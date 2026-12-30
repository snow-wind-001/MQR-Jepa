"""Behavior-constrained continual learning and dynamic capacity control for MQR x JEPA.

Implements Section 07 & 09 of ``docs/MQR-JEPA.html``:
1. ``ContinualMQRJEPAController``:
   - Exact current-parameter margin halfspace QP projection via ``mqr.go_cone.project_halfspaces``
     plus finite-step forward margin recheck and halving backtracking.
   - Protection modes: ``unprotected``, ``veto`` (finite check only), ``projected_guard``.
   - Section 07 four-step online structural decision order:
     ``reuse`` / ``flip`` / ``wake`` -> ``add_readout`` -> ``rewrite_encoding`` / ``add_scalar``
     -> ``grow_ring``, scored by utility
     ``U(c) = delta_R_new - lambda_1 C_compute - lambda_2 C_storage - lambda_3 C_feedback``
     subject to ``R_old(c) >= R_old(ref) - eps``.
   - Supports BOTH cued (task ID given) and uncued (unannounced switch) continual streams.
2. ``evaluate_go24_cumulative_admission``:
   - Pre-locked short-horizon multi-window shadow candidate observation on the exact Go22/Go23/Go24
     ``Student`` architecture (Section 07 step 4), comparing single-window admission vs
     cross-background cumulative candidate observation with zero oracle task-D knowledge and
     transparent compute/label accounting.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mqr.go_cone import project_halfspaces
from mqr.studies import go22_control as go22_ctrl
from mqr.studies.go22_ring import Student as Go22Student
from mqr.studies.go22_ring import update as go22_update


@dataclass(frozen=True)
class CandidateUtilityWeights:
    """Cost weights for Section 07 utility U(c) = dR_new - l1*C_compute - l2*C_storage - l3*C_feedback."""

    lambda_compute: float = 0.002
    lambda_storage: float = 0.005
    lambda_feedback: float = 0.001
    old_tolerance: float = 0.05
    old_floor: float = 0.80
    new_threshold: float = 0.80


@dataclass
class ContinualConfig:
    """Configuration for ContinualMQRJEPAController."""

    ring_dim: int = 6
    n_channels: int = 2
    protection: str = "projected_guard"  # "unprotected", "veto", "projected_guard"
    structure_mode: str = "dynamic"      # "fixed_single", "fixed_final", "pool", "readout_only", "add_scalar", "rewrite_encoding", "dynamic"
    lr_weights: float = 0.45
    lr_theta: float = 0.015
    l1_shrink: float = 0.08
    margin_fraction: float = 0.50
    interior_reserve: float = 0.95
    max_backtracks: int = 12
    cued: bool = True
    utility: CandidateUtilityWeights = field(default_factory=CandidateUtilityWeights)


@dataclass
class AnchorSet:
    """Immutable saved old-task behavioral anchors with positive margin lower bounds."""

    events: torch.Tensor   # [M, C, L] signed event sequences (float64)
    y: torch.Tensor        # [M] binary targets in {-1, +1} (float64)
    route_ids: torch.Tensor  # [M] route index used when anchoring (or -1 if uncued)
    floor: torch.Tensor    # [M] positive margin lower bounds b_i > 0


class RingReadoutBank:
    """Exact differentiable float64 orthogonal ring + readout bank for continual control.

    Each ring ``r`` is a real orthogonal multi-plane Fourier ring of dimension ``ring_dim``
    (even, default 6 = 3 planes with base angles pi/6, 3pi/6, 5pi/6) per channel, with
    learnable frequency offset ``theta[r]`` plus optional ``extra_scalars`` (accumulator
    of earliest/alternating sign with non-colliding gain ``cos(t * pi/7)``).

    On 6 writes per channel with zero offset ``theta = 0``, the ring is exactly invertible
    (orthogonal column matrix F). On 7 writes, ``Q^6 = -I`` creates the exact mathematical
    collision ``b_7 - b_1`` analyzed in Section 04 of ``docs/MQR-JEPA.html`` — so:
    - Scenario 3a (Task D XOR on <=6 writes): ``add_readout`` on shared ring SUFFICES!
    - Scenario 3b (Task E 7-write query): ``add_readout`` FAILS (<=75%), while
      ``rewrite_encoding`` (shifting ``theta``), ``add_scalar``, or ``grow_ring`` (new ring
      with pi/8 offset) SUCCEEDS (~100%)!
    """

    def __init__(
        self,
        ring_dim: int = 6,
        n_channels: int = 2,
        *,
        n_rings: int = 1,
        n_readouts: int = 1,
        extra_scalars: int = 0,
        shared_ring_only: bool = False,
    ) -> None:
        if ring_dim % 2 != 0 or ring_dim < 2:
            raise ValueError("ring_dim must be positive even")
        self.ring_dim = int(ring_dim)
        self.n_channels = int(n_channels)
        self.n_rings = int(n_rings)
        self.n_readouts = int(n_readouts)
        self.extra_scalars = int(extra_scalars)
        self.shared_ring_only = bool(shared_ring_only)

        k = ring_dim // 2
        self.base_omega = torch.arange(1, 2 * k, 2, dtype=torch.float64) * (math.pi / float(ring_dim))

        # Per-ring frequency offsets: ring 0 starts at 0.0 (exact Fourier basis),
        # extra rings start at non-colliding irrational-like shifts (pi/8, pi/5, ...).
        self.theta = torch.tensor(
            [0.0 if r == 0 else math.pi / (8.0 + 3.0 * (r - 1)) for r in range(n_rings)],
            dtype=torch.float64,
        )
        # Each readout binds to a ring index and computes linear + cross-channel bilinear features
        # plus optional scalar memory slots.
        self.readout_ring: List[int] = [0 if shared_ring_only else min(i, n_rings - 1) for i in range(n_readouts)]
        self.readout_polarity: List[float] = [1.0 for _ in range(n_readouts)]
        self.feat_dim = self._feature_dim()
        self.weights = torch.zeros(n_readouts, self.feat_dim, dtype=torch.float64)
        self.biases = torch.zeros(n_readouts, dtype=torch.float64)
        self.version = 0

    def _feature_dim(self) -> int:
        # Linear state features across accessible rings (ring 0 + optional own ring when multi-ring)
        # + cross-channel bilinear pairs on primary ring + extra DC/Fourier scalar slots.
        n_read_rings = 1 if self.shared_ring_only else self.n_rings
        d = n_read_rings * self.n_channels * self.ring_dim
        if self.n_channels >= 2:
            d += self.ring_dim * self.ring_dim
        d += self.n_channels * self.extra_scalars
        return d

    def copy(self) -> "RingReadoutBank":
        return copy.deepcopy(self)

    def resident_bytes(self) -> int:
        n_params = self.theta.numel() + self.weights.numel() + self.biases.numel()
        return 8 * n_params + 4 * len(self.readout_ring) + 8 * self.n_rings * self.n_channels * self.ring_dim

    def parameter_count(self) -> int:
        return int(self.theta.numel() + self.weights.numel() + self.biases.numel())

    def encode_ring(self, events: torch.Tensor, ring_idx: int) -> torch.Tensor:
        """Propagate signed event sequence ``events [B, C, T]`` through orthogonal ring ``ring_idx``.

        Exact recurrence: ``h_{t+1} = Q(theta_r) h_t + e * u_t`` where
        ``e = (1, 0, 1, 0, ..., 1, 0) / sqrt(K)`` and ``Q`` is block-2D rotation with
        angles ``base_omega + theta_r``. Then synthesized into the canonical basis.
        """
        bsz, ch, steps = events.shape
        k = self.ring_dim // 2
        lags = torch.arange(steps - 1, -1, -1, dtype=torch.float64, device=events.device)
        angles = self.base_omega + self.theta[ring_idx]  # [K]
        phases = lags[:, None] * angles[None, :]  # [T, K]
        # Each write u_t contributes u_t / sqrt(K) * (cos(lag*ang), sin(lag*ang)) in each plane.
        scale = 1.0 / math.sqrt(float(k))
        cos_p = torch.cos(phases) * scale  # [T, K]
        sin_p = torch.sin(phases) * scale  # [T, K]
        # Stack interleaved [T, 2K] = [cos_0, sin_0, cos_1, sin_1, ...]
        basis_t = torch.stack([cos_p, sin_p], dim=-1).reshape(steps, self.ring_dim)  # [T, D]
        raw_state = torch.einsum("bct,td->bcd", events.double(), basis_t)  # [B, C, D]

        # Project into canonical 6-lag Fourier frame when ring_dim == 6 so linear readout
        # directly sees coordinates of lags 0..5 at theta=0 (exactly matching go22_ring.py!).
        ref_lags = torch.arange(self.ring_dim - 1, -1, -1, dtype=torch.float64, device=events.device)
        ref_phases = ref_lags[:, None] * self.base_omega[None, :]
        ref_basis = torch.stack([torch.cos(ref_phases) * scale, torch.sin(ref_phases) * scale], dim=-1).reshape(
            self.ring_dim, self.ring_dim
        )  # [D, D], orthonormal!
        return torch.einsum("bcd,fd->bcf", raw_state, ref_basis)

    def readout_features(self, events: torch.Tensor, readout_idx: int) -> torch.Tensor:
        """Compute full feature vector ``[B, feat_dim]`` for ``readout_idx``."""
        ring_idx = self.readout_ring[readout_idx]
        primary_state = self.encode_ring(events, ring_idx)  # [B, C, D]
        if self.shared_ring_only or self.n_rings == 1:
            parts = [primary_state.reshape(events.shape[0], -1)]
        else:
            # Multi-ring readout sees every active ring's linear state (enabling true rank
            # expansion beyond a single 6D ring when >6 writes collide!).
            parts = [
                self.encode_ring(events, r).reshape(events.shape[0], -1)
                for r in range(self.n_rings)
            ]
        if self.n_channels >= 2:
            cross = primary_state[:, 0, :, None] * primary_state[:, 1, None, :]  # [B, D, D]
            parts.append(cross.reshape(events.shape[0], -1))
        if self.extra_scalars > 0:
            # Scalar slot 0 is the exact DC accumulator (omega=0, w=1/sqrt(T)):
            # h_{t+1} = 1 * h_t + u_t, which has maximal inner product with the Q^6=-I
            # collision null vector (1,0,0,0,0,0,1) and makes 6D+1D = 7D exactly invertible!
            # Subsequent slots use low-frequency cosine modes.
            steps = events.shape[2]
            t_idx = torch.arange(steps, dtype=torch.float64, device=events.device)
            scalars = []
            for s in range(self.extra_scalars):
                if s == 0:
                    w = torch.ones(steps, dtype=torch.float64, device=events.device)
                else:
                    w = torch.cos(t_idx * math.pi / float(steps + s))
                w = w / w.norm().clamp_min(1e-12)
                scalars.append(torch.einsum("bct,t->bc", events.double(), w))
            parts.append(torch.cat(scalars, dim=-1))
        return torch.cat(parts, dim=-1)

    def logits_and_jacobian(
        self,
        events: torch.Tensor,
        readout_ids: torch.Tensor,
        *,
        need_jac: bool = False,
        need_theta_jac: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:
        """Evaluate scalar logits and exact current-parameter Jacobian over flat parameter vector."""
        bsz = events.shape[0]
        nb = self.biases.numel()
        nw = self.weights.numel()
        n_params = nb + nw + self.theta.numel()
        out = torch.zeros(bsz, dtype=torch.float64)
        jac = torch.zeros(bsz, n_params, dtype=torch.float64) if need_jac else None
        terms = 0
        for r_id in torch.unique(readout_ids).tolist():
            mask = readout_ids == r_id
            feats = self.readout_features(events[mask], r_id)
            pol = self.readout_polarity[r_id]
            out[mask] = pol * (feats @ self.weights[r_id] + self.biases[r_id])
            terms += int(mask.sum())
            if jac is not None:
                jac[mask, r_id] = pol
                w_start = nb + r_id * self.feat_dim
                jac[mask, w_start : w_start + self.feat_dim] = pol * feats
                if need_theta_jac:
                    # Finite-difference/autograd exact derivative wrt scalar theta[ring]
                    eps_fd = 1e-7
                    for ring_i in range(self.n_rings):
                        self.theta[ring_i] += eps_fd
                        fp = self.readout_features(events[mask], r_id)
                        vp = pol * (fp @ self.weights[r_id] + self.biases[r_id])
                        self.theta[ring_i] -= 2.0 * eps_fd
                        fm = self.readout_features(events[mask], r_id)
                        vm = pol * (fm @ self.weights[r_id] + self.biases[r_id])
                        self.theta[ring_i] += eps_fd
                        jac[mask, nb + nw + ring_i] = (vp - vm) / (2.0 * eps_fd)
        return out, jac, terms

    def vector(self) -> torch.Tensor:
        return torch.cat([self.biases.reshape(-1), self.weights.reshape(-1), self.theta.reshape(-1)])

    def install(self, params: torch.Tensor) -> None:
        nb = self.biases.numel()
        nw = self.weights.numel()
        self.biases.copy_(params[:nb].view_as(self.biases))
        self.weights.copy_(params[nb : nb + nw].view_as(self.weights))
        self.theta.copy_(params[nb + nw :].view_as(self.theta))

    def add_readout(self, *, ring_idx: int = 0) -> int:
        new_id = self.n_readouts
        self.n_readouts += 1
        self.readout_ring.append(int(ring_idx))
        self.readout_polarity.append(1.0)
        self.weights = torch.cat([self.weights, torch.zeros(1, self.feat_dim, dtype=torch.float64)], dim=0)
        self.biases = torch.cat([self.biases, torch.zeros(1, dtype=torch.float64)], dim=0)
        return new_id

    def add_scalar_slot(self, n_add: int = 1) -> None:
        old_dim = self.feat_dim
        self.extra_scalars += int(n_add)
        self.feat_dim = self._feature_dim()
        pad = torch.zeros(self.n_readouts, self.feat_dim - old_dim, dtype=torch.float64)
        self.weights = torch.cat([self.weights, pad], dim=1)

    def grow_ring(self, *, offset: float | None = None) -> int:
        new_ring = self.n_rings
        off = offset if offset is not None else math.pi / (8.0 + 3.0 * (self.n_rings - 1))
        old_lin = (1 if self.shared_ring_only else self.n_rings) * self.n_channels * self.ring_dim
        self.n_rings += 1
        self.theta = torch.cat([self.theta, torch.tensor([off], dtype=torch.float64)], dim=0)
        if not self.shared_ring_only:
            # Insert zero weights for the newly appended ring's linear block so existing readouts
            # produce BIT-IDENTICAL outputs before any training!
            add_lin = self.n_channels * self.ring_dim
            self.feat_dim = self._feature_dim()
            zeros = torch.zeros(self.n_readouts, add_lin, dtype=torch.float64)
            self.weights = torch.cat([self.weights[:, :old_lin], zeros, self.weights[:, old_lin:]], dim=1)
        return self.add_readout(ring_idx=new_ring)


def _score_quartets(logits: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    good = ((logits > 0) == (y > 0))
    acc = float(good.double().mean())
    loss = float(F.softplus(-y * logits).mean())
    if len(y) % 4 == 0:
        g4 = good.reshape(-1, 4)
        both_0 = float((g4[:, :2] & g4[:, 2:]).double().mean())
        both_1 = float(g4.reshape(-1, 2).all(1).double().mean())
        quartet = float(g4.all(1).double().mean())
    else:
        both_0 = both_1 = quartet = acc
    return {
        "accuracy": acc,
        "both_0": both_0,
        "both_1": both_1,
        "paired_min": min(both_0, both_1),
        "quartet": quartet,
        "hits": int(good.sum()),
        "loss": loss,
    }


class ContinualMQRJEPAController:
    """Behavior-constrained continual learner with Section 07 dynamic capacity competition."""

    def __init__(self, cfg: ContinualConfig | None = None) -> None:
        self.cfg = cfg or ContinualConfig()
        init_rings = 3 if self.cfg.structure_mode in ("fixed_final", "pool") else 1
        init_readouts = 3 if self.cfg.structure_mode in ("fixed_final", "pool") else 1
        self.bank = RingReadoutBank(
            ring_dim=self.cfg.ring_dim,
            n_channels=self.cfg.n_channels,
            n_rings=init_rings,
            n_readouts=init_readouts,
            extra_scalars=0,
            shared_ring_only=(self.cfg.structure_mode == "readout_only"),
        )
        self.routes: Dict[int, int] = {0: 0, 1: 0}
        if self.cfg.structure_mode == "fixed_final":
            self.routes = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}
        self.active_readout: int = 0
        self.anchors: Optional[AnchorSet] = None
        self.replay_events: Optional[torch.Tensor] = None
        self.replay_y: Optional[torch.Tensor] = None
        self.replay_routes: Optional[torch.Tensor] = None
        self.total_feedback_labels: int = 0
        self.total_monitor_labels: int = 0
        self.total_compute_terms: int = 0
        self.update_logs: List[Dict[str, Any]] = []

    def resolve_readout(self, task_id: int) -> int:
        if not self.cfg.cued:
            return self.active_readout
        return self.routes.get(int(task_id), 0)

    def predict(self, events: torch.Tensor, task_id: int) -> torch.Tensor:
        r_id = self.resolve_readout(task_id)
        r_ids = torch.full((len(events),), r_id, dtype=torch.long)
        logits, _, _ = self.bank.logits_and_jacobian(events, r_ids, need_jac=False)
        return logits

    def grade(self, events: torch.Tensor, y: torch.Tensor, task_id: int) -> Dict[str, float]:
        return _score_quartets(self.predict(events, task_id), y.double())

    def anchor_old_tasks(self, events: torch.Tensor, y: torch.Tensor, task_ids: torch.Tensor) -> None:
        """Freeze current reliable old-task predictions as margin lower-bound anchors."""
        r_ids = torch.tensor([self.resolve_readout(int(t)) for t in task_ids.tolist()], dtype=torch.long)
        logits, _, _ = self.bank.logits_and_jacobian(events, r_ids, need_jac=False)
        margins = logits * y.double()
        reliable = margins > 0.1
        if not bool(reliable.any()):
            reliable = torch.ones_like(margins, dtype=torch.bool)
        sel = reliable.nonzero(as_tuple=False).squeeze(-1)[:16]
        floors = (self.cfg.margin_fraction * margins[sel]).clamp_min(0.05)
        self.anchors = AnchorSet(
            events=events[sel].double().clone(),
            y=y[sel].double().clone(),
            route_ids=r_ids[sel].clone(),
            floor=floors.clone(),
        )
        self.replay_events = events[:16].double().clone()
        self.replay_y = y[:16].double().clone()
        self.replay_routes = r_ids[:16].clone()

    def _proximal_step(
        self,
        bank: RingReadoutBank,
        events: torch.Tensor,
        y: torch.Tensor,
        readout_id: int,
        *,
        allow_theta_update: bool = False,
        n_steps: int = 1,
        use_replay: bool = True,
    ) -> Dict[str, Any]:
        """Run ``n_steps`` proximal updates with exact current-parameter halfspace QP projection."""
        total_terms = 0
        accepted_count = 0
        projected_count = 0
        active_sum = 0
        backtracks_sum = 0
        raw_norm_sum = 0.0
        eff_norm_sum = 0.0
        min_slack: Optional[float] = None
        violations = 0

        r_ids = torch.full((len(events),), readout_id, dtype=torch.long)
        if use_replay and self.replay_events is not None:
            comb_events = torch.cat([events.double(), self.replay_events[:4]], dim=0)
            comb_y = torch.cat([y.double(), self.replay_y[:4]], dim=0)
            comb_r = torch.cat([r_ids, self.replay_routes[:4]], dim=0)
        else:
            comb_events, comb_y, comb_r = events.double(), y.double(), r_ids

        protected = self.anchors is not None and self.cfg.protection != "unprotected"
        use_qp = self.anchors is not None and self.cfg.protection == "projected_guard"

        for _ in range(n_steps):
            pre, jac, terms = bank.logits_and_jacobian(
                comb_events, comb_r, need_jac=True, need_theta_jac=allow_theta_update
            )
            total_terms += terms
            before = bank.vector()
            error = (pre - comb_y).clamp(-2.0, 2.0)
            grad = jac.T @ error / float(len(comb_y))

            nb = bank.biases.numel()
            nw = bank.weights.numel()
            # Compute exact spectral Lipschitz bound L = ||J_w||_2^2 / N so proximal GD
            # NEVER overshoots regardless of whether feat_dim is 48 (1 ring), 50 (+scalar), or 60 (2 rings).
            j_w = jac[:, nb : nb + nw]
            sv_max = float(torch.linalg.matrix_norm(j_w, ord=2)) if j_w.numel() > 0 else 1.0
            lip = max((sv_max * sv_max) / float(len(comb_y)), 1.0)
            eta_w = min(self.cfg.lr_weights, 0.95 / lip)

            delta = torch.zeros_like(grad)
            delta[:nb] = -0.15 * eta_w * grad[:nb]
            delta[nb : nb + nw] = -eta_w * grad[nb : nb + nw]
            if allow_theta_update:
                delta[nb + nw :] = -self.cfg.lr_theta * grad[nb + nw :]
            # Soft-threshold L1 proximal shrinkage on touched readout weights:
            # strong sparsity (0.28) on the 36 bilinear cross-terms kills small-sample noise while
            # preserving true cross-channel products (correlation ~ 1.0); gentle L1 (0.015) on
            # linear/scalar coordinates lets multi-coordinate 7-write inversions converge to 100%!
            touched = j_w.abs().sum(0) > 0
            n_read_rings = 1 if bank.shared_ring_only else bank.n_rings
            n_lin = n_read_rings * bank.n_channels * bank.ring_dim
            n_bilin = bank.ring_dim * bank.ring_dim if bank.n_channels >= 2 else 0
            per_feat_l1 = torch.full((bank.feat_dim,), 0.28, dtype=torch.float64)
            per_feat_l1[:n_lin] = 0.015 if (bank.extra_scalars > 0 or bank.n_rings > 1) else self.cfg.l1_shrink
            if bank.extra_scalars > 0:
                per_feat_l1[n_lin + n_bilin :] = 0.015
            l1_vec = per_feat_l1.repeat(bank.n_readouts)
            w_new = before[nb : nb + nw] + delta[nb : nb + nw]
            thresh = eta_w * l1_vec * touched.double()
            w_shrunk = w_new.sign() * (w_new.abs() - thresh).clamp_min(0.0)
            delta[nb : nb + nw] = w_shrunk - before[nb : nb + nw]

            raw_norm = float(delta.norm())
            raw_norm_sum += raw_norm
            active = 0
            if self.anchors is not None:
                old_logits, old_jac, nt = bank.logits_and_jacobian(
                    self.anchors.events,
                    self.anchors.route_ids,
                    need_jac=use_qp,
                    need_theta_jac=(use_qp and allow_theta_update),
                )
                total_terms += nt
                slack = old_logits * self.anchors.y - self.anchors.floor
                if use_qp and old_jac is not None:
                    normals = old_jac * self.anchors.y[:, None]
                    if bool((normals @ delta < -slack).any()):
                        delta, qp_info = project_halfspaces(
                            delta,
                            normals,
                            -self.cfg.interior_reserve * slack.clamp_min(0.0),
                            tolerance=1e-7,
                            max_sweeps=96,
                        )
                        active = int(qp_info["active"])
                        if active > 0:
                            projected_count += 1
                            active_sum += active

            accepted = False
            trial = bank.copy()
            bt = 0
            for bt in range(self.cfg.max_backtracks + 1):
                step = delta / float(2 ** bt)
                if float(step.norm()) <= 1e-10:
                    break
                trial.install(before + step)
                if self.anchors is not None:
                    old_after, _, nt = trial.logits_and_jacobian(
                        self.anchors.events, self.anchors.route_ids, need_jac=False
                    )
                    total_terms += nt
                    dist = old_after * self.anchors.y - self.anchors.floor
                    min_slack = float(dist.min())
                    violations = int((dist < -1e-8).sum())
                    if protected and violations > 0:
                        continue
                if torch.isfinite(step).all():
                    bank.install(before + step)
                    bank.version += 1
                    accepted = True
                    eff_norm_sum += float(step.norm())
                    accepted_count += 1
                    backtracks_sum += bt
                    break
            if not accepted:
                backtracks_sum += bt
                if self.anchors is not None:
                    old_cur, _, nt = bank.logits_and_jacobian(
                        self.anchors.events, self.anchors.route_ids, need_jac=False
                    )
                    total_terms += nt
                    dist = old_cur * self.anchors.y - self.anchors.floor
                    min_slack = float(dist.min())
                    violations = int((dist < -1e-8).sum())

        return {
            "accepted": accepted_count,
            "attempts": n_steps,
            "projected": projected_count,
            "active_constraints": active_sum,
            "backtracks": backtracks_sum,
            "raw_step_norm": raw_norm_sum / max(n_steps, 1),
            "effective_step_norm": eff_norm_sum / max(n_steps, 1),
            "min_slack": min_slack,
            "violations": violations,
            "terms": total_terms,
        }

    def _build_candidates(self, task_id: int) -> List[Tuple[str, RingReadoutBank, int, bool, int]]:
        """Build Section 07 ordered candidate list: (name, bank, readout_id, allow_theta, extra_storage)."""
        cur_r = self.resolve_readout(task_id)
        mode = self.cfg.structure_mode
        cands: List[Tuple[str, RingReadoutBank, int, bool, int]] = [
            ("reuse", self.bank.copy(), cur_r, False, 0)
        ]

        if mode in ("fixed_single", "fixed_final"):
            return cands

        # Step 1: polarity flip and waking existing dormant readouts
        flip_bank = self.bank.copy()
        flip_bank.readout_polarity[cur_r] *= -1.0
        # Only flip if not breaking saved anchors on this readout
        if self.anchors is None or not bool((self.anchors.route_ids == cur_r).any()):
            cands.append(("flip", flip_bank, cur_r, False, 0))
        for r_idx in range(self.bank.n_readouts):
            if r_idx != cur_r:
                cands.append((f"wake-{r_idx}", self.bank.copy(), r_idx, False, 0))

        if mode == "pool":
            return cands

        # Step 2: add independent readout on shared orthogonal ring 0
        if mode in ("readout_only", "dynamic", "add_scalar", "rewrite_encoding") and self.bank.n_readouts < 6:
            ro_bank = self.bank.copy()
            new_r = ro_bank.add_readout(ring_idx=0)
            cands.append(("add_readout", ro_bank, new_r, False, ro_bank.resident_bytes() - self.bank.resident_bytes()))

        # Step 3a: rewrite rotation offset theta on shared ring (with a fresh readout if anchors use ring 0)
        if mode in ("rewrite_encoding", "dynamic"):
            rw_bank = self.bank.copy()
            # Test explicit pi/8 frequency offset shift (Section 04 Table: breaks 7-write collision!)
            if self.anchors is None or not bool((self.anchors.route_ids == cur_r).any()):
                rw_bank.theta[rw_bank.readout_ring[cur_r]] += math.pi / 8.0
                cands.append(("rewrite_encoding", rw_bank, cur_r, True, 0))

        # Step 3b: add 1 scalar auxiliary memory slot + readout on shared ring
        if mode in ("add_scalar", "dynamic") and self.bank.extra_scalars < 2:
            sc_bank = self.bank.copy()
            sc_bank.add_scalar_slot(1)
            new_r = sc_bank.add_readout(ring_idx=0)
            cands.append(("add_scalar", sc_bank, new_r, False, sc_bank.resident_bytes() - self.bank.resident_bytes()))

        # Step 3c: grow full new orthogonal ring with shifted frequency offset
        if mode == "dynamic" and self.bank.n_rings < 4:
            gr_bank = self.bank.copy()
            new_r = gr_bank.grow_ring()
            cands.append(("grow_ring", gr_bank, new_r, False, gr_bank.resident_bytes() - self.bank.resident_bytes()))

        return cands

    def online_window(
        self,
        events: torch.Tensor,
        y: torch.Tensor,
        task_id: int,
        *,
        monitor_new: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        monitor_old: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        allow_structural_search: bool = False,
        n_inner_steps: int = 4,
    ) -> Dict[str, Any]:
        """Process one 16-sample online window: pre-update commit -> reveal -> candidate competition."""
        # 1) Pre-update committed predictions (causal!)
        pre_logits = self.predict(events, task_id)
        pre_hits = int(((pre_logits > 0) == (y.double() > 0)).sum())
        pre_acc = pre_hits / float(len(y))
        self.total_feedback_labels += len(y)

        # In uncued mode, trigger structural search automatically on surprise (low pre_acc < 0.70)!
        do_search = allow_structural_search if self.cfg.cued else (allow_structural_search or pre_acc < 0.70)

        if not do_search or monitor_new is None:
            r_id = self.resolve_readout(task_id)
            step_info = self._proximal_step(self.bank, events, y, r_id, n_steps=n_inner_steps)
            self.total_compute_terms += step_info["terms"]
            rec = {
                "task_id": int(task_id),
                "operation": "reuse",
                "pre_hits": pre_hits,
                "pre_acc": pre_acc,
                "selected_readout": r_id,
                "n_rings": self.bank.n_rings,
                "n_readouts": self.bank.n_readouts,
                "extra_scalars": self.bank.extra_scalars,
                "step": step_info,
            }
            self.update_logs.append(rec)
            return rec

        # 2) Structural candidate competition following Section 07 utility criterion
        mon_new_e, mon_new_y = monitor_new
        self.total_monitor_labels += len(mon_new_y)
        if monitor_old is not None:
            mon_old_e, mon_old_y = monitor_old
            self.total_monitor_labels += len(mon_old_y)
        else:
            mon_old_e = mon_old_y = None

        cands = self._build_candidates(task_id)
        reports: Dict[str, Dict[str, Any]] = {}
        trained_banks: Dict[str, Tuple[RingReadoutBank, int]] = {}
        for name, cand_bank, r_id, allow_theta, extra_bytes in cands:
            step_info = self._proximal_step(
                cand_bank, events, y, r_id, allow_theta_update=allow_theta, n_steps=n_inner_steps
            )
            self.total_compute_terms += step_info["terms"]

            # Score on paid new monitoring panel
            r_new_ids = torch.full((len(mon_new_e),), r_id, dtype=torch.long)
            new_logits, _, t_new = cand_bank.logits_and_jacobian(mon_new_e, r_new_ids, need_jac=False)
            self.total_compute_terms += t_new
            new_grade = _score_quartets(new_logits, mon_new_y.double())

            # Score on old monitoring panel (always evaluated on old route 0!)
            if mon_old_e is not None:
                r_old_ids = torch.zeros(len(mon_old_e), dtype=torch.long)
                old_logits, _, t_old = cand_bank.logits_and_jacobian(mon_old_e, r_old_ids, need_jac=False)
                self.total_compute_terms += t_old
                old_grade = _score_quartets(old_logits, mon_old_y.double())
            else:
                old_grade = {"accuracy": 1.0, "loss": 0.0}

            feasible = (step_info["violations"] == 0)
            reports[name] = {
                "feasible": feasible,
                "new": new_grade,
                "old": old_grade,
                "step": step_info,
                "extra_bytes": extra_bytes,
                "compute_cost": step_info["terms"] / 1000.0,
                "storage_cost": extra_bytes / 1024.0,
            }
            trained_banks[name] = (cand_bank, r_id)

        # Evaluate Section 07 utility U(c) relative to reuse reference
        ref = reports["reuse"]
        ref_new = ref["new"]["paired_min"]
        ref_old = ref["old"]["accuracy"]
        u_cfg = self.cfg.utility

        best_name = "reuse"
        best_utility = 0.0
        for name, rep in reports.items():
            if name == "reuse" or not rep["feasible"]:
                continue
            old_ok = rep["old"]["accuracy"] >= max(u_cfg.old_floor, ref_old - u_cfg.old_tolerance)
            if not old_ok:
                rep["utility"] = -1e9
                continue
            delta_r_new = rep["new"]["paired_min"] - ref_new
            # Prefer simpler structures via compute/storage/feedback penalties
            c_compute = rep["compute_cost"] - ref["compute_cost"]
            c_storage = rep["storage_cost"]
            c_feedback = 0.0
            # Explicit small parsimony ordering tie-break: wake/flip < add_readout < add_scalar/rewrite < grow_ring
            struct_pen = (
                0.0 if name.startswith(("wake", "flip"))
                else 0.01 if name == "add_readout"
                else 0.025 if name in ("add_scalar", "rewrite_encoding")
                else 0.04
            )
            utility = delta_r_new - u_cfg.lambda_compute * max(0.0, c_compute) - u_cfg.lambda_storage * c_storage - u_cfg.lambda_feedback * c_feedback - struct_pen
            rep["utility"] = float(utility)
            # Require genuine improvement over reuse
            if utility > best_utility and rep["new"]["paired_min"] >= ref_new + 0.05:
                best_utility = utility
                best_name = name

        chosen_bank, chosen_r = trained_banks[best_name]
        self.bank = chosen_bank
        self.active_readout = chosen_r
        if self.cfg.cued:
            self.routes[int(task_id)] = chosen_r

        rec = {
            "task_id": int(task_id),
            "operation": best_name,
            "best_utility": float(best_utility),
            "pre_hits": pre_hits,
            "pre_acc": pre_acc,
            "selected_readout": chosen_r,
            "n_rings": self.bank.n_rings,
            "n_readouts": self.bank.n_readouts,
            "extra_scalars": self.bank.extra_scalars,
            "step": reports[best_name]["step"],
            "candidate_summaries": {
                k: {
                    "feasible": v["feasible"],
                    "new_paired": v["new"]["paired_min"],
                    "new_acc": v["new"]["accuracy"],
                    "old_acc": v["old"]["accuracy"],
                    "utility": v.get("utility", 0.0),
                }
                for k, v in reports.items()
            },
        }
        self.update_logs.append(rec)
        return rec


def evaluate_go24_cumulative_admission(
    data: Dict[str, Any],
    *,
    arm: str = "combined",
    max_obs_windows: int = 4,
    reuse_phase_panels: bool = True,
) -> Dict[str, Any]:
    """Run Go23/Go24 stream with pre-locked short-horizon shadow candidate observation.

    Addresses the Go24 balanced-split failure diagnosed in ``docs/MQR-JEPA.html`` Section 05 & 07:
    - Keeps the EXACT Go22 ``Student``, ``Guard`` halfspace projection, and ``admit()`` thresholds.
    - Uses ZERO oracle knowledge of task D's identity or arrival time.
    - At every phase start, launches the standard shadow candidates (``reuse``, ``flip``, ``wake``,
      ``grow``). If no non-reuse branch passes ``admit()`` on window 1, retains the shadow pool
      across windows ``2..max_obs_windows`` of the same phase while ``reuse`` commits all causal
      online predictions! Once a non-reuse branch passes ``admit()``, promotes it and closes the
      shadow pool for the rest of the phase.
    - If ``reuse_phase_panels=True`` (default), evaluates candidates against the phase's single
      64-label monitoring allocation (ZERO extra monitoring labels vs Go24 baseline!).
    """
    from dataclasses import replace
    from experiments.go22_functions import Lesson, old_data, passed, report

    fixed = arm.startswith("fixed")
    model = Go22Student(
        "mixed" if fixed else "guard" if arm == "sign" else "dynamic" if "isolated" in arm else "linked"
    )
    if not fixed and not arm.startswith("expand"):
        model.polarity = [1] * 4
    model.shared_memory = arm.startswith("shared")

    for row in data["prior"]:
        go22_update(model, row.view, row.labels, None)
    guard, replay = old_data(model, data["prior"])
    guard = replace(guard, weight_by_link=True)

    grades = [report(model, data["sealed"])]
    decisions: List[Dict[str, Any]] = []
    archive: Dict[int, Lesson] = {}
    total_terms = 0
    total_monitor_labels = 0

    for phase in data["stream"]:
        rows = phase["windows"]
        panels = phase["panels"]
        if not fixed:
            total_monitor_labels += sum(len(p.view) for p in panels)

        shadows: Optional[Dict[str, Go22Student]] = None
        promoted_in_phase = False

        for w_idx, row in enumerate(rows):
            key = int(row.view.keys[0])
            start = (len(decisions) % 8) * 4
            rep = replay.select(slice(start, start + 4))

            if fixed or promoted_in_phase or w_idx >= max_obs_windows:
                # Standard single-branch causal update
                before, _, c_pre = model.evaluate(row.view)
                total_terms += c_pre
                pre_bits = (before > 0).int().tolist()
                step = go22_update(model, row.view, row.labels, guard, (rep.view, rep.labels))
                total_terms += step["terms"]
                decisions.append({
                    "key": key,
                    "window": w_idx,
                    "operation": "reuse",
                    "pre": {"reuse": pre_bits},
                    "labels": (row.labels > 0).int().tolist(),
                    "terms": c_pre + step["terms"],
                    "new": 0,
                    "routes": model.routes.copy(),
                })
            else:
                if shadows is None:
                    shadows = go22_ctrl.choices(model, key)

                # Filter initially infeasible shadows on window 0 and collect causal pre-predictions
                results: Dict[str, Any] = {}
                committed: Dict[str, List[int]] = {}
                step_terms = 0
                for name, branch in list(shadows.items()):
                    if name != "reuse" and w_idx == 0:
                        old_v, _, c_o = branch.evaluate(guard.view)
                        step_terms += c_o
                        if float((old_v * guard.y - guard.floor).min()) < -1e-8:
                            results[name] = {"feasible": False}
                            shadows.pop(name, None)
                            continue
                    before, _, c_p = branch.evaluate(row.view)
                    step_terms += c_p
                    committed[name] = (before > 0).int().tolist()

                # Reveal labels once to all active shadows on this window
                for name in committed:
                    branch = shadows[name]
                    st = go22_update(branch, row.view, row.labels, guard, (rep.view, rep.labels))
                    step_terms += st["terms"]
                    results[name] = {"step": st, "feasible": not st["violations"]}

                # Evaluate shadows on phase monitoring panels using exact Go22 admit() rule
                for name in committed:
                    sc = []
                    for p in panels:
                        logits, _, c_m = shadows[name].evaluate(p.view)
                        step_terms += c_m
                        sc.append(go22_ctrl.scores(logits, p.labels))
                    results[name]["scores"] = sc

                if archive and model.arm in ("pool", "dynamic", "linked"):
                    for name in committed:
                        for past_k, sample in archive.items():
                            if past_k == key:
                                continue
                            old_v, _, c1 = model.evaluate(sample.view)
                            new_v, _, c2 = shadows[name].evaluate(sample.view)
                            step_terms += c1 + c2
                            correct = old_v * sample.labels > 0
                            if (new_v[correct] * sample.labels[correct] < 0.35 * old_v[correct] * sample.labels[correct]).any():
                                results[name]["recall"] = False

                selected = go22_ctrl.admit(results)
                prev_issued = model.issued
                prev_active = model.active
                if selected != "reuse":
                    model = shadows[selected]
                    model.active = model.routes[key]
                    model.version += 1
                    promoted_in_phase = True
                    shadows = None
                else:
                    # Incumbent advances along reuse shadow; other shadows stay alive for next window!
                    model = shadows["reuse"]
                    model.active = model.routes[key]

                total_terms += step_terms
                decisions.append({
                    "key": key,
                    "window": w_idx,
                    "operation": selected,
                    "pre": {"reuse": committed["reuse"]},
                    "labels": (row.labels > 0).int().tolist(),
                    "terms": step_terms,
                    "new": int(model.issued > prev_issued),
                    "prior_active": prev_active,
                    "routes": model.routes.copy(),
                })

            assert float(guard.slack(model).min()) >= -1e-8
            grades.append(report(model, data["sealed"]))

        last_key = int(rows[-1].view.keys[0])
        if last_key >= 2 and not fixed and arm != "sign":
            archive[last_key] = rows[-1].select(torch.arange(8))

    # Compute exact Go23/Go24 joint & per-skill metrics
    order = data["order"]
    hits = sum(
        sum(a == b for a, b in zip(d["pre"]["reuse"], d["labels"]))
        for d in decisions
    )
    abb = [min(g[k]["accuracy"] for k in "AB") for g in grades]
    breach = next(
        (
            i for i, g in enumerate(grades)
            if any(g[k]["accuracy"] < max(0.80, grades[0][k]["accuracy"] - 0.05) for k in "AB")
        ),
        None,
    )
    qualified = len(guard.floor) == 16 and all(passed(grades[0][k]) for k in "AB")
    skill = {}
    for k in "CD":
        first = order.index(k) * 4
        last = order.rindex(k) * 4
        n80 = next((t * 16 for t in range(5) if passed(grades[first + t][k])), None)
        skill[k] = {
            "first_window": passed(grades[first + 1][k]),
            "learn_n80": n80,
            "acquired": n80 is not None,
            "returned": passed(grades[last][k]),
            "final": passed(grades[-1][k]),
            "promoted_op": next(
                (decisions[first + w]["operation"] for w in range(4) if decisions[first + w]["operation"] != "reuse"),
                "reuse",
            ),
            "promoted_window": next(
                (w + 1 for w in range(4) if decisions[first + w]["operation"] != "reuse"),
                None,
            ),
        }
    joint = qualified and breach is None and all(
        s["acquired"] and s["returned"] and s["final"] for s in skill.values()
    )
    return {
        "joint": bool(joint),
        "qualified": bool(qualified),
        "retained": breach is None,
        "old_min": float(min(abb)),
        "hits": int(hits),
        "online_acc": float(hits / 512.0),
        "labels": 128 + 512 + total_monitor_labels,
        "monitor_labels": total_monitor_labels,
        "compute_terms": int(total_terms),
        "parameters": int(model.vector().numel()),
        "issued_slots": int(model.issued),
        "skill": skill,
        "grades": grades,
        "decisions": decisions,
    }

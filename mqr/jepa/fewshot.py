"""Few-shot learning algorithms for MQR x JEPA across embodied MuJoCo robotics and orthogonal-ring tasks.

Implements three zero-leakage, zero-oracle few-shot components:
1. ``FewShotOrthogonalAdapter``:
   Fast-weight readout adapter over a frozen/shared ``RingReadoutBank`` supporting closed-form
   Woodbury ridge, recursive rank-1 Sherman-Morrison updates, optional polarity/prototype reuse,
   cross-background sparse debiasing, Proposition 2 collision escalation, and exact current-parameter
   halfspace QP anchor projection via ``mqr.go_cone.project_halfspaces`` (keeping old-task
   forgetting ``F_old ~ 0``).
2. ``FewShotMQRJEPAWorldModel`` & ``SupportTaskPrototypeEncoder``:
   Wraps any pretrained ``MQRJEPAWorldModel`` (MuJoCo TwoRoom, Reacher, PushCube, or generic
   continuous/discrete control) with a support-set task prototype encoder
   ``e_task = TaskEncoder({(r_i, a_i)}_{i=1}^K)`` and 0-step / 1-step fast-weight adaptation
   for real closed-loop ``mujoco.mj_step`` navigation and manipulation without mutating the
   frozen backbone.
3. ``evaluate_go24_fewshot_admission`` & ``debiased_go22_update``:
   Exact Go22 ``Student`` + ``Guard`` + ``admit()`` stream evaluator with zero task-D oracle
   and hard cap ``<= 1,152`` labels (zero extra feedback or monitoring labels vs Go24).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mqr.go_cone import project_halfspaces
from mqr.jepa.continual import AnchorSet, RingReadoutBank, _score_quartets
from mqr.jepa.mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    TwoRoomEpisode,
    episodes_to_tensors,
)
from mqr.jepa.world_model import MQRJEPAWorldModel
from mqr.studies import go22_control as go22_ctrl
from mqr.studies.go22_ring import Guard as Go22Guard
from mqr.studies.go22_ring import LINK as GO22_LINK
from mqr.studies.go22_ring import LINKED as GO22_LINKED
from mqr.studies.go22_ring import N_FEATURES as GO22_N_FEATURES
from mqr.studies.go22_ring import Student as Go22Student
from mqr.studies.go22_ring import UNPROTECTED as GO22_UNPROTECTED
from mqr.studies.go22_ring import View as Go22View
from mqr.studies.go22_ring import update as go22_update


# ---------------------------------------------------------------------------
# Helpers: Zero-leakage support/query splitting & linear algebra primitives
# ---------------------------------------------------------------------------


def sample_disjoint_support_query(
    events: torch.Tensor,
    y: torch.Tensor,
    k_shots: int,
    *,
    seed: int = 0,
    unpaired_backgrounds: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically partition ``(events, y)`` into strictly disjoint support (K) and query sets.

    Args:
        events: Tensor of shape ``[N, ...]``.
        y: Target tensor of shape ``[N]``.
        k_shots: Number of support samples ``1 <= k_shots < N``.
        seed: Explicit deterministic seed.
        unpaired_backgrounds: If True and ``N % 4 == 0`` (quartet data), pick at most one row
            per quartet when ``k_shots <= N // 4`` so cross-background nuisance correlation is
            genuinely tested rather than cancelled by complete quartets.
    """
    n = int(events.shape[0])
    k = int(k_shots)
    if k < 1 or k >= n:
        raise ValueError(f"k_shots must satisfy 1 <= k_shots < N (got k={k}, N={n})")
    gen = torch.Generator().manual_seed(int(seed))
    if unpaired_backgrounds and n % 4 == 0 and k <= n // 4:
        n_q = n // 4
        q_perm = torch.randperm(n_q, generator=gen)[:k]
        cell_pick = torch.randint(0, 4, (k,), generator=gen)
        sup_idx = q_perm * 4 + cell_pick
    else:
        sup_idx = torch.randperm(n, generator=gen)[:k]
    sup_mask = torch.zeros(n, dtype=torch.bool)
    sup_mask[sup_idx] = True
    qry_idx = (~sup_mask).nonzero(as_tuple=False).squeeze(-1)
    # Invariant: strict disjointness
    assert not bool(sup_mask[qry_idx].any())
    return events[sup_idx], y[sup_idx], events[qry_idx], y[qry_idx]


def woodbury_ridge_solve(
    features: torch.Tensor,
    targets: torch.Tensor,
    ridge_lambda: float = 1.0,
    *,
    feature_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Exact closed-form Woodbury ridge solver with O(1) exact Leave-One-Out MSE.

    Solves ``min_w ||X w - y||_2^2 + lambda ||Gamma^{-1/2} w||_2^2`` in float64 using
    the dual ``N x N`` kernel when ``N < D`` and the primal ``D x D`` system when ``D <= N``.

    Args:
        features: Design matrix ``X [N, D]``.
        targets: Targets ``y [N]`` or ``[N, M]``.
        ridge_lambda: Positive regularization coefficient.
        feature_weights: Optional nonnegative prior variances ``gamma [D]``.

    Returns:
        ``(weights [D] or [D, M], loo_mse)``.
    """
    x = features.to(dtype=torch.float64)
    y_in = targets.to(dtype=torch.float64)
    squeeze_out = y_in.ndim == 1
    y = y_in.unsqueeze(-1) if squeeze_out else y_in
    n, d = x.shape
    lam = max(float(ridge_lambda), 1e-8)

    if feature_weights is not None:
        gamma = feature_weights.to(dtype=torch.float64, device=x.device).clamp_min(0.0)
        x_g = x * gamma.unsqueeze(0)
    else:
        gamma = None
        x_g = x

    if n <= d:
        # Dual Woodbury solve: K = X Gamma X^T + lam I_N
        k_mat = x_g @ x.T
        eye_n = torch.eye(n, dtype=torch.float64, device=x.device)
        k_reg = k_mat + lam * eye_n
        k_inv = torch.linalg.pinv(k_reg) if n == 1 else torch.linalg.solve(k_reg, eye_n)
        alpha = k_inv @ y
        w = x_g.T @ alpha
        # Exact hat matrix diagonal H_ii = (K (K + lam I)^{-1})_ii = 1 - lam * (K + lam I)^{-1}_ii
        one_minus_h = (lam * torch.diag(k_inv)).clamp_min(1e-6)
        resid = y - x @ w
        loo_err = resid / one_minus_h.unsqueeze(-1)
        loo_mse = float(loo_err.pow(2).mean())
    else:
        # Primal solve: (X^T X + lam Gamma^{-1}) w = X^T y -> scale by sqrt(gamma)
        if gamma is not None:
            s = gamma.sqrt()
            xs = x * s.unsqueeze(0)
            a_mat = xs.T @ xs + lam * torch.eye(d, dtype=torch.float64, device=x.device)
            a_inv = torch.linalg.solve(a_mat, torch.eye(d, dtype=torch.float64, device=x.device))
            w_s = a_inv @ (xs.T @ y)
            w = s.unsqueeze(-1) * w_s
            h_diag = (xs * (xs @ a_inv)).sum(dim=-1)
        else:
            a_mat = x.T @ x + lam * torch.eye(d, dtype=torch.float64, device=x.device)
            a_inv = torch.linalg.solve(a_mat, torch.eye(d, dtype=torch.float64, device=x.device))
            w = a_inv @ (x.T @ y)
            h_diag = (x * (x @ a_inv)).sum(dim=-1)
        one_minus_h = (1.0 - h_diag).clamp_min(1e-6)
        resid = y - x @ w
        loo_err = resid / one_minus_h.unsqueeze(-1)
        loo_mse = float(loo_err.pow(2).mean())

    return (w.squeeze(-1) if squeeze_out else w), loo_mse


def sherman_morrison_recursive_ridge(
    features: torch.Tensor,
    targets: torch.Tensor,
    ridge_lambda: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact rank-1 recursive Sherman-Morrison-Woodbury solver as shots arrive one by one.

    Maintains ``P_t = (lam I + sum_{i<=t} x_i x_i^T)^{-1}`` and ``w_t = P_t (sum_{i<=t} x_i y_i)``
    with exact mathematical identity to batch ridge ``(X^T X + lam I)^{-1} X^T y``.

    Args:
        features: ``[K, D]`` support feature matrix.
        targets: ``[K]`` scalar support targets.
        ridge_lambda: Positive ridge regularization parameter.

    Returns:
        ``(weights [D], cov_inv [D, D])`` in float64.
    """
    x = features.to(dtype=torch.float64)
    y = targets.to(dtype=torch.float64).reshape(-1)
    k, d = x.shape
    lam = max(float(ridge_lambda), 1e-8)
    p_inv = torch.eye(d, dtype=torch.float64, device=x.device) / lam
    w = torch.zeros(d, dtype=torch.float64, device=x.device)
    for i in range(k):
        xi = x[i]
        yi = y[i]
        px = p_inv @ xi
        denom = 1.0 + float(xi @ px)
        gain = px / denom
        err = float(yi) - float(xi @ w)
        w = w + gain * err
        p_inv = p_inv - torch.outer(gain, px)
    return w, p_inv


def ard_sparse_bayesian_solve(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_iters: int = 10,
    final_ridge: float = 5e-2,
    sigma2_min: float = 1e-3,
) -> Tuple[torch.Tensor, float]:
    """Correlation-initialized Sparse Bayesian Learning (MacKay ARD) in dual Woodbury form.

    Avoids rank-deficient dense Gram inversion when ``N < D`` (Lesson B1) by initializing
    per-feature prior variances ``gamma_j ~ |corr_j|^4`` and matched noise variance
    ``sigma_0^2 = 0.5 * tr(X Gamma X^T) / N``, then pruning irrelevant nuisance columns
    via iterative MacKay evidence maximization followed by debiased restricted ridge.

    Args:
        features: Design matrix ``X [N, D]``.
        targets: Target vector ``y [N]``.
        n_iters: Number of MacKay evidence-maximization iterations.
        final_ridge: Ridge regularization on the surviving sparse support.
        sigma2_min: Lower bound on empirical-Bayes noise variance.

    Returns:
        ``(weights [D], loo_mse)`` in float64.
    """
    x = features.to(dtype=torch.float64)
    y = targets.to(dtype=torch.float64).reshape(-1)
    n, d = x.shape
    y_norm = float(y.norm())
    if n == 0 or d == 0 or y_norm <= 1e-12:
        return torch.zeros(d, dtype=torch.float64, device=x.device), float(y.pow(2).mean()) if n > 0 else 0.0

    col_norm = x.pow(2).sum(dim=0).sqrt().clamp_min(1e-12)
    abs_corr = (x.T @ y).abs() / (col_norm * y_norm)
    max_corr = float(abs_corr.max())
    if max_corr <= 1e-12:
        return torch.zeros(d, dtype=torch.float64, device=x.device), float(y.pow(2).mean())

    gamma = (abs_corr / max_corr).pow(4).clamp_min(1e-4)
    sigma2 = max(float((x.pow(2) * gamma.unsqueeze(0)).sum()) / float(n) * 0.5, 1e-2)
    eye_n = torch.eye(n, dtype=torch.float64, device=x.device)

    for _ in range(max(1, int(n_iters))):
        gmax = float(gamma.max())
        active = gamma > 1e-5 * max(gmax, 1e-12)
        if not bool(active.any()):
            break
        xa = x[:, active]
        ga = gamma[active]
        xg = xa * ga.unsqueeze(0)
        c_mat = xg @ xa.T + sigma2 * eye_n
        alpha = torch.linalg.solve(c_mat, y)
        mu_a = xg.T @ alpha
        v_mat = torch.linalg.solve(c_mat, xg)
        s_a = (xa * v_mat).sum(dim=0).clamp(1e-6, 1.0 - 1e-6)
        gamma_new = torch.zeros_like(gamma)
        gamma_new[active] = (mu_a.pow(2) / s_a).clamp_max(1e4)
        resid = y - xa @ mu_a
        denom = max(float(n) - float(s_a.sum()), 1.0)
        sigma2 = min(max(float(resid.pow(2).sum()) / denom, sigma2_min), 2.0)
        gamma = gamma_new

    gmax = float(gamma.max())
    if gmax <= 1e-10:
        return torch.zeros(d, dtype=torch.float64, device=x.device), float(y.pow(2).mean())
    supp = gamma > 1e-2 * gmax
    if not bool(supp.any()):
        supp = torch.zeros(d, dtype=torch.bool, device=x.device)
        supp[abs_corr.argmax()] = True
    ws, loo_mse = woodbury_ridge_solve(x[:, supp], y, ridge_lambda=final_ridge)
    w_full = torch.zeros(d, dtype=torch.float64, device=x.device)
    w_full[supp] = ws
    return w_full, loo_mse


# ---------------------------------------------------------------------------
# Pillar 1: FewShotOrthogonalAdapter (Symbolic / Orthogonal Ring Bank)
# ---------------------------------------------------------------------------


@dataclass
class FewShotAdapterConfig:
    """Configuration for ``FewShotOrthogonalAdapter`` (RSI Round 3: Hierarchical ARD + Prop-2 Escalation)."""

    ring_dim: int = 6
    n_channels: int = 2
    ridge_lambda: float = 1.0
    method: str = "ard_hierarchical"
    enable_polarity_check: bool = True
    enable_collision_escalation: bool = True
    enable_hierarchical_subspace: bool = True
    allow_extra_scalar: bool = True
    allow_second_ring: bool = True
    use_anchor_guard: bool = True
    interior_reserve: float = 0.95
    max_backtracks: int = 12
    ard_iters: int = 10
    noise_floor: float = 1e-3


@dataclass
class AdaptationResult:
    """Structured telemetry returned by ``FewShotOrthogonalAdapter.adapt()``."""

    readout_id: int
    operation: str
    k_shots: int
    support_acc: float
    support_mse: float
    loo_mse: float
    collision_detected: bool
    n_rings: int
    extra_scalars: int
    anchor_violations: int
    min_anchor_slack: Optional[float]
    elapsed_ms: float
    method_used: str


class FewShotOrthogonalAdapter:
    """Fast-weight readout adapter over a frozen/shared ``RingReadoutBank``.

    Supports:
    - Closed-form Woodbury ridge & exact recursive rank-1 Sherman-Morrison updates
    - Zero-leakage old-task anchor protection via ``project_halfspaces`` (``F_old ~ 0``)
    - Extensible debiasing, hierarchical subspace selection, and Proposition 2 collision checks
    """

    def __init__(
        self,
        bank: Optional[RingReadoutBank] = None,
        anchors: Optional[AnchorSet] = None,
        cfg: Optional[FewShotAdapterConfig] = None,
        **kwargs: Any,
    ) -> None:
        base_cfg = cfg or FewShotAdapterConfig()
        if kwargs:
            valid_fields = set(FewShotAdapterConfig.__dataclass_fields__.keys())
            updates = {k: v for k, v in kwargs.items() if k in valid_fields}
            if updates:
                base_cfg = replace(base_cfg, **updates)
        self.cfg = base_cfg
        self.bank: RingReadoutBank = (
            bank.copy()
            if bank is not None
            else RingReadoutBank(ring_dim=self.cfg.ring_dim, n_channels=self.cfg.n_channels)
        )
        self.anchors: Optional[AnchorSet] = copy.deepcopy(anchors) if anchors is not None else None
        self.routes: Dict[int, int] = {0: 0, 1: 0}
        self.adaptation_logs: List[AdaptationResult] = []

    def resolve_readout(self, task_id: int) -> int:
        return self.routes.get(int(task_id), 0)

    def predict(self, events: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        """Predict scalar logits ``[B]`` for ``events [B, C, T]`` under ``task_id``."""
        r_id = self.resolve_readout(task_id)
        r_ids = torch.full((events.shape[0],), r_id, dtype=torch.long)
        logits, _, _ = self.bank.logits_and_jacobian(events.double(), r_ids, need_jac=False)
        return logits

    def grade(self, events: torch.Tensor, y: torch.Tensor, task_id: int = 0) -> Dict[str, float]:
        """Grade predictions on ``(events, y)`` using exact quartet/paired metrics."""
        return _score_quartets(self.predict(events, task_id), y.double())

    def old_task_retention(self, events: torch.Tensor, y: torch.Tensor, task_id: int = 0) -> Dict[str, float]:
        """Evaluate old-task accuracy and anchor slack after adaptation."""
        g = self.grade(events, y, task_id=task_id)
        min_slack = None
        violations = 0
        if self.anchors is not None:
            anc_logits, _, _ = self.bank.logits_and_jacobian(
                self.anchors.events, self.anchors.route_ids, need_jac=False
            )
            slack = anc_logits * self.anchors.y - self.anchors.floor
            min_slack = float(slack.min())
            violations = int((slack < -1e-8).sum())
        return {
            **g,
            "min_anchor_slack": min_slack,
            "anchor_violations": violations,
        }

    def anchor_old_tasks(
        self,
        events: torch.Tensor,
        y: torch.Tensor,
        task_ids: torch.Tensor,
        *,
        margin_fraction: float = 0.50,
        max_anchors: int = 16,
    ) -> AnchorSet:
        """Freeze reliable old-task predictions as immutable positive-margin halfspace anchors."""
        r_ids = torch.tensor([self.resolve_readout(int(t)) for t in task_ids.tolist()], dtype=torch.long)
        logits, _, _ = self.bank.logits_and_jacobian(events.double(), r_ids, need_jac=False)
        margins = logits * y.double()
        reliable = margins > 0.1
        if not bool(reliable.any()):
            reliable = torch.ones_like(margins, dtype=torch.bool)
        sel = reliable.nonzero(as_tuple=False).squeeze(-1)[:max_anchors]
        floors = (float(margin_fraction) * margins[sel]).clamp_min(0.05)
        self.anchors = AnchorSet(
            events=events[sel].double().clone(),
            y=y[sel].double().clone(),
            route_ids=r_ids[sel].clone(),
            floor=floors.clone(),
        )
        return self.anchors

    def fit_base_task(
        self,
        events: torch.Tensor,
        y: torch.Tensor,
        *,
        task_id: int = 0,
        anchor_events: Optional[torch.Tensor] = None,
        anchor_y: Optional[torch.Tensor] = None,
        margin_fraction: float = 0.50,
    ) -> Dict[str, float]:
        """Fit initial base task readout (e.g., Task A) on readout 0 and optionally anchor it."""
        r_id = self.resolve_readout(task_id)
        feats = self.bank.readout_features(events.double(), r_id)
        w, _ = woodbury_ridge_solve(feats, y.double(), ridge_lambda=0.5)
        self.bank.weights[r_id].copy_(w)
        self.bank.biases[r_id] = 0.0
        self.bank.version += 1
        if anchor_events is not None and anchor_y is not None:
            t_ids = torch.full((len(anchor_y),), int(task_id), dtype=torch.long)
            self.anchor_old_tasks(anchor_events, anchor_y, t_ids, margin_fraction=margin_fraction)
        return self.grade(events, y, task_id=task_id)

    def sherman_morrison_fit(
        self,
        features: torch.Tensor,
        y: torch.Tensor,
        *,
        ridge_lambda: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact recursive rank-1 Sherman-Morrison ridge update for streaming K-shot adaptation."""
        lam = self.cfg.ridge_lambda if ridge_lambda is None else float(ridge_lambda)
        return sherman_morrison_recursive_ridge(features, y, ridge_lambda=lam)

    def _install_guarded_readout(
        self,
        bank: RingReadoutBank,
        readout_id: int,
        target_w: torch.Tensor,
        target_b: float,
    ) -> Tuple[int, Optional[float]]:
        """Install ``(target_w, target_b)`` onto ``bank`` while strictly respecting ``self.anchors``."""
        before = bank.vector()
        cand = bank.copy()
        cand.weights[readout_id].copy_(target_w.to(dtype=torch.float64))
        cand.biases[readout_id] = float(target_b)
        raw_delta = cand.vector() - before

        if self.anchors is None or not self.cfg.use_anchor_guard:
            bank.install(before + raw_delta)
            bank.version += 1
            return 0, None

        old_logits, old_jac, _ = bank.logits_and_jacobian(
            self.anchors.events, self.anchors.route_ids, need_jac=True, need_theta_jac=False
        )
        slack = old_logits * self.anchors.y - self.anchors.floor
        delta = raw_delta
        if old_jac is not None:
            normals = old_jac * self.anchors.y[:, None]
            if bool((normals @ delta < -slack).any()):
                delta, _ = project_halfspaces(
                    delta,
                    normals,
                    -self.cfg.interior_reserve * slack.clamp_min(0.0),
                    tolerance=1e-7,
                    max_sweeps=96,
                )

        trial = bank.copy()
        min_slack: Optional[float] = None
        violations = 0
        for bt in range(self.cfg.max_backtracks + 1):
            step = delta / float(2 ** bt)
            trial.install(before + step)
            old_after, _, _ = trial.logits_and_jacobian(
                self.anchors.events, self.anchors.route_ids, need_jac=False
            )
            dist = old_after * self.anchors.y - self.anchors.floor
            min_slack = float(dist.min())
            violations = int((dist < -1e-8).sum())
            if violations == 0 and torch.isfinite(step).all():
                bank.install(before + step)
                bank.version += 1
                return 0, min_slack

        # Fallback: keep incumbent untouched if every halved step violates anchors
        old_cur, _, _ = bank.logits_and_jacobian(
            self.anchors.events, self.anchors.route_ids, need_jac=False
        )
        dist = old_cur * self.anchors.y - self.anchors.floor
        return int((dist < -1e-8).sum()), float(dist.min())

    def _solve_on_bank(
        self,
        bank: RingReadoutBank,
        ev: torch.Tensor,
        y: torch.Tensor,
        readout_id: int,
    ) -> Tuple[torch.Tensor, float, float, float, bool, str]:
        """Evaluate exact sparse correlation, overdetermined per-channel linear, and ARD candidates on ``bank``."""
        feats = bank.readout_features(ev, readout_id)
        k, d = feats.shape
        col_norm = feats.pow(2).sum(dim=0).sqrt().clamp_min(1e-12)
        y_norm = y.norm().clamp_min(1e-12)
        corr = (feats.T @ y) / (col_norm * y_norm)
        abs_c = corr.abs()
        max_c = float(abs_c.max())

        # 1) Exact maximal-correlation sparse support (preserves symmetry when ultra-low K has ties)
        if max_c >= 0.999:
            tied = abs_c >= 0.999
            n_t = int(tied.sum())
            idx = tied.nonzero(as_tuple=False).squeeze(-1)
            wt, lt = woodbury_ridge_solve(feats[:, idx], y, ridge_lambda=0.5 if n_t > 1 else 1e-3)
            wf = torch.zeros(d, dtype=torch.float64, device=ev.device)
            wf[idx] = wt
            mse = float((feats @ wf - y).pow(2).mean())
            return wf, lt, mse, 1.0, (n_t == 1), f"exact_sparse_{n_t}"

        # 2) Overdetermined per-channel linear (+scalar) subspaces (exact for 7-write E7 once DC scalar added!)
        if self.cfg.enable_hierarchical_subspace:
            n_read_rings = 1 if bank.shared_ring_only else bank.n_rings
            ring_d = bank.ring_dim
            n_ch = bank.n_channels
            n_lin = n_read_rings * n_ch * ring_d
            n_bilin = ring_d * ring_d if n_ch >= 2 else 0
            best_ch = None
            for ch in range(n_ch):
                cols: List[int] = []
                for r_i in range(n_read_rings):
                    off_r = r_i * n_ch * ring_d + ch * ring_d
                    cols.extend(range(off_r, off_r + ring_d))
                for s_i in range(bank.extra_scalars):
                    cols.append(n_lin + n_bilin + s_i * n_ch + ch)
                if k > len(cols):
                    idx = torch.tensor(cols, dtype=torch.long, device=ev.device)
                    wc, lc = woodbury_ridge_solve(feats[:, idx], y, ridge_lambda=1e-6)
                    wf = torch.zeros(d, dtype=torch.float64, device=ev.device)
                    wf[idx] = wc
                    mse_c = float((feats @ wf - y).pow(2).mean())
                    acc_c = float((((feats @ wf) > 0) == (y > 0)).double().mean())
                    cert_c = (mse_c < 1e-4) and (acc_c >= 0.999)
                    cand = (wf, lc, mse_c, acc_c, cert_c, f"ch{ch}_linear")
                    if best_ch is None or mse_c < best_ch[2]:
                        best_ch = cand
            if best_ch is not None and best_ch[4]:
                return best_ch

        # 3) Correlation-initialized MacKay ARD over full feature bank
        wa, la = ard_sparse_bayesian_solve(
            feats, y, n_iters=self.cfg.ard_iters, final_ridge=5e-2, sigma2_min=self.cfg.noise_floor
        )
        mse_a = float((feats @ wa - y).pow(2).mean())
        acc_a = float((((feats @ wa) > 0) == (y > 0)).double().mean())
        return wa, la, mse_a, acc_a, False, "ard_whitened"

    def adapt(
        self,
        support_events: torch.Tensor,
        support_y: torch.Tensor,
        task_id: int = 2,
        *,
        allow_state_growth: bool = True,
        create_new_readout: bool = True,
        method: Optional[str] = None,
    ) -> AdaptationResult:
        """Adapt to an unseen rule from ``K`` support examples with strict anchor protection.

        Args:
            support_events: ``[K, C, T]`` signed event histories.
            support_y: ``[K]`` binary targets in ``{-1, +1}``.
            task_id: Route ID to bind the adapted readout to.
            allow_state_growth: Whether Proposition 2 collision escalation may expand ring/scalar slots.
            create_new_readout: If True, allocate a fresh readout head (preserving old readouts).
            method: Optional override (``"ard_hierarchical"``, ``"ridge"``, ``"sherman_morrison"``).
        """
        t0 = time.perf_counter()
        ev = support_events.double()
        y = support_y.double().reshape(-1)
        k_shots = int(len(y))
        active_method = (method or self.cfg.method).lower()

        if active_method in ("ridge", "sherman_morrison"):
            r_id = self.bank.add_readout(ring_idx=0) if create_new_readout else self.resolve_readout(task_id)
            feats = self.bank.readout_features(ev, r_id)
            if active_method == "sherman_morrison":
                w_hat, _ = self.sherman_morrison_fit(feats, y, ridge_lambda=self.cfg.ridge_lambda)
                _, loo_mse = woodbury_ridge_solve(feats, y, ridge_lambda=self.cfg.ridge_lambda)
                op = "sherman_morrison"
            else:
                w_hat, loo_mse = woodbury_ridge_solve(feats, y, ridge_lambda=self.cfg.ridge_lambda)
                op = "fast_ridge"
            violations, min_slack = self._install_guarded_readout(self.bank, r_id, w_hat, 0.0)
            self.routes[int(task_id)] = r_id
            sup_logits = self.predict(ev, task_id=int(task_id))
            res = AdaptationResult(
                readout_id=r_id,
                operation=op,
                k_shots=k_shots,
                support_acc=float(((sup_logits > 0) == (y > 0)).double().mean()),
                support_mse=float((sup_logits - y).pow(2).mean()),
                loo_mse=loo_mse,
                collision_detected=False,
                n_rings=self.bank.n_rings,
                extra_scalars=self.bank.extra_scalars,
                anchor_violations=violations,
                min_anchor_slack=min_slack,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                method_used=active_method,
            )
            self.adaptation_logs.append(res)
            return res

        # Tier 0: 1-shot polarity / prototype reuse check against existing bank readouts
        if self.cfg.enable_polarity_check:
            for existing_r in range(self.bank.n_readouts):
                w_ex = self.bank.weights[existing_r]
                if float(w_ex.norm()) <= 1e-8:
                    continue
                f_ex = self.bank.readout_features(ev, existing_r)
                pol_ex = self.bank.readout_polarity[existing_r]
                logits_ex = pol_ex * (f_ex @ w_ex + self.bank.biases[existing_r])
                if float(((logits_ex > 0) == (y > 0)).double().mean()) >= 0.999:
                    r_id = self.bank.add_readout(ring_idx=self.bank.readout_ring[existing_r]) if create_new_readout else existing_r
                    w_copy = (pol_ex * w_ex).clone()
                    b_copy = float(pol_ex * self.bank.biases[existing_r])
                    violations, min_slack = self._install_guarded_readout(self.bank, r_id, w_copy, b_copy)
                    self.routes[int(task_id)] = r_id
                    sup_l = self.predict(ev, task_id=int(task_id))
                    res = AdaptationResult(
                        readout_id=r_id,
                        operation="reuse_proto",
                        k_shots=k_shots,
                        support_acc=float(((sup_l > 0) == (y > 0)).double().mean()),
                        support_mse=float((sup_l - y).pow(2).mean()),
                        loo_mse=0.0,
                        collision_detected=False,
                        n_rings=self.bank.n_rings,
                        extra_scalars=self.bank.extra_scalars,
                        anchor_violations=violations,
                        min_anchor_slack=min_slack,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        method_used=active_method,
                    )
                    self.adaptation_logs.append(res)
                    return res
                if float(((-logits_ex > 0) == (y > 0)).double().mean()) >= 0.999:
                    # Allocate fresh readout initialized to exact antipode so old readout stays untouched!
                    r_id = self.bank.add_readout(ring_idx=self.bank.readout_ring[existing_r]) if create_new_readout else self.resolve_readout(task_id)
                    w_flip = (-pol_ex * w_ex).clone()
                    b_flip = float(-pol_ex * self.bank.biases[existing_r])
                    violations, min_slack = self._install_guarded_readout(self.bank, r_id, w_flip, b_flip)
                    self.routes[int(task_id)] = r_id
                    sup_l = self.predict(ev, task_id=int(task_id))
                    res = AdaptationResult(
                        readout_id=r_id,
                        operation="flip_proto",
                        k_shots=k_shots,
                        support_acc=float(((sup_l > 0) == (y > 0)).double().mean()),
                        support_mse=float((sup_l - y).pow(2).mean()),
                        loo_mse=0.0,
                        collision_detected=False,
                        n_rings=self.bank.n_rings,
                        extra_scalars=self.bank.extra_scalars,
                        anchor_violations=violations,
                        min_anchor_slack=min_slack,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        method_used=active_method,
                    )
                    self.adaptation_logs.append(res)
                    return res

        # Tier 1 & 2: Single-ring hierarchical / ARD solve on current bank
        cand_bank = self.bank.copy()
        r_id = cand_bank.add_readout(ring_idx=0) if create_new_readout else self.resolve_readout(task_id)
        w0, loo0, mse0, acc0, cert0, op0 = self._solve_on_bank(cand_bank, ev, y, r_id)
        chosen_bank, chosen_r, chosen_w, chosen_loo, chosen_op = cand_bank, r_id, w0, loo0, op0
        collision_detected = False

        # Tier 3: Proposition 2 collision detection & state escalation (DC scalar -> 2nd shifted ring)
        can_escalate = (
            allow_state_growth
            and self.cfg.enable_collision_escalation
            and not cert0
            and ev.shape[2] > self.bank.ring_dim
        )
        if can_escalate:
            if self.cfg.allow_extra_scalar and self.bank.extra_scalars < 2:
                sc_bank = self.bank.copy()
                sc_bank.add_scalar_slot(1)
                r_sc = sc_bank.add_readout(ring_idx=0) if create_new_readout else self.resolve_readout(task_id)
                w1, loo1, mse1, acc1, cert1, op1 = self._solve_on_bank(sc_bank, ev, y, r_sc)
                if cert1 or (mse1 < mse0 * 0.25 and acc1 >= acc0):
                    chosen_bank, chosen_r, chosen_w, chosen_loo = sc_bank, r_sc, w1, loo1
                    chosen_op = f"escalate_scalar_{op1}"
                    collision_detected = True
            if not collision_detected and self.cfg.allow_second_ring and self.bank.n_rings < 3:
                gr_bank = self.bank.copy()
                r_gr = gr_bank.grow_ring(offset=math.pi / 8.0)
                w2, loo2, mse2, acc2, cert2, op2 = self._solve_on_bank(gr_bank, ev, y, r_gr)
                if cert2 or (mse2 < mse0 * 0.25 and acc2 >= acc0):
                    chosen_bank, chosen_r, chosen_w, chosen_loo = gr_bank, r_gr, w2, loo2
                    chosen_op = f"escalate_ring_{op2}"
                    collision_detected = True

        violations, min_slack = self._install_guarded_readout(chosen_bank, chosen_r, chosen_w, 0.0)
        self.bank = chosen_bank
        self.routes[int(task_id)] = chosen_r

        sup_logits = self.predict(ev, task_id=int(task_id))
        sup_acc = float(((sup_logits > 0) == (y > 0)).double().mean())
        sup_mse = float((sup_logits - y).pow(2).mean())

        res = AdaptationResult(
            readout_id=chosen_r,
            operation=chosen_op,
            k_shots=k_shots,
            support_acc=sup_acc,
            support_mse=sup_mse,
            loo_mse=chosen_loo,
            collision_detected=collision_detected,
            n_rings=self.bank.n_rings,
            extra_scalars=self.bank.extra_scalars,
            anchor_violations=violations,
            min_anchor_slack=min_slack,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            method_used=active_method,
        )
        self.adaptation_logs.append(res)
        return res


# ---------------------------------------------------------------------------
# Pillar 2: FewShotMQRJEPAWorldModel (Embodied MuJoCo World Model Few-Shot)
# ---------------------------------------------------------------------------


def _extract_episode_field(ep: Any, *names: str, default: Any = None) -> Any:
    """Duck-typed field accessor supporting both dataclass episodes and dicts."""
    if isinstance(ep, dict):
        for n in names:
            if n in ep and ep[n] is not None:
                return ep[n]
        return default
    for n in names:
        if hasattr(ep, n):
            val = getattr(ep, n)
            if val is not None:
                return val
    return default


def collate_robotic_episodes(
    episodes: Sequence[Any],
    *,
    action_dim: int,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate generic MuJoCo robotic episodes (TwoRoom, Reacher, PushCube) into batched tensors."""
    if len(episodes) == 0:
        raise ValueError("episodes must be non-empty")
    if isinstance(episodes[0], TwoRoomEpisode):
        return episodes_to_tensors(episodes, device=device)

    obs_seqs, masks, goals, prev_as, first_as = [], [], [], [], []
    for ep in episodes:
        oseq = np.asarray(_extract_episode_field(ep, "obs_seq", "history_obs"), dtype=np.float32)
        if oseq.ndim == 1:
            oseq = oseq[None, :]
        wmask = _extract_episode_field(ep, "write_mask")
        if wmask is None:
            wmask_arr = np.ones((oseq.shape[0],), dtype=np.float32)
        else:
            wmask_arr = np.asarray(wmask, dtype=np.float32)
        gobs = _extract_episode_field(ep, "goal_obs")
        if gobs is None:
            gobs_arr = oseq[-1].copy()
        else:
            gobs_arr = np.asarray(gobs, dtype=np.float32)
        pa = _extract_episode_field(ep, "prev_action")
        if pa is None:
            pa_arr = np.zeros((action_dim,), dtype=np.float32)
        else:
            pa_arr = np.asarray(pa, dtype=np.float32)
        fa = _extract_episode_field(ep, "first_action_target", "first_action")
        if fa is None:
            nav_a = _extract_episode_field(ep, "nav_actions", "actions")
            if nav_a is not None and len(nav_a) > 0:
                fa_arr = np.asarray(nav_a[0], dtype=np.float32)
            else:
                fa_arr = np.zeros((action_dim,), dtype=np.float32)
        else:
            fa_arr = np.asarray(fa, dtype=np.float32)
        obs_seqs.append(oseq)
        masks.append(wmask_arr)
        goals.append(gobs_arr)
        prev_as.append(pa_arr)
        first_as.append(fa_arr)

    return {
        "obs_seq": torch.from_numpy(np.stack(obs_seqs, axis=0)).to(device),
        "write_mask": torch.from_numpy(np.stack(masks, axis=0)).to(device),
        "goal_obs": torch.from_numpy(np.stack(goals, axis=0)).to(device),
        "prev_action": torch.from_numpy(np.stack(prev_as, axis=0)).to(device),
        "first_action": torch.from_numpy(np.stack(first_as, axis=0)).to(device),
    }


@dataclass
class FewShotWorldModelConfig:
    """Configuration for ``FewShotMQRJEPAWorldModel`` (RSI Round 3: Scale-Calibrated MVDR + Crisp Manifold)."""

    task_embed_dim: int = 32
    ridge_lambda: float = 1.0
    n_fast_steps: int = 0
    fast_lr: float = 0.05
    feature_mode: str = "mvdr_svd_harmonic"
    use_prototype_reprojection: bool = True
    proto_sharpness: float = 20.0
    mvdr_reg: float = 5e-2
    attention_temp: float = 1.0
    use_residual_calibrator: bool = True
    residual_trigger_mse: float = 0.03
    residual_ridge_lambda: float = 1.0


@dataclass
class SupportTaskContext:
    """Zero-leakage task prototype and fast weights extracted strictly from K support episodes."""

    e_task: torch.Tensor
    k_shots: int
    support_states: torch.Tensor
    support_actions: torch.Tensor
    fast_weights: torch.Tensor
    fast_bias: torch.Tensor
    polarity_score: float
    feature_mean: torch.Tensor
    feature_std: torch.Tensor
    support_mse: float
    branch_mode: str = "linear_residual"  # "base_reuse", "base_flip", "subspace_linear", "subspace_harmonic", "linear_residual"
    branch_beamformer: Optional[torch.Tensor] = None  # [D_r, m]
    branch_weights: Optional[torch.Tensor] = None     # [D_b]
    branch_center: Optional[torch.Tensor] = None      # [D_r]
    proto_pos: Optional[torch.Tensor] = None          # [D_r]
    proto_neg: Optional[torch.Tensor] = None          # [D_r]
    act_axis: Optional[torch.Tensor] = None           # [A]
    act_mid: Optional[torch.Tensor] = None            # [A]
    residual_w: Optional[torch.Tensor] = None
    residual_b: Optional[torch.Tensor] = None
    residual_feat_mean: Optional[torch.Tensor] = None
    residual_feat_std: Optional[torch.Tensor] = None
    mode: str = "mvdr_svd_harmonic"


def _harmonic_subspace_features(coords: torch.Tensor) -> torch.Tensor:
    """Build SO(2)-rotation-invariant linear + harmonic quadratic basis from low-rank coords ``[B, m]``.

    For ``m = 2``, ``[c_0, c_1, c_0 * c_1, 0.5 * (c_0^2 - c_1^2)]`` spans EVERY linear combination
    AND EVERY cross-cue XOR product regardless of arbitrary 2D orthogonal SVD basis rotation!
    """
    m = coords.shape[-1]
    parts = [coords]
    for i in range(m):
        for j in range(i + 1, m):
            parts.append((coords[:, i] * coords[:, j]).unsqueeze(-1))
            parts.append((0.5 * (coords[:, i] ** 2 - coords[:, j] ** 2)).unsqueeze(-1))
    return torch.cat(parts, dim=-1)


class SupportTaskPrototypeEncoder(nn.Module):
    """Encodes ``K`` support pairs ``{(r_i, a_i)}_{i=1}^K`` into task prototype ``e_task`` & fast weights.

    Combines prototypical signed-feature correlation ``(1/K) sum_i (r_i outer a_i)`` with
    attention weighting over support ring states ``r_i`` and support actions ``a_i``, plus
    exact MVDR-whitened low-rank subspace harmonic classification for zero-step unseen-rule adaptation.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        task_embed_dim: int = 32,
        cfg: Optional[FewShotWorldModelConfig] = None,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.task_embed_dim = int(task_embed_dim)
        self.cfg = cfg or FewShotWorldModelConfig(task_embed_dim=task_embed_dim)

        self.key_proj = nn.Linear(state_dim, task_embed_dim, bias=False)
        self.val_proj = nn.Linear(state_dim + action_dim, task_embed_dim)
        self.proto_proj = nn.Linear(state_dim * action_dim + action_dim, task_embed_dim)
        nn.init.orthogonal_(self.key_proj.weight)

    def extract_ring_features(
        self,
        r_states: torch.Tensor,
        *,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map ring states ``[B, D_r]`` to normalized feature vectors ``[B, D_f]``."""
        r = r_states.to(dtype=torch.float32)
        if mean is None:
            mean = r.mean(dim=0) if r.shape[0] > 1 else torch.zeros_like(r[0])
        if std is None:
            std = r.std(dim=0, unbiased=False).clamp_min(1e-3) if r.shape[0] > 1 else torch.ones_like(r[0])
        r_norm = (r - mean.unsqueeze(0)) / std.unsqueeze(0)
        return r_norm, mean, std

    def forward(
        self,
        support_states: torch.Tensor,
        support_actions: torch.Tensor,
        *,
        base_actions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode ``(support_states [K, D_r], support_actions [K, A])`` into ``(e_task, fast_dict)``."""
        k = support_states.shape[0]
        r_norm, r_mean, r_std = self.extract_ring_features(support_states)
        a_sup = support_actions.to(dtype=torch.float32)

        # 1) Signed-feature prototypical correlation: [D_r, A]
        signed_corr = (r_norm.T @ a_sup) / float(max(k, 1))
        act_mean = a_sup.mean(dim=0)
        proto_in = torch.cat([signed_corr.reshape(-1), act_mean], dim=-1)

        # 2) Attention pooling over support pairs (r_i, a_i)
        keys = self.key_proj(r_norm)  # [K, E]
        vals = F.gelu(self.val_proj(torch.cat([r_norm, a_sup], dim=-1)))  # [K, E]
        attn_logits = (keys @ keys.T) / math.sqrt(float(self.task_embed_dim))
        attn_w = torch.softmax(attn_logits / max(self.cfg.attention_temp, 1e-3), dim=-1)
        attn_ctx = (attn_w @ vals).mean(dim=0)  # [E]

        e_task = F.layer_norm(self.proto_proj(proto_in) + attn_ctx, (self.task_embed_dim,))

        # 3) Closed-form fast-weight ridge mapping r_norm -> target residual (or action)
        target_y = (a_sup - base_actions.to(dtype=torch.float32)) if base_actions is not None else a_sup
        ones = torch.ones((k, 1), dtype=r_norm.dtype, device=r_norm.device)
        phi = torch.cat([r_norm, ones], dim=-1)
        w_aug, _ = woodbury_ridge_solve(phi, target_y, ridge_lambda=self.cfg.ridge_lambda)
        w_aug = w_aug.to(dtype=torch.float32, device=r_norm.device)
        fast_w = w_aug[:-1]  # [D_f, A]
        fast_b = w_aug[-1]   # [A]

        return e_task, {
            "fast_weights": fast_w,
            "fast_bias": fast_b,
            "feature_mean": r_mean,
            "feature_std": r_std,
            "signed_corr": signed_corr,
        }


class FewShotMQRJEPAWorldModel(nn.Module):
    """In-context support-conditioned INTACT world model wrapping ``MQRJEPAWorldModel``.

    Keeps the wrapped ``base_model`` (encoder, orthogonal ring memory, predictor, INTACT
    action operator) frozen so source-task capabilities have zero forgetting while adapting
    to unseen MuJoCo rules and continuous control variations from ``K`` support episodes via:
    1) **Prototype Manifold Re-Projection** onto the frozen INTACT backbone's native memory
       manifold ``(proto_pos, proto_neg)``, preserving 100% multi-step closed-loop navigation.
    2) **Analytical Q-Propagated MVDR Beamformer + SO(2)-Invariant Harmonic Subspace Classifier**
       extracting low-rank cue coordinates while rejecting continuous delay distractors.
    3) **LOO-Gated Continuous Trajectory Fast-Weight Residual Calibrator** for shifted-physics
       robotic control without mutating ``base_model`` (``F_old = 0.0``).
    """

    def __init__(
        self,
        base_model: MQRJEPAWorldModel,
        cfg: Optional[FewShotWorldModelConfig] = None,
        *,
        source_episodes: Optional[Sequence[Any]] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.cfg = cfg or FewShotWorldModelConfig()
        self.task_encoder = SupportTaskPrototypeEncoder(
            state_dim=base_model.cfg.state_dim,
            action_dim=base_model.cfg.action_dim,
            task_embed_dim=self.cfg.task_embed_dim,
            cfg=self.cfg,
        )
        self.active_context: Optional[SupportTaskContext] = None
        d_r = base_model.cfg.state_dim
        d_a = base_model.cfg.action_dim
        self.register_buffer("proto_pos", torch.zeros(d_r))
        self.register_buffer("proto_neg", torch.zeros(d_r))
        self.register_buffer("r_src_mean", torch.zeros(d_r))
        self.register_buffer("cov_dist", torch.zeros(d_r, d_r, dtype=torch.float64))
        self.register_buffer("act_axis", torch.zeros(d_a))
        self.register_buffer("act_mid", torch.zeros(d_a))
        self.register_buffer("proto_ready", torch.tensor(False))
        if source_episodes is not None and len(source_episodes) > 0:
            self.fit_source_prototypes(source_episodes)

    @torch.no_grad()
    def _estimate_distractor_covariance(
        self,
        comp_diffs: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Analytically propagate per-step delay-write covariance through the exact orthogonal ring Q."""
        d_r = self.base_model.cfg.state_dim
        t_len = comp_diffs.shape[1]
        if t_len <= 3:
            return torch.zeros(d_r, d_r, dtype=torch.float64)

        # Delay frames are non-initial active write steps before the final decision step.
        mask_mean = write_mask.float().mean(dim=0)
        delay_idx = [t for t in range(2, t_len - 1) if float(mask_mean[t]) > 0.5]
        if not delay_idx:
            return torch.zeros(d_r, d_r, dtype=torch.float64)

        delay_writes = comp_diffs[:, delay_idx, :].reshape(-1, d_r).double()
        if delay_writes.shape[0] < 4:
            return torch.zeros(d_r, d_r, dtype=torch.float64)
        dw_c = delay_writes - delay_writes.mean(dim=0, keepdim=True)
        cov_step = (dw_c.T @ dw_c) / float(delay_writes.shape[0])

        mem = self.base_model.memory
        if hasattr(mem, "ring_matrices") and not getattr(mem, "input_conditioned", False):
            static_q = mem.ring_matrices(None).double()  # [R, ring_dim, ring_dim]
            ret = float(getattr(mem, "retention", 1.0))
            q_full = torch.zeros(d_r, d_r, dtype=torch.float64, device=static_q.device)
            n_rings = int(getattr(mem, "n_rings", 1))
            ring_dim = int(getattr(mem, "ring_dim", d_r))
            for r_i in range(n_rings):
                s0 = r_i * ring_dim
                q_full[s0 : s0 + ring_dim, s0 : s0 + ring_dim] = ret * static_q[r_i]
            extra_sc = int(getattr(mem, "extra_scalars", 0))
            if extra_sc > 0:
                s_off = n_rings * ring_dim
                idx = torch.arange(s_off, d_r, device=static_q.device)
                q_full[idx, idx] = ret

            cov_dist = torch.zeros(d_r, d_r, dtype=torch.float64, device=static_q.device)
            # Each delay write at time t sits at lag (t_len - 1 - t) at decision time
            for t in delay_idx:
                lag = (t_len - 1) - t
                qk = torch.linalg.matrix_power(q_full, lag)
                cov_dist = cov_dist + qk @ cov_step.to(static_q.device) @ qk.T
            return cov_dist.cpu()

        return float(len(delay_idx)) * cov_step.cpu()

    @torch.no_grad()
    def fit_source_prototypes(
        self,
        source_episodes: Sequence[Any],
        *,
        device: torch.device | str = "cpu",
    ) -> Dict[str, float]:
        """Extract canonical branch prototypes, principal action axis, and Q-propagated distractor cov
        strictly from source training episodes (zero target leakage)."""
        self.base_model.eval()
        batch = collate_robotic_episodes(
            source_episodes, action_dim=self.base_model.cfg.action_dim, device=device
        )
        roll = self.base_model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        r_last = roll["r_last"]
        fa = batch["first_action"].float()

        # Auto-discover leading principal branch axis v1 of source first actions (domain-agnostic!)
        fa_mean = fa.mean(dim=0)
        fa_c = fa - fa_mean.unsqueeze(0)
        sep = 0.0
        if fa.shape[0] >= 2 and float(fa_c.norm()) > 1e-5:
            _, s_vals, vh = torch.linalg.svd(fa_c, full_matrices=False)
            axis = vh[0]
            proj = fa_c @ axis
            pos_mask = proj >= 0.0
            neg_mask = ~pos_mask
            if bool(pos_mask.any()) and bool(neg_mask.any()) and batch["obs_seq"].shape[1] > 1:
                p_pos = r_last[pos_mask].mean(dim=0)
                p_neg = r_last[neg_mask].mean(dim=0)
                sep = float(torch.linalg.norm(p_pos - p_neg))
                if sep > 1e-4:
                    a_pos = fa[pos_mask].mean(dim=0)
                    a_neg = fa[neg_mask].mean(dim=0)
                    a_diff = a_pos - a_neg
                    a_unit = a_diff / a_diff.norm().clamp_min(1e-6)
                    self.proto_pos.copy_(p_pos.to(self.proto_pos.device))
                    self.proto_neg.copy_(p_neg.to(self.proto_neg.device))
                    self.r_src_mean.copy_((0.5 * (p_pos + p_neg)).to(self.r_src_mean.device))
                    self.act_axis.copy_(a_unit.to(self.act_axis.device))
                    self.act_mid.copy_((0.5 * (a_pos + a_neg)).to(self.act_mid.device))
                    self.proto_ready.fill_(True)

        cov_d = self._estimate_distractor_covariance(roll["comp_diffs"], batch["write_mask"])
        self.cov_dist.copy_(cov_d.to(self.cov_dist.device))
        return {"n_source": float(len(source_episodes)), "prototype_separation": sep}

    def _compute_null_ring_state(
        self,
        obs_seq: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute zero-cue reference ring state by repeating decision frame obs_seq[-1] across T."""
        null_obs = obs_seq[:1, -1:].expand_as(obs_seq[:1])
        return self.base_model.rollout_memory(null_obs, write_mask=write_mask[:1])["r_last"][0]

    def _build_residual_features(
        self,
        a_base: torch.Tensor,
        obs: torch.Tensor,
        z_t: torch.Tensor,
        m_goal: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> torch.Tensor:
        """Compact domain-agnostic state-action features for continuous physics residual calibration."""
        return torch.cat([a_base, obs, z_t, m_goal, prev_a], dim=-1)

    def _remap_memory_state(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        ctx: SupportTaskContext,
    ) -> torch.Tensor:
        """Map raw query ring state ``r_t`` onto the frozen INTACT backbone's native memory manifold."""
        if not self.cfg.use_prototype_reprojection or ctx.proto_pos is None or ctx.proto_neg is None:
            return r_t
        dev = r_t.device
        p_pos = ctx.proto_pos.to(dev).unsqueeze(0)
        p_neg = ctx.proto_neg.to(dev).unsqueeze(0)

        if ctx.branch_mode == "base_reuse":
            return r_t

        if ctx.branch_mode == "base_flip":
            # Strictly r_t-only MVDR source-prototype discriminant (100% consistent across step 0 and steps 1..T!)
            if ctx.branch_beamformer is not None and ctx.branch_center is not None:
                center = ctx.branch_center.to(dev).unsqueeze(0)
                w_src = ctx.branch_beamformer.to(dev)  # [D_r, 1]
                s_base = ((r_t - center) @ w_src).squeeze(-1)
            else:
                a_raw = self.base_model.act_direct(z_t, r_t, z_goal, prev_action)
                axis = ctx.act_axis.to(dev)
                mid = ctx.act_mid.to(dev)
                s_base = (a_raw - mid.unsqueeze(0)) @ axis
            s_hat = torch.tanh(-self.cfg.proto_sharpness * s_base).unsqueeze(-1)
            return 0.5 * (1.0 + s_hat) * p_pos + 0.5 * (1.0 - s_hat) * p_neg

        if ctx.branch_mode in ("subspace_linear", "subspace_harmonic") and ctx.branch_beamformer is not None:
            center = ctx.branch_center.to(dev).unsqueeze(0)
            beam = ctx.branch_beamformer.to(dev)
            w_b = ctx.branch_weights.to(dev)
            coords = (r_t - center) @ beam  # [B, m]
            if ctx.branch_mode == "subspace_harmonic":
                feats = _harmonic_subspace_features(coords)
            else:
                feats = torch.cat([coords, torch.ones((coords.shape[0], 1), device=dev, dtype=coords.dtype)], dim=-1)
            score = feats @ w_b
            s_hat = torch.tanh(self.cfg.proto_sharpness * score).unsqueeze(-1)
            return 0.5 * (1.0 + s_hat) * p_pos + 0.5 * (1.0 - s_hat) * p_neg

        return r_t

    def _fit_dense_trajectory_residual(
        self,
        support_eps: Sequence[Any],
        r_adapted_sup: torch.Tensor,
        z_goal_sup: torch.Tensor,
        device: torch.device | str,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], float]:
        """LOO-gated continuous physics residual adapter fitted on dense support trajectories."""
        obs_list, pa_list, act_list, r_list, zg_list = [], [], [], [], []
        for i, ep in enumerate(support_eps):
            nav_o = _extract_episode_field(ep, "nav_obs", "obs")
            nav_a = _extract_episode_field(ep, "nav_actions", "actions")
            if nav_o is None or nav_a is None or len(nav_a) == 0:
                continue
            nav_o_arr = np.asarray(nav_o, dtype=np.float32)
            nav_a_arr = np.asarray(nav_a, dtype=np.float32)
            pa0 = _extract_episode_field(ep, "prev_action")
            pa0_arr = np.zeros((nav_a_arr.shape[1],), dtype=np.float32) if pa0 is None else np.asarray(pa0, dtype=np.float32)
            t_nav = nav_a_arr.shape[0]
            for t in range(t_nav):
                obs_list.append(nav_o_arr[t])
                pa_list.append(pa0_arr if t == 0 else nav_a_arr[t - 1])
                act_list.append(nav_a_arr[t])
                r_list.append(r_adapted_sup[i])
                zg_list.append(z_goal_sup[i])

        if len(act_list) < 4:
            return None, None, None, None, 0.0

        o_t = torch.from_numpy(np.stack(obs_list, axis=0)).to(device)
        pa_t = torch.from_numpy(np.stack(pa_list, axis=0)).to(device)
        a_tgt = torch.from_numpy(np.stack(act_list, axis=0)).to(device)
        r_t = torch.stack(r_list, dim=0).to(device)
        zg_t = torch.stack(zg_list, dim=0).to(device)

        _, z_t = self.base_model.encode(o_t)
        a_aligned = self.base_model.act_direct(z_t, r_t, zg_t, pa_t)
        aligned_mse = float(F.mse_loss(a_aligned, a_tgt))
        if aligned_mse <= self.cfg.residual_trigger_mse:
            return None, None, None, None, aligned_mse

        m_goal = zg_t - z_t
        raw_f = self._build_residual_features(a_aligned, o_t, z_t, m_goal, pa_t)
        f_mean = raw_f.mean(dim=0)
        f_std = raw_f.std(dim=0, unbiased=False).clamp_min(1e-3)
        f_norm = (raw_f - f_mean.unsqueeze(0)) / f_std.unsqueeze(0)
        ones = torch.ones((f_norm.shape[0], 1), device=device, dtype=f_norm.dtype)
        phi = torch.cat([f_norm, ones], dim=-1)
        delta_tgt = a_tgt - a_aligned

        best_w = None
        best_loo = aligned_mse
        for lam in (0.1, 0.5, 2.0, 8.0):
            w_cand, loo_mse = woodbury_ridge_solve(phi, delta_tgt, ridge_lambda=lam)
            if loo_mse < best_loo * 0.92:
                best_loo = loo_mse
                best_w = w_cand

        if best_w is None:
            return None, None, None, None, aligned_mse
        w_f = best_w.to(dtype=torch.float32, device=device)
        return w_f[:-1], w_f[-1], f_mean, f_std, best_loo

    def adapt_from_support(
        self,
        support_eps: Sequence[Any],
        *,
        n_fast_steps: Optional[int] = None,
        device: torch.device | str = "cpu",
    ) -> SupportTaskContext:
        """Build a zero-leakage ``SupportTaskContext`` strictly from ``K`` support episodes."""
        self.base_model.eval()
        self.task_encoder.eval()
        batch = collate_robotic_episodes(
            support_eps, action_dim=self.base_model.cfg.action_dim, device=device
        )
        with torch.no_grad():
            roll = self.base_model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
            r_sup = roll["r_last"]
            z_sup = roll["z_last"]
            _, z_goal = self.base_model.encode(batch["goal_obs"])
            a_base = self.base_model.act_direct(z_sup, r_sup, z_goal, batch["prev_action"])
            a_sup = batch["first_action"].float()

            e_task, fast = self.task_encoder(r_sup, a_sup, base_actions=a_base)
            denom = float(a_base.norm() * a_sup.norm()) + 1e-8
            polarity_score = float((a_base * a_sup).sum() / denom)

            # Resolve canonical source prototypes & action axis (from fit_source_prototypes or support fallback)
            has_history = batch["obs_seq"].shape[1] > 1
            p_pos = p_neg = r_center = a_axis = a_mid = None
            if self.cfg.use_prototype_reprojection and has_history:
                if bool(self.proto_ready.item()):
                    p_pos = self.proto_pos.to(device)
                    p_neg = self.proto_neg.to(device)
                    r_center = self.r_src_mean.to(device)
                    a_axis = self.act_axis.to(device)
                    a_mid = self.act_mid.to(device)
                else:
                    # Fallback if fit_source_prototypes was not called: infer cleanly from support & r_null
                    r_null = self._compute_null_ring_state(batch["obs_seq"], batch["write_mask"])
                    a_ref = torch.cat([a_base, a_sup], dim=0)
                    a_mid_fb = a_ref.mean(dim=0)
                    a_c = a_ref - a_mid_fb.unsqueeze(0)
                    if float(a_c.norm()) > 1e-5:
                        _, _, vh = torch.linalg.svd(a_c, full_matrices=False)
                        a_axis = vh[0]
                        a_mid = a_mid_fb
                        s_b = (a_base - a_mid.unsqueeze(0)) @ a_axis
                        pos_b = s_b >= 0.0
                        neg_b = ~pos_b
                        if bool(pos_b.any()) and bool(neg_b.any()):
                            p_pos = r_sup[pos_b].mean(dim=0)
                            p_neg = r_sup[neg_b].mean(dim=0)
                            r_center = 0.5 * (p_pos + p_neg)
                        elif len(support_eps) >= 1:
                            p_one = r_sup[0]
                            p_opp = 2.0 * r_null - p_one
                            if float(s_b[0]) >= 0.0:
                                p_pos, p_neg = p_one, p_opp
                            else:
                                p_pos, p_neg = p_opp, p_one
                            r_center = r_null

            branch_mode = "linear_residual"
            beamformer: Optional[torch.Tensor] = None
            branch_w: Optional[torch.Tensor] = None

            if p_pos is not None and p_neg is not None and a_axis is not None and a_mid is not None:
                y_sup = torch.where(((a_sup - a_mid.unsqueeze(0)) @ a_axis) >= 0.0, 1.0, -1.0).double()
                y_base = torch.where(((a_base - a_mid.unsqueeze(0)) @ a_axis) >= 0.0, 1.0, -1.0).double()
                same_acc = float((y_base == y_sup).double().mean())
                flip_acc = float((-y_base == y_sup).double().mean())

                if same_acc >= 0.999:
                    branch_mode = "base_reuse"
                elif flip_acc >= 0.999:
                    branch_mode = "base_flip"
                    # Precompute exact MVDR-whitened source branch vector (depends ONLY on r_t, never on post-step-0 obs!)
                    u_src = (0.5 * (p_pos - p_neg)).double().unsqueeze(-1)  # [D_r, 1]
                    d_r = u_src.shape[0]
                    cov_d = self.cov_dist.to(dtype=torch.float64, device=u_src.device)
                    cov_scale = float(torch.trace(cov_d)) / float(d_r)
                    reg_eff = max(self.cfg.mvdr_reg * cov_scale, 1e-6)
                    sig_reg = cov_d + reg_eff * torch.eye(d_r, dtype=torch.float64, device=u_src.device)
                    a_src = torch.linalg.solve(sig_reg, u_src)
                    denom_src = float((u_src.T @ a_src).item())
                    if abs(denom_src) > 1e-8:
                        beamformer = (a_src / denom_src).to(dtype=torch.float32, device=device)
                elif r_sup.shape[0] >= 3:
                    # Low-rank SVD of centered support states + Analytical Q-Propagated MVDR Beamformer
                    r_sup_d = r_sup.double()
                    dr = r_sup_d - r_sup_d.mean(dim=0, keepdim=True)
                    _, s_vals, vh = torch.linalg.svd(dr, full_matrices=False)
                    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
                    rank_m = int((s_vals > max(1e-4 * s_max, 1e-6)).sum().item())
                    rank_m = max(1, min(rank_m, 3, r_sup.shape[0] - 1))

                    k_scale = math.sqrt(float(r_sup.shape[0]))
                    u_sig = vh[:rank_m].T * (s_vals[:rank_m] / k_scale).clamp_min(1e-6)  # [D_r, m]
                    d_r = r_sup_d.shape[1]
                    cov_d = self.cov_dist.to(dtype=torch.float64, device=r_sup_d.device)
                    # Scale-calibrated MVDR reg: tracks actual cov_scale (never washes out Cauchy-compressed cov!)
                    cov_scale = float(torch.trace(cov_d)) / float(d_r)
                    reg_eff = max(self.cfg.mvdr_reg * cov_scale, 1e-6)
                    sig_reg = cov_d + reg_eff * torch.eye(d_r, dtype=torch.float64, device=r_sup_d.device)
                    a_mat = torch.linalg.solve(sig_reg, u_sig)
                    m_mat = u_sig.T @ a_mat
                    w_mvdr = a_mat @ torch.linalg.solve(
                        m_mat + 1e-8 * torch.eye(rank_m, dtype=torch.float64, device=r_sup_d.device),
                        torch.eye(rank_m, dtype=torch.float64, device=r_sup_d.device),
                    )  # [D_r, m]

                    c_sup = dr @ w_mvdr  # [K, m]
                    # Compare linear vs SO(2)-invariant harmonic quadratic via exact LOO & support residual
                    ones_d = torch.ones((c_sup.shape[0], 1), dtype=torch.float64, device=c_sup.device)
                    phi_lin = torch.cat([c_sup, ones_d], dim=-1)
                    w_lin, loo_lin = woodbury_ridge_solve(phi_lin, y_sup, ridge_lambda=1e-3)
                    acc_lin = float((((phi_lin @ w_lin) > 0) == (y_sup > 0)).double().mean())

                    if rank_m >= 2:
                        phi_harm = _harmonic_subspace_features(c_sup)
                        w_harm, loo_harm = woodbury_ridge_solve(phi_harm, y_sup, ridge_lambda=1e-3)
                        acc_harm = float((((phi_harm @ w_harm) > 0) == (y_sup > 0)).double().mean())
                    else:
                        w_harm, loo_harm, acc_harm = None, float("inf"), 0.0

                    if w_harm is not None and (acc_harm > acc_lin + 1e-6 or (acc_harm >= acc_lin and loo_harm < loo_lin * 0.85)):
                        branch_mode = "subspace_harmonic"
                        branch_w = w_harm.to(dtype=torch.float32, device=device)
                    else:
                        branch_mode = "subspace_linear"
                        branch_w = w_lin.to(dtype=torch.float32, device=device)
                    beamformer = w_mvdr.to(dtype=torch.float32, device=device)

            ctx = SupportTaskContext(
                e_task=e_task.detach(),
                k_shots=int(len(support_eps)),
                support_states=r_sup.detach(),
                support_actions=a_sup.detach(),
                fast_weights=fast["fast_weights"].detach(),
                fast_bias=fast["fast_bias"].detach(),
                polarity_score=polarity_score,
                feature_mean=fast["feature_mean"].detach(),
                feature_std=fast["feature_std"].detach(),
                support_mse=0.0,
                branch_mode=branch_mode,
                branch_beamformer=beamformer,
                branch_weights=branch_w,
                branch_center=r_center.detach() if r_center is not None else None,
                proto_pos=p_pos.detach() if p_pos is not None else None,
                proto_neg=p_neg.detach() if p_neg is not None else None,
                act_axis=a_axis.detach() if a_axis is not None else None,
                act_mid=a_mid.detach() if a_mid is not None else None,
                mode=self.cfg.feature_mode,
            )

            # Stage B: optional LOO-gated continuous physics residual calibrator on dense trajectories.
            # On PO rule shifts, evaluate physics alignment against each support episode's OWN target
            # branch prototype (zero leakage: uses only support actions!) so distractor jitter on r_sup
            # never falsely triggers residual calibration on nominal physics!
            if self.cfg.use_residual_calibrator:
                if (
                    branch_mode in ("base_reuse", "base_flip", "subspace_linear", "subspace_harmonic")
                    and p_pos is not None
                    and p_neg is not None
                    and a_axis is not None
                    and a_mid is not None
                ):
                    s_sup_target = torch.where(
                        ((a_sup - a_mid.unsqueeze(0)) @ a_axis) >= 0.0, 1.0, -1.0
                    ).unsqueeze(-1)
                    r_sup_adapted = 0.5 * (1.0 + s_sup_target) * p_pos.unsqueeze(0) + 0.5 * (1.0 - s_sup_target) * p_neg.unsqueeze(0)
                else:
                    r_sup_adapted = self._remap_memory_state(z_sup, r_sup, z_goal, batch["prev_action"], ctx)
                res_w, res_b, rf_mean, rf_std, _ = self._fit_dense_trajectory_residual(
                    support_eps, r_sup_adapted, z_goal, device=device
                )
                ctx.residual_w = res_w
                ctx.residual_b = res_b
                ctx.residual_feat_mean = rf_mean
                ctx.residual_feat_std = rf_std

            a_pred = self.predict_query_action(z_sup, r_sup, z_goal, batch["prev_action"], context=ctx, step_idx=0)
            ctx.support_mse = float(F.mse_loss(a_pred, a_sup))

        # Optional 1-step fast-weight gradient refinement on residual weights (base_model stays frozen!)
        eff_steps = self.cfg.n_fast_steps if n_fast_steps is None else int(n_fast_steps)
        if eff_steps > 0 and ctx.residual_w is not None and ctx.residual_b is not None:
            rw = ctx.residual_w.clone().detach().requires_grad_(True)
            rb = ctx.residual_b.clone().detach().requires_grad_(True)
            with torch.no_grad():
                r_sup_ad = self._remap_memory_state(z_sup, r_sup, z_goal, batch["prev_action"], ctx)
                a_al = self.base_model.act_direct(z_sup, r_sup_ad, z_goal, batch["prev_action"])
                raw_f = self._build_residual_features(a_al, batch["obs_seq"][:, -1], z_sup, z_goal - z_sup, batch["prev_action"])
                f_n = (raw_f - ctx.residual_feat_mean.unsqueeze(0)) / ctx.residual_feat_std.unsqueeze(0)
            for _ in range(eff_steps):
                pred = torch.clamp(a_al + f_n @ rw + rb, -1.0, 1.0)
                loss = F.mse_loss(pred, a_sup)
                gw, gb = torch.autograd.grad(loss, (rw, rb))
                rw = (rw - self.cfg.fast_lr * gw).detach().requires_grad_(True)
                rb = (rb - self.cfg.fast_lr * gb).detach().requires_grad_(True)
            ctx.residual_w = rw.detach()
            ctx.residual_b = rb.detach()

        self.active_context = ctx
        return ctx

    @torch.no_grad()
    def predict_query_action(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        context: Optional[SupportTaskContext] = None,
        *,
        obs_t: Optional[torch.Tensor] = None,
        step_idx: int = 0,
    ) -> torch.Tensor:
        """Compute adapted continuous action ``[B, action_dim]`` conditioned on ``context``."""
        ctx = context or self.active_context
        if ctx is None:
            return self.base_model.act_direct(z_t, r_t, z_goal, prev_action)

        dev = z_t.device
        if ctx.branch_mode != "linear_residual":
            r_eff = self._remap_memory_state(z_t, r_t, z_goal, prev_action, ctx)
            a_eff = self.base_model.act_direct(z_t, r_eff, z_goal, prev_action)
        else:
            a_base = self.base_model.act_direct(z_t, r_t, z_goal, prev_action)
            if ctx.residual_w is not None:
                a_eff = a_base
            else:
                r_norm, _, _ = self.task_encoder.extract_ring_features(
                    r_t, mean=ctx.feature_mean.to(dev), std=ctx.feature_std.to(dev)
                )
                delta_a = r_norm @ ctx.fast_weights.to(dev) + ctx.fast_bias.to(dev)
                a_eff = torch.clamp(a_base + delta_a, -1.0, 1.0)

        if ctx.residual_w is not None and ctx.residual_b is not None and obs_t is not None:
            m_goal = z_goal - z_t
            raw_f = self._build_residual_features(a_eff, obs_t.to(dev), z_t, m_goal, prev_action)
            f_n = (raw_f - ctx.residual_feat_mean.to(dev).unsqueeze(0)) / ctx.residual_feat_std.to(dev).unsqueeze(0)
            a_eff = torch.clamp(a_eff + f_n @ ctx.residual_w.to(dev) + ctx.residual_b.to(dev), -1.0, 1.0)
        return a_eff

    @torch.no_grad()
    def predict_first_action(
        self,
        batch_or_eps: Dict[str, torch.Tensor] | Sequence[Any],
        context: Optional[SupportTaskContext] = None,
    ) -> torch.Tensor:
        """Predict adapted first actions ``[B, action_dim]`` on query episodes or collated tensor batch."""
        self.base_model.eval()
        dev = next(self.base_model.parameters()).device
        if isinstance(batch_or_eps, dict):
            batch = batch_or_eps
        else:
            batch = collate_robotic_episodes(
                batch_or_eps, action_dim=self.base_model.cfg.action_dim, device=dev
            )
        roll = self.base_model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        _, z_goal = self.base_model.encode(batch["goal_obs"])
        return self.predict_query_action(
            roll["z_last"],
            roll["r_last"],
            z_goal,
            batch["prev_action"],
            context=context,
            obs_t=batch["obs_seq"][:, -1],
            step_idx=0,
        )

    def make_closed_loop_policy(
        self,
        r_i: torch.Tensor,
        zg_i: torch.Tensor,
        context: Optional[SupportTaskContext] = None,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Return a closed-loop ``(obs, step_idx, prev_action) -> action`` callback for MuJoCo rollouts."""
        ctx = context or self.active_context
        dev = next(self.base_model.parameters()).device
        r_t = torch.as_tensor(r_i, dtype=torch.float32, device=dev)
        if r_t.ndim == 1:
            r_t = r_t.unsqueeze(0)
        zg_t = torch.as_tensor(zg_i, dtype=torch.float32, device=dev)
        if zg_t.ndim == 1:
            zg_t = zg_t.unsqueeze(0)

        # Precompute episode-constant remapped memory state once for all r_t-only branch modes
        locked_r: Dict[str, Optional[torch.Tensor]] = {"r_eff": None}
        if ctx is not None and (
            ctx.branch_mode in ("base_reuse", "subspace_linear", "subspace_harmonic")
            or (ctx.branch_mode == "base_flip" and ctx.branch_beamformer is not None)
        ):
            with torch.no_grad():
                dummy_z = zg_t
                dummy_a = torch.zeros((1, self.base_model.cfg.action_dim), dtype=torch.float32, device=dev)
                locked_r["r_eff"] = self._remap_memory_state(dummy_z, r_t, zg_t, dummy_a, ctx)

        @torch.no_grad()
        def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            self.base_model.eval()
            o_t = torch.as_tensor(obs_np, dtype=torch.float32, device=dev).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, dtype=torch.float32, device=dev).view(1, -1)
            _, z_c = self.base_model.encode(o_t)
            if ctx is None:
                return self.base_model.act_direct(z_c, r_t, zg_t, pa_t)[0].detach().cpu().numpy().astype(np.float32)

            if locked_r["r_eff"] is None and ctx.branch_mode == "base_flip":
                # Lock the flipped native branch prototype on the first observation step!
                locked_r["r_eff"] = self._remap_memory_state(z_c, r_t, zg_t, pa_t, ctx)

            if locked_r["r_eff"] is not None:
                a_eff = self.base_model.act_direct(z_c, locked_r["r_eff"], zg_t, pa_t)
                if ctx.residual_w is not None and ctx.residual_b is not None:
                    raw_f = self._build_residual_features(a_eff, o_t, z_c, zg_t - z_c, pa_t)
                    f_n = (raw_f - ctx.residual_feat_mean.to(dev).unsqueeze(0)) / ctx.residual_feat_std.to(dev).unsqueeze(0)
                    a_eff = torch.clamp(a_eff + f_n @ ctx.residual_w.to(dev) + ctx.residual_b.to(dev), -1.0, 1.0)
                return a_eff[0].detach().cpu().numpy().astype(np.float32)

            act = self.predict_query_action(z_c, r_t, zg_t, pa_t, context=ctx, obs_t=o_t, step_idx=step_idx)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return _policy

    @torch.no_grad()
    def evaluate_fewshot_episodes(
        self,
        support_episodes: Sequence[TwoRoomEpisode],
        query_episodes: Sequence[TwoRoomEpisode],
        env_cfg: Optional[TwoRoomConfig] = None,
        *,
        run_mujoco_closedloop: bool = True,
        n_fast_steps: Optional[int] = None,
        device: torch.device | str = "cpu",
    ) -> Dict[str, float]:
        """End-to-end zero-leakage K-shot evaluation on MuJoCo TwoRoom episodes."""
        ctx = self.adapt_from_support(support_episodes, n_fast_steps=n_fast_steps, device=device)
        q_batch = episodes_to_tensors(query_episodes, device=device)
        roll = self.base_model.rollout_memory(q_batch["obs_seq"], write_mask=q_batch["write_mask"])
        _, z_goal = self.base_model.encode(q_batch["goal_obs"])
        act0 = self.predict_query_action(
            roll["z_last"], roll["r_last"], z_goal, q_batch["prev_action"], context=ctx, step_idx=0
        )
        pred_sign = torch.where(act0[:, 1] >= 0.0, 1.0, -1.0)
        correct = (pred_sign == q_batch["open_door"])
        first_acc = float(correct.double().mean())
        if len(query_episodes) % 4 == 0:
            g4 = correct.reshape(-1, 4)
            paired = float((g4[:, :2] & g4[:, 2:]).double().mean())
            quartet = float(g4.all(1).double().mean())
        else:
            paired = quartet = first_acc

        branch_reach = first_acc
        e2e_reach = first_acc
        collisions = 1.0 - first_acc
        if run_mujoco_closedloop:
            env = MuJoCoTwoRoomEnv(env_cfg or TwoRoomConfig())
            act_np = act0.detach().cpu().numpy()
            b_hits = 0
            e_hits = 0
            c_hits = 0
            for i, ep in enumerate(query_episodes):
                rb = env.rollout_policy(
                    ep.open_door,
                    lambda o, s, pa: act_np[i],
                    first_action=act_np[i],
                    commit_branch_after_first=True,
                )
                b_hits += int(rb["reached"])
                pol = self.make_closed_loop_policy(roll["r_last"][i : i + 1], z_goal[i : i + 1], context=ctx)
                re = env.rollout_policy(ep.open_door, pol, first_action=act_np[i])
                e_hits += int(re["reached"])
                c_hits += int(re["hit_closed_gate"])
            n_q = float(len(query_episodes))
            branch_reach = b_hits / n_q
            e2e_reach = e_hits / n_q
            collisions = c_hits / n_q

        return {
            "k_shots": float(len(support_episodes)),
            "first_action_acc": first_acc,
            "paired_relevant": paired,
            "quartet": quartet,
            "mujoco_branch_reach": branch_reach,
            "mujoco_e2e_reach": e2e_reach,
            "mujoco_collision_rate": collisions,
            "polarity_score": float(ctx.polarity_score),
            "support_mse": float(ctx.support_mse),
        }


# ---------------------------------------------------------------------------
# Pillar 3: Debiased Cross-Background Few-Shot Admission for Go24
# ---------------------------------------------------------------------------


@dataclass
class Go24FewShotConfig:
    """Configuration for ``evaluate_go24_fewshot_admission`` (RSI Round 3: Correlation-Init ARD)."""

    arm: str = "combined"
    max_obs_windows: int = 4
    reuse_phase_panels: bool = True
    debias_mode: str = "ard_sparse_bayesian"
    ridge_lambda: float = 5e-2
    threshold_scale: float = 0.85
    ard_iters: int = 10
    cumulative_buffer: bool = True


def _apply_go22_guarded_step(
    model: Go22Student,
    before: torch.Tensor,
    delta: torch.Tensor,
    guard: Optional[Go22Guard],
    pre: torch.Tensor,
    y: torch.Tensor,
    terms: int,
) -> Dict[str, Any]:
    """Apply exact Go22 Guard halfspace QP projection and finite-step halving recheck."""
    off = 4 + model.weights.numel()
    raw = float(delta.norm())
    active = violation = backtracks = normal_bytes = 0
    converged = True
    protected = guard is not None and model.arm not in GO22_UNPROTECTED
    if guard is not None:
        old, normals, nt = model.evaluate(
            guard.view, jac=model.arm not in (*GO22_UNPROTECTED, "veto", "mixed_veto")
        )
        terms += nt
        slack = old * guard.y - guard.floor
        if protected and float(slack.min()) < -1e-8:
            raise ValueError("Infeasible old route")
        if normals is not None:
            if guard.initial_jacobian is not None:
                normals = guard.initial_jacobian.clone()
            if guard.readout_only:
                normals[:, off:] = 0
            normals *= guard.y[:, None]
            normal_bytes = normals.numel() * normals.element_size()
            if bool((normals @ delta < -slack).any()):
                delta, info = project_halfspaces(
                    delta, normals, -0.95 * slack.clamp_min(0), tolerance=1e-7, max_sweeps=96
                )
                active, converged = info["active"], info["converged"]

    accepted = False
    trial = model.copy()
    min_slack = None
    for backtracks in range(13):
        step = delta / (2**backtracks)
        if float(step.norm()) <= 1e-9:
            break
        trial.install(before + step)
        if guard is not None:
            old, _, nt = trial.evaluate(guard.view)
            terms += nt
            dist = old * guard.y - guard.floor
            min_slack = float(dist.min())
            violation = int((dist < -1e-8).sum())
            if protected and violation:
                continue
        if torch.isfinite(step).all():
            model.install(before + step)
            model.version += 1
            accepted = True
            break
    if not accepted and guard is not None:
        dist = guard.slack(model)
        terms += len(guard.view)
        min_slack = float(dist.min())
        violation = int((dist < -1e-8).sum())
    return dict(
        accepted=accepted,
        raw=raw,
        step=float((model.vector() - before).norm()),
        projected=int(active > 0),
        active=active,
        converged=converged,
        backtracks=backtracks,
        slack=min_slack,
        violations=violation,
        correct=int(((pre[:16] > 0) == (y[:16] > 0)).sum()),
        normal_bytes=normal_bytes,
        terms=terms,
        replay=len(y) - 16,
    )


def debiased_go22_update(
    model: Go22Student,
    view: Go22View,
    y: torch.Tensor,
    guard: Optional[Go22Guard],
    replay: Optional[Tuple[Go22View, torch.Tensor]] = None,
    *,
    cfg: Optional[Go24FewShotConfig] = None,
    phase_history: Optional[Tuple[Go22View, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Principled cross-background update strictly preserving Go22 Student & Guard halfspace invariants.

    Supports ``"baseline_l1"`` (original Go22 proximal L1-SGD) and ``"ard_sparse_bayesian"``
    (correlation-initialized MacKay ARD on newly allocated/non-base slots using strictly causal
    phase history, with exact ``Guard`` halfspace QP projection and zero task-D oracle).
    """
    c = cfg or Go24FewShotConfig()
    if c.debias_mode == "baseline_l1":
        return go22_update(model, view, y, guard, replay)

    if c.debias_mode == "ard_sparse_bayesian":
        if len(view) != 16 or y.shape != (16,) or not bool((y.abs() == 1).all()):
            raise ValueError("A transaction needs sixteen binary signs")
        key = int(view.keys[0])
        slot = model.routes[key]
        # Base slot 0 already carries anchored prior tasks A/B: retain safe Go22 guarded proximal step.
        if slot == 0 and guard is not None:
            return go22_update(model, view, y, guard, replay)

        use_view, use_y = phase_history if (c.cumulative_buffer and phase_history is not None) else (view, y)
        pre_cur, _, c_pre = model.evaluate(view, jac=False)
        pre, j, terms = model.evaluate(use_view, jac=True)
        terms += c_pre
        before = model.vector()
        a = 4 + slot * GO22_N_FEATURES
        j_slot = j[:, a : a + GO22_N_FEATURES]
        w_cur = before[a : a + GO22_N_FEATURES]
        # Residual target for the active slot after subtracting bias and any linked base-slot contribution
        r_target = use_y - (pre - j_slot @ w_cur)
        w_ard, _ = ard_sparse_bayesian_solve(
            j_slot, r_target, n_iters=c.ard_iters, final_ridge=c.ridge_lambda, sigma2_min=1e-3
        )
        delta = torch.zeros_like(before)
        delta[a : a + GO22_N_FEATURES] = w_ard - w_cur
        return _apply_go22_guarded_step(model, before, delta, guard, pre_cur, y, terms)

    raise ValueError(f"Unsupported debias_mode: {c.debias_mode}")


def evaluate_go24_fewshot_admission(
    data: Dict[str, Any],
    *,
    arm: str = "combined",
    max_obs_windows: int = 4,
    reuse_phase_panels: bool = True,
    cfg: Optional[Go24FewShotConfig] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run Go23/Go24 stream with ZERO task-D oracle and ZERO extra labels (<= 1,152 total).

    Keeps the exact Go22 ``Student``, ``Guard`` halfspace QP projection, and ``admit()``
    contract while allowing principled cross-background debiasing of candidate updates.
    Returns the exact metric schema of ``evaluate_go24_cumulative_admission``.
    """
    from experiments.go22_functions import Lesson, old_data, passed, report

    base_cfg = cfg or Go24FewShotConfig(
        arm=arm,
        max_obs_windows=max_obs_windows,
        reuse_phase_panels=reuse_phase_panels,
    )
    if kwargs:
        valid = set(Go24FewShotConfig.__dataclass_fields__.keys())
        upd = {k: v for k, v in kwargs.items() if k in valid}
        if upd:
            base_cfg = replace(base_cfg, **upd)

    active_arm = base_cfg.arm
    fixed = active_arm.startswith("fixed")
    model = Go22Student(
        "mixed"
        if fixed
        else "guard"
        if active_arm == "sign"
        else "dynamic"
        if "isolated" in active_arm
        else "linked"
    )
    if not fixed and not active_arm.startswith("expand"):
        model.polarity = [1] * 4
    model.shared_memory = active_arm.startswith("shared")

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
        phase_views: List[Go22View] = []
        phase_labels: List[torch.Tensor] = []

        for w_idx, row in enumerate(rows):
            key = int(row.view.keys[0])
            start = (len(decisions) % 8) * 4
            rep = replay.select(slice(start, start + 4))

            if fixed or promoted_in_phase or w_idx >= base_cfg.max_obs_windows:
                before, _, c_pre = model.evaluate(row.view)
                total_terms += c_pre
                pre_bits = (before > 0).int().tolist()
                phase_views.append(row.view)
                phase_labels.append(row.labels)
                hist = (
                    (Go22View.combine(phase_views), torch.cat(phase_labels))
                    if base_cfg.cumulative_buffer
                    else None
                )
                step = debiased_go22_update(
                    model,
                    row.view,
                    row.labels,
                    guard,
                    (rep.view, rep.labels),
                    cfg=base_cfg,
                    phase_history=hist,
                )
                total_terms += step["terms"]
                decisions.append(
                    {
                        "key": key,
                        "window": w_idx,
                        "operation": "reuse",
                        "pre": {"reuse": pre_bits},
                        "labels": (row.labels > 0).int().tolist(),
                        "terms": c_pre + step["terms"],
                        "new": 0,
                        "routes": model.routes.copy(),
                    }
                )
            else:
                if shadows is None:
                    shadows = go22_ctrl.choices(model, key)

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

                # Reveal causal labels once after every viable shadow committed predictions
                phase_views.append(row.view)
                phase_labels.append(row.labels)
                hist = (
                    (Go22View.combine(phase_views), torch.cat(phase_labels))
                    if base_cfg.cumulative_buffer
                    else None
                )

                for name in committed:
                    branch = shadows[name]
                    st = debiased_go22_update(
                        branch,
                        row.view,
                        row.labels,
                        guard,
                        (rep.view, rep.labels),
                        cfg=base_cfg,
                        phase_history=hist,
                    )
                    step_terms += st["terms"]
                    results[name] = {"step": st, "feasible": not st["violations"]}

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
                            if (
                                new_v[correct] * sample.labels[correct]
                                < 0.35 * old_v[correct] * sample.labels[correct]
                            ).any():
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
                    model = shadows["reuse"]
                    model.active = model.routes[key]

                total_terms += step_terms
                decisions.append(
                    {
                        "key": key,
                        "window": w_idx,
                        "operation": selected,
                        "pre": {"reuse": committed["reuse"]},
                        "labels": (row.labels > 0).int().tolist(),
                        "terms": step_terms,
                        "new": int(model.issued > prev_issued),
                        "prior_active": prev_active,
                        "routes": model.routes.copy(),
                    }
                )

            assert float(guard.slack(model).min()) >= -1e-8
            grades.append(report(model, data["sealed"]))

        last_key = int(rows[-1].view.keys[0])
        if last_key >= 2 and not fixed and active_arm != "sign":
            archive[last_key] = rows[-1].select(torch.arange(8))

    order = data["order"]
    hits = sum(
        sum(a == b for a, b in zip(d["pre"]["reuse"], d["labels"]))
        for d in decisions
    )
    abb = [min(g[k]["accuracy"] for k in "AB") for g in grades]
    breach = next(
        (
            i
            for i, g in enumerate(grades)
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
    total_labels = 128 + 512 + total_monitor_labels
    assert total_labels <= 1152, f"Label budget exceeded: {total_labels} > 1152"
    return {
        "joint": bool(joint),
        "qualified": bool(qualified),
        "retained": breach is None,
        "old_min": float(min(abb)),
        "hits": int(hits),
        "online_acc": float(hits / 512.0),
        "labels": int(total_labels),
        "monitor_labels": int(total_monitor_labels),
        "compute_terms": int(total_terms),
        "parameters": int(model.vector().numel()),
        "issued_slots": int(model.issued),
        "skill": skill,
        "grades": grades,
        "decisions": decisions,
    }


__all__ = [
    "AdaptationResult",
    "FewShotAdapterConfig",
    "FewShotMQRJEPAWorldModel",
    "FewShotOrthogonalAdapter",
    "FewShotWorldModelConfig",
    "Go24FewShotConfig",
    "SupportTaskContext",
    "SupportTaskPrototypeEncoder",
    "ard_sparse_bayesian_solve",
    "collate_robotic_episodes",
    "debiased_go22_update",
    "evaluate_go24_fewshot_admission",
    "sample_disjoint_support_query",
    "sherman_morrison_recursive_ridge",
    "woodbury_ridge_solve",
]

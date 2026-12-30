"""Medium-Timescale Protected Online Parameter Learning for ``MQRJEPAGrowWorldModel``.

Implements TRUE cross-episode protected online parameter learning across feedback windows:

1. **Direct Preconditioned OGD Reuse (``mqr.online.OrthogonalGradientMemory``)**:
   - Wraps ``OrthogonalGradientMemory`` with per-module step-size preconditioning ``D`` in
     fixed-layout parameter groups (growth-safe across dynamic ``grow_ring``, ``add_readout``,
     and ``add_dynamics_slot``) or a single joint fixed-layout memory.
   - Projects new whitened gradients ``w = sqrt(D) g`` onto ``w_perp = (I - Q^T Q) w`` so
     ``delta_theta = -sqrt(D) w_perp = -D g_proj`` satisfies exact first-order orthogonality
     ``<g_old, delta_theta> == 0`` (verified explicitly against both the whitened basis and
     raw historical gradients, down to ``<= 1e-12`` in ``float64``).
   - Supports exact atomic ``snapshot()`` / ``restore()`` rollback of BOTH model topology/weights
     AND every ``OrthogonalGradientMemory`` basis.

2. **Multi-Term Online JEPA Window Objective (``OnlineJEPAWindowLearner``)**:
   - Performs genuine cross-episode parameter updates on active ring readouts ``B_i``, local
     ring write/gate/rotation weights, dynamics residual heads / calibration slots, and/or
     readout slots using:

         ``L_online = l_pred * L_pred(P_phi(z_t, m_t, a_t), sg(z_{t+1}))
                      + l_sadl * L_SADL(H, Z)
                      + l_old * L_old
                      + l_beh * L_behavior``

     (plus optional local-intent and gate regularization), keeping ``BatchNorm1d`` running stats
     frozen when the backbone is frozen so nominal equivalence is never polluted.

3. **Joint OGD + Halfspace Cone + Behavioral Trajectory Trust-Region Verification**:
   - Combines OGD with ``mqr.go_cone.project_halfspaces`` by projecting whitened behavioral
     anchor normals ``G_beh sqrt(D)`` into the OGD nullspace ``null(Q)``, guaranteeing BOTH
     exact OGD orthogonality ``<g_old, delta_theta> == 0`` AND first-order behavioral cone
     feasibility ``G_beh delta_theta >= b_beh`` simultaneously.
   - Enforces finite-step nonlinear behavioral verification ``R_old >= R_old_ref - eps`` via
     halving backtracking (which preserves exact OGD orthogonality) and bit-exact atomic
     rollback on any trust-region violation.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..go_cone import project_halfspaces
from ..online import GradientEntry, OrthogonalGradientMemory
from .grow_world_model import MQRJEPAGrowWorldModel, OfficialSADLLoss, collate_full_trajectories
from .sadl import effective_rank


# ---------------------------------------------------------------------------
# Online Feedback Window & Behavioral Anchor Containers
# ---------------------------------------------------------------------------


@dataclass
class OnlineWindowBatch:
    """Batched trajectory window for medium-timescale online parameter updates (State OR Visual RGB).

    Shapes:
        - ``obs_seq``: ``[B, T, obs_dim]`` (state) or ``[B, T, H, W, 3]`` / ``[B, T, 3, H, W]`` (visual).
        - ``act_seq``: ``[B, T-1, A]`` or ``[B, T, A]`` executed actions.
        - ``goal_obs``: ``[B, obs_dim]`` or ``[B, H, W, 3]`` / ``[B, 3, H, W]``.
        - ``target_act_seq``: optional ``[B, T-1, A]`` behavioral target actions (``None`` for
          purely self-supervised JEPA + SADL updates with zero expert feedback!).
        - ``valid_mask``: optional ``[B, T-1]`` mask for valid physical transitions.
        - ``control_mask``: optional ``[B, T-1]`` mask for behavioral loss steps.
        - ``erasure_mask``: optional bool ``[B, T]`` latent erasure mask.
    """

    obs_seq: torch.Tensor
    act_seq: torch.Tensor
    goal_obs: torch.Tensor
    proprio_seq: Optional[torch.Tensor] = None
    goal_proprio: Optional[torch.Tensor] = None
    target_act_seq: Optional[torch.Tensor] = None
    valid_mask: Optional[torch.Tensor] = None
    control_mask: Optional[torch.Tensor] = None
    erasure_mask: Optional[torch.Tensor] = None
    readout_idx: int = 0
    dynamics_slot: int = 0
    active_ring_mask: Optional[Tuple[bool, ...]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.obs_seq.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.obs_seq.shape[1])

    @property
    def n_transitions(self) -> int:
        return max(0, self.seq_len - 1)

    @property
    def has_behavior_targets(self) -> bool:
        return self.target_act_seq is not None

    def clone(self) -> "OnlineWindowBatch":
        return OnlineWindowBatch(
            obs_seq=self.obs_seq.detach().clone(),
            act_seq=self.act_seq.detach().clone(),
            goal_obs=self.goal_obs.detach().clone(),
            proprio_seq=None if self.proprio_seq is None else self.proprio_seq.detach().clone(),
            goal_proprio=None if self.goal_proprio is None else self.goal_proprio.detach().clone(),
            target_act_seq=None if self.target_act_seq is None else self.target_act_seq.detach().clone(),
            valid_mask=None if self.valid_mask is None else self.valid_mask.detach().clone(),
            control_mask=None if self.control_mask is None else self.control_mask.detach().clone(),
            erasure_mask=None if self.erasure_mask is None else self.erasure_mask.detach().clone(),
            readout_idx=int(self.readout_idx),
            dynamics_slot=int(self.dynamics_slot),
            active_ring_mask=None if self.active_ring_mask is None else tuple(bool(x) for x in self.active_ring_mask),
            metadata=copy.deepcopy(self.metadata),
        )

    def to(
        self,
        device: torch.device,
        dtype: torch.dtype,
        *,
        obs_mode: str = "state",
    ) -> "OnlineWindowBatch":
        def _cast_float(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.to(device=device, dtype=dtype)

        if obs_mode == "visual" and not self.obs_seq.is_floating_point():
            obs_out = self.obs_seq.to(device=device)
            goal_out = self.goal_obs.to(device=device)
        else:
            obs_out = self.obs_seq.to(device=device, dtype=dtype)
            goal_out = self.goal_obs.to(device=device, dtype=dtype)

        return OnlineWindowBatch(
            obs_seq=obs_out,
            act_seq=self.act_seq.to(device=device, dtype=dtype),
            goal_obs=goal_out,
            proprio_seq=_cast_float(self.proprio_seq),
            goal_proprio=_cast_float(self.goal_proprio),
            target_act_seq=_cast_float(self.target_act_seq),
            valid_mask=_cast_float(self.valid_mask),
            control_mask=_cast_float(self.control_mask),
            erasure_mask=None if self.erasure_mask is None else self.erasure_mask.to(device=device, dtype=torch.bool),
            readout_idx=int(self.readout_idx),
            dynamics_slot=int(self.dynamics_slot),
            active_ring_mask=self.active_ring_mask,
            metadata=dict(self.metadata),
        )

    @classmethod
    def from_trajectory(
        cls,
        obs_traj: np.ndarray | torch.Tensor,
        act_traj: np.ndarray | torch.Tensor,
        next_obs_traj: Optional[np.ndarray | torch.Tensor],
        goal_obs: np.ndarray | torch.Tensor,
        *,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        target_actions: Optional[np.ndarray | torch.Tensor] = None,
        action_mask: Optional[np.ndarray | torch.Tensor] = None,
        proprio_traj: Optional[np.ndarray | torch.Tensor] = None,
        next_proprio_traj: Optional[np.ndarray | torch.Tensor] = None,
        pre_proprio_seq: Optional[np.ndarray | torch.Tensor] = None,
        goal_proprio: Optional[np.ndarray | torch.Tensor] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "OnlineWindowBatch":
        """Build a single-episode ``OnlineWindowBatch`` from live stream trajectory arrays.

        Directly compatible with ``continual_stream_v4.py``'s ``observe_episode_end(...)``
        signature: ``(obs_traj [T, ...], act_traj [T, A], next_obs_traj [T, ...], goal_obs)``.
        """
        obs_t = torch.as_tensor(obs_traj)
        act_t = torch.as_tensor(act_traj, dtype=torch.float32)
        goal_t = torch.as_tensor(goal_obs)
        if act_t.ndim == 1:
            act_t = act_t.unsqueeze(0)
        n_ctrl = int(act_t.shape[0])
        act_dim = int(act_t.shape[-1])

        # Build full observation sequence o_0 .. o_{T} (length n_ctrl + 1)
        if next_obs_traj is not None:
            nxt_t = torch.as_tensor(next_obs_traj)
            if int(obs_t.shape[0]) == n_ctrl and int(nxt_t.shape[0]) >= 1:
                ctrl_obs = torch.cat([obs_t, nxt_t[-1:]], dim=0)
            else:
                ctrl_obs = obs_t
        else:
            ctrl_obs = obs_t

        # Prepend optional causal history prefix (e.g. partial-observability memory frames)
        n_pre = 0
        if pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq)
            if int(pre_o.shape[0]) > 1:
                # Last frame of pre_obs_seq aligns with obs_traj[0], so prepend pre_o[:-1]
                pre_prefix = pre_o[:-1]
                n_pre = int(pre_prefix.shape[0])
                full_obs = torch.cat([pre_prefix, ctrl_obs], dim=0)
                if pre_act_seq is not None and len(pre_act_seq) > 0:
                    pa_raw = torch.as_tensor(pre_act_seq, dtype=torch.float32)
                    if int(pa_raw.shape[0]) >= n_pre:
                        pre_a = pa_raw[:n_pre]
                    else:
                        pad = torch.zeros(n_pre - int(pa_raw.shape[0]), act_dim, dtype=torch.float32)
                        pre_a = torch.cat([pa_raw, pad], dim=0)
                else:
                    pre_a = torch.zeros(n_pre, act_dim, dtype=torch.float32)
                full_act = torch.cat([pre_a, act_t], dim=0)
            else:
                full_obs = ctrl_obs
                full_act = act_t
        else:
            full_obs = ctrl_obs
            full_act = act_t

        t_obs = int(full_obs.shape[0])
        t_trans = max(0, t_obs - 1)
        if int(full_act.shape[0]) > t_trans:
            full_act = full_act[:t_trans]
        elif int(full_act.shape[0]) < t_trans:
            pad_a = torch.zeros(t_trans - int(full_act.shape[0]), act_dim, dtype=torch.float32)
            full_act = torch.cat([full_act, pad_a], dim=0)

        valid_mask = torch.ones(1, t_trans, dtype=torch.float32)
        ctrl_mask = torch.zeros(1, t_trans, dtype=torch.float32)
        if t_trans > n_pre:
            if action_mask is not None:
                am = torch.as_tensor(action_mask, dtype=torch.float32).reshape(-1)
                span = min(t_trans - n_pre, int(am.numel()))
                ctrl_mask[0, n_pre : n_pre + span] = am[:span]
            else:
                ctrl_mask[0, n_pre:] = 1.0

        tgt_seq: Optional[torch.Tensor] = None
        if target_actions is not None:
            ta = torch.as_tensor(target_actions, dtype=torch.float32)
            if ta.ndim == 1:
                ta = ta.unsqueeze(0)
            tgt_full = full_act.clone()
            span = min(t_trans - n_pre, int(ta.shape[0]))
            if span > 0:
                tgt_full[n_pre : n_pre + span] = ta[:span]
            tgt_seq = tgt_full.unsqueeze(0)

        prop_seq: Optional[torch.Tensor] = None
        if proprio_traj is not None:
            p_t = torch.as_tensor(proprio_traj, dtype=torch.float32)
            if next_proprio_traj is not None and int(p_t.shape[0]) == n_ctrl:
                np_t = torch.as_tensor(next_proprio_traj, dtype=torch.float32)
                p_t = torch.cat([p_t, np_t[-1:]], dim=0)
            if pre_proprio_seq is not None and n_pre > 0:
                pp_t = torch.as_tensor(pre_proprio_seq, dtype=torch.float32)[:n_pre]
                p_t = torch.cat([pp_t, p_t], dim=0)
            prop_seq = p_t.unsqueeze(0)

        g_prop = None if goal_proprio is None else torch.as_tensor(goal_proprio, dtype=torch.float32).unsqueeze(0)
        return cls(
            obs_seq=full_obs.unsqueeze(0),
            act_seq=full_act.unsqueeze(0),
            goal_obs=goal_t.unsqueeze(0),
            proprio_seq=prop_seq,
            goal_proprio=g_prop,
            target_act_seq=tgt_seq,
            valid_mask=valid_mask,
            control_mask=ctrl_mask,
            readout_idx=int(readout_idx),
            dynamics_slot=int(dynamics_slot),
            active_ring_mask=None if active_ring_mask is None else tuple(bool(x) for x in active_ring_mask),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_episodes(
        cls,
        episodes: Sequence[Any],
        *,
        action_dim: int = 2,
        include_behavior_targets: bool = True,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
        device: torch.device | str = "cpu",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "OnlineWindowBatch":
        """Collate a sequence of state episode objects into a batched ``OnlineWindowBatch``."""
        data = collate_full_trajectories(episodes, action_dim=int(action_dim), device=torch.device(device))
        act_full = data["act_seq"]  # [B, T, A]
        t_trans = max(0, int(data["obs_seq"].shape[1]) - 1)
        act_trans = act_full[:, :t_trans]
        return cls(
            obs_seq=data["obs_seq"],
            act_seq=act_trans,
            goal_obs=data["goal_obs"],
            target_act_seq=act_trans.clone() if include_behavior_targets else None,
            valid_mask=data["valid_mask"],
            control_mask=data["control_mask"],
            readout_idx=int(readout_idx),
            dynamics_slot=int(dynamics_slot),
            active_ring_mask=None if active_ring_mask is None else tuple(bool(x) for x in active_ring_mask),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def stack(cls, windows: Sequence["OnlineWindowBatch"]) -> "OnlineWindowBatch":
        """Pad and stack multiple ``OnlineWindowBatch`` objects along the batch dimension."""
        if not windows:
            raise ValueError("Cannot stack an empty sequence of OnlineWindowBatch")
        if len(windows) == 1:
            return windows[0].clone()

        max_t = max(w.seq_len for w in windows)
        max_tr = max(0, max_t - 1)
        ref = windows[0]
        obs_list, act_list, goal_list, vm_list, cm_list = [], [], [], [], []
        has_tgt = any(w.target_act_seq is not None for w in windows)
        has_prop = all(w.proprio_seq is not None for w in windows)
        has_gprop = all(w.goal_proprio is not None for w in windows)
        tgt_list, prop_list, gprop_list = [], [], []

        for w in windows:
            bsz = w.batch_size
            t_cur = w.seq_len
            tr_cur = w.n_transitions
            act_cur = w.act_seq[:, :tr_cur]
            if t_cur < max_t:
                pad_o = w.obs_seq[:, -1:].expand(bsz, max_t - t_cur, *w.obs_seq.shape[2:])
                o_pad = torch.cat([w.obs_seq, pad_o], dim=1)
                a_pad = torch.cat(
                    [act_cur, act_cur.new_zeros(bsz, max_tr - tr_cur, act_cur.shape[-1])], dim=1
                )
            else:
                o_pad = w.obs_seq
                a_pad = act_cur
            obs_list.append(o_pad)
            act_list.append(a_pad)
            goal_list.append(w.goal_obs)

            vm = w.valid_mask if w.valid_mask is not None else act_cur.new_ones(bsz, tr_cur)
            cm = w.control_mask if w.control_mask is not None else vm.clone()
            if tr_cur < max_tr:
                vm = torch.cat([vm, vm.new_zeros(bsz, max_tr - tr_cur)], dim=1)
                cm = torch.cat([cm, cm.new_zeros(bsz, max_tr - tr_cur)], dim=1)
            vm_list.append(vm)
            cm_list.append(cm)

            if has_tgt:
                if w.target_act_seq is not None:
                    ta = w.target_act_seq[:, :tr_cur]
                    if tr_cur < max_tr:
                        ta = torch.cat([ta, ta.new_zeros(bsz, max_tr - tr_cur, ta.shape[-1])], dim=1)
                else:
                    ta = a_pad.clone()
                    # Zero control mask for windows that had no supervised targets
                    cm_list[-1] = torch.zeros_like(cm_list[-1])
                tgt_list.append(ta)

            if has_prop and w.proprio_seq is not None:
                p = w.proprio_seq
                if t_cur < max_t:
                    p = torch.cat([p, p[:, -1:].expand(bsz, max_t - t_cur, p.shape[-1])], dim=1)
                prop_list.append(p)
            if has_gprop and w.goal_proprio is not None:
                gprop_list.append(w.goal_proprio)

        return cls(
            obs_seq=torch.cat(obs_list, dim=0),
            act_seq=torch.cat(act_list, dim=0),
            goal_obs=torch.cat(goal_list, dim=0),
            proprio_seq=torch.cat(prop_list, dim=0) if has_prop else None,
            goal_proprio=torch.cat(gprop_list, dim=0) if has_gprop else None,
            target_act_seq=torch.cat(tgt_list, dim=0) if has_tgt else None,
            valid_mask=torch.cat(vm_list, dim=0),
            control_mask=torch.cat(cm_list, dim=0),
            readout_idx=ref.readout_idx,
            dynamics_slot=ref.dynamics_slot,
            active_ring_mask=ref.active_ring_mask,
        )


@dataclass
class BehavioralAnchor:
    """Frozen old-regime behavioral & prediction anchor used for OGD, halfspaces, and trust-region checks."""

    name: str
    window: OnlineWindowBatch
    ref_actions: torch.Tensor     # [B, T-1, A] model actions at consolidation time
    ref_z_pred: torch.Tensor      # [B, T-1, D_z] model predictions at consolidation time
    ref_loss: float               # Anchor loss L_anchor(theta_ref) at consolidation time
    ref_act_loss: float
    ref_pred_loss: float
    has_targets: bool
    anchor_slack: float           # Maximum allowed per-anchor loss increase tau_i = ref_loss + anchor_slack

    def clone(self) -> "BehavioralAnchor":
        return BehavioralAnchor(
            name=str(self.name),
            window=self.window.clone(),
            ref_actions=self.ref_actions.detach().clone(),
            ref_z_pred=self.ref_z_pred.detach().clone(),
            ref_loss=float(self.ref_loss),
            ref_act_loss=float(self.ref_act_loss),
            ref_pred_loss=float(self.ref_pred_loss),
            has_targets=bool(self.has_targets),
            anchor_slack=float(self.anchor_slack),
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class OnlineLearnerConfig:
    """Configuration for ``OnlineJEPAWindowLearner`` medium-timescale protected learning."""

    # Base step size & per-module step-size preconditioning ratios (relative ratios stay invariant for OGD!)
    lr: float = 2e-2
    ring_proj_lr_ratio: float = 1.0       # Active ring readouts B_i
    ring_gate_lr_ratio: float = 0.5       # Causal ring routing gates alpha_i
    ring_write_lr_ratio: float = 0.5      # Local ring write/gate/candidate weights
    ring_rot_lr_ratio: float = 0.25       # Orthogonal ring rotation parameters (slower timescale)
    readout_lr_ratio: float = 1.0         # Added readout slots
    dynamics_slot_lr_ratio: float = 1.0   # Added dynamics calibration slots
    dyn_residual_lr_ratio: float = 0.5    # Online dynamics residual head dP(h_dyn, a)
    surprise_ring_lr_ratio: float = 0.25  # Dynamics-surprise orthogonal ring
    predictor_lr_ratio: float = 0.25      # JEPA forward predictor P_phi
    action_lr_ratio: float = 0.5          # Nominal INTACT action head f_psi
    backbone_lr_ratio: float = 0.1        # Shared encoder + projector (only if explicitly enabled)

    # Multi-term online objective weights:
    # L_online = l_pred * L_pred + l_sadl * L_SADL + l_old * L_old + l_beh * L_behavior
    l_pred: float = 1.0
    l_sadl: float = 0.25
    l_old: float = 0.5
    l_beh: float = 1.0
    l_local_act: float = 0.25
    l_gate: float = 0.01
    anchor_pred_weight: float = 0.5

    # OGD protection (reuses mqr.online.OrthogonalGradientMemory directly)
    ogd_mode: str = "per_group"           # "per_group" (growth-safe) or "joint" (fixed-layout global basis)
    ogd_max_rank: int = 16
    ogd_tolerance: float = 1e-8
    use_ogd: bool = True
    track_raw_old_grads: bool = True
    max_tracked_old_grads: int = 32

    # Halfspace cone + finite-step behavioral trajectory trust-region protection
    use_halfspaces: bool = True
    use_trust_region: bool = True
    halfspace_interior_reserve: float = 0.90
    halfspace_tolerance: float = 1e-8
    halfspace_max_sweeps: int = 512
    old_score_tolerance: float = 0.02     # eps in R_old >= R_old_ref - eps
    anchor_loss_slack: float = 0.02       # Per-anchor allowable loss increase before halfspace activates
    max_update_norm: Optional[float] = 0.5
    grad_clip_norm: Optional[float] = 5.0
    max_backtracks: int = 8
    n_steps: int = 4

    # Runtime hygiene
    freeze_bn_stats: bool = True          # Prevent BatchNorm1d drift during online small-window updates
    sync_new_groups_with_anchors: bool = True
    detach_encoder_to_rings: bool = False


# ---------------------------------------------------------------------------
# Preconditioned OGD + Nullspace Halfspace Manager
# ---------------------------------------------------------------------------


class PreconditionedOGDManager(nn.Module):
    """Growth-safe manager wrapping ``mqr.online.OrthogonalGradientMemory`` & ``mqr.go_cone.project_halfspaces``.

    Supports two modes:
    - ``mode="per_group"`` (default): maintains one fixed-layout ``OrthogonalGradientMemory`` per
      canonical module group (``ring_proj_0``, ``ring_0``, ``dyn_residual``, ``ring_proj_1``, ...),
      so dynamic ``grow_ring()`` / ``add_readout()`` / ``add_dynamics_slot()`` NEVER invalidates
      existing OGD bases.
    - ``mode="joint"``: maintains a single joint ``OrthogonalGradientMemory`` across a fixed
      parameter set (maximizing plasticity when topology is fixed or for exact global fp64 proofs).

    When combined with ``project_halfspaces``, whitened behavioral normals ``G_beh sqrt(D)`` are
    projected into ``null(Q)`` before calling ``project_halfspaces``. Because the dual step lies in
    ``span(G_perp^T) subset null(Q)``, the final parameter update ``delta_theta`` simultaneously
    satisfies BOTH exact OGD orthogonality ``<g_old, delta_theta> == 0`` AND behavioral halfspace
    feasibility ``G_beh delta_theta >= b_beh``.
    """

    def __init__(
        self,
        *,
        mode: str = "per_group",
        max_rank: int = 16,
        tolerance: float = 1e-8,
        track_raw_old_grads: bool = True,
        max_tracked_old_grads: int = 32,
    ) -> None:
        super().__init__()
        if mode not in ("per_group", "joint"):
            raise ValueError('mode must be "per_group" or "joint"')
        self.mode = str(mode)
        self.max_rank = int(max_rank)
        self.tolerance = float(tolerance)
        self.track_raw_old_grads = bool(track_raw_old_grads)
        self.max_tracked_old_grads = int(max_tracked_old_grads)

        self.memories = nn.ModuleDict()
        # Raw historical gradients stored as List[Dict[param_name, Tensor]] per group_key for exact
        # explicit verification of <g_old, delta_theta> == 0!
        self._raw_old_grads: Dict[str, List[Dict[str, torch.Tensor]]] = {}
        self._step_ratios: Dict[str, Dict[str, float]] = {}

    def _effective_group_key(self, group_key: str) -> str:
        return "joint" if self.mode == "joint" else str(group_key)

    def _get_or_create_memory(self, group_key: str) -> OrthogonalGradientMemory:
        key = self._effective_group_key(group_key)
        if key not in self.memories:
            self.memories[key] = OrthogonalGradientMemory(
                max_rank=self.max_rank,
                tolerance=self.tolerance,
            )
            self._raw_old_grads.setdefault(key, [])
        return self.memories[key]  # type: ignore[return-value]

    def has_group(self, group_key: str) -> bool:
        return self._effective_group_key(group_key) in self.memories

    @property
    def total_rank(self) -> int:
        return int(sum(m.rank for m in self.memories.values()))  # type: ignore[attr-defined]

    @property
    def group_ranks(self) -> Dict[str, int]:
        return {str(k): int(m.rank) for k, m in self.memories.items()}  # type: ignore[attr-defined]

    @property
    def storage_bytes(self) -> int:
        return int(sum(m.storage_bytes for m in self.memories.values()))  # type: ignore[attr-defined]

    @torch.no_grad()
    def basis_orthogonality_error(self) -> float:
        if not self.memories:
            return 0.0
        return float(max(m.orthogonality_error() for m in self.memories.values()))  # type: ignore[attr-defined]

    @torch.no_grad()
    def snapshot(self) -> Dict[str, Any]:
        """Exact atomic in-memory snapshot of every ``OrthogonalGradientMemory`` & raw gradient audit log."""
        return {
            "version": 1,
            "mode": self.mode,
            "max_rank": self.max_rank,
            "tolerance": self.tolerance,
            "memories": {
                str(k): m.snapshot()  # type: ignore[attr-defined]
                for k, m in self.memories.items()
            },
            "raw_old_grads": {
                str(k): [{pn: g.detach().clone() for pn, g in rec.items()} for rec in recs]
                for k, recs in self._raw_old_grads.items()
            },
            "step_ratios": copy.deepcopy(self._step_ratios),
        }

    @torch.no_grad()
    def restore(self, snap: Dict[str, Any]) -> None:
        """Atomically restore every ``OrthogonalGradientMemory`` & audit log from ``snapshot()``."""
        if not isinstance(snap, dict) or snap.get("version") != 1:
            raise ValueError("Invalid PreconditionedOGDManager snapshot")
        self.memories = nn.ModuleDict()
        for k, m_snap in snap["memories"].items():
            target_dev = m_snap["basis"].device if isinstance(m_snap.get("basis"), torch.Tensor) else torch.device("cpu")
            mem = OrthogonalGradientMemory(max_rank=self.max_rank, tolerance=self.tolerance).to(device=target_dev)
            mem.restore(m_snap)
            self.memories[str(k)] = mem
        self._raw_old_grads = {
            str(k): [{pn: g.detach().clone() for pn, g in rec.items()} for rec in recs]
            for k, recs in snap["raw_old_grads"].items()
        }
        self._step_ratios = copy.deepcopy(snap["step_ratios"])

    @torch.no_grad()
    def clear(self, group_key: Optional[str] = None, *, reset_layout: bool = False) -> None:
        if group_key is None:
            for k, m in self.memories.items():
                m.clear(reset_layout=reset_layout)  # type: ignore[attr-defined]
                self._raw_old_grads[str(k)] = []
            if reset_layout:
                self.memories = nn.ModuleDict()
                self._raw_old_grads.clear()
                self._step_ratios.clear()
            return
        key = self._effective_group_key(group_key)
        if key in self.memories:
            self.memories[key].clear(reset_layout=reset_layout)  # type: ignore[attr-defined]
            self._raw_old_grads[key] = []
            if reset_layout:
                del self.memories[key]
                self._raw_old_grads.pop(key, None)
                self._step_ratios.pop(key, None)

    @torch.no_grad()
    def observe_grouped(
        self,
        grouped_entries: Dict[str, List[GradientEntry]],
    ) -> Dict[str, bool]:
        """Observe historical old-task gradients into ``OrthogonalGradientMemory`` per group (or joint)."""
        results: Dict[str, bool] = {}
        if self.mode == "joint":
            flat_entries: List[GradientEntry] = []
            for g_key in sorted(grouped_entries.keys()):
                flat_entries.extend(grouped_entries[g_key])
            if not flat_entries:
                return {}
            mem = self._get_or_create_memory("joint")
            added = bool(mem.observe(flat_entries))
            if self.track_raw_old_grads and added:
                raw_rec = {n: g.detach().clone() for n, g, _ in flat_entries}
                buf = self._raw_old_grads.setdefault("joint", [])
                if len(buf) < self.max_tracked_old_grads:
                    buf.append(raw_rec)
            results["joint"] = added
            return results

        for g_key, entries in grouped_entries.items():
            if not entries:
                continue
            mem = self._get_or_create_memory(g_key)
            added = bool(mem.observe(entries))
            if self.track_raw_old_grads and added:
                raw_rec = {n: g.detach().clone() for n, g, _ in entries}
                buf = self._raw_old_grads.setdefault(str(g_key), [])
                if len(buf) < self.max_tracked_old_grads:
                    buf.append(raw_rec)
            results[str(g_key)] = added
        return results

    @torch.no_grad()
    def verify_orthogonality(
        self,
        delta_by_name: Dict[str, torch.Tensor],
        *,
        step_sizes_by_name: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Explicitly verify exact first-order non-interference ``<g_old, delta_theta> == 0``.

        Checks BOTH:
        1. Explicit raw inner products ``|<g_old^(k), delta_theta>|`` against every recorded raw
           historical gradient ``g_old^(k)``.
        2. Whitened basis overlap ``||Q (D^{-1/2} delta_theta)||_inf`` directly against every active
           ``OrthogonalGradientMemory._basis``.
        """
        max_abs_ip = 0.0
        max_rel_ip = 0.0
        n_checked = 0

        for recs in self._raw_old_grads.values():
            for rec in recs:
                ip = 0.0
                g_sq = 0.0
                d_sq = 0.0
                matched = False
                for name, g_old in rec.items():
                    if name not in delta_by_name:
                        continue
                    matched = True
                    d = delta_by_name[name]
                    g64 = g_old.reshape(-1).to(device=d.device, dtype=torch.float64)
                    d64 = d.reshape(-1).to(dtype=torch.float64)
                    ip += float(torch.dot(g64, d64).item())
                    g_sq += float(torch.dot(g64, g64).item())
                    d_sq += float(torch.dot(d64, d64).item())
                if matched:
                    n_checked += 1
                    abs_ip = abs(ip)
                    denom = math.sqrt(g_sq * d_sq)
                    rel_ip = abs_ip / denom if denom > 1e-30 else 0.0
                    max_abs_ip = max(max_abs_ip, abs_ip)
                    max_rel_ip = max(max_rel_ip, rel_ip)

        max_basis_ov = 0.0
        if step_sizes_by_name is not None:
            for mem in self.memories.values():
                m: OrthogonalGradientMemory = mem  # type: ignore[assignment]
                if m.rank == 0 or m._layout is None:
                    continue
                if not all(name in delta_by_name and name in step_sizes_by_name for name, _ in m._layout):
                    continue
                u_parts = []
                for name, _shape in m._layout:
                    d = delta_by_name[name].reshape(-1).to(dtype=torch.float64)
                    step = float(step_sizes_by_name[name])
                    u_parts.append(d / math.sqrt(step))
                u_vec = torch.cat(u_parts)
                basis64 = m._basis.to(device=u_vec.device, dtype=torch.float64)
                ov = float((basis64 @ u_vec).abs().max().item()) if u_vec.numel() > 0 else 0.0
                max_basis_ov = max(max_basis_ov, ov)

        return {
            "ogd_max_abs_inner_product": float(max_abs_ip),
            "ogd_max_rel_inner_product": float(max_rel_ip),
            "ogd_max_basis_overlap": float(max_basis_ov),
            "ogd_basis_ortho_error": self.basis_orthogonality_error(),
            "ogd_checked_old_grads": float(n_checked),
        }

    @torch.no_grad()
    def compute_protected_step(
        self,
        grouped_entries: Dict[str, List[GradientEntry]],
        *,
        allowed_names_by_group: Optional[Dict[str, Sequence[str]]] = None,
        halfspace_normals_by_name: Optional[Dict[str, torch.Tensor]] = None,
        halfspace_bounds: Optional[torch.Tensor] = None,
        use_ogd: bool = True,
        use_halfspaces: bool = True,
        halfspace_tolerance: float = 1e-8,
        halfspace_max_sweeps: int = 512,
        max_update_norm: Optional[float] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Compute exact preconditioned OGD + nullspace-halfspace parameter step ``delta_theta``.

        Args:
            grouped_entries: ``{group_key: [(name, grad, step_size), ...]}``.
            allowed_names_by_group: Optional subset of parameter names permitted to move inside a
                group while maintaining full-layout orthogonality.
            halfspace_normals_by_name: Optional ``{param_name: Tensor[K, *param_shape]}`` behavioral
                constraint normals ``G_beh`` such that ``sum_p <G_beh[k, p], delta_p> >= b[k]``.
            halfspace_bounds: Optional ``Tensor[K]`` with ``bounds <= 0``.
            use_ogd: Whether to project via ``OrthogonalGradientMemory``.
            use_halfspaces: Whether to apply ``mqr.go_cone.project_halfspaces`` in the OGD nullspace.
            max_update_norm: Optional uniform global Euclidean norm cap on ``delta_theta`` (scalar
                scaling preserves both exact ``<g_old, delta_theta> == 0`` and cone feasibility!).

        Returns:
            ``(delta_by_name, audit_dict)`` where ``delta_by_name[name]`` is the additive parameter
            update ``delta_theta`` (i.e., ``param_new = param_old + delta_by_name[name]``).
        """
        if self.mode == "joint":
            flat_entries: List[GradientEntry] = []
            allowed_joint: Optional[List[str]] = None
            for g_key in sorted(grouped_entries.keys()):
                flat_entries.extend(grouped_entries[g_key])
            if allowed_names_by_group is not None and any(v is not None for v in allowed_names_by_group.values()):
                allowed_joint = []
                for g_key in sorted(grouped_entries.keys()):
                    group_allowed = allowed_names_by_group.get(g_key)
                    if group_allowed is not None:
                        allowed_joint.extend(str(n) for n in group_allowed)
                    else:
                        allowed_joint.extend(str(n) for n, _, _ in grouped_entries[g_key])
            work_groups: Dict[str, List[GradientEntry]] = {"joint": flat_entries} if flat_entries else {}
            work_allowed: Dict[str, Optional[Sequence[str]]] = {"joint": allowed_joint}
        else:
            work_groups = {str(k): list(v) for k, v in grouped_entries.items() if v}
            work_allowed = {
                str(k): (None if allowed_names_by_group is None else allowed_names_by_group.get(str(k)))
                for k in work_groups
            }

        if not work_groups:
            return {}, {
                "raw_step_norm": 0.0,
                "projected_step_norm": 0.0,
                "ogd_retained_norm": 0.0,
                "ogd_max_basis_overlap": 0.0,
                "ogd_max_abs_inner_product": 0.0,
                "ogd_max_rel_inner_product": 0.0,
                "ogd_basis_ortho_error": self.basis_orthogonality_error(),
                "ogd_rank_total": self.total_rank,
                "halfspace_constraints": 0,
                "halfspace_active": 0,
                "halfspace_converged": True,
                "halfspace_projected": False,
            }

        # Step 1: Per-group preconditioned OGD projection directly via OrthogonalGradientMemory!
        step_sizes_by_name: Dict[str, float] = {}
        u_ogd_blocks: List[torch.Tensor] = []
        meta_blocks: List[Tuple[str, List[Tuple[str, torch.Tensor, float, bool]], torch.Tensor, Optional[torch.Tensor]]] = []
        raw_sq_sum = 0.0
        proj_sq_sum = 0.0
        max_ogd_ov = 0.0

        # Track device/dtype from first entry
        first_entry = next(iter(work_groups.values()))[0]
        ref_dev = first_entry[1].device
        ref_dt = first_entry[1].dtype

        for g_key, entries in work_groups.items():
            allowed_seq = work_allowed[g_key]
            allowed_set = None if allowed_seq is None else {str(n) for n in allowed_seq}
            if use_ogd:
                mem = self._get_or_create_memory(g_key)
                proj_grads, p_stats = mem.project_preconditioned(entries, allowed_names=allowed_seq)
                raw_sq_sum += float(p_stats["raw_norm"]) ** 2
                proj_sq_sum += float(p_stats["projected_norm"]) ** 2
                max_ogd_ov = max(max_ogd_ov, float(p_stats["max_abs_overlap"]))
                basis_mat = mem._basis if mem.rank > 0 else None
            else:
                proj_grads = {}
                basis_mat = None
                for n, g, s in entries:
                    is_ok = True if allowed_set is None else (n in allowed_set)
                    g_eff = g.detach() if is_ok else torch.zeros_like(g)
                    proj_grads[n] = g_eff
                    w_sq = float((g_eff.double() * math.sqrt(float(s))).pow(2).sum().item())
                    raw_sq_sum += w_sq
                    proj_sq_sum += w_sq

            # Build whitened step u_ogd = -sqrt(D) g_proj on allowed coordinates of this group
            mask_parts: List[torch.Tensor] = []
            u_parts: List[torch.Tensor] = []
            entry_meta: List[Tuple[str, torch.Tensor, float, bool]] = []
            for name, grad, step in entries:
                step_f = float(step)
                step_sizes_by_name[name] = step_f
                is_ok = True if allowed_set is None else (name in allowed_set)
                mask_parts.append(
                    torch.full((grad.numel(),), is_ok, device=ref_dev, dtype=torch.bool)
                )
                entry_meta.append((name, grad, step_f, is_ok))
                if is_ok:
                    # delta_ogd = -step * proj_grads[name]  =>  u_ogd = delta_ogd / sqrt(step) = -sqrt(step) * proj_grads[name]
                    u_parts.append(
                        (-math.sqrt(step_f) * proj_grads[name].to(device=ref_dev, dtype=ref_dt).reshape(-1))
                    )
            mask_vec = torch.cat(mask_parts)
            u_block = torch.cat(u_parts) if u_parts else torch.empty(0, device=ref_dev, dtype=ref_dt)
            u_ogd_blocks.append(u_block)
            meta_blocks.append((g_key, entry_meta, mask_vec, basis_mat))

        u_ogd_all = torch.cat(u_ogd_blocks) if u_ogd_blocks else torch.empty(0, device=ref_dev, dtype=ref_dt)

        # Step 2: Optional halfspace cone projection in the EXACT OGD nullspace!
        hs_constraints = 0
        hs_active = 0
        hs_converged = True
        hs_projected = False
        u_final_all = u_ogd_all

        if (
            use_halfspaces
            and halfspace_normals_by_name is not None
            and halfspace_bounds is not None
            and halfspace_bounds.numel() > 0
            and u_ogd_all.numel() > 0
        ):
            k_cons = int(halfspace_bounds.numel())
            hs_constraints = k_cons
            bounds_t = halfspace_bounds.to(device=ref_dev, dtype=torch.float64).clamp_max(0.0)

            # Build whitened normals G_w and project EACH group block onto null(R_g) in float64!
            g_perp_blocks: List[torch.Tensor] = []
            for _g_key, entry_meta, mask_vec, basis_mat in meta_blocks:
                gw_parts: List[torch.Tensor] = []
                for name, grad, step_f, is_ok in entry_meta:
                    if not is_ok:
                        continue
                    if name in halfspace_normals_by_name:
                        gn = halfspace_normals_by_name[name].reshape(k_cons, grad.numel()).to(
                            device=ref_dev, dtype=torch.float64
                        )
                    else:
                        gn = torch.zeros(k_cons, grad.numel(), device=ref_dev, dtype=torch.float64)
                    # Whitened normal: G_beh @ delta = (G_beh * sqrt(step)) @ u
                    gw_parts.append(gn * math.sqrt(step_f))
                if not gw_parts:
                    continue
                gw_block = torch.cat(gw_parts, dim=1)  # [K, P_allowed_g]
                if use_ogd and basis_mat is not None and basis_mat.size(0) > 0:
                    r_basis = basis_mat[:, mask_vec].to(device=ref_dev, dtype=torch.float64)  # [r, P_allowed_g]
                    if r_basis.size(1) > 0:
                        gram = r_basis @ r_basis.transpose(0, 1)
                        gram_pinv = torch.linalg.pinv(gram, hermitian=True)
                        # Two-pass re-orthogonalization guarantees ||G_perp R^T|| <= 1e-15 in float64!
                        for _ in range(2):
                            ov = gw_block @ r_basis.transpose(0, 1)
                            gw_block = gw_block - (ov @ gram_pinv) @ r_basis
                g_perp_blocks.append(gw_block)

            if g_perp_blocks:
                g_perp_all = torch.cat(g_perp_blocks, dim=1)  # [K, P_allowed_total]
                u_ogd_64 = u_ogd_all.to(dtype=torch.float64)
                # Only invoke QP solver if at least one halfspace is violated by u_ogd
                if bool((g_perp_all @ u_ogd_64 < bounds_t - 1e-12).any()):
                    u_proj_64, hs_info = project_halfspaces(
                        u_ogd_64,
                        g_perp_all,
                        bounds_t,
                        tolerance=float(halfspace_tolerance),
                        max_sweeps=int(halfspace_max_sweeps),
                    )
                    hs_active = int(hs_info.get("active", 0))
                    hs_converged = bool(hs_info.get("converged", False))
                    hs_projected = True
                    u_final_all = u_proj_64.to(dtype=ref_dt)

        # Step 3: Unwhiten back to parameter coordinates: delta_theta = sqrt(D) * u_final
        delta_by_name: Dict[str, torch.Tensor] = {}
        offset = 0
        raw_delta_sq = 0.0
        final_delta_sq = 0.0

        for _g_key, entry_meta, _mask_vec, _basis_mat in meta_blocks:
            for name, grad, step_f, is_ok in entry_meta:
                if not is_ok:
                    delta_by_name[name] = torch.zeros_like(grad)
                    continue
                cnt = grad.numel()
                u_part = u_final_all[offset : offset + cnt].reshape(grad.shape)
                u_raw_part = u_ogd_all[offset : offset + cnt].reshape(grad.shape)
                offset += cnt
                d_part = (math.sqrt(step_f) * u_part).to(device=grad.device, dtype=grad.dtype)
                d_raw_part = (math.sqrt(step_f) * u_raw_part).to(device=grad.device, dtype=grad.dtype)
                delta_by_name[name] = d_part
                raw_delta_sq += float(d_raw_part.double().pow(2).sum().item())
                final_delta_sq += float(d_part.double().pow(2).sum().item())

        final_norm = math.sqrt(final_delta_sq)
        if max_update_norm is not None and final_norm > float(max_update_norm) and final_norm > 0.0:
            scale = float(max_update_norm) / final_norm
            for name in delta_by_name:
                delta_by_name[name] = delta_by_name[name] * scale
            final_norm = float(max_update_norm)

        ortho_audit = self.verify_orthogonality(delta_by_name, step_sizes_by_name=step_sizes_by_name)
        raw_w_norm = math.sqrt(raw_sq_sum)
        proj_w_norm = math.sqrt(proj_sq_sum)
        retained = proj_w_norm / raw_w_norm if raw_w_norm > 0.0 else 0.0

        return delta_by_name, {
            "raw_step_norm": math.sqrt(raw_delta_sq),
            "projected_step_norm": final_norm,
            "ogd_retained_norm": float(retained),
            "ogd_max_basis_overlap": max(max_ogd_ov, ortho_audit["ogd_max_basis_overlap"]),
            "ogd_max_abs_inner_product": ortho_audit["ogd_max_abs_inner_product"],
            "ogd_max_rel_inner_product": ortho_audit["ogd_max_rel_inner_product"],
            "ogd_basis_ortho_error": ortho_audit["ogd_basis_ortho_error"],
            "ogd_checked_old_grads": ortho_audit["ogd_checked_old_grads"],
            "ogd_rank_total": self.total_rank,
            "halfspace_constraints": hs_constraints,
            "halfspace_active": hs_active,
            "halfspace_converged": hs_converged,
            "halfspace_projected": hs_projected,
        }


# ---------------------------------------------------------------------------
# Online JEPA Window Learner (Medium-Timescale Protected Online Learning)
# ---------------------------------------------------------------------------


_RING_ROT_KEYWORDS = ("rot_head", "base_rot", "free_transition", "free_mod")


class OnlineJEPAWindowLearner:
    """TRUE medium-timescale protected online learner for ``MQRJEPAGrowWorldModel``.

    Updates active ring readouts ``B_i``, local ring write/gate/rotation weights, dynamics residual
    heads / calibration slots, and/or readout slots across real cross-episode feedback windows using:

        ``L_online = l_pred * L_pred(P_phi(z_t, m_t, a_t), sg(z_{t+1}))
                     + l_sadl * L_SADL(H, Z)
                     + l_old * L_old
                     + l_beh * L_behavior``

    Protected simultaneously by:
    1. Preconditioned OGD via ``mqr.online.OrthogonalGradientMemory`` (``<g_old, delta_theta> == 0``).
    2. Nullspace-projected behavioral halfspaces via ``mqr.go_cone.project_halfspaces``.
    3. Nonlinear behavioral trajectory trust-region verification (``R_old >= R_old_ref - eps``)
       with halving backtracking and exact atomic ``snapshot()`` / ``restore()`` rollback.
    """

    def __init__(
        self,
        model: MQRJEPAGrowWorldModel,
        cfg: Optional[OnlineLearnerConfig] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg or OnlineLearnerConfig()
        self.ogd = PreconditionedOGDManager(
            mode=self.cfg.ogd_mode,
            max_rank=self.cfg.ogd_max_rank,
            tolerance=self.cfg.ogd_tolerance,
            track_raw_old_grads=self.cfg.track_raw_old_grads,
            max_tracked_old_grads=self.cfg.max_tracked_old_grads,
        )
        self.anchors: List[BehavioralAnchor] = []
        self.r_old_ref_proxy: Optional[float] = None
        self.r_old_ref_external: Optional[float] = None
        self.cumulative_updates: int = 0
        self.cumulative_accepted_steps: int = 0
        self.cumulative_rollbacks: int = 0
        self.update_history: List[Dict[str, Any]] = []

    @property
    def device(self) -> torch.device:
        return self.model.rings[0].h0.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.rings[0].h0.dtype

    @property
    def storage_bytes(self) -> int:
        anchor_bytes = 0
        for a in self.anchors:
            for t in (
                a.window.obs_seq,
                a.window.act_seq,
                a.window.goal_obs,
                a.window.target_act_seq,
                a.window.valid_mask,
                a.window.control_mask,
                a.ref_actions,
                a.ref_z_pred,
            ):
                if t is not None:
                    anchor_bytes += int(t.numel() * t.element_size())
        return int(self.ogd.storage_bytes + anchor_bytes)

    # ------------------------------------------------------------------
    # Atomic Snapshot & Rollback (Model + OGD Memory + Anchors)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def snapshot(self) -> Dict[str, Any]:
        """Create an exact atomic snapshot of model topology/weights, OGD bases, and anchors."""
        return {
            "version": 1,
            "model": self.model.snapshot_state(),
            "ogd": self.ogd.snapshot(),
            "anchors": [a.clone() for a in self.anchors],
            "r_old_ref_proxy": self.r_old_ref_proxy,
            "r_old_ref_external": self.r_old_ref_external,
            "cumulative_updates": int(self.cumulative_updates),
            "cumulative_accepted_steps": int(self.cumulative_accepted_steps),
            "cumulative_rollbacks": int(self.cumulative_rollbacks),
            "history_len": len(self.update_history),
        }

    @torch.no_grad()
    def restore(self, snap: Dict[str, Any]) -> None:
        """Atomically restore model topology/weights, OGD bases, anchors, and counters."""
        if not isinstance(snap, dict) or snap.get("version") != 1:
            raise ValueError("Invalid OnlineJEPAWindowLearner snapshot")
        self.model.restore_state(snap["model"])
        self.ogd.restore(snap["ogd"])
        self.anchors = [a.clone() for a in snap["anchors"]]
        self.r_old_ref_proxy = snap["r_old_ref_proxy"]
        self.r_old_ref_external = snap["r_old_ref_external"]
        self.cumulative_updates = int(snap["cumulative_updates"])
        self.cumulative_accepted_steps = int(snap["cumulative_accepted_steps"])
        self.cumulative_rollbacks = int(snap["cumulative_rollbacks"])
        del self.update_history[int(snap["history_len"]) :]

    # ------------------------------------------------------------------
    # Canonical Disjoint Parameter Groups & Preconditioning Step Sizes
    # ------------------------------------------------------------------

    def _canonical_group_params(self, group_key: str) -> List[Tuple[str, nn.Parameter]]:
        """Return disjoint fixed-layout ``[(name, param)]`` for a canonical group key."""
        m = self.model
        if group_key.startswith("ring_proj_"):
            idx = int(group_key.split("_")[-1])
            return m.named_ring_projection_parameters(idx)
        if group_key.startswith("ring_gate_"):
            idx = int(group_key.split("_")[-1])
            if idx <= 0 or idx >= len(m.ring_gates):
                return []
            return [(f"ring_gates.{idx}.{n}", p) for n, p in m.ring_gates[idx].named_parameters()]
        if group_key.startswith("ring_"):
            idx = int(group_key.split("_")[-1])
            return m.named_ring_parameters(idx, include_projection=False, include_gate=False)
        if group_key.startswith("readout_"):
            idx = int(group_key.split("_")[-1])
            if idx == 0:
                return m.named_action_head_parameters()
            return m.named_readout_parameters(idx)
        if group_key.startswith("dynamics_slot_"):
            idx = int(group_key.split("_")[-1])
            return m.named_dynamics_slot_parameters(idx)
        if group_key == "dyn_residual":
            return [(f"dyn_pred_residual.{n}", p) for n, p in m.dyn_pred_residual.named_parameters()]
        if group_key == "surprise_ring":
            return [(f"surprise_ring.{n}", p) for n, p in m.surprise_ring.named_parameters()]
        if group_key == "predictor":
            return [(f"predictor.{n}", p) for n, p in m.predictor.named_parameters()]
        if group_key == "action":
            return m.named_action_head_parameters()
        if group_key == "backbone":
            return m.named_backbone_parameters()
        raise ValueError(f"Unknown canonical group key: {group_key!r}")

    def _step_size_for_param(self, group_key: str, param_name: str, *, lr_scale: float = 1.0) -> float:
        c = self.cfg
        base = float(c.lr) * float(lr_scale)
        if group_key.startswith("ring_proj_"):
            ratio = c.ring_proj_lr_ratio
        elif group_key.startswith("ring_gate_"):
            ratio = c.ring_gate_lr_ratio
        elif group_key.startswith("ring_"):
            is_rot = any(tok in param_name for tok in _RING_ROT_KEYWORDS)
            ratio = c.ring_rot_lr_ratio if is_rot else c.ring_write_lr_ratio
        elif group_key.startswith("readout_"):
            ratio = c.action_lr_ratio if group_key == "readout_0" else c.readout_lr_ratio
        elif group_key.startswith("dynamics_slot_"):
            ratio = c.dynamics_slot_lr_ratio
        elif group_key == "dyn_residual":
            ratio = c.dyn_residual_lr_ratio
        elif group_key == "surprise_ring":
            ratio = c.surprise_ring_lr_ratio
        elif group_key == "predictor":
            ratio = c.predictor_lr_ratio
        elif group_key == "action":
            ratio = c.action_lr_ratio
        elif group_key == "backbone":
            ratio = c.backbone_lr_ratio
        else:
            ratio = 1.0
        return max(1e-12, base * float(ratio))

    def resolve_trainable_groups(
        self,
        scope: str = "online_default",
        *,
        ring_ids: Optional[Sequence[int]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        update_ring_rotations: bool = True,
        lr_scale: float = 1.0,
        custom_named_params: Optional[Dict[str, Sequence[Tuple[str, nn.Parameter]]]] = None,
    ) -> Tuple[Dict[str, List[Tuple[str, nn.Parameter, float]]], Dict[str, Optional[List[str]]], bool]:
        """Resolve disjoint trainable groups, per-param step sizes, allowed-name masks, & backbone flag.

        Supported ``scope`` presets:
        - ``"ring_readout_only"``: active ring projections ``B_i`` (+ ``ring_gates`` for ``i > 0``).
        - ``"ring_local"``: active ring projections ``B_i`` + local ring write/gate/(rot) weights.
        - ``"new_ring"``: latest ring (or ``ring_ids``) ``B_i``, gate, and internal ring weights.
        - ``"readout_slot"``: readout slot ``readout_idx`` ONLY (``action_operator`` if ``0``).
        - ``"dynamics_slot"``: dynamics calibration slot ``dynamics_slot`` ONLY (or ``dyn_residual`` if ``0``).
        - ``"dyn_residual"``: ``dyn_pred_residual`` (+ ``surprise_ring``).
        - ``"online_default"``: active ring projections ``B_i``, local ring weights, ``dyn_residual``,
          and active extra ``readout_idx > 0`` / ``dynamics_slot > 0``.
        - ``"full_protected"``: active rings + ``dyn_residual`` + ``predictor`` + ``action`` (+ extra slots).
        - ``"full_with_backbone"``: ``full_protected`` + ``backbone`` (encoder + projector, with SADL).
        """
        if custom_named_params is not None:
            grouped: Dict[str, List[Tuple[str, nn.Parameter, float]]] = {}
            allowed: Dict[str, Optional[List[str]]] = {}
            touches_bb = False
            for g_key, nps in custom_named_params.items():
                key = str(g_key)
                if key == "backbone":
                    touches_bb = True
                items = [
                    (str(n), p, self._step_size_for_param(key, str(n), lr_scale=lr_scale))
                    for n, p in nps
                    if p.requires_grad
                ]
                if items:
                    grouped[key] = items
                    allowed[key] = None
            return grouped, allowed, touches_bb

        m = self.model
        if ring_ids is not None:
            r_ids = [int(i) for i in ring_ids]
        elif scope == "new_ring":
            r_ids = [m.n_rings - 1]
        else:
            r_ids = [i for i, active in enumerate(m.active_ring_mask()) if active]
            if not r_ids:
                r_ids = [0]

        group_keys: List[str] = []
        if scope == "ring_readout_only":
            for i in r_ids:
                group_keys.append(f"ring_proj_{i}")
                if i > 0:
                    group_keys.append(f"ring_gate_{i}")
        elif scope in ("ring_local", "new_ring"):
            for i in r_ids:
                group_keys.append(f"ring_proj_{i}")
                if i > 0:
                    group_keys.append(f"ring_gate_{i}")
                group_keys.append(f"ring_{i}")
        elif scope == "readout_slot":
            group_keys.append("action" if int(readout_idx) == 0 else f"readout_{int(readout_idx)}")
        elif scope == "dynamics_slot":
            group_keys.append("dyn_residual" if int(dynamics_slot) == 0 else f"dynamics_slot_{int(dynamics_slot)}")
        elif scope == "dyn_residual":
            group_keys.extend(["dyn_residual", "surprise_ring"])
        elif scope == "online_default":
            for i in r_ids:
                group_keys.append(f"ring_proj_{i}")
                if i > 0:
                    group_keys.append(f"ring_gate_{i}")
                group_keys.append(f"ring_{i}")
            group_keys.append("dyn_residual")
            if int(readout_idx) > 0:
                group_keys.append(f"readout_{int(readout_idx)}")
            if int(dynamics_slot) > 0:
                group_keys.append(f"dynamics_slot_{int(dynamics_slot)}")
        elif scope in ("full_protected", "full_with_backbone"):
            for i in r_ids:
                group_keys.append(f"ring_proj_{i}")
                if i > 0:
                    group_keys.append(f"ring_gate_{i}")
                group_keys.append(f"ring_{i}")
            group_keys.extend(["dyn_residual", "predictor", "action"])
            if int(readout_idx) > 0:
                group_keys.append(f"readout_{int(readout_idx)}")
            if int(dynamics_slot) > 0:
                group_keys.append(f"dynamics_slot_{int(dynamics_slot)}")
            if scope == "full_with_backbone":
                group_keys.append("backbone")
        else:
            raise ValueError(f"Unknown online update scope: {scope!r}")

        # Deduplicate while preserving deterministic order
        seen_keys: List[str] = []
        for k in group_keys:
            if k not in seen_keys:
                seen_keys.append(k)

        grouped = {}
        allowed = {}
        touches_bb = "backbone" in seen_keys
        for key in seen_keys:
            raw_nps = self._canonical_group_params(key)
            items = [
                (str(n), p, self._step_size_for_param(key, str(n), lr_scale=lr_scale))
                for n, p in raw_nps
                if p.requires_grad
            ]
            if not items:
                continue
            grouped[key] = items
            if (not update_ring_rotations) and key.startswith("ring_") and not key.startswith(("ring_proj_", "ring_gate_")):
                allowed[key] = [n for n, _, _ in items if not any(tok in n for tok in _RING_ROT_KEYWORDS)]
            else:
                allowed[key] = None

        return grouped, allowed, touches_bb

    # ------------------------------------------------------------------
    # Mode Context Helper (Straight-Through Gates Active, Frozen BN Safe)
    # ------------------------------------------------------------------

    def _enter_grad_modes(self, *, touches_backbone: bool) -> Dict[nn.Module, bool]:
        saved = {mod: mod.training for mod in self.model.modules()}
        self.model.train(True)
        if self.cfg.freeze_bn_stats and not touches_backbone:
            self.model.encoder.eval()
            self.model.projector.eval()
        return saved

    @staticmethod
    def _restore_modes(saved: Dict[nn.Module, bool]) -> None:
        for mod, was_tr in saved.items():
            mod.train(was_tr)

    # ------------------------------------------------------------------
    # Anchor Evaluation & Multi-Term L_online Computation
    # ------------------------------------------------------------------

    def _forward_window_predictions(
        self,
        window: OnlineWindowBatch,
        *,
        readout_idx: Optional[int] = None,
        dynamics_slot: Optional[int] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        detach_encoder_to_rings: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run differentiable causal sequence rollout + JEPA predictor + INTACT goal/local actions."""
        w = window.to(self.device, self.dtype, obs_mode=self.model.cfg.obs_mode)
        c = self.model.cfg
        bsz = w.batch_size
        t_len = w.seq_len
        t_act = w.n_transitions
        ro_idx = w.readout_idx if readout_idx is None else int(readout_idx)
        d_slot = w.dynamics_slot if dynamics_slot is None else int(dynamics_slot)
        mask_r = w.active_ring_mask if active_ring_mask is None else list(active_ring_mask)
        det_enc = self.cfg.detach_encoder_to_rings if detach_encoder_to_rings is None else bool(detach_encoder_to_rings)

        act_pad = w.act_seq
        if int(act_pad.shape[1]) == t_act:
            act_pad = torch.cat([act_pad, act_pad.new_zeros(bsz, 1, c.action_dim)], dim=1)
        pa_seq = torch.cat([act_pad.new_zeros(bsz, 1, c.action_dim), act_pad[:, :-1]], dim=1)

        roll = self.model.forward_sequence(
            w.obs_seq,
            act_pad,
            proprio_seq=w.proprio_seq,
            erasure_mask=w.erasure_mask,
            active_ring_mask=mask_r,
            dynamics_slot=d_slot,
            detach_encoder_to_rings=det_enc,
        )
        h_enc_seq = roll["h_enc_seq"]
        z_seq = roll["z_seq"]
        m_seq = roll["m_seq"]
        h_dyn_seq = roll["h_dyn_seq"]
        ro_seqs = roll["ring_readouts_seq"]

        h_goal, z_goal = self.model.encode(w.goal_obs, w.goal_proprio, update_bn=False)
        vm = w.valid_mask if w.valid_mask is not None else z_seq.new_ones(bsz, t_act)
        cm = w.control_mask if w.control_mask is not None else vm

        if t_act > 0:
            z_cur = z_seq[:, :-1].reshape(bsz * t_act, -1)
            z_nxt = z_seq[:, 1:].reshape(bsz * t_act, -1)
            m_cur = m_seq[:, :-1].reshape(bsz * t_act, -1)
            hd_cur = h_dyn_seq[:, :-1].reshape(bsz * t_act, -1)
            a_cur = act_pad[:, :-1].reshape(bsz * t_act, -1)
            pa_cur = pa_seq[:, :-1].reshape(bsz * t_act, -1)
            zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            ro_cur = [rs[:, :-1].reshape(bsz * t_act, -1) for rs in ro_seqs]

            z_pred = self.model.predict_next(
                z_cur, m_cur, a_cur, h_dyn=hd_cur, dynamics_slot=d_slot
            ).view(bsz, t_act, -1)
            a_goal = self.model.act_direct(
                z_cur, m_cur, hd_cur, zg_rep, pa_cur,
                ring_readouts=ro_cur, readout_idx=ro_idx, dynamics_slot=d_slot,
            ).view(bsz, t_act, -1)
            a_local = self.model._apply_action_head(
                z_cur, m_cur, hd_cur, z_nxt - z_cur, pa_cur,
                ring_readouts=ro_cur, readout_idx=ro_idx, dynamics_slot=d_slot,
            ).view(bsz, t_act, -1)
        else:
            z_pred = z_seq[:, :0]
            a_goal = act_pad[:, :0]
            a_local = act_pad[:, :0]

        return {
            "window": w,
            "roll": roll,
            "h_enc_seq": h_enc_seq,
            "z_seq": z_seq,
            "h_goal": h_goal,
            "z_goal": z_goal,
            "z_pred": z_pred,
            "a_goal": a_goal,
            "a_local": a_local,
            "vm": vm,
            "cm": cm,
        }

    def _single_anchor_loss(self, anchor: BehavioralAnchor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable ``(total_anchor_loss, act_loss, pred_loss)`` for one old-regime anchor."""
        out = self._forward_window_predictions(anchor.window)
        w = out["window"]
        vm = out["vm"]
        cm = out["cm"]
        z_pred = out["z_pred"]
        a_goal = out["a_goal"]

        if w.n_transitions == 0:
            zero = self.model.rings[0].h0.new_zeros(())
            return zero, zero, zero

        if anchor.has_targets and w.target_act_seq is not None:
            act_tgt = w.target_act_seq[:, : w.n_transitions].detach()
            pred_tgt = out["z_seq"][:, 1:].detach()
        else:
            act_tgt = anchor.ref_actions.to(device=a_goal.device, dtype=a_goal.dtype).detach()
            pred_tgt = anchor.ref_z_pred.to(device=z_pred.device, dtype=z_pred.dtype).detach()

        act_err = (a_goal - act_tgt).pow(2).mean(dim=-1)
        pred_err = (z_pred - pred_tgt).pow(2).mean(dim=-1)
        l_act = (act_err * cm).sum() / cm.sum().clamp_min(1.0)
        l_pred = (pred_err * vm).sum() / vm.sum().clamp_min(1.0)
        total = l_act + float(self.cfg.anchor_pred_weight) * l_pred
        return total, l_act, l_pred

    def compute_online_loss(
        self,
        window: OnlineWindowBatch,
        *,
        readout_idx: Optional[int] = None,
        dynamics_slot: Optional[int] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        include_old_loss: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute exact 4-term online JEPA window loss:

            ``L_online = l_pred * L_pred + l_sadl * L_SADL + l_old * L_old + l_beh * L_behavior``
            ``           (+ l_local_act * L_local + l_gate * L_gate)``.
        """
        out = self._forward_window_predictions(
            window,
            readout_idx=readout_idx,
            dynamics_slot=dynamics_slot,
            active_ring_mask=active_ring_mask,
        )
        w = out["window"]
        vm = out["vm"]
        cm = out["cm"]
        z_seq = out["z_seq"]
        h_enc_seq = out["h_enc_seq"]
        c = self.model.cfg

        # 1) L_pred(P_phi(z_t, m_t, a_t), sg(z_{t+1}))
        if w.n_transitions > 0 and float(vm.sum().item()) > 0.0:
            pred_err = (out["z_pred"] - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
            loss_pred = (pred_err * vm).sum() / vm.sum().clamp_min(1.0)
        else:
            loss_pred = z_seq.new_zeros(())

        # 2) L_SADL(H, Z) — match P0-1 official 3D [B, T+1, D] -> [T+1, B, D] SIGReg B-scaling when B >= 2!
        if self.cfg.l_sadl > 0.0 and (h_enc_seq.shape[0] * (h_enc_seq.shape[1] + 1)) >= 2:
            if isinstance(self.model.sadl, OfficialSADLLoss) and w.batch_size >= 2:
                h_3d = torch.cat([h_enc_seq, out["h_goal"].unsqueeze(1)], dim=1)
                z_3d = torch.cat([z_seq, out["z_goal"].unsqueeze(1)], dim=1)
                loss_sadl, sadl_info = self.model.sadl(h_3d, z_3d)
            else:
                h_pool = torch.cat([h_enc_seq.reshape(-1, c.enc_dim), out["h_goal"].reshape(-1, c.enc_dim)], dim=0)
                z_pool = torch.cat([z_seq.reshape(-1, c.latent_dim), out["z_goal"].reshape(-1, c.latent_dim)], dim=0)
                loss_sadl, sadl_info = self.model.sadl(h_pool, z_pool)
        else:
            h_pool = torch.cat([h_enc_seq.reshape(-1, c.enc_dim), out["h_goal"].reshape(-1, c.enc_dim)], dim=0)
            z_pool = torch.cat([z_seq.reshape(-1, c.latent_dim), out["z_goal"].reshape(-1, c.latent_dim)], dim=0)
            loss_sadl = z_seq.new_zeros(())
            sadl_info = {
                "eff_rank_h": effective_rank(h_pool.detach()) if h_pool.shape[0] >= 2 else 0.0,
                "eff_rank_z": effective_rank(z_pool.detach()) if z_pool.shape[0] >= 2 else 0.0,
            }

        # 3) L_behavior (supervised action feedback when provided, else 0 for pure self-supervised updates!)
        if w.has_behavior_targets and w.target_act_seq is not None and w.n_transitions > 0 and float(cm.sum().item()) > 0.0:
            tgt = w.target_act_seq[:, : w.n_transitions]
            loss_beh = ((out["a_goal"] - tgt).pow(2).mean(dim=-1) * cm).sum() / cm.sum().clamp_min(1.0)
            loss_loc = ((out["a_local"] - tgt).pow(2).mean(dim=-1) * cm).sum() / cm.sum().clamp_min(1.0)
        else:
            loss_beh = z_seq.new_zeros(())
            loss_loc = z_seq.new_zeros(())

        # 4) L_old (protected old-regime behavioral & prediction consistency across saved anchors)
        if include_old_loss and self.cfg.l_old > 0.0 and self.anchors:
            anchor_terms = [self._single_anchor_loss(a)[0] for a in self.anchors]
            loss_old = torch.stack(anchor_terms).mean()
        else:
            loss_old = z_seq.new_zeros(())

        loss_gate = out["roll"]["g_mean_seq"].mean()

        total = (
            float(self.cfg.l_pred) * loss_pred
            + float(self.cfg.l_sadl) * loss_sadl
            + float(self.cfg.l_old) * loss_old
            + float(self.cfg.l_beh) * loss_beh
            + float(self.cfg.l_local_act) * loss_loc
            + float(self.cfg.l_gate) * loss_gate
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_sadl": float(loss_sadl.detach().item()),
            "loss_old": float(loss_old.detach().item()),
            "loss_beh": float(loss_beh.detach().item()),
            "loss_loc": float(loss_loc.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "eff_rank_h": float(sadl_info.get("eff_rank_h", 0.0)),
            "eff_rank_z": float(sadl_info.get("eff_rank_z", 0.0)),
        }
        return total, metrics

    @torch.no_grad()
    def evaluate_old_behavior(
        self,
        *,
        old_eval_fn: Optional[Callable[[MQRJEPAGrowWorldModel], float]] = None,
    ) -> Dict[str, Any]:
        """Evaluate current old-task behavioral retention ``R_old`` across all anchors & optional live eval."""
        saved = {mod: mod.training for mod in self.model.modules()}
        self.model.eval()
        try:
            per_anchor_losses: List[float] = []
            per_anchor_slacks: List[float] = []
            violations = 0
            for anchor in self.anchors:
                l_tot, _, _ = self._single_anchor_loss(anchor)
                l_val = float(l_tot.item())
                per_anchor_losses.append(l_val)
                slack = (anchor.ref_loss + anchor.anchor_slack) - l_val
                per_anchor_slacks.append(float(slack))
                if slack < -1e-6:
                    violations += 1
            mean_loss = float(np.mean(per_anchor_losses)) if per_anchor_losses else 0.0
            r_proxy = float(math.exp(-max(0.0, mean_loss))) if per_anchor_losses else 1.0
            r_ext = float(old_eval_fn(self.model)) if old_eval_fn is not None else None
        finally:
            self._restore_modes(saved)

        r_old = r_ext if r_ext is not None else r_proxy
        r_ref = (
            self.r_old_ref_external
            if (r_ext is not None and self.r_old_ref_external is not None)
            else (self.r_old_ref_proxy if self.r_old_ref_proxy is not None else r_old)
        )
        return {
            "r_old": float(r_old),
            "r_old_ref": float(r_ref),
            "r_old_drop": float(r_ref - r_old),  # Raw untruncated drop (negative = backward improvement!)
            "r_old_proxy": float(r_proxy),
            "r_old_external": r_ext,
            "mean_anchor_loss": mean_loss,
            "per_anchor_losses": per_anchor_losses,
            "min_anchor_slack": float(min(per_anchor_slacks)) if per_anchor_slacks else 0.0,
            "anchor_violations": int(violations),
        }

    # ------------------------------------------------------------------
    # Consolidation: Anchor Recording + OGD Basis Observation
    # ------------------------------------------------------------------

    def _collect_group_gradients(
        self,
        loss: torch.Tensor,
        grouped_params: Dict[str, List[Tuple[str, nn.Parameter, float]]],
        *,
        retain_graph: bool = False,
    ) -> Dict[str, List[GradientEntry]]:
        """Compute exact autograd gradients wrt ``grouped_params``, replacing unused grads with zeros."""
        flat_params: List[nn.Parameter] = []
        meta: List[Tuple[str, str, float]] = []
        for g_key, items in grouped_params.items():
            for name, param, step in items:
                flat_params.append(param)
                meta.append((g_key, name, step))
        if not flat_params:
            return {}
        raw_grads = torch.autograd.grad(
            loss, flat_params, retain_graph=retain_graph, allow_unused=True
        )
        out: Dict[str, List[GradientEntry]] = {k: [] for k in grouped_params}
        for (g_key, name, step), param, grad in zip(meta, flat_params, raw_grads):
            g_t = torch.zeros_like(param) if grad is None else grad.detach()
            out[g_key].append((name, g_t, step))
        return out

    def consolidate_anchors(
        self,
        anchor_windows: Sequence[OnlineWindowBatch],
        *,
        name_prefix: str = "nominal",
        old_eval_fn: Optional[Callable[[MQRJEPAGrowWorldModel], float]] = None,
        scope: str = "online_default",
        ring_ids: Optional[Sequence[int]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        record_ogd: bool = True,
        separate_pred_beh_ogd: bool = True,
        max_ogd_anchors: Optional[int] = None,
        anchor_slack: Optional[float] = None,
        custom_named_params: Optional[Dict[str, Sequence[Tuple[str, nn.Parameter]]]] = None,
    ) -> Dict[str, Any]:
        """Freeze old-regime behavioral anchors & observe their gradients into ``OrthogonalGradientMemory``.

        Call after nominal pretraining or after mastering a regime so future online updates
        cannot interfere with its predictions or behaviors.
        """
        if not anchor_windows:
            raise ValueError("anchor_windows must be non-empty")

        slack_val = float(self.cfg.anchor_loss_slack if anchor_slack is None else anchor_slack)
        saved_eval = {mod: mod.training for mod in self.model.modules()}
        self.model.eval()
        added_anchors: List[BehavioralAnchor] = []
        try:
            with torch.no_grad():
                for i, raw_w in enumerate(anchor_windows):
                    w = raw_w.clone()
                    out = self._forward_window_predictions(w)
                    w_cast = out["window"]
                    ref_a = out["a_goal"].detach().clone()
                    ref_zp = out["z_pred"].detach().clone()
                    has_t = w_cast.has_behavior_targets
                    if has_t and w_cast.target_act_seq is not None and w_cast.n_transitions > 0:
                        cm = out["cm"]
                        vm = out["vm"]
                        l_a = float(
                            (((ref_a - w_cast.target_act_seq[:, : w_cast.n_transitions]).pow(2).mean(dim=-1) * cm).sum()
                             / cm.sum().clamp_min(1.0)).item()
                        )
                        l_p = float(
                            (((ref_zp - out["z_seq"][:, 1:]).pow(2).mean(dim=-1) * vm).sum()
                             / vm.sum().clamp_min(1.0)).item()
                        )
                        l_ref = l_a + float(self.cfg.anchor_pred_weight) * l_p
                    else:
                        l_a = 0.0
                        l_p = 0.0
                        l_ref = 0.0
                    added_anchors.append(
                        BehavioralAnchor(
                            name=f"{name_prefix}_{len(self.anchors) + i}",
                            window=w,
                            ref_actions=ref_a.cpu(),
                            ref_z_pred=ref_zp.cpu(),
                            ref_loss=l_ref,
                            ref_act_loss=l_a,
                            ref_pred_loss=l_p,
                            has_targets=has_t,
                            anchor_slack=slack_val,
                        )
                    )
        finally:
            self._restore_modes(saved_eval)

        self.anchors.extend(added_anchors)

        # Calibrate reference behavioral scores R_old_ref
        eval_info = self.evaluate_old_behavior(old_eval_fn=old_eval_fn)
        self.r_old_ref_proxy = float(eval_info["r_old_proxy"])
        if eval_info["r_old_external"] is not None:
            self.r_old_ref_external = float(eval_info["r_old_external"])

        # Observe historical old-task gradients into OrthogonalGradientMemory
        ogd_added: Dict[str, int] = {}
        if record_ogd and self.cfg.use_ogd:
            grouped_params, _, touches_bb = self.resolve_trainable_groups(
                scope=scope,
                ring_ids=ring_ids,
                readout_idx=readout_idx,
                dynamics_slot=dynamics_slot,
                custom_named_params=custom_named_params,
            )
            if grouped_params:
                saved_grad = self._enter_grad_modes(touches_backbone=touches_bb)
                try:
                    n_obs = len(added_anchors) if max_ogd_anchors is None else min(len(added_anchors), int(max_ogd_anchors))
                    # First observe individual anchor losses (captures per-trajectory sensitivity directions)
                    for anchor in added_anchors[:n_obs]:
                        with torch.enable_grad():
                            l_anc, l_act, l_pred = self._single_anchor_loss(anchor)
                            if separate_pred_beh_ogd and anchor.has_targets:
                                if l_act.requires_grad:
                                    e_act = self._collect_group_gradients(
                                        l_act, grouped_params, retain_graph=bool(l_pred.requires_grad)
                                    )
                                    for k, ok in self.ogd.observe_grouped(e_act).items():
                                        ogd_added[k] = ogd_added.get(k, 0) + int(ok)
                                if l_pred.requires_grad:
                                    e_pred = self._collect_group_gradients(l_pred, grouped_params)
                                    for k, ok in self.ogd.observe_grouped(e_pred).items():
                                        ogd_added[k] = ogd_added.get(k, 0) + int(ok)
                            elif l_anc.requires_grad:
                                entries = self._collect_group_gradients(l_anc, grouped_params)
                                res = self.ogd.observe_grouped(entries)
                                for k, ok in res.items():
                                    ogd_added[k] = ogd_added.get(k, 0) + int(ok)
                            # Also observe raw supervised prediction + action gradient on the anchor window
                            # (crucial when anchor has no targets, where L_anc(theta_ref) == 0 has 0 gradient
                            #  at the exact minimum — observing functional output Jacobian directions protects
                            #  actions & predictions against first-order drift!)
                            if not anchor.has_targets:
                                out_f = self._forward_window_predictions(anchor.window)
                                a_out = out_f["a_goal"]
                                zp_out = out_f["z_pred"]
                                if a_out.numel() > 0 and a_out.requires_grad:
                                    for dim_a in range(a_out.shape[-1]):
                                        scalar_a = a_out[..., dim_a].mean()
                                        if scalar_a.requires_grad:
                                            e_a = self._collect_group_gradients(
                                                scalar_a, grouped_params, retain_graph=True
                                            )
                                            res_a = self.ogd.observe_grouped(e_a)
                                            for k, ok in res_a.items():
                                                ogd_added[k] = ogd_added.get(k, 0) + int(ok)
                                if zp_out.numel() > 0 and zp_out.requires_grad:
                                    # Observe latent prediction energy sensitivity
                                    l_p_true = (zp_out - out_f["z_seq"][:, 1:].detach()).pow(2).mean()
                                    if l_p_true.requires_grad:
                                        e_p = self._collect_group_gradients(l_p_true, grouped_params)
                                        res_p = self.ogd.observe_grouped(e_p)
                                        for k, ok in res_p.items():
                                            ogd_added[k] = ogd_added.get(k, 0) + int(ok)
                finally:
                    self._restore_modes(saved_grad)

        return {
            "n_anchors_added": len(added_anchors),
            "n_anchors_total": len(self.anchors),
            "r_old_ref_proxy": self.r_old_ref_proxy,
            "r_old_ref_external": self.r_old_ref_external,
            "ogd_directions_added": ogd_added,
            "ogd_rank_total": self.ogd.total_rank,
            "ogd_basis_ortho_error": self.ogd.basis_orthogonality_error(),
        }

    def sync_new_groups_with_anchors(
        self,
        grouped_params: Dict[str, List[Tuple[str, nn.Parameter, float]]],
        *,
        touches_backbone: bool = False,
    ) -> Dict[str, int]:
        """Populate ``OrthogonalGradientMemory`` for newly grown groups that have nonzero old-anchor sensitivity."""
        if not self.anchors or not self.cfg.use_ogd or self.ogd.mode == "joint":
            return {}
        missing = {k: v for k, v in grouped_params.items() if not self.ogd.has_group(k)}
        if not missing:
            return {}

        added: Dict[str, int] = {}
        saved_grad = self._enter_grad_modes(touches_backbone=touches_backbone)
        try:
            for anchor in self.anchors:
                with torch.enable_grad():
                    l_anc, _, _ = self._single_anchor_loss(anchor)
                    if l_anc.requires_grad:
                        entries = self._collect_group_gradients(l_anc, missing)
                        res = self.ogd.observe_grouped(entries)
                        for k, ok in res.items():
                            added[k] = added.get(k, 0) + int(ok)
                    if not anchor.has_targets:
                        out_f = self._forward_window_predictions(anchor.window)
                        a_out = out_f["a_goal"]
                        if a_out.numel() > 0 and a_out.requires_grad:
                            for dim_a in range(a_out.shape[-1]):
                                scalar_a = a_out[..., dim_a].mean()
                                if scalar_a.requires_grad:
                                    e_a = self._collect_group_gradients(scalar_a, missing, retain_graph=True)
                                    res_a = self.ogd.observe_grouped(e_a)
                                    for k, ok in res_a.items():
                                        added[k] = added.get(k, 0) + int(ok)
        finally:
            self._restore_modes(saved_grad)
        return added

    # ------------------------------------------------------------------
    # Halfspace Constraint Jacobians for Anchors
    # ------------------------------------------------------------------

    def _compute_anchor_halfspaces(
        self,
        grouped_params: Dict[str, List[Tuple[str, nn.Parameter, float]]],
        *,
        touches_backbone: bool = False,
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor], List[float]]:
        """Compute current-parameter behavioral halfspace normals ``G_beh`` and bounds ``b_beh <= 0``.

        For each anchor ``i`` with ceiling ``tau_i = ref_loss_i + anchor_slack_i``:
            ``slack_i = tau_i - L_anchor_i(theta)``
            ``g_i = -grad_theta L_anchor_i(theta)``
            ``b_i = -interior_reserve * max(slack_i, 0) <= 0``
        """
        if not self.anchors:
            return None, None, []

        flat_params: List[nn.Parameter] = []
        flat_names: List[str] = []
        for items in grouped_params.values():
            for name, param, _ in items:
                flat_params.append(param)
                flat_names.append(name)
        if not flat_params:
            return None, None, []

        per_name_rows: Dict[str, List[torch.Tensor]] = {n: [] for n in flat_names}
        bounds_list: List[float] = []
        losses_before: List[float] = []

        saved_grad = self._enter_grad_modes(touches_backbone=touches_backbone)
        try:
            for anchor in self.anchors:
                with torch.enable_grad():
                    l_anc, _, _ = self._single_anchor_loss(anchor)
                    l_val = float(l_anc.detach().item())
                    losses_before.append(l_val)
                    slack = max(0.0, (anchor.ref_loss + anchor.anchor_slack) - l_val)
                    bounds_list.append(-float(self.cfg.halfspace_interior_reserve) * slack)
                    if l_anc.requires_grad:
                        grads = torch.autograd.grad(l_anc, flat_params, allow_unused=True)
                    else:
                        grads = tuple(None for _ in flat_params)
                    for name, param, g in zip(flat_names, flat_params, grads):
                        # Constraint is L(theta + delta) <= tau <=> (-grad L)^T delta >= -slack
                        row = torch.zeros_like(param) if g is None else (-g.detach())
                        per_name_rows[name].append(row)
        finally:
            self._restore_modes(saved_grad)

        normals_by_name = {
            name: torch.stack(rows, dim=0) for name, rows in per_name_rows.items()
        }
        bounds = torch.tensor(bounds_list, device=self.device, dtype=torch.float64)
        return normals_by_name, bounds, losses_before

    # ------------------------------------------------------------------
    # TRUE Cross-Episode Protected Online Parameter Update
    # ------------------------------------------------------------------

    def update_window(
        self,
        window: OnlineWindowBatch,
        *,
        scope: str = "online_default",
        ring_ids: Optional[Sequence[int]] = None,
        readout_idx: Optional[int] = None,
        dynamics_slot: Optional[int] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        update_ring_rotations: bool = True,
        n_steps: Optional[int] = None,
        lr_scale: float = 1.0,
        old_eval_fn: Optional[Callable[[MQRJEPAGrowWorldModel], float]] = None,
        remember_gradient: bool = False,
        project_with_memory: Optional[bool] = None,
        custom_named_params: Optional[Dict[str, Sequence[Tuple[str, nn.Parameter]]]] = None,
    ) -> Dict[str, Any]:
        """Run protected multi-step online parameter learning on one feedback window.

        Guarantees:
        - Genuine cross-episode parameter mutation (NOT ``@torch.no_grad()`` reset).
        - Exact first-order OGD orthogonality ``<g_old, delta_theta> == 0`` when enabled.
        - Joint nullspace-halfspace feasibility via ``project_halfspaces``.
        - Nonlinear trust-region check ``R_old >= R_old_ref - eps`` with halving backtracking and
          bit-exact atomic rollback on violation.
        """
        t0 = time.perf_counter()
        ro_idx = window.readout_idx if readout_idx is None else int(readout_idx)
        d_slot = window.dynamics_slot if dynamics_slot is None else int(dynamics_slot)
        steps_total = max(1, int(self.cfg.n_steps if n_steps is None else n_steps))
        use_ogd = self.cfg.use_ogd if project_with_memory is None else bool(project_with_memory)
        use_hs = bool(self.cfg.use_halfspaces and self.anchors)
        use_tr = bool(self.cfg.use_trust_region and (self.anchors or old_eval_fn is not None))

        grouped_params, allowed_by_group, touches_bb = self.resolve_trainable_groups(
            scope=scope,
            ring_ids=ring_ids,
            readout_idx=ro_idx,
            dynamics_slot=d_slot,
            update_ring_rotations=update_ring_rotations,
            lr_scale=lr_scale,
            custom_named_params=custom_named_params,
        )
        if not grouped_params:
            return {
                "accepted": False,
                "rolled_back": False,
                "rollback_reason": "no_trainable_parameters",
                "steps_accepted": 0,
                "steps_attempted": 0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Atomic outer window snapshot (covers model + OGD + anchors + counters)
        window_snap = self.snapshot()

        # Sync any newly grown groups with existing old-regime anchors before updating
        if self.cfg.sync_new_groups_with_anchors and use_ogd and self.anchors:
            self.sync_new_groups_with_anchors(grouped_params, touches_backbone=touches_bb)

        # Record pre-update old behavioral reference & initial window loss
        old_before_info = self.evaluate_old_behavior(old_eval_fn=old_eval_fn)
        if old_eval_fn is not None and self.r_old_ref_external is None:
            self.r_old_ref_external = float(old_before_info["r_old_external"])
            old_before_info["r_old_ref"] = self.r_old_ref_external
            old_before_info["r_old_drop"] = 0.0

        saved_eval = {mod: mod.training for mod in self.model.modules()}
        self.model.eval()
        try:
            with torch.no_grad():
                _, loss_before_metrics = self.compute_online_loss(
                    window, readout_idx=ro_idx, dynamics_slot=d_slot, active_ring_mask=active_ring_mask
                )
        finally:
            self._restore_modes(saved_eval)

        # Flat param lookup & initial parameter clone for cumulative delta verification
        param_map: Dict[str, nn.Parameter] = {}
        step_size_map: Dict[str, float] = {}
        init_param_vals: Dict[str, torch.Tensor] = {}
        for items in grouped_params.values():
            for name, param, step in items:
                param_map[name] = param
                step_size_map[name] = step
                init_param_vals[name] = param.detach().clone()

        steps_accepted = 0
        total_backtracks = 0
        hs_projected_steps = 0
        hs_active_max = 0
        hs_all_converged = True
        raw_step_norm_sum = 0.0
        ogd_retained_vals: List[float] = []
        ogd_max_abs_ip_step = 0.0
        ogd_max_rel_ip_step = 0.0
        ogd_max_basis_ov_step = 0.0
        second_order_drift_max = 0.0
        last_entries_for_remember: Optional[Dict[str, List[GradientEntry]]] = None

        for _step_i in range(steps_total):
            # 1) Compute gradient of L_online
            saved_grad = self._enter_grad_modes(touches_backbone=touches_bb)
            try:
                with torch.enable_grad():
                    loss_val, _ = self.compute_online_loss(
                        window, readout_idx=ro_idx, dynamics_slot=d_slot, active_ring_mask=active_ring_mask
                    )
                    if not bool(torch.isfinite(loss_val).all()):
                        break
                    grouped_entries = self._collect_group_gradients(loss_val, grouped_params)
            finally:
                self._restore_modes(saved_grad)

            # Optional global gradient norm clip (uniform scalar scaling preserves relative LR ratios!)
            if self.cfg.grad_clip_norm is not None:
                g_sq = sum(
                    float(g.double().pow(2).sum().item())
                    for entries in grouped_entries.values()
                    for _, g, _ in entries
                )
                g_norm = math.sqrt(g_sq)
                if g_norm > float(self.cfg.grad_clip_norm) and g_norm > 0.0:
                    clip_scale = float(self.cfg.grad_clip_norm) / g_norm
                    grouped_entries = {
                        k: [(n, g * clip_scale, s) for n, g, s in entries]
                        for k, entries in grouped_entries.items()
                    }

            last_entries_for_remember = grouped_entries

            # 2) Compute current-parameter behavioral anchor halfspaces (if anchors exist)
            hs_normals: Optional[Dict[str, torch.Tensor]] = None
            hs_bounds: Optional[torch.Tensor] = None
            anc_losses_before: List[float] = []
            if use_hs:
                hs_normals, hs_bounds, anc_losses_before = self._compute_anchor_halfspaces(
                    grouped_params, touches_backbone=touches_bb
                )

            # 3) Compute protected update via OrthogonalGradientMemory + nullspace project_halfspaces!
            delta_by_name, proj_audit = self.ogd.compute_protected_step(
                grouped_entries,
                allowed_names_by_group=allowed_by_group,
                halfspace_normals_by_name=hs_normals,
                halfspace_bounds=hs_bounds,
                use_ogd=use_ogd,
                use_halfspaces=use_hs,
                halfspace_tolerance=self.cfg.halfspace_tolerance,
                halfspace_max_sweeps=self.cfg.halfspace_max_sweeps,
                max_update_norm=self.cfg.max_update_norm,
            )

            raw_step_norm_sum += float(proj_audit["raw_step_norm"])
            ogd_retained_vals.append(float(proj_audit["ogd_retained_norm"]))
            ogd_max_abs_ip_step = max(ogd_max_abs_ip_step, float(proj_audit["ogd_max_abs_inner_product"]))
            ogd_max_rel_ip_step = max(ogd_max_rel_ip_step, float(proj_audit["ogd_max_rel_inner_product"]))
            ogd_max_basis_ov_step = max(ogd_max_basis_ov_step, float(proj_audit["ogd_max_basis_overlap"]))
            hs_active_max = max(hs_active_max, int(proj_audit["halfspace_active"]))
            hs_all_converged = hs_all_converged and bool(proj_audit["halfspace_converged"])
            if proj_audit["halfspace_projected"]:
                hs_projected_steps += 1

            if float(proj_audit["projected_step_norm"]) <= 1e-14:
                break

            # 4) Finite-step nonlinear trust-region verification with halving backtracking!
            before_step_params = {n: p.detach().clone() for n, p in param_map.items()}
            step_accepted = False
            bt_used = 0
            for bt in range(int(self.cfg.max_backtracks) + 1):
                bt_used = bt
                scale = 0.5 ** bt
                finite_ok = True
                with torch.no_grad():
                    for name, param in param_map.items():
                        cand = before_step_params[name] + delta_by_name[name] * scale
                        if not bool(torch.isfinite(cand).all()):
                            finite_ok = False
                            break
                        param.copy_(cand)

                if not finite_ok:
                    with torch.no_grad():
                        for name, param in param_map.items():
                            param.copy_(before_step_params[name])
                    continue

                if use_tr and self.anchors:
                    tr_check = self.evaluate_old_behavior(old_eval_fn=None)
                    # Measure empirical second-order drift |L_old(theta+d) - (L_old(theta) + <g, d>)|
                    if hs_normals is not None and anc_losses_before:
                        for a_idx, (l_b, l_a) in enumerate(zip(anc_losses_before, tr_check["per_anchor_losses"])):
                            lin_term = 0.0
                            for name, gn_mat in hs_normals.items():
                                # hs_normals stores -grad L_i, so grad L_i = -hs_normals
                                lin_term -= float(
                                    torch.dot(
                                        gn_mat[a_idx].reshape(-1).double(),
                                        (delta_by_name[name] * scale).reshape(-1).double(),
                                    ).item()
                                )
                            rem = abs(l_a - (l_b + lin_term))
                            second_order_drift_max = max(second_order_drift_max, rem)

                    r_proxy_ref = (
                        self.r_old_ref_proxy if self.r_old_ref_proxy is not None else old_before_info["r_old_proxy"]
                    )
                    proxy_ok = (
                        tr_check["r_old_proxy"] >= r_proxy_ref - float(self.cfg.old_score_tolerance)
                        and tr_check["anchor_violations"] == 0
                    )
                    if not proxy_ok:
                        with torch.no_grad():
                            for name, param in param_map.items():
                                param.copy_(before_step_params[name])
                        continue

                step_accepted = True
                break

            total_backtracks += bt_used
            if step_accepted:
                steps_accepted += 1
            else:
                with torch.no_grad():
                    for name, param in param_map.items():
                        param.copy_(before_step_params[name])
                break

        # 5) Window-level external trajectory trust-region verification (R_old >= R_old_ref - eps)
        #    with halving backtracking along the cumulative OGD-orthogonal delta, then atomic rollback!
        rolled_back = False
        rollback_reason: Optional[str] = None
        if use_tr and old_eval_fn is not None and steps_accepted > 0:
            cum_delta = {n: (param_map[n].detach() - init_param_vals[n]) for n in param_map}
            ext_ref = (
                self.r_old_ref_external
                if self.r_old_ref_external is not None
                else float(old_before_info["r_old_external"])
            )
            ext_ok = False
            for bt_ext in range(int(self.cfg.max_backtracks) + 1):
                if bt_ext > 0:
                    scale_e = 0.5 ** bt_ext
                    with torch.no_grad():
                        for n, p in param_map.items():
                            p.copy_(init_param_vals[n] + cum_delta[n] * scale_e)
                ext_check = self.evaluate_old_behavior(old_eval_fn=old_eval_fn)
                r_ext_cur = float(ext_check["r_old_external"])
                if r_ext_cur >= ext_ref - float(self.cfg.old_score_tolerance) and ext_check["anchor_violations"] == 0:
                    ext_ok = True
                    total_backtracks += bt_ext
                    break
            if not ext_ok:
                # ATOMIC ROLLBACK: bit-exact restoration of model weights AND OGD memory!
                self.restore(window_snap)
                rolled_back = True
                rollback_reason = "external_behavioral_trust_region_violated"
                steps_accepted = 0

        # 6) Check final cumulative parameter delta & explicit OGD orthogonality!
        cum_delta_final = {n: (param_map[n].detach() - init_param_vals[n]) for n in param_map}
        cum_delta_norm = math.sqrt(
            sum(float(d.double().pow(2).sum().item()) for d in cum_delta_final.values())
        )
        cum_ortho = self.ogd.verify_orthogonality(cum_delta_final, step_sizes_by_name=step_size_map)

        # Optional staged OGD observation AFTER the update is verified (only if accepted and requested!)
        if remember_gradient and steps_accepted > 0 and not rolled_back and last_entries_for_remember is not None:
            self.ogd.observe_grouped(last_entries_for_remember)

        old_after_info = self.evaluate_old_behavior(old_eval_fn=old_eval_fn)
        saved_eval2 = {mod: mod.training for mod in self.model.modules()}
        self.model.eval()
        try:
            with torch.no_grad():
                _, loss_after_metrics = self.compute_online_loss(
                    window, readout_idx=ro_idx, dynamics_slot=d_slot, active_ring_mask=active_ring_mask
                )
        finally:
            self._restore_modes(saved_eval2)

        accepted = (steps_accepted > 0) and (not rolled_back) and (cum_delta_norm > 0.0)
        self.cumulative_updates += 1
        self.cumulative_accepted_steps += int(steps_accepted)
        if rolled_back or not accepted:
            self.cumulative_rollbacks += 1

        report: Dict[str, Any] = {
            "accepted": bool(accepted),
            "rolled_back": bool(rolled_back),
            "rollback_reason": rollback_reason,
            "scope": str(scope),
            "steps_accepted": int(steps_accepted),
            "steps_attempted": int(steps_total),
            "total_backtracks": int(total_backtracks),
            "loss_before": float(loss_before_metrics["loss_total"]),
            "loss_after": float(loss_after_metrics["loss_total"]),
            "loss_delta": float(loss_after_metrics["loss_total"] - loss_before_metrics["loss_total"]),
            "loss_breakdown_before": loss_before_metrics,
            "loss_breakdown_after": loss_after_metrics,
            "param_delta_norm": float(cum_delta_norm),
            "raw_step_norm": float(raw_step_norm_sum / max(steps_total, 1)),
            "ogd_retained_norm": float(np.mean(ogd_retained_vals)) if ogd_retained_vals else 0.0,
            "ogd_max_abs_inner_product": max(ogd_max_abs_ip_step, float(cum_ortho["ogd_max_abs_inner_product"])),
            "ogd_max_rel_inner_product": max(ogd_max_rel_ip_step, float(cum_ortho["ogd_max_rel_inner_product"])),
            "ogd_max_basis_overlap": max(ogd_max_basis_ov_step, float(cum_ortho["ogd_max_basis_overlap"])),
            "ogd_basis_ortho_error": float(cum_ortho["ogd_basis_ortho_error"]),
            "ogd_rank_total": int(self.ogd.total_rank),
            "halfspace_active_constraints": int(hs_active_max),
            "halfspace_converged": bool(hs_all_converged),
            "halfspace_projected_steps": int(hs_projected_steps),
            "r_old_ref": float(old_after_info["r_old_ref"]),
            "r_old_before": float(old_before_info["r_old"]),
            "r_old_after": float(old_after_info["r_old"]),
            "r_old_drop": float(old_after_info["r_old_drop"]),
            "r_old_proxy_after": float(old_after_info["r_old_proxy"]),
            "anchor_violations": int(old_after_info["anchor_violations"]),
            "second_order_drift_max": float(second_order_drift_max),
            "ogd_storage_bytes": int(self.ogd.storage_bytes),
            "learner_storage_bytes": int(self.storage_bytes),
            "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
        }
        self.update_history.append(report)
        return report

    def try_candidate_update(
        self,
        window: OnlineWindowBatch,
        *,
        mutate_fn: Optional[Callable[[MQRJEPAGrowWorldModel], Dict[str, Any]]] = None,
        scope: str = "online_default",
        ring_ids: Optional[Sequence[int]] = None,
        readout_idx: Optional[int] = None,
        dynamics_slot: Optional[int] = None,
        n_steps: Optional[int] = None,
        lr_scale: float = 1.0,
        old_eval_fn: Optional[Callable[[MQRJEPAGrowWorldModel], float]] = None,
        new_eval_fn: Optional[Callable[[MQRJEPAGrowWorldModel], float]] = None,
        commit: bool = False,
    ) -> Dict[str, Any]:
        """Atomically trial an optional structural mutation + protected online update for candidate competition.

        Directly serves ``AutonomousMQRJEPAController`` (``grow_admission.py``): snapshots model + OGD
        before ``mutate_fn`` (e.g., ``grow_ring``, ``add_readout``, ``add_dynamics_slot``), executes
        ``update_window(...)``, scores candidate via ``new_eval_fn`` & ``old_eval_fn``, and atomically
        restores the pre-trial snapshot unless ``commit=True`` and trust-region checks pass.
        """
        snap_before = self.snapshot()
        mut_info: Dict[str, Any] = {}
        try:
            if mutate_fn is not None:
                mut_info = dict(mutate_fn(self.model) or {})
            eff_ring_ids = mut_info.get("ring_ids", ring_ids)
            eff_ro = mut_info.get("readout_idx", readout_idx)
            eff_ds = mut_info.get("dynamics_slot", dynamics_slot)
            upd = self.update_window(
                window,
                scope=scope,
                ring_ids=eff_ring_ids,
                readout_idx=eff_ro,
                dynamics_slot=eff_ds,
                n_steps=n_steps,
                lr_scale=lr_scale,
                old_eval_fn=old_eval_fn,
            )
            r_new = float(new_eval_fn(self.model)) if new_eval_fn is not None else float(-upd["loss_after"])
            cand_snap = self.snapshot()
        finally:
            if not commit:
                self.restore(snap_before)

        if commit and (upd["rolled_back"] or upd["anchor_violations"] > 0):
            self.restore(snap_before)
            upd["committed"] = False
        else:
            upd["committed"] = bool(commit)

        upd["mutation"] = mut_info
        upd["r_new"] = float(r_new)
        upd["candidate_snapshot"] = None if commit else cand_snap
        return upd


# ---------------------------------------------------------------------------
# Standalone Deterministic CPU Verification Suite
# ---------------------------------------------------------------------------


def _run_self_tests() -> Dict[str, Any]:
    """Run deterministic CPU unit tests verifying OGD, halfspaces, online learning, and atomic rollback."""
    from .grow_world_model import MQRJEPAGrowConfig

    torch.manual_seed(42)
    np.random.seed(42)

    # Helper to construct synthetic state windows
    def _make_window(seed: int, *, batch_size: int = 4, seq_len: int = 8, obs_dim: int = 12, act_dim: int = 2,
                     sign: float = 1.0, dtype: torch.dtype = torch.float32, with_targets: bool = True) -> OnlineWindowBatch:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        obs = torch.randn(batch_size, seq_len, obs_dim, generator=gen, dtype=dtype) * 0.5
        act = torch.tanh(torch.randn(batch_size, seq_len - 1, act_dim, generator=gen, dtype=dtype))
        goal = torch.randn(batch_size, obs_dim, generator=gen, dtype=dtype) * 0.5
        tgt = (sign * torch.tanh(obs[:, :-1, :act_dim] * 1.5 + 0.3 * act)) if with_targets else None
        return OnlineWindowBatch(
            obs_seq=obs,
            act_seq=act,
            goal_obs=goal,
            target_act_seq=tgt,
            valid_mask=torch.ones(batch_size, seq_len - 1, dtype=dtype),
            control_mask=torch.ones(batch_size, seq_len - 1, dtype=dtype),
        )

    # Test 0: Verify exact P0-1 3D [B, T+1, D] OfficialSADL parity with MQRJEPAGrowWorldModel.compute_online_window_loss!
    cfg_p01 = MQRJEPAGrowConfig(
        obs_mode="state", obs_dim=12, action_dim=2, enc_dim=16, latent_dim=8,
        hidden_dim=24, mem_dim=8, ring_dim=8, dyn_dim=4, ring_hidden_dim=12,
        projector_norm="layer", sigreg_num_proj=64,
    )
    m_p01 = MQRJEPAGrowWorldModel(cfg_p01).eval()
    w_p01 = _make_window(77, batch_size=4, seq_len=10, obs_dim=12, dtype=torch.float32)
    l_p01 = OnlineJEPAWindowLearner(m_p01, OnlineLearnerConfig(l_sadl=1.0, l_old=0.0))
    with torch.no_grad():
        _, m_online = l_p01.compute_online_loss(w_p01)
        _, m_wm = m_p01.compute_online_window_loss(
            w_p01.obs_seq, w_p01.act_seq, w_p01.goal_obs,
            target_act_seq=w_p01.target_act_seq,
            valid_mask=w_p01.valid_mask, control_mask=w_p01.control_mask,
            w_sadl=1.0,
        )
    sadl_3d_parity_diff = abs(m_online["loss_sadl"] - m_wm["loss_sadl"])
    assert sadl_3d_parity_diff <= 1e-7, f"3D SADL parity mismatch vs grow_world_model: {sadl_3d_parity_diff}"

    # Test 1: float64 EXACT OGD inner-product verification (<g_old, delta_theta> <= 1e-12)
    # BOTH with pure OGD AND with ACTIVE nullspace project_halfspaces + allowed_names!
    cfg64 = MQRJEPAGrowConfig(
        obs_mode="state", obs_dim=12, action_dim=2, enc_dim=16, latent_dim=8,
        hidden_dim=24, mem_dim=8, ring_dim=8, dyn_dim=4, ring_hidden_dim=12,
        projector_norm="layer", sigreg_num_proj=64,
    )
    model64 = MQRJEPAGrowWorldModel(cfg64).double()
    w_old64_a = _make_window(101, batch_size=3, seq_len=6, obs_dim=12, sign=+1.0, dtype=torch.float64)
    w_old64_b = _make_window(102, batch_size=3, seq_len=6, obs_dim=12, sign=+1.0, dtype=torch.float64)
    w_new64 = _make_window(202, batch_size=4, seq_len=6, obs_dim=12, sign=-1.0, dtype=torch.float64)
    # Construct an explicitly anti-aligned halfspace anchor (same inputs as w_new64, opposite target actions!)
    # with record_ogd=False & anchor_slack=0.0 so project_halfspaces MUST activate inside null(Q)!
    w_old64_hs = w_new64.clone()
    assert w_new64.target_act_seq is not None
    w_old64_hs.target_act_seq = -w_new64.target_act_seq.clone()

    lcfg64 = OnlineLearnerConfig(
        lr=0.05, ogd_mode="joint", ogd_max_rank=16, ogd_tolerance=1e-12,
        use_ogd=True, use_halfspaces=True, use_trust_region=True,
        halfspace_tolerance=1e-10, anchor_loss_slack=1e-3, old_score_tolerance=0.05,
        l_old=0.0, n_steps=3,
    )
    learner64 = OnlineJEPAWindowLearner(model64, lcfg64)
    # Observe OGD on anchors a & b, then register anchor hs with record_ogd=False & zero slack
    # so project_halfspaces MUST actively project inside null(Q) while preserving <g_old, delta> == 0!
    cons64 = learner64.consolidate_anchors([w_old64_a, w_old64_b], scope="ring_local", record_ogd=True)
    assert cons64["ogd_rank_total"] >= 2, f"Expected >=2 OGD directions, got {cons64}"
    assert cons64["ogd_basis_ortho_error"] <= 1e-13, f"Basis ortho error too large: {cons64['ogd_basis_ortho_error']}"
    learner64.consolidate_anchors(
        [w_old64_hs], name_prefix="hs_only", scope="ring_local", record_ogd=False, anchor_slack=0.0
    )

    upd64 = learner64.update_window(w_new64, scope="ring_local")
    assert upd64["accepted"], f"Expected fp64 update accepted, got {upd64}"
    assert upd64["param_delta_norm"] > 1e-6, "Expected real parameter update!"
    assert upd64["ogd_max_abs_inner_product"] <= 1e-12, (
        f"OGD inner product violated in fp64: {upd64['ogd_max_abs_inner_product']}"
    )
    assert upd64["ogd_basis_ortho_error"] <= 1e-13
    assert upd64["halfspace_projected_steps"] >= 1 and upd64["halfspace_active_constraints"] >= 1, (
        f"Expected active halfspace projection inside OGD nullspace, got {upd64}"
    )

    # Test 1b: allowed_names (update_ring_rotations=False) in fp64: rotations strictly 0.0, OGD <= 1e-12!
    rot_before = {
        n: p.detach().clone()
        for n, p in model64.named_ring_parameters(0, include_projection=False, include_gate=False)
        if any(tok in n for tok in _RING_ROT_KEYWORDS)
    }
    upd64_norot = learner64.update_window(w_new64, scope="ring_local", update_ring_rotations=False, n_steps=2)
    assert upd64_norot["accepted"]
    assert upd64_norot["ogd_max_abs_inner_product"] <= 1e-12
    for n, p in model64.named_ring_parameters(0, include_projection=False, include_gate=False):
        if n in rot_before:
            assert float((p.detach() - rot_before[n]).abs().max().item()) == 0.0, f"Rotation param {n} moved!"

    # Test 1c: per_group mode in fp64 with ACTIVE nullspace halfspace projection -> <= 1e-12!
    model64_pg = MQRJEPAGrowWorldModel(cfg64).double()
    lcfg64_pg = OnlineLearnerConfig(
        lr=0.05, ogd_mode="per_group", ogd_max_rank=16, ogd_tolerance=1e-12,
        use_ogd=True, use_halfspaces=True, use_trust_region=True,
        halfspace_tolerance=1e-10, anchor_loss_slack=1e-3, old_score_tolerance=0.05,
        l_old=0.0, n_steps=2,
    )
    learner64_pg = OnlineJEPAWindowLearner(model64_pg, lcfg64_pg)
    learner64_pg.consolidate_anchors([w_old64_a, w_old64_b], scope="ring_local", record_ogd=True)
    learner64_pg.consolidate_anchors(
        [w_old64_hs], name_prefix="hs_pg", scope="ring_local", record_ogd=False, anchor_slack=0.0
    )
    upd64_pg = learner64_pg.update_window(w_new64, scope="ring_local")
    assert upd64_pg["accepted"] and upd64_pg["halfspace_projected_steps"] >= 1
    assert upd64_pg["ogd_max_abs_inner_product"] <= 1e-12, (
        f"per_group OGD inner product violated in fp64: {upd64_pg['ogd_max_abs_inner_product']}"
    )

    # Test 2: Real cross-episode online learning reduces new-window loss across episodes
    # AND works seamlessly across dynamic grow_ring() with per_group OGD!
    cfg32 = MQRJEPAGrowConfig(
        obs_mode="state", obs_dim=12, action_dim=2, enc_dim=16, latent_dim=8,
        hidden_dim=32, mem_dim=8, ring_dim=8, dyn_dim=4, ring_hidden_dim=12,
        projector_norm="hidden_batch", sigreg_num_proj=64,
    )
    model32 = MQRJEPAGrowWorldModel(cfg32)
    bn_mean_before = model32.projector[1].running_mean.detach().clone()
    w_old32 = _make_window(301, batch_size=4, seq_len=8, obs_dim=12, sign=+1.0, dtype=torch.float32)
    w_new32 = _make_window(302, batch_size=4, seq_len=8, obs_dim=12, sign=-1.0, dtype=torch.float32)

    learner32 = OnlineJEPAWindowLearner(
        model32,
        OnlineLearnerConfig(lr=0.05, ogd_mode="per_group", n_steps=6, l_old=0.5, l_sadl=0.2, old_score_tolerance=0.05),
    )
    learner32.consolidate_anchors([w_old32], scope="online_default")
    # Grow ring dynamically AFTER consolidation -> per_group OGD MUST preserve ring_0 basis and train ring_1!
    new_ring_idx = model32.grow_ring(seed=7)
    assert new_ring_idx == 1
    b1_before = model32.ring_projections[1].weight.detach().clone()
    assert float(b1_before.abs().max()) == 0.0

    # Cross-episode learning across 3 consecutive feedback windows
    losses_traj = []
    for ep_i in range(3):
        rep = learner32.update_window(w_new32, scope="online_default")
        assert rep["accepted"], f"Episode {ep_i} update failed: {rep}"
        losses_traj.append((rep["loss_before"], rep["loss_after"]))
    b1_after = model32.ring_projections[1].weight.detach()
    assert float((b1_after - b1_before).norm()) > 1e-4, "New ring projection B_1 did not learn!"
    assert losses_traj[-1][1] < losses_traj[0][0], f"Cross-episode loss did not decrease: {losses_traj}"
    assert float((model32.projector[1].running_mean - bn_mean_before).abs().max()) == 0.0, (
        "BatchNorm1d running_mean drifted while backbone was frozen!"
    )
    assert rep["ogd_max_abs_inner_product"] <= 1e-5

    # Test 3: Atomic rollback on behavioral trajectory trust-region violation (R_old < R_old_ref - eps)!
    snap_pre_rb = learner32.snapshot()
    state_pre_rb = {k: v.detach().clone() for k, v in model32.state_dict().items()}
    ogd_pre_rb = learner32.ogd.snapshot()

    call_count = {"n": 0}
    def _strict_failing_eval(_m: MQRJEPAGrowWorldModel) -> float:
        call_count["n"] += 1
        # Returns 1.0 before update, then drops to 0.50 after any parameter change -> must rollback!
        return 1.0 if call_count["n"] == 1 else 0.50

    rb_rep = learner32.update_window(
        w_new32, scope="online_default", old_eval_fn=_strict_failing_eval, n_steps=2
    )
    assert rb_rep["rolled_back"] and not rb_rep["accepted"], f"Expected atomic rollback, got {rb_rep}"
    max_param_diff_rb = max(
        float((v - state_pre_rb[k]).abs().max().item()) for k, v in model32.state_dict().items()
    )
    assert max_param_diff_rb == 0.0, f"Atomic rollback left parameter diff={max_param_diff_rb}"
    assert set(learner32.ogd.memories.keys()) == set(ogd_pre_rb["memories"].keys())
    for k, m_snap in ogd_pre_rb["memories"].items():
        cur_b = learner32.ogd.memories[k]._basis  # type: ignore[attr-defined]
        assert cur_b.shape == m_snap["basis"].shape, "OGD basis shape not atomically restored!"
        if cur_b.numel() > 0:
            assert float((cur_b - m_snap["basis"]).abs().max().item()) == 0.0, "OGD basis not atomically restored!"
    learner32.restore(snap_pre_rb)

    # Test 4: add_readout() and add_dynamics_slot() scopes learn while nominal slot 0 stays BIT-EXACT 0.0!
    with torch.no_grad():
        model32.eval()
        nom_act_before, _ = model32.step_control(
            w_old32.obs_seq[0, 0], w_old32.goal_obs[0], torch.zeros(2), readout_idx=0, dynamics_slot=0
        )
    ro1 = model32.add_readout(seed=11)
    ds1 = model32.add_dynamics_slot(seed=13)
    rep_ro = learner32.update_window(w_new32, scope="readout_slot", readout_idx=ro1, n_steps=4)
    rep_ds = learner32.update_window(w_new32, scope="dynamics_slot", dynamics_slot=ds1, n_steps=4)
    assert rep_ro["accepted"] and rep_ro["loss_after"] < rep_ro["loss_before"]
    assert rep_ds["accepted"] and rep_ds["loss_after"] < rep_ds["loss_before"]
    with torch.no_grad():
        model32.eval()
        nom_act_after, _ = model32.step_control(
            w_old32.obs_seq[0, 0], w_old32.goal_obs[0], torch.zeros(2), readout_idx=0, dynamics_slot=0
        )
    nom_slot_diff = float((nom_act_after - nom_act_before).abs().max().item())
    assert nom_slot_diff == 0.0, f"Nominal slot 0 perturbed after updating extra slots: {nom_slot_diff}"

    # Test 5: Candidate competition trial with grow_ring + rollback restores exact topology & weights!
    n_rings_before = model32.n_rings
    cand_rep = learner32.try_candidate_update(
        w_new32,
        mutate_fn=lambda m: {"ring_ids": [m.grow_ring(seed=99)]},
        scope="new_ring",
        n_steps=2,
        commit=False,
    )
    assert model32.n_rings == n_rings_before, "Candidate trial mutated topology after commit=False rollback!"
    assert cand_rep["candidate_snapshot"] is not None

    # Test 6: OnlineWindowBatch.from_trajectory compatibility (continual_stream_v4 protocol)
    obs_np = np.random.randn(6, 12).astype(np.float32)
    act_np = np.tanh(np.random.randn(6, 2)).astype(np.float32)
    nxt_np = np.random.randn(6, 12).astype(np.float32)
    goal_np = np.random.randn(12).astype(np.float32)
    pre_obs_np = np.random.randn(4, 12).astype(np.float32)
    w_stream = OnlineWindowBatch.from_trajectory(
        obs_np, act_np, nxt_np, goal_np, pre_obs_seq=pre_obs_np, target_actions=act_np * 0.5
    )
    assert w_stream.obs_seq.shape == (1, 10, 12)
    assert w_stream.act_seq.shape == (1, 9, 2)
    assert float(w_stream.control_mask.sum().item()) == 6.0
    rep_stream = learner32.update_window(w_stream, scope="online_default", n_steps=2)
    assert rep_stream["accepted"]

    # Test 7: Pure self-supervised (zero expert feedback) online update works cleanly!
    w_unlab = _make_window(404, batch_size=3, seq_len=7, obs_dim=12, with_targets=False)
    rep_unlab = learner32.update_window(w_unlab, scope="dyn_residual", n_steps=3)
    assert rep_unlab["accepted"] and rep_unlab["loss_breakdown_before"]["loss_beh"] == 0.0

    # Test 8: Visual RGB mode compatibility (zero GPU!)
    cfg_vis = MQRJEPAGrowConfig.for_visual(
        backbone="cnn", proprio_dim=4, action_dim=2, enc_dim=16, latent_dim=8,
        hidden_dim=24, mem_dim=8, ring_dim=8, dyn_dim=4, ring_hidden_dim=12,
        sigreg_num_proj=32,
    )
    model_vis = MQRJEPAGrowWorldModel(cfg_vis)
    w_vis = OnlineWindowBatch(
        obs_seq=torch.randint(0, 255, (2, 4, 64, 64, 3), dtype=torch.uint8),
        act_seq=torch.tanh(torch.randn(2, 3, 2)),
        goal_obs=torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8),
        proprio_seq=torch.randn(2, 4, 4),
        goal_proprio=torch.randn(2, 4),
        target_act_seq=torch.tanh(torch.randn(2, 3, 2)),
    )
    learner_vis = OnlineJEPAWindowLearner(model_vis, OnlineLearnerConfig(lr=0.02, n_steps=2, l_sadl=0.1))
    learner_vis.consolidate_anchors([w_vis], scope="ring_readout_only")
    rep_vis = learner_vis.update_window(w_vis, scope="ring_readout_only")
    assert rep_vis["accepted"]

    return {
        "p01_sadl_3d_parity_diff": float(sadl_3d_parity_diff),
        "fp64_ogd_max_abs_ip": float(upd64["ogd_max_abs_inner_product"]),
        "fp64_ogd_basis_ortho_err": float(upd64["ogd_basis_ortho_error"]),
        "fp64_halfspace_projected": int(upd64["halfspace_projected_steps"]),
        "fp64_halfspace_active": int(upd64["halfspace_active_constraints"]),
        "fp64_norot_ogd_ip": float(upd64_norot["ogd_max_abs_inner_product"]),
        "fp32_cross_ep_loss_start": float(losses_traj[0][0]),
        "fp32_cross_ep_loss_end": float(losses_traj[-1][1]),
        "fp32_b1_learned_norm": float((b1_after - b1_before).norm().item()),
        "rollback_max_param_diff": float(max_param_diff_rb),
        "nominal_slot_max_diff": float(nom_slot_diff),
        "visual_online_accepted": bool(rep_vis["accepted"]),
        "all_passed": True,
    }


if __name__ == "__main__":
    summary = _run_self_tests()
    print("[grow_online self-test PASS]", summary)

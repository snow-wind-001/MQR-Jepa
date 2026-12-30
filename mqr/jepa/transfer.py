"""Zero-Shot & Few-Shot Transfer Algorithms for MQR x JEPA World Models.

Provides domain-general transfer mechanisms across MuJoCo 3.3.7 embodied robotics
(``TwoRoom``, ``Reacher``, ``PushCube``) and 10x10 Go symbolic histories:

1. **Phase-Aligned Delay-Extrapolation Transfer**:
   - Exact orthogonal inverse propagation ``Q^{-Delta L}`` (Givens closed-form and Cayley
     binary exponentiation in ``float64``) with causal idle-pose drift compensation so a
     world model trained ONLY at short delay ``L_train = 16`` transfers zero-shot to unseen
     long delays ``L_test in {32, 64, 128, 256}`` under continuous distractors.
   - Explicit **no-timestamp ablation** (``use_timestamp=False``) using ``SO(2)``-invariant
     plane-energy spectral features that never read ``train_delay``, ``test_delay``, or
     sequence length ``T``.
2. **Fast Residual Intent & Dynamics Calibrator (``PhysicsShiftAdapter``)**:
   - Freezes the pretrained encoder, projector, orthogonal ring memory, and base INTACT
     operator (guaranteeing ``F_old = 0.0`` source retention) and adapts compact residual
     action + JEPA forward-predictor calibrators from ``K = 1, 4, 8, 16`` target-world
     trajectories.
   - Infers ``obs_dim``, ``action_dim``, ``latent_dim``, and ``state_dim`` strictly from
     ``model.cfg`` so the exact same adapter plugs into ``TwoRoom``, ``Reacher``, and
     ``PushCube`` closed-loop ``rollout_policy`` evaluators.
3. **Cross-Domain Structural Transfer (MuJoCo TwoRoom <-> 10x10 Go)**:
   - Transfers learned orthogonal ring dynamics ``(Q, B)`` and source-calibrated group-sparse
     interaction priors between real MuJoCo TwoRoom physical histories and real 56-ply legal
     10x10 Go histories (``go22_stream``), measuring positive transfer gain vs fair
     from-scratch training at ``K = 4, 8, 16`` shots on strictly disjoint support/query sets.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mqr.studies.go22_ring import observe as go22_observe
from mqr.studies.go22_stream import make_batch as go22_make_batch

from .memory import OrthogonalRingMemory, block_rotation_matrix
from .mujoco_transfer import (
    PRESET_SHIFTS,
    ShiftedMuJoCoTwoRoomEnv,
    ShiftedTwoRoomConfig,
    generate_shifted_quartet_dataset,
)
from .mujoco_tworoom import TwoRoomEpisode
from .world_model import MQRJEPAWorldModel, WorldModelConfig


# ---------------------------------------------------------------------------
# Generic Episode Extraction Helpers (TwoRoom / Reacher / PushCube duck-type)
# ---------------------------------------------------------------------------

def _get_field(ep: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if isinstance(ep, dict):
            if name in ep and ep[name] is not None:
                return ep[name]
        elif hasattr(ep, name):
            val = getattr(ep, name)
            if val is not None:
                return val
    return default


def collate_robotics_episodes(
    episodes: Sequence[Any],
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate duck-typed MuJoCo robotics episodes (TwoRoom/Reacher/PushCube) into tensors."""
    if len(episodes) == 0:
        raise ValueError("episodes must be non-empty")
    obs_seq = np.stack([np.asarray(_get_field(e, ("obs_seq",)), dtype=np.float32) for e in episodes], axis=0)
    write_mask = np.stack([np.asarray(_get_field(e, ("write_mask",)), dtype=np.float32) for e in episodes], axis=0)
    goal_obs = np.stack([np.asarray(_get_field(e, ("goal_obs",)), dtype=np.float32) for e in episodes], axis=0)
    prev_action = np.stack([np.asarray(_get_field(e, ("prev_action",)), dtype=np.float32) for e in episodes], axis=0)

    first_act_list = []
    for e in episodes:
        fa = _get_field(e, ("first_action_target", "first_action"))
        if fa is None:
            na = _get_field(e, ("nav_actions", "actions"))
            fa = na[0]
        first_act_list.append(np.asarray(fa, dtype=np.float32))
    first_action = np.stack(first_act_list, axis=0)

    next_obs_list = []
    for e in episodes:
        no = _get_field(e, ("next_obs_target", "next_obs"))
        if no is None:
            nobs = _get_field(e, ("nav_obs", "obs"))
            no = nobs[1] if nobs is not None and len(nobs) > 1 else obs_seq[0, -1]
        next_obs_list.append(np.asarray(no, dtype=np.float32))
    next_obs = np.stack(next_obs_list, axis=0)

    regime_vals = []
    for e in episodes:
        reg = _get_field(e, ("open_door", "regime", "target_sign"), default=1)
        regime_vals.append(float(reg))

    return {
        "obs_seq": torch.from_numpy(obs_seq).to(device),
        "write_mask": torch.from_numpy(write_mask).to(device),
        "goal_obs": torch.from_numpy(goal_obs).to(device),
        "prev_action": torch.from_numpy(prev_action).to(device),
        "first_action": torch.from_numpy(first_action).to(device),
        "next_obs": torch.from_numpy(next_obs).to(device),
        "regime": torch.tensor(regime_vals, dtype=torch.float32, device=device),
    }


def _extract_nav_transitions(
    episodes: Sequence[Any],
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract dense along-trajectory ``(obs_t, prev_a_t, act_t, next_obs_t, ep_idx)`` frames."""
    obs_list, prev_list, act_list, next_list, ep_idx_list = [], [], [], [], []
    for i, ep in enumerate(episodes):
        nav_obs = _get_field(ep, ("nav_obs", "traj_obs", "obs"))
        nav_act = _get_field(ep, ("nav_actions", "traj_actions", "actions"))
        if nav_obs is None or nav_act is None or len(nav_act) == 0:
            # Fallback to single-step decision transition if full trajectory is absent.
            obs_seq = np.asarray(_get_field(ep, ("obs_seq",)), dtype=np.float32)
            prev_a = np.asarray(_get_field(ep, ("prev_action",)), dtype=np.float32)
            first_a = np.asarray(_get_field(ep, ("first_action_target", "first_action")), dtype=np.float32)
            next_o = np.asarray(_get_field(ep, ("next_obs_target", "next_obs"), default=obs_seq[-1]), dtype=np.float32)
            obs_list.append(obs_seq[-1])
            prev_list.append(prev_a)
            act_list.append(first_a)
            next_list.append(next_o)
            ep_idx_list.append(i)
            continue

        nav_obs = np.asarray(nav_obs, dtype=np.float32)
        nav_act = np.asarray(nav_act, dtype=np.float32)
        init_prev = np.asarray(_get_field(ep, ("prev_action",), default=np.zeros(nav_act.shape[-1], dtype=np.float32)), dtype=np.float32)
        n_steps = len(nav_act)
        for t in range(n_steps):
            obs_list.append(nav_obs[t])
            prev_list.append(init_prev if t == 0 else nav_act[t - 1])
            act_list.append(nav_act[t])
            next_list.append(nav_obs[min(t + 1, len(nav_obs) - 1)])
            ep_idx_list.append(i)

    return (
        torch.from_numpy(np.stack(obs_list, axis=0)).to(device),
        torch.from_numpy(np.stack(prev_list, axis=0)).to(device),
        torch.from_numpy(np.stack(act_list, axis=0)).to(device),
        torch.from_numpy(np.stack(next_list, axis=0)).to(device),
        torch.tensor(ep_idx_list, dtype=torch.long, device=device),
    )


# ---------------------------------------------------------------------------
# Orthogonal Ring Exact Matrix Powers & SO(2)-Invariant Spectral Features
# ---------------------------------------------------------------------------

def orthogonal_ring_power(
    memory: OrthogonalRingMemory,
    steps: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute exact full-state transition power ``(retention * Q)^steps`` in ``float64``.

    Supports positive, zero, and negative ``steps`` for both Givens (exact analytical
    multiplied angles, zero cumulative drift) and dense Cayley (exact transpose inverse +
    binary exponentiation) orthogonal rings, including multi-ring banks and scalar slots.
    """
    if not isinstance(memory, OrthogonalRingMemory):
        raise TypeError("orthogonal_ring_power requires OrthogonalRingMemory")
    if memory.input_conditioned:
        raise ValueError("Static orthogonal_ring_power is defined for input-independent rings")

    dev = memory.write_proj.weight.device
    s_dim = memory.state_dim
    r_dim = memory.ring_dim
    n_rings = memory.n_rings
    steps_int = int(steps)

    q_full = torch.zeros(s_dim, s_dim, device=dev, dtype=dtype)
    scale = float(memory.retention) ** steps_int if memory.retention != 1.0 else 1.0

    if memory.param_mode == "givens":
        angles = memory.angles.to(dtype=dtype) * float(steps_int)
        q_blocks = block_rotation_matrix(angles)  # [R, d, d]
        for r in range(n_rings):
            s0 = r * r_dim
            q_full[s0 : s0 + r_dim, s0 : s0 + r_dim] = scale * q_blocks[r]
    else:
        q_base = memory.ring_matrices(None).to(dtype=dtype)  # [R, d, d]
        if steps_int == 0:
            q_blocks = torch.eye(r_dim, device=dev, dtype=dtype).unsqueeze(0).expand(n_rings, -1, -1)
        else:
            step_q = q_base if steps_int > 0 else q_base.transpose(-1, -2)
            q_blocks = _batched_matrix_power(step_q, abs(steps_int))
        for r in range(n_rings):
            s0 = r * r_dim
            q_full[s0 : s0 + r_dim, s0 : s0 + r_dim] = scale * q_blocks[r]

    if memory.extra_scalars > 0:
        s_off = n_rings * r_dim
        idx = torch.arange(s_off, s_dim, device=dev)
        q_full[idx, idx] = scale
    return q_full


def _batched_matrix_power(mat: torch.Tensor, power: int) -> torch.Tensor:
    """Exact ``O(log power)`` binary exponentiation for ``[..., d, d]`` matrices."""
    d = mat.shape[-1]
    res = torch.eye(d, device=mat.device, dtype=mat.dtype).expand_as(mat).clone()
    cur = mat.clone()
    n = int(power)
    while n > 0:
        if n & 1:
            res = res @ cur
        n >>= 1
        if n > 0:
            cur = cur @ cur
    return res


def _geometric_transition_sum(q_full: torch.Tensor, n_terms: int) -> torch.Tensor:
    """Compute exact ``sum_{k=1}^{n_terms} Q^k`` in ``O(log n_terms)`` matrix multiplications.

    Returns a ``[D, D]`` matrix ``S`` such that for row vector ``mu``,
    ``mu @ S.T = sum_{k=1}^{n_terms} (Q^k mu)^T``.
    """
    d = q_full.shape[0]
    if n_terms <= 0:
        return torch.zeros(d, d, device=q_full.device, dtype=q_full.dtype)

    # Compute P_n = I + Q + ... + Q^{n-1} via binary doubling, then multiply by Q.
    def _sum_from_zero(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if n == 1:
            return torch.eye(d, device=q_full.device, dtype=q_full.dtype), q_full
        half_sum, half_pow = _sum_from_zero(n // 2)
        even_sum = half_sum + half_pow @ half_sum
        even_pow = half_pow @ half_pow
        if n % 2 == 0:
            return even_sum, even_pow
        return even_sum + even_pow, even_pow @ q_full

    s_zero, _ = _sum_from_zero(int(n_terms))
    return q_full @ s_zero


def spectral_ring_features(
    r_state: torch.Tensor,
    memory: Optional[OrthogonalRingMemory] = None,
) -> torch.Tensor:
    """Extract strictly ``SO(2)``-invariant plane-energy features with ZERO timestamp dependency.

    For every 2D Givens plane ``(r_{2k}, r_{2k+1})``, ``e_k = r_{2k}^2 + r_{2k+1}^2`` and
    ``a_k = sqrt(e_k + 1e-8)`` are invariant to arbitrary powers ``Q^L`` for all ``L >= 0``
    while preserving signed cue information via cross-terms ``2 s <p_k, c_k>`` against any
    co-located pilot/phase component. Never accesses sequence length or delay metadata.
    """
    bsz, state_dim = r_state.shape
    if isinstance(memory, OrthogonalRingMemory):
        ring_total = memory.n_rings * memory.ring_dim
        ring_part = r_state[:, :ring_total]
        n_planes = ring_total // 2
        pairs = ring_part.view(bsz, n_planes, 2)
        energies = (pairs ** 2).sum(dim=-1)
        amps = torch.sqrt(energies + 1e-8)
        parts = [energies, amps]
        if memory.extra_scalars > 0:
            parts.append(r_state[:, ring_total:])
        return torch.cat(parts, dim=-1)

    n_planes = state_dim // 2
    pairs = r_state[:, : 2 * n_planes].view(bsz, n_planes, 2)
    energies = (pairs ** 2).sum(dim=-1)
    amps = torch.sqrt(energies + 1e-8)
    parts = [energies, amps]
    if 2 * n_planes < state_dim:
        parts.append(r_state[:, 2 * n_planes :])
    return torch.cat(parts, dim=-1)


def _safe_atanh(x: torch.Tensor, eps: float = 1.5e-2) -> torch.Tensor:
    clamped = x.clamp(-1.0 + eps, 1.0 - eps)
    return 0.5 * torch.log((1.0 + clamped) / (1.0 - clamped))


def _solve_group_ridge(
    phi: torch.Tensor,
    target: torch.Tensor,
    group_lambdas: torch.Tensor,
) -> torch.Tensor:
    """Exact ``float64`` Cholesky/linear solve for group-weighted ridge regression.

    Solves ``(Phi^T Phi + diag(group_lambdas)) W = Phi^T Y`` where ``Phi`` is ``[N, F]``
    and ``Y`` is ``[N, D]``.
    """
    phi64 = phi.to(dtype=torch.float64)
    tgt64 = target.to(dtype=torch.float64)
    lam64 = group_lambdas.to(device=phi.device, dtype=torch.float64).clamp_min(1e-8)
    gram = phi64.T @ phi64 + torch.diag(lam64)
    rhs = phi64.T @ tgt64
    return torch.linalg.solve(gram, rhs)


# ---------------------------------------------------------------------------
# Configuration & Physics Shift Residual Calibrator
# ---------------------------------------------------------------------------

@dataclass
class TransferConfig:
    """Hyperparameters controlling ``MQRJEPATransferAdapter`` behavior (RSI-tunable)."""

    # Delay extrapolation settings
    delay_drift_compensation: bool = True
    delay_kshot_ridge: float = 2.0
    delay_spectral_ridge: float = 1.0
    source_write_sparsity_weight: float = 0.12
    source_write_sparsity_tau: float = 0.25

    # Physics & geometry shift calibration settings
    physics_mode: str = "sym_jepa_gat"  # "sym_jepa_gat", "conjugate_loeo_varmatch", "ridge_linear", "pretanh_penultimate_ridge", "nystrom_rbf_pretanh", "lora_finetune"
    ridge_dyn: float = 0.25
    ridge_latent: float = 6.0
    ridge_rbf: float = 3.0
    ridge_pred: float = 1.0
    rbf_gamma: float = 0.35
    rbf_max_centers: int = 48
    k1_latent_penalty_mult: float = 25.0
    conj_varmatch_beta: float = 0.60
    conj_steps: int = 95
    conj_lr: float = 0.05
    gat_steps: int = 80
    gat_lr: float = 0.06
    gat_dyn_cv_weight: float = 1.15
    gat_im_cv_weight: float = 0.50
    stall_escape_obs_tol: float = 0.012
    stall_escape_act_min: float = 0.25
    stall_escape_gain: float = 0.25
    lora_rank: int = 4
    lora_steps: int = 80
    lora_lr: float = 8e-3
    lora_weight_decay: float = 2e-2

    # Cross-domain structural transfer settings
    cross_ring_dim: int = 6
    cross_source_steps: int = 320
    cross_source_lr: float = 0.06
    cross_source_l1: float = 0.28
    cross_source_orth_weight: float = 0.40
    cross_scratch_steps: int = 120
    cross_prior_ridge_lin: float = 0.35
    cross_prior_ridge_bilin: float = 0.85
    cross_prior_l1_steps: int = 24
    cross_prior_l1_alpha: float = 0.12


class _LowRankResidualHead(nn.Module):
    """Tiny zero-initialized low-rank residual MLP adapter (for optional LoRA RSI ablation)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 4) -> None:
        super().__init__()
        self.down = nn.Linear(in_dim, rank)
        self.up = nn.Linear(rank, out_dim)
        nn.init.normal_(self.down.weight, std=0.05)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))


class PhysicsShiftAdapter:
    """Frozen-backbone K-shot physics & geometry residual calibrator.

    Keeps the pretrained ``MQRJEPAWorldModel`` 100% immutable (zero source-world
    forgetting: ``F_old = 0.0``) while adapting both continuous INTACT actions and
    JEPA forward latent predictions to shifted MuJoCo dynamics/geometry across
    ``TwoRoom``, ``Reacher``, and ``PushCube``.
    """

    def __init__(
        self,
        model: MQRJEPAWorldModel,
        cfg: TransferConfig,
        *,
        mode: str,
        w_act: Optional[torch.Tensor],
        w_pred: Optional[torch.Tensor],
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        rbf_centers: Optional[torch.Tensor],
        rbf_scale: float,
        use_pretanh: bool,
        use_penultimate: bool,
        use_r_in_penultimate: bool,
        lora_head: Optional[_LowRankResidualHead],
        diag: Dict[str, float],
        conj_w: Optional[torch.Tensor] = None,
        conj_b: Optional[torch.Tensor] = None,
        conj_w_inv: Optional[torch.Tensor] = None,
        conj_use_pb: bool = False,
        conj_res_kind: str = "none",
        gat_m: Optional[torch.Tensor] = None,
        gat_d: Optional[torch.Tensor] = None,
        gat_m_inv: Optional[torch.Tensor] = None,
        use_stall_escape: bool = False,
    ) -> None:
        # Freeze a read-only reference without mutating the caller's model parameters.
        self.model = model
        self.cfg = cfg
        self.mode = mode
        self.w_act = w_act
        self.w_pred = w_pred
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.rbf_centers = rbf_centers
        self.rbf_scale = float(rbf_scale)
        self.use_pretanh = bool(use_pretanh)
        self.use_penultimate = bool(use_penultimate)
        self.use_r_in_penultimate = bool(use_r_in_penultimate)
        self.lora_head = lora_head
        self.conj_w = conj_w
        self.conj_b = conj_b
        self.conj_w_inv = conj_w_inv
        self.conj_use_pb = bool(conj_use_pb)
        self.conj_res_kind = str(conj_res_kind)
        self.gat_m = gat_m
        self.gat_d = gat_d
        self.gat_m_inv = gat_m_inv
        self.use_stall_escape = bool(use_stall_escape)
        self._diag = dict(diag)

    @staticmethod
    @torch.no_grad()
    def _base_raw_and_penultimate(
        model: MQRJEPAWorldModel,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        zero_r_in_h: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute base action, pre-tanh logit, and penultimate INTACT hidden representation."""
        r_act, _ = model._wire_memory(r_t)
        m_goal = z_goal.detach() - z_t
        inp_full = torch.cat([z_t, r_act, m_goal, prev_action], dim=-1)
        h_full = model.action_operator[:-1](inp_full)
        u_base = model.action_operator[-1](h_full)
        a_base = torch.tanh(u_base) if model.cfg.action_space == "continuous" else u_base
        if zero_r_in_h:
            inp_no_r = torch.cat([z_t, torch.zeros_like(r_act), m_goal, prev_action], dim=-1)
            h_feat = model.action_operator[:-1](inp_no_r)
        else:
            h_feat = h_full
        return a_base, u_base, h_feat

    def _build_action_features(
        self,
        obs: torch.Tensor,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        a_base: torch.Tensor,
        u_base: torch.Tensor,
        h_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble normalized residual feature vector matching training layout."""
        ones = torch.ones(obs.shape[0], 1, device=obs.device, dtype=obs.dtype)
        m_goal = z_goal - z_t
        if self.mode == "ridge_linear":
            raw = torch.cat([a_base, obs, prev_action], dim=-1)
            normed = (raw - self.feat_mean) / self.feat_std
            return torch.cat([normed, ones], dim=-1)

        parts = [u_base, a_base, obs, prev_action]
        if self.use_penultimate:
            parts.extend([z_t, m_goal, h_feat])
        raw = torch.cat(parts, dim=-1)
        normed = (raw - self.feat_mean) / self.feat_std

        if self.rbf_centers is not None and len(self.rbf_centers) > 0:
            # Anchor RBF kernel strictly on domain-general physical + base-action coordinates [obs, a_base]
            # (standardized using the first obs+action columns) so K=1 still generalizes across branches!
            k_in = torch.cat([obs, a_base], dim=-1)
            d2 = torch.cdist(k_in, self.rbf_centers, p=2.0).pow(2)
            rbf = torch.exp(-self.rbf_scale * d2)
            return torch.cat([normed, rbf, ones], dim=-1)
        return torch.cat([normed, ones], dim=-1)

    @torch.no_grad()
    def predict_action(
        self,
        obs: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Predict calibrated continuous action ``[B, action_dim]`` in ``[-1, 1]``."""
        was_train = self.model.training
        self.model.eval()
        _, z_t = self.model.encode(obs)

        if self.mode == "sym_jepa_gat" and self.gat_m is not None and self.gat_d is not None and self.gat_m_inv is not None:
            is_zero = prev_action.abs().sum(dim=-1, keepdim=True) < 1e-8
            if self.conj_use_pb:
                pa_src = (prev_action.to(dtype=torch.float64) @ self.gat_m + self.gat_d.unsqueeze(0)).clamp(-1.0, 1.0)
                pa_in = torch.where(is_zero, torch.zeros_like(prev_action), pa_src.to(dtype=prev_action.dtype))
            else:
                pa_in = torch.zeros_like(prev_action)
            a_base, _, h_feat = self._base_raw_and_penultimate(
                self.model, z_t, r_t, z_goal, pa_in, zero_r_in_h=(not self.use_r_in_penultimate)
            )
            out64 = ((a_base.to(dtype=torch.float64) - self.gat_d.unsqueeze(0)) @ self.gat_m_inv).clamp(-1.0, 1.0)
            if self.w_act is not None and self.conj_res_kind != "none":
                ones = torch.ones(obs.shape[0], 1, device=obs.device, dtype=obs.dtype)
                if self.conj_res_kind == "obs":
                    phi = torch.cat([a_base, obs, ones], dim=-1).to(dtype=torch.float64)
                else:
                    phi = torch.cat([a_base, obs, z_t, z_goal - z_t, h_feat, ones], dim=-1).to(dtype=torch.float64)
                out64 = (out64 + phi @ self.w_act).clamp(-1.0, 1.0)
            if was_train:
                self.model.train()
            return out64.to(dtype=obs.dtype)

        if self.mode == "conjugate_loeo_varmatch" and self.conj_w is not None and self.conj_b is not None:
            is_zero = prev_action.abs().sum(dim=-1, keepdim=True) < 1e-8
            if self.conj_use_pb and self.conj_w_inv is not None:
                pa_src = ((prev_action.to(dtype=torch.float64) - self.conj_b.unsqueeze(0)) @ self.conj_w_inv).clamp(-1.0, 1.0)
                pa_in = torch.where(is_zero, torch.zeros_like(prev_action), pa_src.to(dtype=prev_action.dtype))
            else:
                pa_in = torch.zeros_like(prev_action)
            a_base, _, h_feat = self._base_raw_and_penultimate(
                self.model, z_t, r_t, z_goal, pa_in, zero_r_in_h=(not self.use_r_in_penultimate)
            )
            out64 = (a_base.to(dtype=torch.float64) @ self.conj_w + self.conj_b).clamp(-1.0, 1.0)
            if self.w_act is not None and self.conj_res_kind != "none":
                ones = torch.ones(obs.shape[0], 1, device=obs.device, dtype=obs.dtype)
                if self.conj_res_kind == "obs":
                    phi = torch.cat([a_base, obs, ones], dim=-1).to(dtype=torch.float64)
                else:
                    phi = torch.cat([a_base, obs, z_t, z_goal - z_t, h_feat, ones], dim=-1).to(dtype=torch.float64)
                out64 = (out64 + phi @ self.w_act).clamp(-1.0, 1.0)
            if was_train:
                self.model.train()
            return out64.to(dtype=obs.dtype)

        a_base, u_base, h_feat = self._base_raw_and_penultimate(
            self.model, z_t, r_t, z_goal, prev_action, zero_r_in_h=(not self.use_r_in_penultimate)
        )
        phi = self._build_action_features(obs, z_t, r_t, z_goal, prev_action, a_base, u_base, h_feat)

        if self.lora_head is not None:
            delta = self.lora_head(phi)
        elif self.w_act is not None:
            delta = (phi.to(dtype=torch.float64) @ self.w_act).to(dtype=obs.dtype)
        else:
            delta = torch.zeros_like(a_base)

        if was_train:
            self.model.train()

        if self.model.cfg.action_space == "continuous":
            if self.use_pretanh:
                return torch.tanh(u_base + delta)
            return (a_base + delta).clamp(-1.0, 1.0)
        return u_base + delta

    @torch.no_grad()
    def predict_first_action(
        self,
        batch_or_eps: Union[Dict[str, torch.Tensor], Sequence[Any]],
    ) -> torch.Tensor:
        """Predict calibrated first action ``[B, action_dim]`` from collated batch or episode list."""
        dev = next(self.model.parameters()).device
        if isinstance(batch_or_eps, dict):
            batch = batch_or_eps
        else:
            batch = collate_robotics_episodes(batch_or_eps, device=dev)

        was_train = self.model.training
        self.model.eval()
        roll = self.model.rollout_memory(batch["obs_seq"], write_mask=batch.get("write_mask"))
        _, z_goal = self.model.encode(batch["goal_obs"])
        out = self.predict_action(batch["obs_seq"][:, -1], roll["r_last"], z_goal, batch["prev_action"])
        if was_train:
            self.model.train()
        return out

    @torch.no_grad()
    def predict_next_latent(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Calibrated JEPA forward latent prediction ``z_hat_{t+1}`` under shifted physics."""
        z_pred_base = self.model.predict_next(z_t, r_t, action)
        if self.w_pred is None:
            return z_pred_base
        _, r_pred = self.model._wire_memory(r_t)
        h_pred = self.model.predictor[:-1](torch.cat([z_t, r_pred, action], dim=-1))
        ones = torch.ones(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
        phi_p = torch.cat([z_t, action, h_pred, ones], dim=-1).to(dtype=torch.float64)
        delta_z = (phi_p @ self.w_pred).to(dtype=z_t.dtype)
        return z_pred_base + delta_z

    def make_closed_loop_policy(
        self,
        r_i: torch.Tensor,
        zg_i: torch.Tensor,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Build a fast CPU closed-loop policy ``(obs, step, prev_a) -> action`` for MuJoCo rollouts."""
        dev = next(self.model.parameters()).device
        r_fixed = r_i.detach().to(dev)
        if r_fixed.ndim == 1:
            r_fixed = r_fixed.unsqueeze(0)
        zg_fixed = zg_i.detach().to(dev)
        if zg_fixed.ndim == 1:
            zg_fixed = zg_fixed.unsqueeze(0)

        st: Dict[str, Any] = {"prev_o": None, "stall": 0}
        obs_tol = float(self.cfg.stall_escape_obs_tol)
        act_min = float(self.cfg.stall_escape_act_min)
        boost_gain = float(self.cfg.stall_escape_gain)

        def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            o_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).to(dev).unsqueeze(0)
            pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).to(dev).unsqueeze(0)
            act = self.predict_action(o_t, r_fixed, zg_fixed, pa_t)
            if self.use_stall_escape:
                if step_idx == 0 or st["prev_o"] is None:
                    st["stall"] = 0
                else:
                    do = float((o_t - st["prev_o"]).norm().item())
                    pa_norm = float(pa_t.norm().item())
                    if do < obs_tol and pa_norm > act_min:
                        st["stall"] = min(int(st["stall"]) + 1, 5)
                    else:
                        st["stall"] = 0
                st["prev_o"] = o_t
                if st["stall"] >= 2:
                    act = (act * (1.0 + boost_gain * float(st["stall"] - 1))).clamp(-1.0, 1.0)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return policy_fn

    def diagnostics(self) -> Dict[str, float]:
        return dict(self._diag)


# ---------------------------------------------------------------------------
# Cross-Domain Structural Transfer Model (MuJoCo TwoRoom <-> 10x10 Go)
# ---------------------------------------------------------------------------

class CrossDomainRingModel(nn.Module):
    """Domain-agnostic 2-channel orthogonal ring + learned readout frame for cross-domain transfer.

    Starts with **randomly initialized** orthogonal ring frequencies ``angles``, write
    direction ``write_dir``, and orthogonal readout frame ``readout_frame`` (NO hardcoded
    Fourier frequencies and NO analytical ``basis^{-1}`` inversion!). Transfer, scratch,
    and untrained controls all share the exact same feature map and readout solver.
    """

    def __init__(self, ring_dim: int = 6, seed: int = 0) -> None:
        super().__init__()
        if ring_dim % 2 != 0 or ring_dim < 2:
            raise ValueError("ring_dim must be positive even")
        self.ring_dim = int(ring_dim)
        self.n_planes = ring_dim // 2
        gen = torch.Generator().manual_seed(int(seed))
        # Random initial frequencies in [0.15, pi - 0.15] (uncalibrated before training!)
        init_angles = 0.15 + (math.pi - 0.30) * torch.rand(self.n_planes, generator=gen, dtype=torch.float64)
        self.angles = nn.Parameter(init_angles)
        # Random write direction
        init_w = torch.randn(self.ring_dim, generator=gen, dtype=torch.float64)
        init_w = init_w / init_w.norm().clamp_min(1e-8)
        self.write_dir = nn.Parameter(init_w)
        # Random orthogonal readout frame (learned purely by gradient descent, never analytically inverted)
        q_rand, _ = torch.linalg.qr(torch.randn(self.ring_dim, self.ring_dim, generator=gen, dtype=torch.float64))
        self.readout_frame = nn.Parameter(q_rand)
        self.feat_dim = 2 * self.ring_dim + self.ring_dim * self.ring_dim

    def basis_matrix(self, steps: int) -> torch.Tensor:
        """Exact ``[steps, ring_dim]`` lag basis ``[Q^{steps-1} b, ..., Q^0 b]``."""
        lags = torch.arange(steps - 1, -1, -1, dtype=torch.float64, device=self.angles.device)
        phases = lags[:, None] * self.angles[None, :]  # [T, K]
        c = torch.cos(phases)
        s = torch.sin(phases)
        b_pairs = self.write_dir.view(self.n_planes, 2)  # [K, 2]
        bx = b_pairs[:, 0][None, :]
        by = b_pairs[:, 1][None, :]
        rx = c * bx - s * by
        ry = s * bx + c * by
        return torch.stack([rx, ry], dim=-1).reshape(steps, self.ring_dim)

    def encode_channels(self, events: torch.Tensor) -> torch.Tensor:
        """Encode 2-channel signed history ``events [B, 2, T]`` -> ``[B, 2, ring_dim]``."""
        steps = events.shape[-1]
        basis = self.basis_matrix(steps)  # [T, D]
        return torch.einsum("bct,td->bcd", events.to(dtype=torch.float64), basis)

    def features(self, events: torch.Tensor) -> torch.Tensor:
        """Compute ``[B, 2*D + D^2]`` linear + cross-channel bilinear interaction features."""
        state = self.encode_channels(events)  # [B, 2, D]
        u = torch.einsum("bcd,df->bcf", state, self.readout_frame)
        lin = u.reshape(u.shape[0], -1)
        cross = (u[:, 0, :, None] * u[:, 1, None, :]).reshape(u.shape[0], -1)
        return torch.cat([lin, cross], dim=-1)


def _fit_group_sparse_readout(
    feats: torch.Tensor,
    y: torch.Tensor,
    *,
    n_lin: int,
    ridge_lin: float,
    ridge_bilin: float,
    l1_alpha: float = 0.0,
    l1_steps: int = 0,
) -> Tuple[torch.Tensor, float]:
    """Fit binary {-1, +1} readout weights with group-specific ridge + optional sparse ISTA refinement."""
    f64 = feats.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    n, d = f64.shape
    ones = torch.ones(n, 1, dtype=torch.float64, device=f64.device)
    x = torch.cat([f64, ones], dim=-1)

    lam = torch.empty(d + 1, dtype=torch.float64, device=f64.device)
    lam[:n_lin] = float(ridge_lin)
    lam[n_lin:d] = float(ridge_bilin)
    lam[d] = 1e-4

    w_full = _solve_group_ridge(x, y64.unsqueeze(-1), lam).squeeze(-1)
    w = w_full[:d].clone()
    b = float(w_full[d].item())

    if l1_alpha > 0.0 and l1_steps > 0:
        # Exact proximal ISTA refinement promoting sparse slot discovery when K is small (4..16)!
        sv_max = float(torch.linalg.matrix_norm(f64, ord=2)) if f64.numel() > 0 else 1.0
        lip = max((sv_max * sv_max) / float(max(n, 1)), 1.0)
        eta = 0.9 / lip
        l1_vec = torch.empty(d, dtype=torch.float64, device=f64.device)
        l1_vec[:n_lin] = float(l1_alpha) * 0.75
        l1_vec[n_lin:] = float(l1_alpha)
        for _ in range(int(l1_steps)):
            pred = f64 @ w + b
            err = (pred - y64) / float(max(n, 1))
            w_tmp = w - eta * (f64.T @ err)
            b = b - 0.25 * eta * float(err.sum().item())
            w = w_tmp.sign() * (w_tmp.abs() - eta * l1_vec).clamp_min(0.0)
    return w, b


def _generate_mujoco_sixwrite_events(
    seed: int,
    n_quartets: int,
    *,
    targets: Tuple[Tuple[int, int], Tuple[int, int]] = ((0, 0), (1, 1)),
    rule: str = "xor",
    shift_cfg: Optional[ShiftedTwoRoomConfig] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[TwoRoomEpisode]]:
    """Generate real MuJoCo TwoRoom 2-channel x 6-write histories with verified doorway physics."""
    scfg = shift_cfg or PRESET_SHIFTS["source_base"]
    env = ShiftedMuJoCoTwoRoomEnv(scfg)
    exp_cache = {+1: env.rollout_expert(+1), -1: env.rollout_expert(-1)}
    rng = np.random.default_rng(int(seed))
    cells = ((-1, -1), (-1, 1), (1, -1), (1, 1))

    events_list: List[np.ndarray] = []
    y_list: List[float] = []
    episodes: List[TwoRoomEpisode] = []
    goal_vec = env.goal_obs()
    prev_a = np.zeros(2, dtype=np.float32)

    (a0, i0), (a1, i1) = targets
    for _ in range(n_quartets):
        base = rng.choice([-1.0, 1.0], size=(2, 6)).astype(np.float64)
        for s0, s1 in cells:
            ev = base.copy()
            ev[a0, i0] = float(s0)
            ev[a1, i1] = float(s1)
            if rule == "follow":
                open_d = int(s0)
            elif rule == "reverse":
                open_d = int(-s0)
            elif rule == "xor":
                open_d = int(s0 * s1)
            else:
                raise ValueError(f"Unknown rule: {rule}")
            events_list.append(ev)
            y_list.append(float(open_d))

            # Construct corresponding real MuJoCo episode (6 cue frames + silent delay + decision)
            env.reset(open_door=open_d)
            frames = [env.get_obs(cue_rel=float(ev[0, t]), cue_irr=float(ev[1, t]), phase_cue=1.0) for t in range(6)]
            masks = [1.0] * 6
            for _d in range(4):
                frames.append(env.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0))
                masks.append(0.0)
            frames.append(env.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0))
            masks.append(0.0)
            traj = exp_cache[open_d]
            episodes.append(
                TwoRoomEpisode(
                    obs_seq=np.stack(frames, axis=0),
                    write_mask=np.asarray(masks, dtype=np.float32),
                    goal_obs=goal_vec.copy(),
                    prev_action=prev_a.copy(),
                    open_door=open_d,
                    relevant_cue=int(s0),
                    irrelevant_cue=int(s1),
                    cue_sequence=(int(s0), int(s1)),
                    task_id=3 if rule == "xor" else (2 if rule == "reverse" else 0),
                    first_action_target=traj["actions"][0].copy(),
                    next_obs_target=traj["obs"][1].copy(),
                    nav_obs=traj["obs"].copy(),
                    nav_actions=traj["actions"].copy(),
                )
            )
    return (
        torch.from_numpy(np.stack(events_list, axis=0)),
        torch.tensor(y_list, dtype=torch.float64),
        episodes,
    )


def _generate_go_events(
    seed: int,
    n_quartets: int,
    *,
    sealed: bool,
    targets: Tuple[Tuple[int, int], Tuple[int, int]] = ((0, 1), (1, 4)),
    rule: str = "xor",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate real 56-ply legal 10x10 Go histories decoded into ``[4*n_quartets, 2, 6]`` events."""
    moves = go22_make_batch(int(seed), 4 * int(n_quartets), sealed=bool(sealed), targets=targets)
    view = go22_observe(moves, torch.zeros(len(moves), dtype=torch.long))
    events = view.signs.double()  # [N, 2, 6]
    (a0, i0), (a1, i1) = targets
    s0 = events[:, a0, i0]
    s1 = events[:, a1, i1]
    if rule == "follow":
        y = s0
    elif rule == "reverse":
        y = -s0
    elif rule == "xor":
        y = s0 * s1
    else:
        raise ValueError(f"Unknown rule: {rule}")
    return events, y


def _pretrain_cross_domain_ring(
    source_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    cfg: TransferConfig,
    *,
    seed: int,
) -> CrossDomainRingModel:
    """Pretrain random-init orthogonal ring purely via supervised multi-task sparse gradient descent."""
    ring = CrossDomainRingModel(ring_dim=cfg.cross_ring_dim, seed=seed)
    n_tasks = len(source_batches)
    n_steps = max(1, int(cfg.cross_source_steps))
    heads = nn.ModuleList([nn.Linear(ring.feat_dim, 1, dtype=torch.float64) for _ in range(n_tasks)])
    opt = torch.optim.Adam(list(ring.parameters()) + list(heads.parameters()), lr=float(cfg.cross_source_lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_steps, eta_min=float(cfg.cross_source_lr) * 0.05
    )
    eye = torch.eye(ring.ring_dim, dtype=torch.float64)
    l1_w = float(cfg.cross_source_l1)
    orth_w = float(cfg.cross_source_orth_weight)

    for _ in range(n_steps):
        opt.zero_grad()
        loss_sup = torch.tensor(0.0, dtype=torch.float64)
        for t_idx, (ev, y) in enumerate(source_batches):
            feats = ring.features(ev)
            logits = heads[t_idx](feats).squeeze(-1)
            loss_sup = loss_sup + F.softplus(-y * logits).mean() + l1_w * heads[t_idx].weight.abs().mean()
        rf_gram = ring.readout_frame.T @ ring.readout_frame
        loss = loss_sup / float(max(n_tasks, 1)) + orth_w * F.mse_loss(rf_gram, eye)
        loss.backward()
        opt.step()
        sched.step()

    return ring


def _fit_shared_cross_readout(
    ring: CrossDomainRingModel,
    ev_sup: torch.Tensor,
    y_sup: torch.Tensor,
    cfg: TransferConfig,
) -> Tuple[torch.Tensor, float]:
    """Identical readout solver shared by transfer, scratch, and untrained controls (strictly fair)."""
    with torch.no_grad():
        feats_sup = ring.features(ev_sup)
        return _fit_group_sparse_readout(
            feats_sup,
            y_sup,
            n_lin=2 * ring.ring_dim,
            ridge_lin=cfg.cross_prior_ridge_lin,
            ridge_bilin=cfg.cross_prior_ridge_bilin,
            l1_alpha=cfg.cross_prior_l1_alpha,
            l1_steps=int(cfg.cross_prior_l1_steps),
        )


def _train_scratch_ring_on_kshots(
    ev_sup: torch.Tensor,
    y_sup: torch.Tensor,
    cfg: TransferConfig,
    *,
    seed: int,
) -> Tuple[CrossDomainRingModel, torch.Tensor, float]:
    """Fair from-scratch baseline: same ``CrossDomainRingModel`` + same readout solver on K target shots."""
    ring = CrossDomainRingModel(ring_dim=cfg.cross_ring_dim, seed=seed + 777)
    n_steps = max(1, int(cfg.cross_scratch_steps))
    head = nn.Linear(ring.feat_dim, 1, dtype=torch.float64)
    opt = torch.optim.AdamW(list(ring.parameters()) + list(head.parameters()), lr=0.04, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.002)
    eye = torch.eye(ring.ring_dim, dtype=torch.float64)
    l1_w = float(cfg.cross_source_l1)
    orth_w = float(cfg.cross_source_orth_weight)
    for _ in range(n_steps):
        opt.zero_grad()
        logits = head(ring.features(ev_sup)).squeeze(-1)
        rf_gram = ring.readout_frame.T @ ring.readout_frame
        loss = F.softplus(-y_sup * logits).mean() + l1_w * head.weight.abs().mean() + orth_w * F.mse_loss(rf_gram, eye)
        loss.backward()
        opt.step()
        sched.step()
    w, b = _fit_shared_cross_readout(ring, ev_sup, y_sup, cfg)
    return ring, w, b


# ---------------------------------------------------------------------------
# Main Public Facade: MQRJEPATransferAdapter
# ---------------------------------------------------------------------------

class MQRJEPATransferAdapter:
    """Unified zero-shot & few-shot transfer adapter for MQR x JEPA world models.

    Supports:
    1. ``predict_delay_transfer(...)``: delay extrapolation ``L_train -> L_test`` with causal
       drift-compensated inverse propagation (``use_timestamp=True``) AND explicit
       no-timestamp ``SO(2)``-invariant spectral ablation (``use_timestamp=False``).
    2. ``adapt_physics_shift(...)``: frozen-backbone K-shot residual dynamics & geometry
       calibrator returning ``PhysicsShiftAdapter`` compatible with ``TwoRoom``, ``Reacher``,
       and ``PushCube`` closed-loop MuJoCo rollouts.
    3. ``evaluate_cross_domain_pair(...)``: bidirectional ``MuJoCo TwoRoom <-> 10x10 Go``
       structural transfer vs fair from-scratch training on strictly disjoint support/query sets.
    """

    def __init__(self, cfg: Optional[TransferConfig] = None) -> None:
        self.cfg = cfg or TransferConfig()

    # ----- 1) Phase-Aligned Delay-Extrapolation Transfer -----

    @torch.no_grad()
    def align_delay_memory_state(
        self,
        model: MQRJEPAWorldModel,
        obs_seq: torch.Tensor,
        write_mask: Optional[torch.Tensor],
        *,
        train_delay: int,
        test_delay: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Roll out memory on ``obs_seq`` and apply causal drift-compensated ``Q^{-Delta L}``.

        Strictly causal & zero-leakage: uses ONLY the public causal elapsed delay difference
        ``delta_steps = test_delay - train_delay`` and the decision-time neutral observation
        ``obs_seq[:, -1]`` (identical across quartet branches) to cancel constant idle-pose drift.
        """
        was_train = model.training
        model.eval()
        roll = model.rollout_memory(obs_seq, write_mask=write_mask)
        z_last = roll["z_last"]
        r_raw = roll["r_last"]

        mem = model.memory
        delta_steps = int(test_delay) - int(train_delay)
        if not isinstance(mem, OrthogonalRingMemory) or mem.input_conditioned or delta_steps == 0:
            if was_train:
                model.train()
            return z_last, r_raw, {"delta_steps": float(delta_steps), "applied_derotation": 0.0}

        # Exact orthogonal inverse propagation in float64:
        # forward_sequence computes h_T = sum_t delta_t @ (Q^{T-1-t})^T,
        # so undoing Q^{delta_steps} on row vector h_T is right-multiplying by Q^{delta_steps}!
        q_delta = orthogonal_ring_power(mem, delta_steps, dtype=torch.float64)
        r_work = r_raw.to(dtype=torch.float64)

        drift_norm = 0.0
        if self.cfg.delay_drift_compensation and write_mask is not None and test_delay > 0:
            # Per-episode strictly causal check of whether delay steps are actively written.
            t_len = obs_seq.shape[1]
            d_start = max(0, t_len - 1 - int(test_delay))
            d_end = max(d_start, t_len - 1)
            if d_end > d_start:
                ep_active = (write_mask[:, d_start:d_end].mean(dim=1) > 0.5).to(dtype=torch.float64).unsqueeze(-1)
            else:
                ep_active = torch.zeros(obs_seq.shape[0], 1, device=obs_seq.device, dtype=torch.float64)
            if bool((ep_active > 0.5).any()):
                # Causal neutral/idle observation = decision frame obs_seq[:, -1] (zero cue, bit-identical across quartet!)
                idle_z = z_last
                if model.cfg.action_leakage_ablation:
                    z_pad = torch.zeros(
                        idle_z.shape[0], model.cfg.action_dim, device=idle_z.device, dtype=idle_z.dtype
                    )
                    mu_write = mem.write_proj(torch.cat([idle_z, z_pad], dim=-1))
                else:
                    mu_write = mem.write_proj(idle_z)
                if mem.normalize_write_dir:
                    mu_write = F.normalize(mu_write, dim=-1)
                mu64 = mu_write.to(dtype=torch.float64)

                q_one = orthogonal_ring_power(mem, 1, dtype=torch.float64)
                s_test = _geometric_transition_sum(q_one, int(test_delay))
                s_train = _geometric_transition_sum(q_one, int(train_delay))
                b_test = ep_active * (mu64 @ s_test.T)
                b_train = ep_active * (mu64 @ s_train.T)
                drift_norm = float((b_test - b_train).norm(dim=-1).mean().item())
                r_aligned = (r_work - b_test) @ q_delta + b_train
            else:
                r_aligned = r_work @ q_delta
        else:
            r_aligned = r_work @ q_delta

        if was_train:
            model.train()
        return (
            z_last,
            r_aligned.to(dtype=r_raw.dtype),
            {"delta_steps": float(delta_steps), "applied_derotation": 1.0, "drift_norm": drift_norm},
        )

    @torch.no_grad()
    def predict_delay_transfer(
        self,
        model: MQRJEPAWorldModel,
        eval_eps: Sequence[Any],
        *,
        train_delay: int = 16,
        test_delay: int = 64,
        use_timestamp: bool = True,
        support_eps: Optional[Sequence[Any]] = None,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Predict first actions ``[B, action_dim]`` under unseen delay extrapolation ``train_delay -> test_delay``.

        - ``use_timestamp=True``: Causal drift-compensated inverse propagation ``Q^{-(test_delay-train_delay)}``.
          Supports zero-shot (``support_eps=None``) AND K-shot phase-aligned ridge calibration.
        - ``use_timestamp=False``: Strict no-timestamp ablation that NEVER reads ``train_delay``,
          ``test_delay``, or sequence length ``T``:
            * With ``support_eps``: fits regularized ridge readout on ``SO(2)``-invariant spectral
              plane-energy features ``spectral_ring_features(r_T)``.
            * Without ``support_eps``: uses attached ``model._spectral_notime_head`` if present,
              else falls back honestly to un-aligned raw ``model.act_direct``.
        """
        dev = next(model.parameters()).device
        was_train = model.training
        model.eval()
        ev_batch = collate_robotics_episodes(eval_eps, device=dev)
        _, z_goal_ev = model.encode(ev_batch["goal_obs"])
        diag: Dict[str, Any] = {
            "use_timestamp": bool(use_timestamp),
            "k_shots": 0 if support_eps is None else len(support_eps),
        }

        if use_timestamp:
            z_ev, r_ev, align_info = self.align_delay_memory_state(
                model,
                ev_batch["obs_seq"],
                ev_batch["write_mask"],
                train_delay=train_delay,
                test_delay=test_delay,
            )
            diag.update(align_info)
            a_base_ev = model.act_direct(z_ev, r_ev, z_goal_ev, ev_batch["prev_action"])

            if support_eps is None or len(support_eps) == 0:
                if was_train:
                    model.train()
                return (a_base_ev, diag) if return_diagnostics else a_base_ev

            # K-shot phase-aligned residual calibration on top of drift-compensated r_aligned
            sup_batch = collate_robotics_episodes(support_eps, device=dev)
            _, z_goal_sup = model.encode(sup_batch["goal_obs"])
            z_sup, r_sup, _ = self.align_delay_memory_state(
                model,
                sup_batch["obs_seq"],
                sup_batch["write_mask"],
                train_delay=train_delay,
                test_delay=test_delay,
            )
            a_base_sup = model.act_direct(z_sup, r_sup, z_goal_sup, sup_batch["prev_action"])

            # Residual in pre-tanh space anchored on base action + phase-aligned ring coordinates
            u_base_sup = _safe_atanh(a_base_sup) if model.cfg.action_space == "continuous" else a_base_sup
            u_base_ev = _safe_atanh(a_base_ev) if model.cfg.action_space == "continuous" else a_base_ev
            u_tgt_sup = (
                _safe_atanh(sup_batch["first_action"])
                if model.cfg.action_space == "continuous"
                else sup_batch["first_action"]
            )

            phi_sup_raw = torch.cat([u_base_sup, r_sup], dim=-1)
            phi_ev_raw = torch.cat([u_base_ev, r_ev], dim=-1)
            mean = phi_sup_raw.mean(dim=0, keepdim=True)
            std = phi_sup_raw.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-3)
            phi_sup = torch.cat([(phi_sup_raw - mean) / std, torch.ones(len(sup_batch["obs_seq"]), 1, device=dev)], dim=-1)
            phi_ev = torch.cat([(phi_ev_raw - mean) / std, torch.ones(len(ev_batch["obs_seq"]), 1, device=dev)], dim=-1)

            a_dim = u_base_sup.shape[-1]
            r_dim = r_sup.shape[-1]
            lam = torch.empty(a_dim + r_dim + 1, device=dev, dtype=torch.float64)
            lam[:a_dim] = 0.5 * self.cfg.delay_kshot_ridge
            lam[a_dim : a_dim + r_dim] = float(self.cfg.delay_kshot_ridge)
            lam[-1] = 0.5
            w_res = _solve_group_ridge(phi_sup, u_tgt_sup - u_base_sup, lam)
            delta_ev = (phi_ev.to(dtype=torch.float64) @ w_res).to(dtype=u_base_ev.dtype)
            out = torch.tanh(u_base_ev + delta_ev) if model.cfg.action_space == "continuous" else (u_base_ev + delta_ev)
            if was_train:
                model.train()
            return (out, diag) if return_diagnostics else out

        # --- Strict No-Timestamp Ablation (never reads train_delay, test_delay, or T!) ---
        roll_ev = model.rollout_memory(ev_batch["obs_seq"], write_mask=ev_batch["write_mask"])
        z_ev = roll_ev["z_last"]
        r_ev = roll_ev["r_last"]
        mem = model.memory if isinstance(model.memory, OrthogonalRingMemory) else None

        if support_eps is not None and len(support_eps) > 0:
            sup_batch = collate_robotics_episodes(support_eps, device=dev)
            roll_sup = model.rollout_memory(sup_batch["obs_seq"], write_mask=sup_batch["write_mask"])
            spec_sup = spectral_ring_features(roll_sup["r_last"], mem)
            spec_ev = spectral_ring_features(r_ev, mem)
            _, z_goal_sup = model.encode(sup_batch["goal_obs"])

            raw_sup = torch.cat([spec_sup, roll_sup["z_last"], z_goal_sup - roll_sup["z_last"], sup_batch["prev_action"]], dim=-1)
            raw_ev = torch.cat([spec_ev, z_ev, z_goal_ev - z_ev, ev_batch["prev_action"]], dim=-1)
            mean = raw_sup.mean(dim=0, keepdim=True)
            std = raw_sup.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-3)
            phi_sup = torch.cat([(raw_sup - mean) / std, torch.ones(len(sup_batch["obs_seq"]), 1, device=dev)], dim=-1)
            phi_ev = torch.cat([(raw_ev - mean) / std, torch.ones(len(ev_batch["obs_seq"]), 1, device=dev)], dim=-1)

            tgt_sup = (
                _safe_atanh(sup_batch["first_action"])
                if model.cfg.action_space == "continuous"
                else sup_batch["first_action"]
            )
            lam = torch.full((phi_sup.shape[-1],), float(self.cfg.delay_spectral_ridge), device=dev, dtype=torch.float64)
            lam[-1] = 1e-2
            w_spec = _solve_group_ridge(phi_sup, tgt_sup, lam)
            u_ev = (phi_ev.to(dtype=torch.float64) @ w_spec).to(dtype=z_ev.dtype)
            out = torch.tanh(u_ev) if model.cfg.action_space == "continuous" else u_ev
            diag["notime_mode"] = "spectral_kshot_ridge"
            if was_train:
                model.train()
            return (out, diag) if return_diagnostics else out

        # Zero-shot no-timestamp: use pre-attached spectral head (trained strictly on train_delay) if available,
        # otherwise evaluate un-aligned raw r_T honestly showing phase-rotation drift.
        if hasattr(model, "_spectral_notime_head") and model._spectral_notime_head is not None:
            head_state = model._spectral_notime_head
            spec_ev = spectral_ring_features(r_ev, mem)
            raw_ev = torch.cat([spec_ev, z_ev, z_goal_ev - z_ev, ev_batch["prev_action"]], dim=-1)
            phi_ev = torch.cat(
                [(raw_ev - head_state["mean"].to(dev)) / head_state["std"].to(dev), torch.ones(len(z_ev), 1, device=dev)],
                dim=-1,
            )
            u_ev = (phi_ev.to(dtype=torch.float64) @ head_state["w"].to(dev)).to(dtype=z_ev.dtype)
            out = torch.tanh(u_ev) if model.cfg.action_space == "continuous" else u_ev
            diag["notime_mode"] = "spectral_zeroshot_head"
        else:
            out = model.act_direct(z_ev, r_ev, z_goal_ev, ev_batch["prev_action"])
            diag["notime_mode"] = "raw_unaligned_baseline"

        if was_train:
            model.train()
        return (out, diag) if return_diagnostics else out

    @torch.no_grad()
    def fit_spectral_notime_head(
        self,
        model: MQRJEPAWorldModel,
        train_eps: Sequence[Any],
        *,
        ridge: float = 0.5,
    ) -> MQRJEPAWorldModel:
        """Fit a zero-timestamp ``SO(2)``-invariant spectral head strictly on ``train_eps`` (e.g. ``L=16``)."""
        dev = next(model.parameters()).device
        was_train = model.training
        model.eval()
        batch = collate_robotics_episodes(train_eps, device=dev)
        roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        _, z_goal = model.encode(batch["goal_obs"])
        mem = model.memory if isinstance(model.memory, OrthogonalRingMemory) else None
        spec = spectral_ring_features(roll["r_last"], mem)
        raw = torch.cat([spec, roll["z_last"], z_goal - roll["z_last"], batch["prev_action"]], dim=-1)
        mean = raw.mean(dim=0, keepdim=True)
        std = raw.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-3)
        phi = torch.cat([(raw - mean) / std, torch.ones(len(raw), 1, device=dev)], dim=-1)
        tgt = _safe_atanh(batch["first_action"]) if model.cfg.action_space == "continuous" else batch["first_action"]
        lam = torch.full((phi.shape[-1],), float(ridge), device=dev, dtype=torch.float64)
        lam[-1] = 1e-2
        w = _solve_group_ridge(phi, tgt, lam)
        model._spectral_notime_head = {"w": w.detach().clone(), "mean": mean.detach().clone(), "std": std.detach().clone()}
        if was_train:
            model.train()
        return model

    # ----- 2) Fast Residual Intent & Dynamics Calibrator -----

    def adapt_physics_shift(
        self,
        model: MQRJEPAWorldModel,
        support_eps: Sequence[Any],
        *,
        mode: Optional[str] = None,
        ridge_dyn: Optional[float] = None,
        ridge_latent: Optional[float] = None,
        ridge_pred: Optional[float] = None,
        use_pretanh: Optional[bool] = None,
    ) -> PhysicsShiftAdapter:
        """Adapt a frozen pretrained ``MQRJEPAWorldModel`` to shifted physics/geometry from ``K`` trajectories.

        Infers ``obs_dim``, ``action_dim``, ``latent_dim``, and ``state_dim`` strictly from
        ``model.cfg`` (compatible with ``TwoRoom``, ``Reacher``, and ``PushCube``).
        Never modifies ``model``'s weights in-place (``F_old = 0.0``).
        """
        dev = next(model.parameters()).device
        mode_eff = mode or self.cfg.physics_mode
        valid_modes = (
            "sym_jepa_gat",
            "conjugate_loeo_varmatch",
            "ridge_linear",
            "pretanh_penultimate_ridge",
            "nystrom_rbf_pretanh",
            "lora_finetune",
        )
        if mode_eff not in valid_modes:
            raise ValueError(f"Unknown physics_mode: {mode_eff}")

        r_dyn = self.cfg.ridge_dyn if ridge_dyn is None else float(ridge_dyn)
        r_lat = self.cfg.ridge_latent if ridge_latent is None else float(ridge_latent)
        r_prd = self.cfg.ridge_pred if ridge_pred is None else float(ridge_pred)
        pretanh = (
            mode_eff not in ("ridge_linear", "conjugate_loeo_varmatch", "sym_jepa_gat")
            if use_pretanh is None
            else bool(use_pretanh)
        )

        was_train = model.training
        model.eval()

        # Zero-shot pass-through if support_eps is empty
        if len(support_eps) == 0:
            dummy_dim = model.cfg.action_dim + model.cfg.obs_dim + model.cfg.action_dim
            if was_train:
                model.train()
            return PhysicsShiftAdapter(
                model=model,
                cfg=self.cfg,
                mode="ridge_linear",
                w_act=None,
                w_pred=None,
                feat_mean=torch.zeros(1, dummy_dim, device=dev),
                feat_std=torch.ones(1, dummy_dim, device=dev),
                rbf_centers=None,
                rbf_scale=self.cfg.rbf_gamma,
                use_pretanh=False,
                use_penultimate=False,
                use_r_in_penultimate=False,
                lora_head=None,
                diag={"n_support_eps": 0.0, "n_support_frames": 0.0, "adapter_params": 0.0},
            )

        if mode_eff == "sym_jepa_gat":
            return self._fit_sym_jepa_gat(model, support_eps, r_prd=r_prd, was_train=was_train)

        if mode_eff == "conjugate_loeo_varmatch":
            return self._fit_conjugate_loeo_varmatch(model, support_eps, r_prd=r_prd, was_train=was_train)

        with torch.no_grad():
            ep_batch = collate_robotics_episodes(support_eps, device=dev)
            roll = model.rollout_memory(ep_batch["obs_seq"], write_mask=ep_batch["write_mask"])
            r_ep = roll["r_last"]  # [K, state_dim]
            _, z_goal_ep = model.encode(ep_batch["goal_obs"])

            obs_f, prev_f, act_f, next_f, ep_idx = _extract_nav_transitions(support_eps, device=dev)
            r_f = r_ep[ep_idx]
            zg_f = z_goal_ep[ep_idx]
            _, z_f = model.encode(obs_f)
            _, z_next_f = model.encode(next_f)

            # Detect whether support episodes cover multiple distinct memory branches (e.g. K>=2 with both doors).
            branch_diversity = float(r_ep.std(dim=0, unbiased=False).mean().item()) if len(support_eps) >= 2 else 0.0
            has_multi_branch = (len(support_eps) >= 2) and (branch_diversity > 1e-3)

            use_pen = mode_eff in ("pretanh_penultimate_ridge", "nystrom_rbf_pretanh", "lora_finetune")
            a_base, u_base, h_feat = PhysicsShiftAdapter._base_raw_and_penultimate(
                model, z_f, r_f, zg_f, prev_f, zero_r_in_h=(not has_multi_branch)
            )
            m_goal_f = zg_f - z_f

            # Assemble raw features and standardization stats
            if mode_eff == "ridge_linear":
                raw_feat = torch.cat([a_base, obs_f, prev_f], dim=-1)
                n_dyn = raw_feat.shape[-1]
                n_lat = 0
            else:
                dyn_part = torch.cat([u_base, a_base, obs_f, prev_f], dim=-1)
                lat_part = torch.cat([z_f, m_goal_f, h_feat], dim=-1)
                raw_feat = torch.cat([dyn_part, lat_part], dim=-1)
                n_dyn = dyn_part.shape[-1]
                n_lat = lat_part.shape[-1]

            feat_mean = raw_feat.mean(dim=0, keepdim=True)
            feat_std = raw_feat.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-2)
            normed = (raw_feat - feat_mean) / feat_std

            rbf_centers: Optional[torch.Tensor] = None
            rbf_scale = float(self.cfg.rbf_gamma) / float(max(model.cfg.obs_dim + model.cfg.action_dim, 1))
            n_rbf = 0
            if mode_eff == "nystrom_rbf_pretanh":
                k_in = torch.cat([obs_f, a_base], dim=-1)
                max_c = min(int(self.cfg.rbf_max_centers), len(k_in))
                pick = torch.linspace(0, len(k_in) - 1, steps=max_c, device=dev).long().unique()
                rbf_centers = k_in[pick].clone()
                d2 = torch.cdist(k_in, rbf_centers, p=2.0).pow(2)
                rbf_mat = torch.exp(-rbf_scale * d2)
                n_rbf = rbf_mat.shape[-1]
                phi = torch.cat([normed, rbf_mat, torch.ones(len(obs_f), 1, device=dev)], dim=-1)
            else:
                phi = torch.cat([normed, torch.ones(len(obs_f), 1, device=dev)], dim=-1)

            if model.cfg.action_space == "continuous" and pretanh:
                tgt_res = _safe_atanh(act_f) - u_base
            else:
                tgt_res = act_f - a_base

            # Calibrate JEPA forward predictor residual: delta_z = z_{t+1} - P_phi(z_t, r_t, a_t)
            z_pred_base = model.predict_next(z_f, r_f, act_f)
            _, r_pred_f = model._wire_memory(r_f)
            h_pred_f = model.predictor[:-1](torch.cat([z_f, r_pred_f, act_f], dim=-1))
            phi_pred = torch.cat([z_f, act_f, h_pred_f, torch.ones(len(obs_f), 1, device=dev)], dim=-1)
            lam_pred = torch.full((phi_pred.shape[-1],), r_prd, device=dev, dtype=torch.float64)
            lam_pred[-1] = 1e-2
            w_pred = _solve_group_ridge(phi_pred, z_next_f - z_pred_base, lam_pred)
            pred_res_hat = (phi_pred.to(dtype=torch.float64) @ w_pred).to(dtype=z_f.dtype)
            pred_mse_after = float(F.mse_loss(z_pred_base + pred_res_hat, z_next_f).item())

        w_act: Optional[torch.Tensor] = None
        lora_head: Optional[_LowRankResidualHead] = None

        if mode_eff == "lora_finetune":
            torch.manual_seed(17 + len(support_eps))
            lora_head = _LowRankResidualHead(phi.shape[-1], model.cfg.action_dim, rank=self.cfg.lora_rank).to(dev)
            opt = torch.optim.AdamW(
                lora_head.parameters(), lr=self.cfg.lora_lr, weight_decay=self.cfg.lora_weight_decay
            )
            phi_det = phi.detach()
            u_base_det = u_base.detach()
            act_det = act_f.detach()
            lora_head.train()
            for _ in range(int(self.cfg.lora_steps)):
                opt.zero_grad()
                pred_a = torch.tanh(u_base_det + lora_head(phi_det)) if pretanh else (a_base.detach() + lora_head(phi_det)).clamp(-1.0, 1.0)
                loss = F.mse_loss(pred_a, act_det)
                loss.backward()
                opt.step()
            lora_head.eval()
            with torch.no_grad():
                pred_fit = torch.tanh(u_base_det + lora_head(phi_det)) if pretanh else (a_base.detach() + lora_head(phi_det)).clamp(-1.0, 1.0)
                act_mse = float(F.mse_loss(pred_fit, act_det).item())
                n_adapter_params = sum(p.numel() for p in lora_head.parameters()) + w_pred.numel()
        else:
            with torch.no_grad():
                lam = torch.empty(phi.shape[-1], device=dev, dtype=torch.float64)
                lam[:n_dyn] = r_dyn
                if n_lat > 0:
                    lat_scale = 1.0 if has_multi_branch else float(self.cfg.k1_latent_penalty_mult)
                    lam[n_dyn : n_dyn + n_lat] = r_lat * lat_scale
                if n_rbf > 0:
                    rbf_mult = 1.0 if has_multi_branch else 6.0
                    lam[n_dyn + n_lat : n_dyn + n_lat + n_rbf] = float(self.cfg.ridge_rbf) * rbf_mult
                lam[-1] = 0.1 * r_dyn
                w_act = _solve_group_ridge(phi, tgt_res, lam)
                delta_fit = (phi.to(dtype=torch.float64) @ w_act).to(dtype=act_f.dtype)
                pred_fit = torch.tanh(u_base + delta_fit) if pretanh else (a_base + delta_fit).clamp(-1.0, 1.0)
                act_mse = float(F.mse_loss(pred_fit, act_f).item())
                n_adapter_params = int(w_act.numel() + w_pred.numel())

        if was_train:
            model.train()

        return PhysicsShiftAdapter(
            model=model,
            cfg=self.cfg,
            mode=mode_eff,
            w_act=w_act,
            w_pred=w_pred,
            feat_mean=feat_mean,
            feat_std=feat_std,
            rbf_centers=rbf_centers,
            rbf_scale=rbf_scale,
            use_pretanh=pretanh,
            use_penultimate=use_pen,
            use_r_in_penultimate=has_multi_branch,
            lora_head=lora_head,
            diag={
                "n_support_eps": float(len(support_eps)),
                "n_support_frames": float(len(obs_f)),
                "branch_diversity": branch_diversity,
                "multi_branch": float(has_multi_branch),
                "support_action_mse": act_mse,
                "support_pred_mse": pred_mse_after,
                "adapter_params": float(n_adapter_params),
            },
        )

    def _fit_sym_jepa_gat(
        self,
        model: MQRJEPAWorldModel,
        support_eps: Sequence[Any],
        *,
        r_prd: float,
        was_train: bool,
    ) -> PhysicsShiftAdapter:
        """Fit Symmetry-Structured JEPA Forward-Model Action Conjugation + Hierarchical Residual.

        Stage 1 solves ``P_phi(z_t, r_t, a_tgt @ M + d) == z_{t+1}`` jointly with conjugate
        INTACT policy consistency across a symmetry group hierarchy:
        - ``s0_id`` (0 params): identity gauge
        - ``s1_iso`` (1 param): signed isotropic scaling ``m * I`` (polarity inversion & uniform drag)
        - ``s2_diag`` (4 params): diagonal gain + bias ``diag(m), d`` (zero rotation noise)
        - ``s3_gat_dyn`` (6 params): dynamics-anchored full affine conjugation ``(M, d)``
        - ``s3_joint`` (6 params): balanced dynamics + conjugate policy ``(M, d)``

        Stage 2/3 adds optional unstandardized ``obs`` or ``penultimate`` ridge residuals for
        workspace/geometry shifts, selected strictly by leave-one-episode-out cross-validation
        (LOEO-CV) combining held-out JEPA forward-dynamics error and non-teacher-forced action error.
        """
        dev = next(model.parameters()).device
        a_dim = model.cfg.action_dim
        n_ep = len(support_eps)
        eye32 = torch.eye(a_dim, device=dev, dtype=torch.float32)
        eye64 = torch.eye(a_dim, device=dev, dtype=torch.float64)

        with torch.no_grad():
            ep_batch = collate_robotics_episodes(support_eps, device=dev)
            roll = model.rollout_memory(ep_batch["obs_seq"], write_mask=ep_batch["write_mask"])
            r_ep = roll["r_last"]
            _, z_goal_ep = model.encode(ep_batch["goal_obs"])

            obs_f, prev_f, act_f, next_f, ep_idx = _extract_nav_transitions(support_eps, device=dev)
            r_f = r_ep[ep_idx]
            zg_f = z_goal_ep[ep_idx]
            _, z_f = model.encode(obs_f)
            _, z_nf = model.encode(next_f)

            branch_diversity = float(r_ep.std(dim=0, unbiased=False).mean().item()) if n_ep >= 2 else 0.0
            has_multi_branch = (n_ep >= 2) and (branch_diversity > 1e-3)
            zero_pa = torch.zeros_like(prev_f)
            is_step0 = prev_f.abs().sum(dim=-1, keepdim=True) < 1e-8
            a_z, _, h_z = PhysicsShiftAdapter._base_raw_and_penultimate(
                model, z_f, r_f, zg_f, zero_pa, zero_r_in_h=(not has_multi_branch)
            )
            ones32 = torch.ones(len(obs_f), 1, device=dev, dtype=obs_f.dtype)
            y64 = act_f.to(dtype=torch.float64)
            z_var = (z_nf - z_f).pow(2).mean().clamp_min(1e-4)
            a_var = act_f.pow(2).mean().clamp_min(1e-3)

            # Calibrate JEPA forward predictor residual (unstandardized ridge)
            z_pred_base = model.predict_next(z_f, r_f, act_f)
            _, r_pred_f = model._wire_memory(r_f)
            h_pred_f = model.predictor[:-1](torch.cat([z_f, r_pred_f, act_f], dim=-1))
            phi_pred = torch.cat([z_f, act_f, h_pred_f, ones32], dim=-1)
            lam_pred = torch.full((phi_pred.shape[-1],), float(r_prd), device=dev, dtype=torch.float64)
            lam_pred[-1] = 1e-2
            w_pred = _solve_group_ridge(phi_pred, z_nf - z_pred_base, lam_pred)
            pred_res_hat = (phi_pred.to(dtype=torch.float64) @ w_pred).to(dtype=z_f.dtype)
            pred_mse_after = float(F.mse_loss(z_pred_base + pred_res_hat, z_nf).item())

            # Quick zero-grad polarity check to skip redundant sign restarts when clearly positive
            l_pos = float(F.mse_loss(model.predict_next(z_f, r_f, act_f), z_nf).item())
            l_neg = float(F.mse_loss(model.predict_next(z_f, r_f, -act_f), z_nf).item())
            cos_az = float(F.cosine_similarity(a_z, act_f, dim=-1).mean().item())
            signs_to_try = (1.0, -1.0) if (l_neg < l_pos * 1.35 or cos_az < 0.35) else (1.0,)

        n_steps = max(25, int(self.cfg.gat_steps))
        gat_lr = float(self.cfg.gat_lr)

        def _fit_group(tr_mask: torch.Tensor, gname: str) -> Tuple[torch.Tensor, torch.Tensor]:
            z_t = z_f[tr_mask]
            zn_t = z_nf[tr_mask]
            r_t = r_f[tr_mask]
            zg_t = zg_f[tr_mask]
            pa_t = prev_f[tr_mask]
            y_t = act_f[tr_mask]
            s0_t = is_step0[tr_mask]
            tgt_s = y_t.std(0, unbiased=False)
            tgt_n = y_t.norm(dim=-1).mean()

            if gname == "s0_id":
                return eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64)

            if gname == "s1_iso":
                best_l, best_m = float("inf"), 1.0
                for sgn in signs_to_try:
                    m_s = nn.Parameter(torch.tensor(sgn, device=dev, dtype=torch.float32))
                    opt = torch.optim.Adam([m_s], lr=gat_lr)
                    with torch.enable_grad():
                        for _ in range(n_steps):
                            opt.zero_grad()
                            ms = m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)
                            ae = (y_t * ms).clamp(-1.8, 1.8)
                            l_d = F.mse_loss(model.predict_next(z_t, r_t, ae), zn_t) / z_var
                            pa_s = torch.where(s0_t, torch.zeros_like(pa_t), (pa_t * ms).clamp(-1.0, 1.0))
                            raw = model.act_direct(z_t, r_t, zg_t, pa_s) / ms
                            pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                            l_i = (
                                F.mse_loss(pred, y_t) / a_var
                                + 0.35 * F.mse_loss(pred.norm(dim=-1).mean(), tgt_n) / a_var
                            )
                            loss = 0.40 * l_d + l_i
                            loss.backward()
                            opt.step()
                    lv = float(loss.detach().item())
                    if lv < best_l:
                        ms_det = float((m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)).detach().item())
                        best_l, best_m = lv, ms_det
                return float(best_m) * eye64, torch.zeros(a_dim, device=dev, dtype=torch.float64)

            if gname == "s2_diag":
                best_l = float("inf")
                best_md = (eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64))
                for sgn in signs_to_try:
                    mv = nn.Parameter(torch.full((a_dim,), sgn, device=dev, dtype=torch.float32))
                    dv = nn.Parameter(torch.zeros(a_dim, device=dev, dtype=torch.float32))
                    opt = torch.optim.Adam([mv, dv], lr=gat_lr * 0.9)
                    with torch.enable_grad():
                        for _ in range(n_steps):
                            opt.zero_grad()
                            ms = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25))
                            ae = (y_t * ms.unsqueeze(0) + dv.unsqueeze(0)).clamp(-1.8, 1.8)
                            l_d = F.mse_loss(model.predict_next(z_t, r_t, ae), zn_t) / z_var
                            pa_s = torch.where(
                                s0_t,
                                torch.zeros_like(pa_t),
                                (pa_t * ms.unsqueeze(0) + dv.unsqueeze(0)).clamp(-1.0, 1.0),
                            )
                            raw = (model.act_direct(z_t, r_t, zg_t, pa_s) - dv.unsqueeze(0)) / ms.unsqueeze(0)
                            pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                            l_i = (
                                F.mse_loss(pred, y_t) / a_var
                                + 0.25 * F.mse_loss(pred.std(0, unbiased=False), tgt_s) / a_var
                            )
                            loss = 0.45 * l_d + l_i + 2e-4 * (mv.pow(2).mean() + dv.pow(2).mean())
                            loss.backward()
                            opt.step()
                    lv = float(loss.detach().item())
                    if lv < best_l:
                        ms_det = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25)).detach().double()
                        best_l = lv
                        best_md = (torch.diag(ms_det), dv.detach().double().clone())
                return best_md

            w_im = 0.05 if gname == "s3_gat_dyn" else 0.55
            best_l = float("inf")
            best_md = (eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64))
            for sgn in signs_to_try:
                mc = nn.Parameter(sgn * eye32.clone())
                dc = nn.Parameter(torch.zeros(a_dim, device=dev, dtype=torch.float32))
                opt = torch.optim.Adam([mc, dc], lr=gat_lr * 0.9)
                with torch.enable_grad():
                    for _ in range(n_steps + 15):
                        opt.zero_grad()
                        ae = (y_t @ mc + dc).clamp(-1.8, 1.8)
                        l_d = F.mse_loss(model.predict_next(z_t, r_t, ae), zn_t) / z_var
                        pa_s = torch.where(s0_t, torch.zeros_like(pa_t), (pa_t @ mc + dc).clamp(-1.0, 1.0))
                        m_inv = mc.T @ torch.linalg.inv(mc @ mc.T + 0.03 * eye32)
                        raw = (model.act_direct(z_t, r_t, zg_t, pa_s) - dc.unsqueeze(0)) @ m_inv
                        pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                        l_i = (
                            F.mse_loss(pred, y_t) / a_var
                            + 0.20 * F.mse_loss(pred.std(0, unbiased=False), tgt_s) / a_var
                        )
                        loss = l_d + w_im * l_i + 2e-4 * (mc.pow(2).mean() + dc.pow(2).mean())
                        loss.backward()
                        opt.step()
                lv = float(loss.detach().item())
                if lv < best_l:
                    best_l = lv
                    best_md = (mc.detach().double().clone(), dc.detach().double().clone())
            return best_md

        def _inv_m(m64: torch.Tensor) -> torch.Tensor:
            return m64.T @ torch.linalg.inv(m64 @ m64.T + 0.03 * eye64)

        w_dyn_cv = float(self.cfg.gat_dyn_cv_weight)
        w_im_cv = float(self.cfg.gat_im_cv_weight)

        def _score_va(
            m64: torch.Tensor,
            d64: torch.Tensor,
            va_mask: torch.Tensor,
            pred_override: Optional[torch.Tensor] = None,
        ) -> float:
            with torch.no_grad():
                ae = (y64[va_mask] @ m64 + d64.unsqueeze(0)).clamp(-1.8, 1.8).to(dtype=act_f.dtype)
                l_dyn = float(F.mse_loss(model.predict_next(z_f[va_mask], r_f[va_mask], ae), z_nf[va_mask]).item()) / float(z_var)
                if pred_override is None:
                    m_inv = _inv_m(m64)
                    pred = ((a_z[va_mask].double() - d64.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
                else:
                    pred = pred_override
                l_im = float(((pred - y64[va_mask]) ** 2).mean().item()) / float(a_var)
                l_nm = float((pred.norm(dim=-1).mean() - y64[va_mask].norm(dim=-1).mean()).pow(2).item()) / float(a_var)
                return w_dyn_cv * l_dyn + w_im_cv * (l_im + 0.25 * l_nm)

        if n_ep >= 2:
            s1_groups = (
                ("s0_id", 1.00),
                ("s1_iso", 1.005),
                ("s2_diag", 1.022),
                ("s3_gat_dyn", 1.020),
                ("s3_joint", 1.028),
            )
            folds: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = []
            for h in range(n_ep):
                tr = ep_idx != h
                va = ep_idx == h
                gmap = {gname: _fit_group(tr, gname) for gname, _ in s1_groups}
                folds.append((tr, va, gmap))

            best_cand = ("s1_iso", "none", 1e9, True)
            best_sc = float("inf")
            best_s1_name = "s1_iso"
            best_s1_sc = float("inf")
            for gname, occam in s1_groups:
                errs = [_score_va(gmap[gname][0], gmap[gname][1], va) for _, va, gmap in folds]
                sc = float(np.mean(errs)) * occam
                if sc < best_s1_sc:
                    best_s1_sc = sc
                    best_s1_name = gname
                if sc < best_sc:
                    best_sc = sc
                    best_cand = (gname, "none", 1e9, True)

            # Stage 2/3 unstandardized residuals on top of best Stage-1 gauge & identity gauge (for geometry shifts!)
            res_bases = list(dict.fromkeys([best_s1_name, "s0_id"]))
            res_specs = (
                ("obs", 1.6, 1.055),
                ("penultimate", 0.8, 1.06),
                ("penultimate", 6.0, 1.055),
            )
            with torch.no_grad():
                for bname in res_bases:
                    for rkind, rval, occam in res_specs:
                        errs = []
                        for tr, va, gmap in folds:
                            mf, df = gmap[bname]
                            m_inv = _inv_m(mf)
                            a1_tr = ((a_z[tr].double() - df.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
                            a1_va = ((a_z[va].double() - df.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
                            if rkind == "obs":
                                p_tr = torch.cat([a_z[tr], obs_f[tr], ones32[tr]], dim=-1).double()
                                p_va = torch.cat([a_z[va], obs_f[va], ones32[va]], dim=-1).double()
                            else:
                                p_tr = torch.cat([a_z[tr], obs_f[tr], z_f[tr], zg_f[tr] - z_f[tr], h_z[tr], ones32[tr]], dim=-1).double()
                                p_va = torch.cat([a_z[va], obs_f[va], z_f[va], zg_f[va] - z_f[va], h_z[va], ones32[va]], dim=-1).double()
                            lam = torch.full((p_tr.shape[-1],), float(rval), device=dev, dtype=torch.float64)
                            lam[:a_dim] = min(float(rval), 0.4)
                            lam[-1] = min(float(rval) * 0.1, 0.08)
                            w_r = _solve_group_ridge(p_tr, y64[tr] - a1_tr, lam)
                            pred_va = (a1_va + p_va @ w_r).clamp(-1.0, 1.0)
                            errs.append(_score_va(mf, df, va, pred_override=pred_va))
                        sc = float(np.mean(errs)) * occam
                        if sc < best_sc:
                            best_sc = sc
                            best_cand = (bname, rkind, rval, False)
        else:
            # Ultra-low-shot K=1: full JEPA-GAT balanced dynamics + policy (zero branch/goal overfitting!)
            best_cand = ("s3_joint", "none", 1e9, True)

        gname_fin, rkind_fin, rval_fin, use_pb_fin = best_cand
        all_mask = torch.ones(len(obs_f), dtype=torch.bool, device=dev)
        m_fin, d_fin = _fit_group(all_mask, gname_fin)
        m_inv_fin = _inv_m(m_fin)

        with torch.no_grad():
            if use_pb_fin:
                pa_all = torch.where(
                    is_step0,
                    torch.zeros_like(prev_f),
                    (prev_f.to(dtype=torch.float64) @ m_fin + d_fin.unsqueeze(0)).clamp(-1.0, 1.0).to(dtype=prev_f.dtype),
                )
                ab_all, _, h_all = PhysicsShiftAdapter._base_raw_and_penultimate(
                    model, z_f, r_f, zg_f, pa_all, zero_r_in_h=(not has_multi_branch)
                )
            else:
                ab_all, h_all = a_z, h_z
            a1_all = ((ab_all.double() - d_fin.unsqueeze(0)) @ m_inv_fin).clamp(-1.0, 1.0)
            if rkind_fin == "none":
                w_res_fin = None
                pred_fit = a1_all
            else:
                if rkind_fin == "obs":
                    p_all = torch.cat([ab_all, obs_f, ones32], dim=-1).double()
                else:
                    p_all = torch.cat([ab_all, obs_f, z_f, zg_f - z_f, h_all, ones32], dim=-1).double()
                lam = torch.full((p_all.shape[-1],), float(rval_fin), device=dev, dtype=torch.float64)
                lam[:a_dim] = min(float(rval_fin), 0.4)
                lam[-1] = min(float(rval_fin) * 0.1, 0.08)
                w_res_fin = _solve_group_ridge(p_all, y64 - a1_all, lam)
                pred_fit = (a1_all + p_all @ w_res_fin).clamp(-1.0, 1.0)
            act_mse = float(((pred_fit - y64) ** 2).mean().item())
            n_params = int(m_fin.numel() + d_fin.numel() + (0 if w_res_fin is None else w_res_fin.numel()) + w_pred.numel())

        if was_train:
            model.train()

        dummy_dim = model.cfg.action_dim + model.cfg.obs_dim + model.cfg.action_dim
        tier_map = {"s0_id": 0.0, "s1_iso": 1.0, "s2_diag": 2.0, "s3_gat_dyn": 3.0, "s3_joint": 3.5}
        return PhysicsShiftAdapter(
            model=model,
            cfg=self.cfg,
            mode="sym_jepa_gat",
            w_act=w_res_fin,
            w_pred=w_pred,
            feat_mean=torch.zeros(1, dummy_dim, device=dev),
            feat_std=torch.ones(1, dummy_dim, device=dev),
            rbf_centers=None,
            rbf_scale=self.cfg.rbf_gamma,
            use_pretanh=False,
            use_penultimate=(rkind_fin == "penultimate"),
            use_r_in_penultimate=has_multi_branch,
            lora_head=None,
            conj_use_pb=use_pb_fin,
            conj_res_kind=rkind_fin,
            gat_m=m_fin,
            gat_d=d_fin,
            gat_m_inv=m_inv_fin,
            use_stall_escape=(rkind_fin == "none"),
            diag={
                "n_support_eps": float(n_ep),
                "n_support_frames": float(len(obs_f)),
                "branch_diversity": branch_diversity,
                "multi_branch": float(has_multi_branch),
                "support_action_mse": act_mse,
                "support_pred_mse": pred_mse_after,
                "adapter_params": float(n_params),
                "selected_tier_code": float(tier_map.get(gname_fin, 3.0) + (0.0 if rkind_fin == "none" else 10.0)),
            },
        )

    def _fit_conjugate_loeo_varmatch(
        self,
        model: MQRJEPAWorldModel,
        support_eps: Sequence[Any],
        *,
        r_prd: float,
        was_train: bool,
    ) -> PhysicsShiftAdapter:
        """Fit hierarchical 3-tier variance-matched conjugate actuator + unstandardized LOEO-CV residual."""
        dev = next(model.parameters()).device
        a_dim = model.cfg.action_dim
        n_ep = len(support_eps)

        with torch.no_grad():
            ep_batch = collate_robotics_episodes(support_eps, device=dev)
            roll = model.rollout_memory(ep_batch["obs_seq"], write_mask=ep_batch["write_mask"])
            r_ep = roll["r_last"]
            _, z_goal_ep = model.encode(ep_batch["goal_obs"])

            obs_f, prev_f, act_f, next_f, ep_idx = _extract_nav_transitions(support_eps, device=dev)
            r_f = r_ep[ep_idx]
            zg_f = z_goal_ep[ep_idx]
            _, z_f = model.encode(obs_f)
            _, z_next_f = model.encode(next_f)

            branch_diversity = float(r_ep.std(dim=0, unbiased=False).mean().item()) if n_ep >= 2 else 0.0
            has_multi_branch = (n_ep >= 2) and (branch_diversity > 1e-3)
            zero_pa = torch.zeros_like(prev_f)
            is_step0 = prev_f.abs().sum(dim=-1, keepdim=True) < 1e-8

            a_z, _, h_z = PhysicsShiftAdapter._base_raw_and_penultimate(
                model, z_f, r_f, zg_f, zero_pa, zero_r_in_h=(not has_multi_branch)
            )
            ones = torch.ones(len(obs_f), 1, device=dev, dtype=torch.float64)
            y64 = act_f.to(dtype=torch.float64)

            # Calibrate JEPA forward predictor residual (unstandardized ridge)
            z_pred_base = model.predict_next(z_f, r_f, act_f)
            _, r_pred_f = model._wire_memory(r_f)
            h_pred_f = model.predictor[:-1](torch.cat([z_f, r_pred_f, act_f], dim=-1))
            phi_pred = torch.cat([z_f, act_f, h_pred_f, torch.ones(len(obs_f), 1, device=dev)], dim=-1)
            lam_pred = torch.full((phi_pred.shape[-1],), float(r_prd), device=dev, dtype=torch.float64)
            lam_pred[-1] = 1e-2
            w_pred = _solve_group_ridge(phi_pred, z_next_f - z_pred_base, lam_pred)
            pred_res_hat = (phi_pred.to(dtype=torch.float64) @ w_pred).to(dtype=z_f.dtype)
            pred_mse_after = float(F.mse_loss(z_pred_base + pred_res_hat, z_next_f).item())

            def _pull_prev(w_mat: torch.Tensor, b_vec: torch.Tensor, pa_tgt: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
                w_inv = w_mat.T @ torch.linalg.inv(w_mat @ w_mat.T + 0.08 * torch.eye(a_dim, device=dev, dtype=torch.float64))
                pa_s = ((pa_tgt.to(dtype=torch.float64) - b_vec.unsqueeze(0)) @ w_inv).clamp(-1.0, 1.0).to(dtype=pa_tgt.dtype)
                return torch.where(s0, torch.zeros_like(pa_s), pa_s)

            def _fit_stage1(tr_mask: torch.Tensor, beta_var: float, procrustes_init: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
                ab_t = a_z[tr_mask]
                y_t = act_f[tr_mask]
                if procrustes_init:
                    mb = ab_t.mean(0, keepdim=True)
                    mt = y_t.mean(0, keepdim=True)
                    cb = ab_t - mb
                    ct = y_t - mt
                    u_s, _, vh_s = torch.linalg.svd(cb.T @ ct)
                    q_p = u_s @ vh_s
                    g_p = (ct.std(0, unbiased=False) / (cb @ q_p).std(0, unbiased=False).clamp_min(0.08)).clamp(0.3, 3.5)
                    w0 = q_p * g_p.unsqueeze(0)
                    b0 = (mt - mb @ w0).squeeze(0)
                else:
                    x1 = torch.cat([ab_t.double(), ones[tr_mask]], dim=-1)
                    lam0 = torch.tensor([0.10] * a_dim + [0.02], dtype=torch.float64, device=dev)
                    wb0 = _solve_group_ridge(x1, y64[tr_mask], lam0)
                    w0 = wb0[:a_dim].float()
                    b0 = wb0[a_dim].float()

                w_a = nn.Parameter(w0.clone())
                b_a = nn.Parameter(b0.clone())
                opt = torch.optim.Adam([w_a, b_a], lr=float(self.cfg.conj_lr))
                tgt_std = y_t.std(0, unbiased=False)
                tgt_norm = y_t.norm(dim=-1).mean()
                with torch.enable_grad():
                    for _ in range(int(self.cfg.conj_steps)):
                        opt.zero_grad()
                        raw = ab_t @ w_a + b_a
                        pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                        loss = F.mse_loss(pred, y_t) + 2e-4 * (w_a.pow(2).mean() + b_a.pow(2).mean())
                        if beta_var > 0.0:
                            loss = loss + float(beta_var) * (
                                F.mse_loss(pred.std(0, unbiased=False), tgt_std)
                                + F.mse_loss(pred.norm(dim=-1).mean(), tgt_norm)
                            )
                        loss.backward()
                        opt.step()
                return w_a.detach().to(dtype=torch.float64), b_a.detach().to(dtype=torch.float64)

            def _cv_loss(pred64: torch.Tensor, tgt64: torch.Tensor) -> float:
                mse = float(((pred64 - tgt64) ** 2).mean().item())
                # Small variance/norm alignment term prevents CV from picking static-friction-failing attenuated maps.
                std_pen = float(((pred64.std(0, unbiased=False) - tgt64.std(0, unbiased=False)) ** 2).mean().item())
                norm_pen = float((pred64.norm(dim=-1).mean() - tgt64.norm(dim=-1).mean()).pow(2).item())
                return mse + 0.20 * (std_pen + norm_pen)

            beta_hi = float(self.cfg.conj_varmatch_beta)
            if n_ep >= 2:
                # Precompute fold-wise Stage-1 actuator fits for beta=0.0 and beta=beta_hi once.
                folds: List[Tuple[torch.Tensor, torch.Tensor, Dict[float, Tuple[torch.Tensor, torch.Tensor]]]] = []
                for h in range(n_ep):
                    tr = ep_idx != h
                    va = ep_idx == h
                    s1_map = {
                        0.0: _fit_stage1(tr, beta_var=0.0, procrustes_init=False),
                        beta_hi: _fit_stage1(tr, beta_var=beta_hi, procrustes_init=True),
                    }
                    folds.append((tr, va, s1_map))

                # Candidate grid: (tier, beta_var, use_pb, res_kind, ridge_val, occam)
                cands = [
                    ("t0_zs", 0.0, False, "none", 1e9, 1.00),
                    ("t1_act", 0.0, False, "none", 1e9, 1.00),
                    ("t1_act_vm", beta_hi, False, "none", 1e9, 1.00),
                    ("t1_act_pb", 0.0, True, "none", 1e9, 1.01),
                    ("t1_act_vm_pb", beta_hi, True, "none", 1e9, 1.01),
                    ("t2_obs", 0.0, False, "obs", 1.0, 1.02),
                    ("t2_obs_vm", beta_hi, False, "obs", 1.5, 1.02),
                    ("t2_obs_pb", 0.0, True, "obs", 1.0, 1.02),
                    ("t2_obs_vm_pb", beta_hi, True, "obs", 1.5, 1.02),
                    ("t3_pen", 0.0, False, "penultimate", 0.8, 1.06),
                    ("t3_pen_hi", 0.0, False, "penultimate", 6.0, 1.05),
                ]
                best_c = ("t1_act_vm", beta_hi, False, "none", 1e9, 1.00)
                best_cv = float("inf")
                for cname, bv, use_pb, rkind, rval, occam in cands:
                    errs = []
                    for tr, va, s1_map in folds:
                        if cname == "t0_zs":
                            errs.append(_cv_loss(a_z[va].double(), y64[va]))
                            continue
                        w_f, b_f = s1_map[bv]
                        if use_pb:
                            pa_tr = _pull_prev(w_f, b_f, prev_f[tr], is_step0[tr])
                            pa_va = _pull_prev(w_f, b_f, prev_f[va], is_step0[va])
                            ab_tr, _, h_tr = PhysicsShiftAdapter._base_raw_and_penultimate(
                                model, z_f[tr], r_f[tr], zg_f[tr], pa_tr, zero_r_in_h=(not has_multi_branch)
                            )
                            ab_va, _, h_va = PhysicsShiftAdapter._base_raw_and_penultimate(
                                model, z_f[va], r_f[va], zg_f[va], pa_va, zero_r_in_h=(not has_multi_branch)
                            )
                        else:
                            ab_tr, h_tr = a_z[tr], h_z[tr]
                            ab_va, h_va = a_z[va], h_z[va]
                        a1_tr = (ab_tr.double() @ w_f + b_f).clamp(-1.0, 1.0)
                        a1_va = (ab_va.double() @ w_f + b_f).clamp(-1.0, 1.0)
                        if rkind == "none":
                            pred = a1_va
                        else:
                            if rkind == "obs":
                                p_tr = torch.cat([ab_tr, obs_f[tr], ones[tr].float()], dim=-1).double()
                                p_va = torch.cat([ab_va, obs_f[va], ones[va].float()], dim=-1).double()
                            else:
                                p_tr = torch.cat([ab_tr, obs_f[tr], z_f[tr], zg_f[tr] - z_f[tr], h_tr, ones[tr].float()], dim=-1).double()
                                p_va = torch.cat([ab_va, obs_f[va], z_f[va], zg_f[va] - z_f[va], h_va, ones[va].float()], dim=-1).double()
                            lam = torch.full((p_tr.shape[-1],), float(rval), device=dev, dtype=torch.float64)
                            lam[:a_dim] = min(float(rval), 0.4)
                            lam[-1] = min(float(rval) * 0.1, 0.08)
                            w_r = _solve_group_ridge(p_tr, y64[tr] - a1_tr, lam)
                            pred = (a1_va + p_va @ w_r).clamp(-1.0, 1.0)
                        errs.append(_cv_loss(pred, y64[va]))
                    sc = float(np.mean(errs)) * occam
                    if sc < best_cv:
                        best_cv, best_c = sc, (cname, bv, use_pb, rkind, rval, occam)
            else:
                # Ultra-low-shot K=1: lock to pure 6-param variance-matched actuator map (zero branch/goal overfitting!)
                best_c = ("t1_act_k1", beta_hi * 0.5, False, "none", 1e9, 1.0)

            cname, bv, use_pb, rkind, rval, _ = best_c
            all_mask = torch.ones(len(obs_f), dtype=torch.bool, device=dev)
            if cname == "t0_zs":
                w_fin = torch.eye(a_dim, device=dev, dtype=torch.float64)
                b_fin = torch.zeros(a_dim, device=dev, dtype=torch.float64)
                w_res_fin = None
                pred_fit = a_z.double()
            else:
                w_fin, b_fin = _fit_stage1(all_mask, beta_var=bv, procrustes_init=(bv > 0.0 or n_ep == 1))
                if use_pb:
                    pa_all = _pull_prev(w_fin, b_fin, prev_f, is_step0)
                    ab_all, _, h_all = PhysicsShiftAdapter._base_raw_and_penultimate(
                        model, z_f, r_f, zg_f, pa_all, zero_r_in_h=(not has_multi_branch)
                    )
                else:
                    ab_all, h_all = a_z, h_z
                a1_all = (ab_all.double() @ w_fin + b_fin).clamp(-1.0, 1.0)
                if rkind == "none":
                    w_res_fin = None
                    pred_fit = a1_all
                else:
                    if rkind == "obs":
                        p_all = torch.cat([ab_all, obs_f, ones.float()], dim=-1).double()
                    else:
                        p_all = torch.cat([ab_all, obs_f, z_f, zg_f - z_f, h_all, ones.float()], dim=-1).double()
                    lam = torch.full((p_all.shape[-1],), float(rval), device=dev, dtype=torch.float64)
                    lam[:a_dim] = min(float(rval), 0.4)
                    lam[-1] = min(float(rval) * 0.1, 0.08)
                    w_res_fin = _solve_group_ridge(p_all, y64 - a1_all, lam)
                    pred_fit = (a1_all + p_all @ w_res_fin).clamp(-1.0, 1.0)

            w_inv_fin = w_fin.T @ torch.linalg.inv(w_fin @ w_fin.T + 0.08 * torch.eye(a_dim, device=dev, dtype=torch.float64))
            act_mse = float(((pred_fit - y64) ** 2).mean().item())
            n_params = int(w_fin.numel() + b_fin.numel() + (0 if w_res_fin is None else w_res_fin.numel()) + w_pred.numel())

        if was_train:
            model.train()

        dummy_dim = model.cfg.action_dim + model.cfg.obs_dim + model.cfg.action_dim
        return PhysicsShiftAdapter(
            model=model,
            cfg=self.cfg,
            mode="conjugate_loeo_varmatch",
            w_act=w_res_fin,
            w_pred=w_pred,
            feat_mean=torch.zeros(1, dummy_dim, device=dev),
            feat_std=torch.ones(1, dummy_dim, device=dev),
            rbf_centers=None,
            rbf_scale=self.cfg.rbf_gamma,
            use_pretanh=False,
            use_penultimate=(rkind == "penultimate"),
            use_r_in_penultimate=has_multi_branch,
            lora_head=None,
            conj_w=w_fin,
            conj_b=b_fin,
            conj_w_inv=w_inv_fin,
            conj_use_pb=use_pb,
            conj_res_kind=rkind,
            diag={
                "n_support_eps": float(n_ep),
                "n_support_frames": float(len(obs_f)),
                "branch_diversity": branch_diversity,
                "multi_branch": float(has_multi_branch),
                "support_action_mse": act_mse,
                "support_pred_mse": pred_mse_after,
                "adapter_params": float(n_params),
                "selected_tier_code": float(0 if cname == "t0_zs" else 1 if rkind == "none" else 2 if rkind == "obs" else 3),
            },
        )

    # ----- 3) Cross-Domain Structural Transfer (MuJoCo TwoRoom <-> 10x10 Go) -----

    def evaluate_cross_domain_pair(
        self,
        seed: int,
        k_shots: int = 8,
        *,
        source_quartets: int = 12,
        query_quartets: int = 16,
        include_physics: bool = True,
    ) -> Dict[str, float]:
        """Bidirectional MuJoCo TwoRoom <-> 10x10 Go structural transfer with strictly fair controls.

        Transfer, scratch, and untrained-ring controls ALL use the exact same
        ``CrossDomainRingModel`` feature map and identical ``_fit_shared_cross_readout``
        solver (zero analytical ``basis^{-1}`` bypass, strictly disjoint support/query sets).

        Direction 1 (``mujoco_to_go``):
          Pretrain purely via supervised multi-task gradient descent on MuJoCo TwoRoom
          source tasks (6 single-slot rules + 1 XOR on ``((0,0),(1,1))``, zero Go data),
          then adapt in ``k_shots`` to unseen 10x10 Go XOR ``((0,2),(1,5))`` evaluated on
          disjoint ``sealed=True`` legal 56-ply Go games.
        Direction 2 (``go_to_mujoco``):
          Pretrain purely via supervised multi-task gradient descent on 10x10 Go source
          tasks (6 single-slot rules + 1 XOR on ``((0,1),(1,4))``, zero MuJoCo data),
          then adapt in ``k_shots`` to unseen MuJoCo TwoRoom XOR ``((0,2),(1,5))`` and
          verify real ``mujoco.mj_step`` doorway reachability.
        """
        if k_shots < 1:
            raise ValueError("k_shots must be >= 1")
        sup_q = max(1, (int(k_shots) + 3) // 4)
        base_seed = int(seed) * 1000

        # --- Direction 1: MuJoCo TwoRoom (source) -> 10x10 Go (unseen target role mapping) ---
        mj_src_tasks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for slot in range(6):
            ev_s, y_s, _ = _generate_mujoco_sixwrite_events(
                base_seed + 10 + slot, source_quartets, targets=((0, slot), (1, (slot + 1) % 6)), rule="follow"
            )
            mj_src_tasks.append((ev_s, y_s))
        ev_mx, y_mx, _ = _generate_mujoco_sixwrite_events(
            base_seed + 20, source_quartets, targets=((0, 0), (1, 1)), rule="xor"
        )
        mj_src_tasks.append((ev_mx, y_mx))
        ev_mx2, y_mx2, _ = _generate_mujoco_sixwrite_events(
            base_seed + 21, source_quartets, targets=((0, 3), (1, 0)), rule="xor"
        )
        mj_src_tasks.append((ev_mx2, y_mx2))
        ev_mx3, y_mx3, _ = _generate_mujoco_sixwrite_events(
            base_seed + 22, source_quartets, targets=((0, 4), (1, 1)), rule="xor"
        )
        mj_src_tasks.append((ev_mx3, y_mx3))

        mj_ring = _pretrain_cross_domain_ring(mj_src_tasks, self.cfg, seed=base_seed + 101)

        # Strictly disjoint Go support (sealed=False) and Go query (sealed=True) on UNSEEN targets ((0,2),(1,5))
        go_sup_ev, go_sup_y = _generate_go_events(base_seed + 201, sup_q, sealed=False, targets=((0, 2), (1, 5)), rule="xor")
        go_sup_ev, go_sup_y = go_sup_ev[:k_shots], go_sup_y[:k_shots]
        go_qry_ev, go_qry_y = _generate_go_events(base_seed + 202, query_quartets, sealed=True, targets=((0, 2), (1, 5)), rule="xor")

        w_m2g, b_m2g = _fit_shared_cross_readout(mj_ring, go_sup_ev, go_sup_y, self.cfg)
        with torch.no_grad():
            pred_m2g = torch.where((mj_ring.features(go_qry_ev) @ w_m2g + b_m2g) >= 0.0, 1.0, -1.0)
            m2g_transfer = float((pred_m2g == go_qry_y).double().mean().item())

        scr_go_ring, w_go_scr, b_go_scr = _train_scratch_ring_on_kshots(go_sup_ev, go_sup_y, self.cfg, seed=base_seed + 203)
        with torch.no_grad():
            pred_go_scr = torch.where((scr_go_ring.features(go_qry_ev) @ w_go_scr + b_go_scr) >= 0.0, 1.0, -1.0)
            m2g_scratch = float((pred_go_scr == go_qry_y).double().mean().item())

        un_go_ring = CrossDomainRingModel(ring_dim=self.cfg.cross_ring_dim, seed=base_seed + 203 + 777)
        w_go_un, b_go_un = _fit_shared_cross_readout(un_go_ring, go_sup_ev, go_sup_y, self.cfg)
        with torch.no_grad():
            pred_go_un = torch.where((un_go_ring.features(go_qry_ev) @ w_go_un + b_go_un) >= 0.0, 1.0, -1.0)
            m2g_untrained = float((pred_go_un == go_qry_y).double().mean().item())

        # --- Direction 2: 10x10 Go (source) -> MuJoCo TwoRoom (unseen target rule + physics) ---
        go_src_tasks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for slot in range(6):
            ev_g, y_g = _generate_go_events(
                base_seed + 310 + slot, source_quartets, sealed=False, targets=((0, slot), (1, (slot + 1) % 6)), rule="follow"
            )
            go_src_tasks.append((ev_g, y_g))
        ev_gx, y_gx = _generate_go_events(
            base_seed + 320, source_quartets, sealed=False, targets=((0, 1), (1, 4)), rule="xor"
        )
        go_src_tasks.append((ev_gx, y_gx))
        ev_gx2, y_gx2 = _generate_go_events(
            base_seed + 321, source_quartets, sealed=False, targets=((0, 3), (1, 0)), rule="xor"
        )
        go_src_tasks.append((ev_gx2, y_gx2))
        ev_gx3, y_gx3 = _generate_go_events(
            base_seed + 322, source_quartets, sealed=False, targets=((0, 4), (1, 1)), rule="xor"
        )
        go_src_tasks.append((ev_gx3, y_gx3))

        go_ring = _pretrain_cross_domain_ring(go_src_tasks, self.cfg, seed=base_seed + 401)

        # Strictly disjoint MuJoCo support & query seeds on UNSEEN slot-XOR targets ((0,2),(1,5))
        mj_sup_ev, mj_sup_y, _ = _generate_mujoco_sixwrite_events(base_seed + 501, sup_q, targets=((0, 2), (1, 5)), rule="xor")
        mj_sup_ev, mj_sup_y = mj_sup_ev[:k_shots], mj_sup_y[:k_shots]
        mj_qry_ev, mj_qry_y, mj_qry_eps = _generate_mujoco_sixwrite_events(base_seed + 502, query_quartets, targets=((0, 2), (1, 5)), rule="xor")

        w_g2m, b_g2m = _fit_shared_cross_readout(go_ring, mj_sup_ev, mj_sup_y, self.cfg)
        with torch.no_grad():
            pred_g2m = torch.where((go_ring.features(mj_qry_ev) @ w_g2m + b_g2m) >= 0.0, 1.0, -1.0)
            g2m_transfer = float((pred_g2m == mj_qry_y).double().mean().item())

        scr_mj_ring, w_mj_scr, b_mj_scr = _train_scratch_ring_on_kshots(mj_sup_ev, mj_sup_y, self.cfg, seed=base_seed + 503)
        with torch.no_grad():
            pred_mj_scr = torch.where((scr_mj_ring.features(mj_qry_ev) @ w_mj_scr + b_mj_scr) >= 0.0, 1.0, -1.0)
            g2m_scratch = float((pred_mj_scr == mj_qry_y).double().mean().item())

        un_mj_ring = CrossDomainRingModel(ring_dim=self.cfg.cross_ring_dim, seed=base_seed + 503 + 777)
        w_mj_un, b_mj_un = _fit_shared_cross_readout(un_mj_ring, mj_sup_ev, mj_sup_y, self.cfg)
        with torch.no_grad():
            pred_mj_un = torch.where((un_mj_ring.features(mj_qry_ev) @ w_mj_un + b_mj_un) >= 0.0, 1.0, -1.0)
            g2m_untrained = float((pred_mj_un == mj_qry_y).double().mean().item())

        # Optional real MuJoCo 3.3.7 physical doorway reach check for Go -> MuJoCo predictions
        reach_tr = g2m_transfer
        reach_sc = g2m_scratch
        if include_physics:
            env = ShiftedMuJoCoTwoRoomEnv(PRESET_SHIFTS["source_base"])
            tr_ok = 0
            sc_ok = 0
            for idx, ep in enumerate(mj_qry_eps):
                d_tr = 1 if float(pred_g2m[idx].item()) >= 0.0 else -1
                d_sc = 1 if float(pred_mj_scr[idx].item()) >= 0.0 else -1
                r_tr = env.rollout_expert(ep.open_door, chosen_door=d_tr)
                r_sc = env.rollout_expert(ep.open_door, chosen_door=d_sc)
                tr_ok += int(r_tr["reached"])
                sc_ok += int(r_sc["reached"])
            reach_tr = tr_ok / float(len(mj_qry_eps))
            reach_sc = sc_ok / float(len(mj_qry_eps))

        return {
            "mujoco_to_go_transfer": m2g_transfer,
            "mujoco_to_go_scratch": m2g_scratch,
            "mujoco_to_go_untrained": m2g_untrained,
            "go_to_mujoco_transfer": g2m_transfer,
            "go_to_mujoco_scratch": g2m_scratch,
            "go_to_mujoco_untrained": g2m_untrained,
            "mujoco_to_go_gain": m2g_transfer - m2g_scratch,
            "go_to_mujoco_gain": g2m_transfer - g2m_scratch,
            "go_to_mujoco_physics_reach_transfer": reach_tr,
            "go_to_mujoco_physics_reach_scratch": reach_sc,
            "k_shots": float(k_shots),
            "seed": float(seed),
        }


# ---------------------------------------------------------------------------
# Reusable Helper: Train Source World Model & Evaluate Shifted Physics Transfer
# ---------------------------------------------------------------------------

def train_source_world_model(
    train_eps: Sequence[Any],
    cfg: WorldModelConfig,
    *,
    seed: int = 0,
    steps: int = 260,
    lr: float = 3e-3,
    device: torch.device | str = "cpu",
    nav_weight: float = 2.0,
    write_sparsity_weight: float = 0.0,
    write_sparsity_tau: float = 0.25,
    prev_action_dropout: float = 0.35,
) -> MQRJEPAWorldModel:
    """Train an ``MQRJEPAWorldModel`` on source-domain episodes + dense trajectory frames.

    Domain-general across ``TwoRoom``, ``Reacher``, and ``PushCube`` (inferred from ``cfg``).
    Uses cosine LR decay, dense INTACT local-intent (``z_{t+1} - z_t``) + goal-intent
    isomorphism, anti-copycat ``prev_action`` dropout, and optional causal Cauchy/log-sum
    relative write-energy bottleneck ``log(1 + ||bu_t - bu_idle||^2 / tau^2)`` strictly
    at ``L_train``.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    model = MQRJEPAWorldModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=lr * 0.08)

    batch = collate_robotics_episodes(train_eps, device=dev)
    nav_obs, nav_prev, nav_act, nav_next, nav_ep = _extract_nav_transitions(train_eps, device=dev)
    n_nav = len(nav_obs)
    rng = torch.Generator(device=dev).manual_seed(int(seed) + 77)

    model.train()
    for _ in range(int(steps)):
        opt.zero_grad()
        roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        sub_n = min(256, n_nav)
        idx = torch.randint(0, n_nav, (sub_n,), generator=rng, device=dev)
        o_sub = nav_obs[idx]
        p_sub = nav_prev[idx]
        a_sub = nav_act[idx]
        on_sub = nav_next[idx]
        ep_sub = nav_ep[idx]
        r_sub = roll["r_last"][ep_sub]

        loss, _ = model.training_loss(
            batch["obs_seq"],
            batch["goal_obs"],
            batch["prev_action"],
            batch["first_action"],
            batch["next_obs"],
            write_mask=batch["write_mask"],
            extra_trans=(o_sub, a_sub, on_sub, r_sub),
            precomputed_roll=roll,
        )

        # Dense along-trajectory closed-loop INTACT goal + local intent supervision
        _, z_sub = model.encode(o_sub)
        _, z_next_sub = model.encode(on_sub)
        _, z_g_sub = model.encode(batch["goal_obs"][ep_sub])
        if prev_action_dropout > 0.0:
            keep = (torch.rand(len(idx), 1, generator=rng, device=dev) > float(prev_action_dropout)).to(dtype=p_sub.dtype)
            pa_in = keep * p_sub
        else:
            pa_in = p_sub
        a_pred = model.act_direct(z_sub, r_sub, z_g_sub, pa_in)
        loss_nav = F.mse_loss(a_pred, a_sub)
        if cfg.use_local_intent and cfg.action_space == "continuous":
            a_local = model._apply_action_head(z_sub, r_sub, z_next_sub - z_sub, pa_in)
            loss_nav = loss_nav + 0.40 * F.mse_loss(a_local, a_sub)

        total = loss + float(nav_weight) * loss_nav
        if write_sparsity_weight > 0.0 and "comp_diffs" in roll:
            # Causal Cauchy / log-sum relative write-energy bottleneck (Candès-Wakin-Boyd):
            # compares active writes against the episode's own causal idle/decision write so
            # stationary distractors are driven to zero while high-salience cues stay un-shrunk.
            bu_seq = roll["comp_diffs"]
            if isinstance(model.memory, OrthogonalRingMemory):
                idle_z = roll["z_last"]
                if model.cfg.action_leakage_ablation:
                    z_pad = torch.zeros(
                        idle_z.shape[0], model.cfg.action_dim, device=idle_z.device, dtype=idle_z.dtype
                    )
                    bu_idle = model.memory.write_proj(torch.cat([idle_z, z_pad], dim=-1))
                else:
                    bu_idle = model.memory.write_proj(idle_z)
                if model.memory.normalize_write_dir:
                    bu_idle = F.normalize(bu_idle, dim=-1)
                bu_idle = bu_idle.unsqueeze(1)
            else:
                bu_idle = bu_seq[:, -1:]
            dev_sq = ((bu_seq[:, :-1] - bu_idle) ** 2).sum(dim=-1)
            tau2 = max(float(write_sparsity_tau) ** 2, 1e-6)
            total = total + float(write_sparsity_weight) * torch.log1p(dev_sq / tau2).mean()

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model

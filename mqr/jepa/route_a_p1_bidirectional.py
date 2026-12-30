"""Route A Stage P1: Bidirectional JEPA <-> MQR World Model, Candidate MPC, & Two-Stage Protected Ring Unfreezing.

Solves the three v4 architectural breakpoints identified in ``analysis/mqr_jepa_v4_outcome_control.md``:

1. **Zero-Disruption Ring Growth + Two-Stage Protected Unfreezing into Shared Memory ``m_t``**:
   - ``grow_ring()`` appends a non-commutative ``GrowableOrthogonalRing`` with exact ``B_i = 0``
     (verified bit-exact ``0.0`` insertion diff on ``m_t``, 1/3/5-step ``z_hat``, ``V_hat``, ``D_hat``,
     ``pi_hat``, and ``CandidateMPCController`` executed actions).
   - ``two_stage_ogd_ring_adapt()`` breaks the ``B_i = 0`` step-0 gradient block
     ``dL / d theta_{ring_i} = B_i^T (...) = 0`` cleanly:
     * **Stage 1 (Projection Warmup)**: Freezes backbone, prior rings ``0..i-1``, surprise ring,
       heads, and ``theta_{ring_i}``; optimizes ``(B_i, W_{gate, i})`` projected via
       ``PreconditionedOGDManager`` + ``project_halfspaces`` against nominal source anchor gradients.
     * **Stage 2 (Joint Protected Ring + Projection Learning)**: Once ``||B_i||_F > eps``, registers
       nominal anchor gradients for ``ring_i`` and jointly optimizes ``(B_i, W_{gate, i}, theta_{ring_i})``
       under OGD + halfspace cone + finite-step nominal behavioral trust-region verification.

2. **Non-Canceling Unified Shared Memory Coupling**:
   Both orthogonal history rings ``{r_{i,t}}`` and live dynamics-surprise ring ``d_t`` feed into
   fixed-width shared memory:

       ``m_t = B_0 r_{0,t} + B_dyn d_t + sum_{i >= 1} alpha_{i,t} B_i r_{i,t}``

   consumed via non-canceling multiplicative/bilinear interactions by:
   - Multi-step JEPA predictor ``P_phi(z_t, m_t, a_t)`` over ``[z_t, m_t, a_t, z_t * m_t, (W_a a_t) * m_t]``
   - History-conditioned goal-value & physical-delivery head ``V_psi(z_t, m_t, z_g, a_t)``, ``D_psi(z_t, m_t, a_t)``
   - Neural action proposal head ``pi_theta(z_t, m_t, z_g, a_{t-1})``

3. **Deployment Candidate Action Evaluation (``CandidateMPCController``, ZERO ``ContactServo``)**:
   Evaluates ``C`` short-horizon ``H``-step action sequences around ``pi_theta`` proposals by rolling
   out ``z_hat_{t+1:t+H}`` through ``P_phi(., m_t, .)`` and scoring predicted goal progress, ``V_psi``,
   ``D_psi``, and near-goal overshoot risk. Post-training ``reset_predictor_no_refit()`` directly and
   measurably degrades candidate ranking, alters executed actions, and drops closed-loop MuJoCo success.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..go_cone import project_halfspaces
from ..online import GradientEntry, OrthogonalGradientMemory
from .grow_online import PreconditionedOGDManager
from .grow_world_model import (
    GrowableOrthogonalRing,
    OfficialSADLLoss,
    RingCausalGate,
    build_grow_projector,
    control_feature_balance,
)
from .sadl import effective_rank
from .zero_fusion import DynamicsSurpriseRing, apply_cyclic_givens, build_shared_encoder

HORIZONS_135: Tuple[int, int, int] = (1, 3, 5)

__all__ = [
    "HORIZONS_135",
    "RouteAP1Config",
    "BidirectionalOnlineState",
    "OnlineEpisodeRecord",
    "BilinearJEPAPredictor",
    "HistoryValueOutcomeHead",
    "NeuralActionProposalHead",
    "SeparateB0FrozenReadoutHead",
    "OpenLoopActionGauge",
    "BidirectionalMQRJEPAWorldModel",
    "CandidateMPCController",
    "TwoStageOGDConfig",
    "TwoStageAdaptationResult",
    "collate_episode_records",
    "prediction_origin_mask",
    "compute_multistep_jepa_errors",
    "train_bidirectional_source_model",
    "two_stage_ogd_ring_adapt",
    "naive_one_stage_ring_adapt",
    "frozen_b0_separate_readout_adapt",
    "open_loop_gauge_adapt",
]


# ---------------------------------------------------------------------------
# Configuration & Trajectory Containers
# ---------------------------------------------------------------------------


@dataclass
class RouteAP1Config:
    """Configuration for ``BidirectionalMQRJEPAWorldModel`` and ``CandidateMPCController``."""

    obs_dim: int = 16
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    hidden_dim: int = 64
    mem_dim: int = 16
    ring_dim: int = 16
    dyn_dim: int = 8
    ring_hidden_dim: int = 24
    goal_align_dim: int = 8
    projector_norm: str = "hidden_layer"  # LayerNorm on hidden ONLY (zero BN eval drift, zero output LN collapse!)

    # Orthogonal ring & surprise ring parameters
    param_mode: str = "cyclic_givens"
    write_leak: float = 0.95
    gate_init_bias: float = -1.65
    grown_gate_init_bias: float = -2.05   # strict Q_t = I inside deadzone=0.15 on idle/hold frames!
    grown_surp_in_scale: float = 0.95
    gate_deadzone: float = 0.15
    dyn_retention: float = 0.76
    dyn_surp_thresh: float = 0.06

    # SADL and feature balance. Effective rank is measured on held-out control frames.
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    sadl_eps: float = 1e-6
    lambda_d: float = 0.085
    lambda_s: float = 0.120
    sadl_demand_type: str = "vicreg"
    sigreg_num_proj: int = 64
    sigreg_knots: int = 17
    w_feature_balance: float = 0.15

    # Source joint training weights
    w_pred: float = 1.35
    w_value: float = 0.75
    w_delivery: float = 0.35
    w_act: float = 1.25
    w_sadl: float = 1.0
    w_progress: float = 0.75
    w_gate_reg: float = 0.005
    prev_action_dropout: float = 0.15

    # Deployment CandidateMPCController weights (ZERO ContactServo!)
    mpc_horizon: int = 4
    mpc_num_candidates: int = 13
    mpc_discount: float = 0.94
    mpc_w_track: float = 4.60
    mpc_w_goal: float = 0.20
    mpc_w_value: float = 0.40
    mpc_w_delivery: float = 0.15
    mpc_w_overshoot: float = 1.35
    mpc_overshoot_beta: float = 4.5
    mpc_w_prior: float = 0.06  # clean nominal tie-break while P_phi + V_psi drive shifted selection!


@dataclass
class BidirectionalOnlineState:
    """Live step-by-step recurrent state for closed-loop control (Stage P1 & P2 compatible)."""

    h_rings: List[torch.Tensor]          # N tensors of shape [B, ring_dim_i]
    h_dyn: torch.Tensor                  # [B, dyn_dim]
    d_t: torch.Tensor                    # [B, dyn_dim] bounded surprise readout h_dyn / (1 + ||h_dyn||)
    m_t: torch.Tensor                    # [B, mem_dim] unified shared memory
    m_base: torch.Tensor                 # [B, mem_dim] base ring 0 memory B_0 r_{0,t}
    alpha_rings: torch.Tensor            # [B, N] causal ring routing weights
    ring_readouts: List[torch.Tensor]    # N tensors of shape [B, ring_dim_i]
    prev_z: Optional[torch.Tensor]       # [B, latent_dim]
    prev_a: torch.Tensor                 # [B, action_dim]
    step: int = 0


@dataclass
class OnlineEpisodeRecord:
    """Self-contained episode trajectory + factual binary outcomes for training & online adaptation.

    Contains NO regime labels, NO privileged physics parameters, and NO target expert actions
    on online adaptation episodes (``is_expert=False``).
    """

    obs_seq: np.ndarray                             # float32[T + 1, obs_dim]
    act_seq: np.ndarray                             # float32[T, action_dim]
    goal_obs: np.ndarray                            # float32[obs_dim]
    control_start: int = 16                         # index where navigation control begins
    success: float = 0.0                            # factual binary collision-free goal success in {0, 1}
    delivered: float = 0.0                          # factual binary collision-free physical delivery in {0, 1}
    collided: float = 0.0                           # factual binary wall/barrier collision in {0, 1}
    is_expert: bool = False                         # True ONLY on Phase-0 source demonstrations
    reset_boundary_step: Optional[int] = None       # optional non-physical fixture recenter transition index to mask in L_pred
    candidate_goal_obs: Optional[np.ndarray] = None # optional float32[K_g, obs_dim] for multi-goal evaluation
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_transitions(self) -> int:
        return int(self.act_seq.shape[0])


def collate_episode_records(
    episodes: Sequence[OnlineEpisodeRecord],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Pad and batch ``OnlineEpisodeRecord`` items into dense tensors with validity & control masks."""
    if not episodes:
        raise ValueError("collate_episode_records requires at least one episode")
    dev = torch.device(device)
    bsz = len(episodes)
    obs_dim = int(episodes[0].obs_seq.shape[-1])
    act_dim = int(episodes[0].act_seq.shape[-1])
    max_tr = max(int(ep.act_seq.shape[0]) for ep in episodes)
    max_obs = max_tr + 1

    obs_batch = torch.zeros(bsz, max_obs, obs_dim, device=dev, dtype=dtype)
    act_batch = torch.zeros(bsz, max_tr, act_dim, device=dev, dtype=dtype)
    goal_batch = torch.zeros(bsz, obs_dim, device=dev, dtype=dtype)
    valid_mask = torch.zeros(bsz, max_tr, device=dev, dtype=dtype)
    control_mask = torch.zeros(bsz, max_tr, device=dev, dtype=dtype)
    expert_mask = torch.zeros(bsz, max_tr, device=dev, dtype=dtype)
    success_vec = torch.zeros(bsz, device=dev, dtype=dtype)
    delivered_vec = torch.zeros(bsz, device=dev, dtype=dtype)
    collided_vec = torch.zeros(bsz, device=dev, dtype=dtype)
    control_starts = torch.zeros(bsz, device=dev, dtype=torch.long)

    for i, ep in enumerate(episodes):
        tr = int(ep.act_seq.shape[0])
        t_o = int(ep.obs_seq.shape[0])
        if t_o != tr + 1:
            raise ValueError("Each action must have a real successor observation")
        obs_t = torch.as_tensor(ep.obs_seq[:t_o], device=dev, dtype=dtype)
        obs_batch[i, :t_o] = obs_t
        if t_o < max_obs:
            obs_batch[i, t_o:] = obs_t[-1:].expand(max_obs - t_o, -1)
        act_t = torch.as_tensor(ep.act_seq[:tr], device=dev, dtype=dtype)
        act_batch[i, :tr] = act_t
        goal_batch[i] = torch.as_tensor(ep.goal_obs, device=dev, dtype=dtype)
        valid_mask[i, :tr] = 1.0
        if ep.reset_boundary_step is not None:
            rb = int(ep.reset_boundary_step)
            for rb_k in (rb - 1, rb, rb + 1):
                if 0 <= rb_k < tr:
                    valid_mask[i, rb_k] = 0.0
        cs = min(max(0, int(ep.control_start)), tr)
        control_starts[i] = cs
        if tr > cs:
            control_mask[i, cs:tr] = 1.0
            if ep.is_expert:
                expert_mask[i, cs:tr] = 1.0
        success_vec[i] = float(ep.success)
        delivered_vec[i] = float(ep.delivered)
        collided_vec[i] = float(ep.collided)

    return {
        "obs_seq": obs_batch,
        "act_seq": act_batch,
        "goal_obs": goal_batch,
        "valid_mask": valid_mask,
        "control_mask": control_mask * valid_mask,
        "expert_mask": expert_mask * valid_mask,
        "success": success_vec,
        "delivered": delivered_vec,
        "collided": collided_vec,
        "control_starts": control_starts,
    }


# ---------------------------------------------------------------------------
# Non-Canceling Joint Heads Consuming Unified Shared Memory m_t
# ---------------------------------------------------------------------------


class BilinearJEPAPredictor(nn.Module):
    """Multi-step JEPA predictor ``P_phi(z_t, m_t, a_t)`` with non-canceling bilinear interaction.

    Input features:
        ``[z_t, m_t, a_t, z_m, (W_a a_t) * m_t]``
    where ``z_m = z_t * m_t`` (when ``latent_dim == mem_dim`` else ``(W_z z_t) * m_t``), combined
    with an explicit orthogonal-initialized bilinear action-memory residual branch
    ``W_am ((U_a a_t) * m_t) + W_zm z_m`` so ``d^2 z_hat / (d a_t d m_t)`` retains full rank across
    ``m_t in R^{mem_dim}`` without algebraic cancellation of ``d_t`` or ``r_{i,t}``.
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.z_to_mem: Optional[nn.Linear] = (
            None if self.latent_dim == self.mem_dim else nn.Linear(self.latent_dim, self.mem_dim, bias=False)
        )
        self.act_proj = nn.Linear(self.action_dim, self.mem_dim)
        # Surjective full-row-rank bilinear action-memory operator W_gamma m_t in R^{A x A} +
        # scalar transition amplitude gain g_amp(m_t) in [0.39, 2.58]: expresses fast surge,
        # heavy drag, & y-inversion cleanly without dead clamp gradients!
        self.act_mem_bilinear = nn.Linear(self.mem_dim, self.action_dim * self.action_dim, bias=False)
        self.amp_mem_proj = nn.Linear(self.mem_dim, 1, bias=False)
        self.diag_amp_proj = nn.Linear(self.mem_dim, self.latent_dim, bias=False)
        self.coast_mem_proj = nn.Linear(self.mem_dim, self.latent_dim, bias=False)

        in_dim = self.latent_dim + self.mem_dim + self.action_dim + 2 * self.mem_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for mod in self.mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.act_proj.weight, gain=1.0)
        nn.init.zeros_(self.act_proj.bias)

        n_imp = min(8, max(self.action_dim * self.action_dim + 1, self.mem_dim // 2))
        imp_start = self.mem_dim - n_imp
        with torch.no_grad():
            self.act_mem_bilinear.weight.zero_()
            self.amp_mem_proj.weight.zero_()
            self.diag_amp_proj.weight.zero_()
            n_ja = self.action_dim * self.action_dim + 1
            w_joint = torch.empty(n_ja, n_imp)
            nn.init.orthogonal_(w_joint, gain=1.65)
            self.act_mem_bilinear.weight[:, imp_start:] = w_joint[:-1]
            self.amp_mem_proj.weight[:, imp_start:] = w_joint[-1:]

            w_da = torch.empty(self.latent_dim, n_imp)
            nn.init.orthogonal_(w_da, gain=1.35)
            self.diag_amp_proj.weight[:, imp_start:] = w_da

            self.coast_mem_proj.weight.zero_()
            w_cm = torch.empty(self.latent_dim, n_imp)
            nn.init.orthogonal_(w_cm, gain=0.65)
            self.coast_mem_proj.weight[:, imp_start:] = w_cm

        if self.z_to_mem is not None:
            nn.init.orthogonal_(self.z_to_mem.weight, gain=1.0)

    def effective_action(self, m_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        """Smooth bilinear memory-modulated effective action without dead hard-clamp saturation."""
        gamma_raw = self.act_mem_bilinear(m_t).reshape(*m_t.shape[:-1], self.action_dim, self.action_dim)
        gamma_mat = 2.5 * torch.tanh(0.5 * gamma_raw)
        raw_eff = a_t + torch.einsum("...ij,...j->...i", gamma_mat, a_t)
        return 1.25 * torch.tanh(0.80 * raw_eff)

    def amplitude_gain(self, m_t: torch.Tensor) -> torch.Tensor:
        """Per-latent-coordinate transition amplitude gain ``g_amp(m_t) [..., latent_dim]`` (1.0 at ``m_nom``)."""
        scalar_log = 0.85 * torch.tanh(0.5 * self.amp_mem_proj(m_t))
        diag_log = 0.95 * torch.tanh(0.5 * self.diag_amp_proj(m_t))
        return torch.exp(scalar_log + diag_log)

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 1-step next latent ``z_hat_{t+1} [..., latent_dim]``."""
        a_eff = self.effective_action(m_t, a_t)
        g_amp = self.amplitude_gain(m_t)
        m_b = torch.tanh(m_t)
        z_m_base = z_t if self.z_to_mem is None else self.z_to_mem(z_t)
        zm = z_m_base * m_b
        am = self.act_proj(a_eff) * m_b
        feat = torch.cat([z_t, m_b, a_eff, zm, am], dim=-1)
        coast_res = 0.28 * torch.tanh(0.5 * self.coast_mem_proj(m_t)) * torch.tanh(z_m_base)
        delta_z = g_amp * self.mlp(feat) + coast_res
        return z_t + delta_z

    def rollout_open_loop(
        self,
        z_0: torch.Tensor,
        m_t: torch.Tensor,
        act_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out ``H``-step open-loop latent trajectory ``z_hat_{1:H} [B, H, latent_dim]`` holding ``m_t`` fixed."""
        if act_seq.ndim != 3:
            raise ValueError(f"Expected act_seq [B, H, A], got {tuple(act_seq.shape)}")
        z_cur = z_0
        preds: List[torch.Tensor] = []
        for k in range(int(act_seq.shape[1])):
            z_cur = self.forward(z_cur, m_t, act_seq[:, k])
            preds.append(z_cur)
        return torch.stack(preds, dim=1)


class HistoryValueOutcomeHead(nn.Module):
    """History-conditioned Goal-Value Head ``V_psi`` + Auxiliary Physical Delivery Head ``D_psi``.

    - ``V_psi(z_t, m_t, z_g, a_t) in (0, 1)``: predicts probability of collision-free delivery AND
      goal-rule satisfaction.
    - ``D_psi(z_t, m_t, a_t) in (0, 1)``: predicts probability of collision-free physical transport
      delivery independent of goal-rule polarity, keeping physical transport failure vs wrong goal
      rule strictly separable for Stage P2.
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.action_dim = int(action_dim)

        self.z_to_mem: Optional[nn.Linear] = (
            None if self.latent_dim == self.mem_dim else nn.Linear(self.latent_dim, self.mem_dim, bias=False)
        )
        self.act_proj = nn.Linear(self.action_dim, self.mem_dim)

        # V_psi consumes [z_t, m_t, z_g, z_t - z_g, z_t * z_g, z_m, g_m, (W_a a_t) * m_t, a_t]
        v_in = 4 * self.latent_dim + 4 * self.mem_dim + self.action_dim
        self.value_mlp = nn.Sequential(
            nn.Linear(v_in, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )

        # Auxiliary physical delivery head D_psi consumes [z_t, m_t, a_t, z_m, (W_a a_t) * m_t]
        d_in = self.latent_dim + 3 * self.mem_dim + self.action_dim
        h_half = max(32, int(hidden_dim) // 2)
        self.delivery_mlp = nn.Sequential(
            nn.Linear(d_in, h_half),
            nn.LayerNorm(h_half),
            nn.GELU(),
            nn.Linear(h_half, 1),
        )

    def forward_logits(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        a_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(goal_value_logit [..., 1], delivery_logit [..., 1])``."""
        m_b = torch.tanh(m_t)
        zm_b = z_t if self.z_to_mem is None else self.z_to_mem(z_t)
        gm_b = z_g if self.z_to_mem is None else self.z_to_mem(z_g)
        zm = zm_b * m_b
        gm = gm_b * m_b
        a_scaled = 0.20 * a_t
        am = self.act_proj(a_scaled) * m_b
        v_feat = torch.cat([z_t, m_b, z_g, z_t - z_g, z_t * z_g, zm, gm, am, a_scaled], dim=-1)
        d_feat = torch.cat([z_t, m_b, a_scaled, zm, am], dim=-1)
        return self.value_mlp(v_feat), self.delivery_mlp(d_feat)

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        a_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(V_prob in (0, 1) [..., 1], D_prob in (0, 1) [..., 1])``."""
        v_log, d_log = self.forward_logits(z_t, m_t, z_g, a_t)
        return torch.sigmoid(v_log), torch.sigmoid(d_log)


class NeuralActionProposalHead(nn.Module):
    """History-conditioned neural actor ``pi_theta(z_t, m_t, z_g, a_{t-1}) in [-1, 1]^A``."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.action_dim = int(action_dim)
        self.z_to_mem: Optional[nn.Linear] = (
            None if self.latent_dim == self.mem_dim else nn.Linear(self.latent_dim, self.mem_dim, bias=False)
        )
        in_dim = 4 * self.latent_dim + 3 * self.mem_dim + self.action_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.action_dim),
        )

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        m_b = torch.tanh(m_t)
        zm_b = z_t if self.z_to_mem is None else self.z_to_mem(z_t)
        gm_b = z_g if self.z_to_mem is None else self.z_to_mem(z_g)
        feat = torch.cat(
            [z_t, m_b, z_g, z_t - z_g, z_t * z_g, zm_b * m_b, gm_b * m_b, prev_action],
            dim=-1,
        )
        return torch.tanh(self.net(feat))


class SeparateB0FrozenReadoutHead(nn.Module):
    """Auxiliary readout reading ``r_{i,t}`` directly when ``B_i == 0`` stays frozen (``grown_ring_B_frozen_zero`` ablation).

    Zero-initialized at creation so insertion diff == 0.0, reproducing the ``outcome_control``
    breakpoint where value/action readouts see ``r_{1,t}`` directly while ``m_t`` and ``P_phi``
    remain completely blind to ``ring_1``.
    """

    def __init__(
        self,
        latent_dim: int,
        ring_dim: int,
        action_dim: int,
        *,
        ring_idx: int = 1,
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        self.ring_idx = int(ring_idx)
        in_act = 2 * int(latent_dim) + int(ring_dim) + int(action_dim)
        self.act_res = nn.Sequential(
            nn.Linear(in_act, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(action_dim)),
        )
        in_val = 2 * int(latent_dim) + int(ring_dim) + int(action_dim)
        self.val_res = nn.Sequential(
            nn.Linear(in_val, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 2),
        )
        nn.init.zeros_(self.act_res[-1].weight)
        nn.init.zeros_(self.act_res[-1].bias)
        nn.init.zeros_(self.val_res[-1].weight)
        nn.init.zeros_(self.val_res[-1].bias)

    def forward_action_delta(
        self,
        z_t: torch.Tensor,
        r_i: torch.Tensor,
        z_g: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.act_res(torch.cat([z_t, z_t - z_g, r_i, prev_action], dim=-1))

    def forward_value_delta(
        self,
        z_t: torch.Tensor,
        r_i: torch.Tensor,
        z_g: torch.Tensor,
        a_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.val_res(torch.cat([z_t, z_t - z_g, r_i, a_t], dim=-1))
        return out[..., 0:1], out[..., 1:2]


class OpenLoopActionGauge(nn.Module):
    """Memoryless open-loop affine action calibration (``open_loop_gauge_only`` baseline)."""

    def __init__(self, action_dim: int = 2) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.delta_A_fwd = nn.Parameter(torch.zeros(self.action_dim, self.action_dim))
        self.b_fwd = nn.Parameter(torch.zeros(self.action_dim))
        self.delta_G_ctrl = nn.Parameter(torch.zeros(self.action_dim, self.action_dim))
        self.c_ctrl = nn.Parameter(torch.zeros(self.action_dim))

    def forward_action(self, a: torch.Tensor) -> torch.Tensor:
        return a + F.linear(a, self.delta_A_fwd, self.b_fwd)

    def control_action(self, a_base: torch.Tensor) -> torch.Tensor:
        return (a_base + F.linear(a_base, self.delta_G_ctrl, self.c_ctrl)).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Bidirectional MQR-JEPA World Model
# ---------------------------------------------------------------------------


def build_p1_projector(
    enc_dim: int,
    hidden_dim: int,
    latent_dim: int,
    *,
    norm: str = "hidden_layer",
) -> nn.Sequential:
    """Build JEPA projector without BatchNorm eval drift and without output LayerNorm rank collapse."""
    if norm == "hidden_layer":
        return nn.Sequential(
            nn.Linear(int(enc_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )
    return build_grow_projector(int(enc_dim), int(hidden_dim), int(latent_dim), norm=norm)


class BidirectionalMQRJEPAWorldModel(nn.Module):
    """Bidirectional JEPA <-> MQR World Model with Unified Non-Canceling Shared Memory ``m_t``."""

    def __init__(
        self,
        cfg: Optional[RouteAP1Config] = None,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or RouteAP1Config()
        c = self.cfg

        self.encoder: nn.Module = (
            encoder
            if encoder is not None
            else build_shared_encoder(in_dim=c.obs_dim, hidden_dim=c.hidden_dim, enc_dim=c.enc_dim)
        )
        self.projector: nn.Module = (
            projector
            if projector is not None
            else build_p1_projector(c.enc_dim, c.hidden_dim, c.latent_dim, norm=c.projector_norm)
        )

        # Stack of GrowableOrthogonalRing modules + shared memory projections B_i + causal gates alpha_i
        self.rings = nn.ModuleList()
        self.ring_projections = nn.ModuleList()
        self.ring_gates = nn.ModuleList()
        self._ring_active_mask: List[bool] = []
        self._ring_names: List[str] = []

        self._append_ring_internal(
            ring_dim=c.ring_dim,
            name="ring_0_base",
            is_base=True,
            init_b_scale=1.0,
            gate_init_bias=c.gate_init_bias,
            surp_in_scale=0.25,
        )

        # Live Dynamics-Surprise Orthogonal Ring + B_dyn projection into unified m_t
        self.surprise_ring = DynamicsSurpriseRing(
            latent_dim=c.latent_dim,
            action_dim=c.action_dim,
            dyn_dim=c.dyn_dim,
            hidden_dim=max(20, c.ring_hidden_dim),
            retention=c.dyn_retention,
            surp_thresh_init=c.dyn_surp_thresh,
        )
        self.dyn_projection = nn.Linear(c.dyn_dim, c.mem_dim, bias=False)
        nn.init.orthogonal_(self.dyn_projection.weight, gain=0.35)
        with torch.no_grad():
            n_imp = min(6, max(c.action_dim * c.action_dim, c.mem_dim // 2))
            self.dyn_projection.weight[c.mem_dim - n_imp :].mul_(0.25)

        # Three Joint Heads Consuming m_t
        self.predictor = BilinearJEPAPredictor(
            latent_dim=c.latent_dim,
            mem_dim=c.mem_dim,
            action_dim=c.action_dim,
            hidden_dim=c.hidden_dim,
        )
        self.value_head = HistoryValueOutcomeHead(
            latent_dim=c.latent_dim,
            mem_dim=c.mem_dim,
            action_dim=c.action_dim,
            hidden_dim=c.hidden_dim,
        )
        self.actor_head = NeuralActionProposalHead(
            latent_dim=c.latent_dim,
            mem_dim=c.mem_dim,
            action_dim=c.action_dim,
            hidden_dim=c.hidden_dim,
        )
        # Self-supervised bounded Lyapunov goal-settle subspace g_omega(z) in (-1, 1)^{goal_align_dim}:
        # aligns settled cube-at-goal latent states z_T with z_g without forcing pusher overlap px == gx!
        g_hid = max(24, c.hidden_dim // 2)
        self.goal_align_head = nn.Sequential(
            nn.Linear(c.latent_dim, g_hid),
            nn.LayerNorm(g_hid),
            nn.GELU(),
            nn.Linear(g_hid, c.goal_align_dim),
            nn.Tanh(),
        )
        # Physics-invariant desired kinematic latent step head T_omega(z_t, z_g) -> z^*_{t+1}
        # (trained purely on nominal expert state pairs (z_t, z_g) -> z_{t+1} with ZERO action/physics inputs!)
        self.ideal_transition_head = nn.Sequential(
            nn.Linear(3 * c.latent_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.latent_dim),
        )

        # Official 3D SADL Loss
        self.sadl = OfficialSADLLoss(
            gamma=c.sadl_gamma,
            rho=c.sadl_rho,
            lambda_d=c.lambda_d,
            lambda_s=c.lambda_s,
            eps=c.sadl_eps,
            demand_type=c.sadl_demand_type,
            sigreg_num_proj=c.sigreg_num_proj,
            sigreg_knots=c.sigreg_knots,
        )

        # Optional ablation-only auxiliary modules (None during normal bidirectional P1/P2 operation!)
        self.separate_b0_readout: Optional[SeparateB0FrozenReadoutHead] = None
        self.open_loop_gauge: Optional[OpenLoopActionGauge] = None

        self._base_param_count = self.parameter_count()
        self._base_runtime_bytes = self.resident_bytes()

    # ------------------------------------------------------------------
    # Capacity, Growth, & Interventions
    # ------------------------------------------------------------------

    @property
    def device(self) -> torch.device:
        return self.rings[0].h0.device

    @property
    def dtype(self) -> torch.dtype:
        return self.rings[0].h0.dtype

    @property
    def n_rings(self) -> int:
        return len(self.rings)

    @property
    def n_active_rings(self) -> int:
        return sum(1 for a in self._ring_active_mask if a)

    def active_ring_mask(self) -> List[bool]:
        return list(self._ring_active_mask)

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        return int(sum(p.numel() for p in self.parameters()))

    def resident_bytes(self) -> int:
        p_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        b_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        return int(p_bytes + b_bytes)

    def capacity_summary(self) -> Dict[str, Any]:
        tot_p = self.parameter_count()
        tot_b = self.resident_bytes()
        b_norms = [float(torch.linalg.norm(proj.weight).item()) for proj in self.ring_projections]
        ortho_errs = [float(r.orthogonality_error()) for r in self.rings]
        return {
            "n_rings": self.n_rings,
            "n_active_rings": self.n_active_rings,
            "ring_names": list(self._ring_names),
            "ring_active_mask": list(self._ring_active_mask),
            "ring_B_fro_norms": b_norms,
            "dyn_B_fro_norm": float(torch.linalg.norm(self.dyn_projection.weight).item()),
            "ring_ortho_errors": ortho_errs,
            "surprise_ring_ortho_error": float(self.surprise_ring.orthogonality_error()),
            "total_params": tot_p,
            "added_params": max(0, tot_p - self._base_param_count),
            "total_runtime_bytes": tot_b,
            "added_runtime_bytes": max(0, tot_b - self._base_runtime_bytes),
        }

    def _append_ring_internal(
        self,
        *,
        ring_dim: int,
        name: str,
        is_base: bool,
        init_b_scale: float,
        gate_init_bias: float,
        surp_in_scale: float,
        routing_bias: float = 0.0,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> int:
        idx = len(self.rings)
        c = self.cfg
        ring = GrowableOrthogonalRing(
            latent_dim=c.latent_dim,
            state_dim=int(ring_dim),
            ring_idx=idx,
            hidden_dim=c.ring_hidden_dim,
            action_dim=c.action_dim,
            param_mode=c.param_mode,
            write_leak=c.write_leak,
            gate_init_bias=float(gate_init_bias),
            deadzone=c.gate_deadzone,
            non_orthogonal=False,
            name=name,
        )
        with torch.no_grad():
            ring.surp_in_scale.fill_(float(surp_in_scale))
            if not is_base:
                # Calibrate deterministic signed event-selective SO(d) latch:
                # - Positive anchor units 16..h_r keep LayerNorm baseline fixed when idle/hold (delta_jepa ~ 0)
                #   so trigger unit 0 is deterministically negative -> g_wr == 0.0, g_rot == 0.0, Q_t == I!
                # - Units 1..15 have constant positive SiLU gate and orthogonal zero-bias linear value projection
                #   on signed delta_jepa (+ novel cue channels), so +surge (slippery), -deficit (heavy),
                #   lateral -y skew, and +/- cue pulses write mutually orthogonal / opposite-sign vectors!
                d_lat = c.latent_dim
                h_r = c.ring_hidden_dim
                if ring.rot_head is not None:
                    ring.base_rot.mul_(0.06)
                    ring.rot_head.weight.mul_(0.08)
                    ring.rot_head.bias.zero_()

                ring.in_gate.weight.zero_()
                ring.in_gate.bias.zero_()
                ring.in_val.weight.zero_()
                ring.in_val.bias.zero_()

                # Unit 0: surprise-norm trigger (strictly below deadzone across ALL nominal steps!)
                ring.in_gate.weight[0, 2 * d_lat] = 6.2
                ring.in_gate.bias[0] = -4.35
                ring.in_val.weight[0, 2 * d_lat] = 6.2
                ring.in_val.bias[0] = 0.55

                # Units 1..16: linear signed innovation encoders in the UNSATURATED regime of tanh!
                n_sig = min(16, h_r - 4)
                ring.in_gate.bias[1:n_sig] = 1.50
                w_dj_orth = torch.empty(n_sig - 1, d_lat)
                nn.init.orthogonal_(w_dj_orth, gain=1.85)
                ring.in_val.weight[1:n_sig, d_lat : 2 * d_lat] = w_dj_orth

                # Units n_sig..h_r: constant positive baseline anchors stabilizing LayerNorm at rest
                ring.in_gate.bias[n_sig:] = 1.40
                ring.in_val.bias[n_sig:] = 1.40

                # Cauchy-Schwarz exact latch on balanced zero-mean h0 = [+1, -1, +1, -1, ...] / sqrt(d):
                # Since |feat_0| <= sqrt(h_r - 1) ~ 4.80 after LayerNorm, (-12.20 + 1.60 * 4.80 + 11.50 * 0.20 = -2.22 < -1.7346)
                # makes it mathematically impossible for t=12 or control steps to ever overwrite a latched probe/cue!
                alt = torch.tensor([1.0 if (j % 2 == 0) else -1.0 for j in range(int(ring_dim))], dtype=ring.h0.dtype)
                h0_bal = alt / math.sqrt(float(ring_dim))
                ring.h0.copy_(h0_bal)
                if ring.rot_head is not None:
                    ring.base_rot.mul_(0.12)
                    ring.rot_head.weight.mul_(0.12)

                ring.wr_gate_head.weight.zero_()
                ring.rot_gate_head.weight.zero_()
                ring.wr_gate_head.weight[:, 0] = 1.60
                ring.wr_gate_head.weight[:, h_r:] = 11.50 * h0_bal.unsqueeze(0)
                ring.rot_gate_head.weight[:, 0] = 0.90
                ring.rot_gate_head.weight[:, h_r:] = 9.50 * h0_bal.unsqueeze(0)
                ring.wr_gate_head.bias.fill_(-12.20)
                ring.rot_gate_head.bias.fill_(-11.80)

                ring.cand_head.weight.zero_()
                ring.cand_head.bias.zero_()
                w_cand = torch.empty(int(ring_dim), n_sig - 1)
                nn.init.orthogonal_(w_cand, gain=1.60)
                ones_u = torch.ones(int(ring_dim), 1, dtype=w_cand.dtype) / math.sqrt(float(ring_dim))
                h0_u = h0_bal.reshape(-1, 1).to(dtype=w_cand.dtype)
                w_cand = w_cand - ones_u @ (ones_u.T @ w_cand)
                w_cand = w_cand - h0_u @ (h0_u.T @ w_cand)
                ring.cand_head.weight[:, 1:n_sig] = w_cand

        proj = nn.Linear(int(ring_dim), c.mem_dim, bias=False)
        with torch.no_grad():
            if is_base:
                proj.weight.zero_()
                n_imp = min(6, max(c.action_dim * c.action_dim, c.mem_dim // 2))
                k_base = min(max(2, c.mem_dim - n_imp), int(ring_dim))
                proj.weight[:k_base, :k_base] = 0.35 * torch.eye(k_base)
            elif init_b_scale == 0.0:
                proj.weight.zero_()
            else:
                nn.init.orthogonal_(proj.weight)
                proj.weight.mul_(float(init_b_scale))

        gate = RingCausalGate(c.latent_dim, int(ring_dim), init_bias=2.0 if is_base else float(routing_bias))
        if device is not None or dtype is not None:
            ring = ring.to(device=device, dtype=dtype)
            proj = proj.to(device=device, dtype=dtype)
            gate = gate.to(device=device, dtype=dtype)

        self.rings.append(ring)
        self.ring_projections.append(proj)
        self.ring_gates.append(gate)
        self._ring_active_mask.append(True)
        self._ring_names.append(str(name))
        return idx

    def grow_ring(
        self,
        ring_dim: Optional[int] = None,
        *,
        name: Optional[str] = None,
        init_b_scale: float = 0.0,
        routing_bias: float = 0.0,
        seed: Optional[int] = None,
    ) -> int:
        """Append a new orthogonal ring with ``B_i = 0`` (bit-exact ``0.0`` insertion disruption)."""
        dev, dt = self.device, self.dtype
        r_dim = int(ring_dim) if ring_dim is not None else int(self.cfg.ring_dim)
        r_name = str(name) if name is not None else f"ring_{len(self.rings)}"
        kwargs = dict(
            ring_dim=r_dim,
            name=r_name,
            is_base=False,
            init_b_scale=float(init_b_scale),
            gate_init_bias=self.cfg.grown_gate_init_bias,
            surp_in_scale=self.cfg.grown_surp_in_scale,
            routing_bias=float(routing_bias),
            device=dev,
            dtype=dt,
        )
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                return self._append_ring_internal(**kwargs)
        return self._append_ring_internal(**kwargs)

    def set_ring_active(self, ring_idx: int, active: bool) -> None:
        idx = int(ring_idx)
        if not 0 <= idx < len(self.rings):
            raise IndexError(f"ring_idx {idx} out of range [0, {len(self.rings)})")
        self._ring_active_mask[idx] = bool(active)

    def attach_separate_b0_readout(self, ring_idx: int = 1, *, seed: Optional[int] = None) -> SeparateB0FrozenReadoutHead:
        """Attach auxiliary direct ring readout for ``grown_ring_B_frozen_zero`` ablation ONLY."""
        dev, dt = self.device, self.dtype
        r_dim = int(self.rings[ring_idx].state_dim)
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                head = SeparateB0FrozenReadoutHead(
                    self.cfg.latent_dim, r_dim, self.cfg.action_dim, ring_idx=ring_idx
                ).to(device=dev, dtype=dt)
        else:
            head = SeparateB0FrozenReadoutHead(
                self.cfg.latent_dim, r_dim, self.cfg.action_dim, ring_idx=ring_idx
            ).to(device=dev, dtype=dt)
        self.separate_b0_readout = head
        return head

    def attach_open_loop_gauge(self) -> OpenLoopActionGauge:
        """Attach zero-init memoryless open-loop affine action calibration for ``open_loop_gauge_only``."""
        gauge = OpenLoopActionGauge(self.cfg.action_dim).to(device=self.device, dtype=self.dtype)
        self.open_loop_gauge = gauge
        return gauge

    @torch.no_grad()
    def reset_predictor_no_refit(self, seed: int = 99991) -> None:
        """Post-training causality intervention: re-initialize ``P_phi`` ONLY with ZERO refitting!"""
        dev, dt = self.device, self.dtype
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            fresh = BilinearJEPAPredictor(
                latent_dim=self.cfg.latent_dim,
                mem_dim=self.cfg.mem_dim,
                action_dim=self.cfg.action_dim,
                hidden_dim=self.cfg.hidden_dim,
            ).to(device=dev, dtype=dt)
        self.predictor.load_state_dict(fresh.state_dict())

    @torch.no_grad()
    def mask_grown_ring_projection(self, ring_idx: int = 1) -> None:
        """Post-training causality intervention: zero out ``B_{ring_idx} <- 0`` with ZERO refitting!"""
        idx = int(ring_idx)
        if not 1 <= idx < len(self.ring_projections):
            raise IndexError(f"Grown ring_idx {idx} out of range [1, {len(self.ring_projections)})")
        self.ring_projections[idx].weight.zero_()

    # ------------------------------------------------------------------
    # Named Parameter Groups & Atomic Snapshots (OGD-Compatible)
    # ------------------------------------------------------------------

    def named_ring_projection_parameters(self, ring_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(ring_idx)
        return [(f"ring_projections.{idx}.{n}", p) for n, p in self.ring_projections[idx].named_parameters()]

    def named_ring_gate_parameters(self, ring_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(ring_idx)
        if idx <= 0:
            return []
        return [(f"ring_gates.{idx}.{n}", p) for n, p in self.ring_gates[idx].named_parameters()]

    def named_ring_internal_parameters(self, ring_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(ring_idx)
        return [(f"rings.{idx}.{n}", p) for n, p in self.rings[idx].named_parameters()]

    def named_predictor_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(f"predictor.{n}", p) for n, p in self.predictor.named_parameters()]

    def named_value_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(f"value_head.{n}", p) for n, p in self.value_head.named_parameters()]

    def named_actor_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(f"actor_head.{n}", p) for n, p in self.actor_head.named_parameters()]

    def named_backbone_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        out = [(f"encoder.{n}", p) for n, p in self.encoder.named_parameters()]
        out.extend((f"projector.{n}", p) for n, p in self.projector.named_parameters())
        return out

    def clone_model(self) -> "BidirectionalMQRJEPAWorldModel":
        return copy.deepcopy(self)

    @torch.no_grad()
    def snapshot_state(self) -> Dict[str, Any]:
        """Exact atomic in-memory snapshot of topology and weights."""
        return {
            "version": 1,
            "ring_specs": [
                (int(r.state_dim), str(self._ring_names[i]), bool(self._ring_active_mask[i]))
                for i, r in enumerate(self.rings)
            ],
            "has_sep_b0": None if self.separate_b0_readout is None else int(self.separate_b0_readout.ring_idx),
            "has_gauge": self.open_loop_gauge is not None,
            "state_dict": {k: v.detach().clone() for k, v in self.state_dict().items()},
        }

    @torch.no_grad()
    def restore_state(self, snap: Dict[str, Any]) -> None:
        """Atomically restore topology and weights from ``snapshot_state()``."""
        if not isinstance(snap, dict) or snap.get("version") != 1:
            raise ValueError("Invalid BidirectionalMQRJEPAWorldModel snapshot")
        dev, dt = self.device, self.dtype
        ring_specs = snap["ring_specs"]
        if len(ring_specs) != len(self.rings) or any(
            int(self.rings[i].state_dim) != r_dim for i, (r_dim, _, _) in enumerate(ring_specs)
        ):
            self.rings = nn.ModuleList()
            self.ring_projections = nn.ModuleList()
            self.ring_gates = nn.ModuleList()
            self._ring_active_mask = []
            self._ring_names = []
            for i, (r_dim, r_name, r_act) in enumerate(ring_specs):
                self._append_ring_internal(
                    ring_dim=r_dim,
                    name=r_name,
                    is_base=(i == 0),
                    init_b_scale=0.0,
                    gate_init_bias=self.cfg.gate_init_bias if i == 0 else self.cfg.grown_gate_init_bias,
                    surp_in_scale=0.25 if i == 0 else self.cfg.grown_surp_in_scale,
                    device=dev,
                    dtype=dt,
                )
                self._ring_active_mask[i] = bool(r_act)
        else:
            for i, (_, r_name, r_act) in enumerate(ring_specs):
                self._ring_names[i] = str(r_name)
                self._ring_active_mask[i] = bool(r_act)

        if snap["has_sep_b0"] is not None and self.separate_b0_readout is None:
            self.attach_separate_b0_readout(int(snap["has_sep_b0"]))
        elif snap["has_sep_b0"] is None:
            self.separate_b0_readout = None

        if snap["has_gauge"] and self.open_loop_gauge is None:
            self.attach_open_loop_gauge()
        elif not snap["has_gauge"]:
            self.open_loop_gauge = None

        sd = {k: v.to(device=dev, dtype=dt) for k, v in snap["state_dict"].items()}
        self.load_state_dict(sd, strict=True)

    # ------------------------------------------------------------------
    # Encoding, Unified Shared Memory Aggregation, & Joint Heads
    # ------------------------------------------------------------------

    def encode(self, obs: torch.Tensor | np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observation ``[..., obs_dim] -> (H [..., enc_dim], Z [..., latent_dim])``."""
        x = torch.as_tensor(obs, device=self.device, dtype=self.dtype)
        lead = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        h_flat = self.encoder(x_flat)
        if isinstance(self.projector, nn.Sequential) and any(isinstance(m, nn.BatchNorm1d) for m in self.projector):
            if self.training and h_flat.shape[0] <= 1:
                was_tr = self.projector.training
                self.projector.eval()
                z_flat = self.projector(h_flat)
                self.projector.train(was_tr)
            else:
                z_flat = self.projector(h_flat)
        else:
            z_flat = self.projector(h_flat)
        return h_flat.reshape(*lead, -1), z_flat.reshape(*lead, -1)

    def aggregate_shared_memory(
        self,
        h_rings: Sequence[torch.Tensor],
        h_dyn: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        *,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Compute unified shared memory:

            ``m_t = B_0 r_{0,t} + B_dyn d_t + sum_{i >= 1} alpha_{i,t} B_i r_{i,t}``

        Returns:
            ``(m_t, m_base, d_t, alpha_rings [B, N], ring_readouts)``
        """
        mask = self._ring_active_mask if active_ring_mask is None else [bool(a) for a in active_ring_mask]
        ring_readouts: List[torch.Tensor] = [self.rings[i].readout(h_rings[i]) for i in range(len(self.rings))]
        d_t = self.surprise_ring.readout(h_dyn)  # h_dyn / (1 + ||h_dyn||_2)

        if mask[0]:
            m_base = self.ring_projections[0](ring_readouts[0])
            a0 = torch.ones(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
        else:
            m_base = torch.zeros(z_t.shape[0], self.cfg.mem_dim, device=z_t.device, dtype=z_t.dtype)
            a0 = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)

        m_total = m_base + self.dyn_projection(d_t)
        alphas: List[torch.Tensor] = [a0]

        for i in range(1, len(self.rings)):
            if i < len(mask) and mask[i]:
                alpha_i = self.ring_gates[i](z_t, delta_jepa, ring_readouts[i])  # [B, 1]
                m_total = m_total + alpha_i * self.ring_projections[i](ring_readouts[i])
                alphas.append(alpha_i)
            else:
                alphas.append(torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype))

        return m_total, m_base, d_t, torch.cat(alphas, dim=-1), ring_readouts

    def predict_next(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 1-step next latent ``P_phi(z_t, m_t, a_t)``."""
        a_in = self.open_loop_gauge.forward_action(a_t) if self.open_loop_gauge is not None else a_t
        return self.predictor(z_t, m_t, a_in)

    def predict_open_loop(
        self,
        z_0: torch.Tensor,
        m_t: torch.Tensor,
        act_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out ``H``-step latent predictions ``z_hat_{1:H} [B, H, latent_dim]``."""
        a_in = self.open_loop_gauge.forward_action(act_seq) if self.open_loop_gauge is not None else act_seq
        return self.predictor.rollout_open_loop(z_0, m_t, a_in)

    def predict_ideal_next(self, z_t: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """Predict desired 1-step kinematic progress state ``z^*_{t+1}`` toward settled ``z_g``."""
        return z_t + self.ideal_transition_head(torch.cat([z_t, z_g, z_t - z_g], dim=-1))

    def predict_value_outcomes(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        a_t: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate ``V_psi(z_t, m_t, z_g, a_t)`` and ``D_psi(z_t, m_t, a_t)``."""
        a_in = self.open_loop_gauge.forward_action(a_t) if self.open_loop_gauge is not None else a_t
        v_log, d_log = self.value_head.forward_logits(z_t, m_t, z_g, a_in)
        if self.separate_b0_readout is not None and ring_readouts is not None:
            r_idx = self.separate_b0_readout.ring_idx
            if r_idx < len(ring_readouts):
                dv, dd = self.separate_b0_readout.forward_value_delta(z_t, ring_readouts[r_idx], z_g, a_in)
                v_log = v_log + dv
                d_log = d_log + dd
        if return_logits:
            return v_log, d_log
        return torch.sigmoid(v_log), torch.sigmoid(d_log)

    def propose_action(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Propose closed-loop action ``pi_theta(z_t, m_t, z_g, a_{t-1}) in [-1, 1]^A``."""
        act = self.actor_head(z_t, m_t, z_g, prev_action)
        if self.separate_b0_readout is not None and ring_readouts is not None:
            r_idx = self.separate_b0_readout.ring_idx
            if r_idx < len(ring_readouts):
                act = (act + self.separate_b0_readout.forward_action_delta(z_t, ring_readouts[r_idx], z_g, prev_action)).clamp(-1.0, 1.0)
        if self.open_loop_gauge is not None:
            act = self.open_loop_gauge.control_action(act)
        return act

    # ------------------------------------------------------------------
    # Causal Step-by-Step & Vectorized Sequence Rollout
    # ------------------------------------------------------------------

    def reset_online_state(self, batch_size: int = 1) -> BidirectionalOnlineState:
        dev, dt = self.device, self.dtype
        h_rings = [r.init_state(batch_size, device=dev, dtype=dt) for r in self.rings]
        h_dyn = self.surprise_ring.init_state(batch_size, device=dev, dtype=dt)
        z_zero = torch.zeros(batch_size, self.cfg.latent_dim, device=dev, dtype=dt)
        m_0, m_base_0, d_0, alpha_0, r_ro = self.aggregate_shared_memory(h_rings, h_dyn, z_zero, z_zero)
        return BidirectionalOnlineState(
            h_rings=h_rings,
            h_dyn=h_dyn,
            d_t=d_0,
            m_t=m_0,
            m_base=m_base_0,
            alpha_rings=alpha_0,
            ring_readouts=r_ro,
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.cfg.action_dim, device=dev, dtype=dt),
            step=0,
        )

    def step_online_rings(
        self,
        obs_t: torch.Tensor | np.ndarray,
        prev_action: torch.Tensor | np.ndarray,
        state: BidirectionalOnlineState,
        *,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, BidirectionalOnlineState, Dict[str, Any]]:
        """Causally advance encoder/projector, surprise ring ``d_t``, all history rings, and unified ``m_t``."""
        dev, dt = self.device, self.dtype
        o_t = torch.as_tensor(obs_t, device=dev, dtype=dt)
        if o_t.ndim == 1:
            o_t = o_t.unsqueeze(0)
        bsz = int(o_t.shape[0])
        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt)
        if pa_t.ndim == 1:
            pa_t = pa_t.unsqueeze(0).expand(bsz, -1)

        h_enc, z_t = self.encode(o_t)

        # Compute causal innovation delta_jepa against base nominal memory B_0 r_{0,t-1}
        # so ring_i's probe detection never self-erases once B_i compensates in P_phi!
        if state.prev_z is None:
            delta_jepa = torch.zeros_like(z_t)
            h_dyn_next = state.h_dyn
            g_dyn = torch.zeros(bsz, 1, device=dev, dtype=dt)
        else:
            z_hat_base = self.predictor(state.prev_z, state.m_base, pa_t)
            delta_jepa = z_t - z_hat_base.detach()
            h_dyn_next, g_dyn = self.surprise_ring.step(state.h_dyn, delta_jepa, pa_t)

        h_prev_list = list(state.h_rings)
        while len(h_prev_list) < len(self.rings):
            new_r = self.rings[len(h_prev_list)]
            h_prev_list.append(new_r.init_state(bsz, device=dev, dtype=dt))

        h_next_list: List[torch.Tensor] = []
        ring_diags: List[Dict[str, torch.Tensor]] = []
        for i, ring in enumerate(self.rings):
            h_i_next, d_i = ring.step(h_prev_list[i], z_t, delta_jepa, prev_action=pa_t)
            h_next_list.append(h_i_next)
            ring_diags.append(d_i)

        m_next, m_base_next, d_next, alpha_next, ring_readouts = self.aggregate_shared_memory(
            h_next_list, h_dyn_next, z_t, delta_jepa, active_ring_mask=active_ring_mask
        )
        next_state = BidirectionalOnlineState(
            h_rings=h_next_list,
            h_dyn=h_dyn_next,
            d_t=d_next,
            m_t=m_next,
            m_base=m_base_next,
            alpha_rings=alpha_next,
            ring_readouts=ring_readouts,
            prev_z=z_t,
            prev_a=pa_t,
            step=state.step + 1,
        )
        return h_enc, z_t, next_state, {
            "delta_jepa": delta_jepa,
            "g_dyn": g_dyn,
            "ring_diags": ring_diags,
        }

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        active_ring_mask: Optional[Sequence[bool]] = None,
        detach_backbone: bool = False,
    ) -> Dict[str, Any]:
        """Differentiable causal sequence rollout across ``[B, T+1, obs_dim]`` and ``[B, T, A]``."""
        bsz, t_obs, _ = obs_seq.shape
        t_act = int(act_seq.shape[1])
        dev, dt = self.device, self.dtype

        if detach_backbone:
            with torch.no_grad():
                h_enc_seq, z_seq = self.encode(obs_seq)
        else:
            h_enc_seq, z_seq = self.encode(obs_seq)

        z_for_rings = z_seq.detach() if detach_backbone else z_seq

        h_rings = [r.init_state(bsz, device=dev, dtype=dt) for r in self.rings]
        h_dyn = self.surprise_ring.init_state(bsz, device=dev, dtype=dt)

        m_list: List[torch.Tensor] = []
        d_list: List[torch.Tensor] = []
        alpha_list: List[torch.Tensor] = []
        delta_list: List[torch.Tensor] = []
        gate_means_per_ring: List[List[torch.Tensor]] = [[] for _ in range(len(self.rings))]
        ro_per_ring: List[List[torch.Tensor]] = [[] for _ in range(len(self.rings))]

        m_base_prev: Optional[torch.Tensor] = None
        for t in range(t_obs):
            z_t = z_for_rings[:, t]
            if t == 0:
                pa_t = torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)
                delta_jepa = torch.zeros_like(z_t)
            else:
                idx_a = min(t - 1, t_act - 1)
                pa_t = act_seq[:, idx_a]
                assert m_base_prev is not None
                z_hat_base = self.predictor(z_for_rings[:, t - 1].detach(), m_base_prev.detach(), pa_t)
                delta_jepa = z_t.detach() - z_hat_base.detach()
                h_dyn, _ = self.surprise_ring.step(h_dyn, delta_jepa, pa_t)

            h_next_rings: List[torch.Tensor] = []
            for i, ring in enumerate(self.rings):
                h_i, diag_i = ring.step(h_rings[i], z_t, delta_jepa, prev_action=pa_t)
                h_next_rings.append(h_i)
                gate_means_per_ring[i].append(diag_i["g_mean"])
            h_rings = h_next_rings

            m_t, m_base_t, d_t, alpha_t, r_ro = self.aggregate_shared_memory(
                h_rings, h_dyn, z_t, delta_jepa, active_ring_mask=active_ring_mask
            )
            m_base_prev = m_base_t
            m_list.append(m_t)
            d_list.append(d_t)
            alpha_list.append(alpha_t)
            delta_list.append(delta_jepa)
            for i in range(len(self.rings)):
                ro_per_ring[i].append(r_ro[i])

        return {
            "h_enc_seq": h_enc_seq,                                         # [B, T+1, enc_dim]
            "z_seq": z_seq,                                                 # [B, T+1, latent_dim]
            "m_seq": torch.stack(m_list, dim=1),                            # [B, T+1, mem_dim]
            "d_seq": torch.stack(d_list, dim=1),                            # [B, T+1, dyn_dim]
            "alpha_seq": torch.stack(alpha_list, dim=1),                    # [B, T+1, N]
            "delta_jepa_seq": torch.stack(delta_list, dim=1),               # [B, T+1, latent_dim]
            "ring_readouts_seq": [torch.stack(r, dim=1) for r in ro_per_ring],  # List[[B, T+1, d_i]]
            "ring_gate_means": [torch.stack(g, dim=1) for g in gate_means_per_ring],
        }

    @torch.no_grad()
    def verify_zero_disruption_insertion(
        self,
        obs_seq: torch.Tensor | np.ndarray,
        act_seq: torch.Tensor | np.ndarray,
        goal_obs: torch.Tensor | np.ndarray,
        *,
        ring_seed: int = 12345,
    ) -> Dict[str, float]:
        """Verify bit-exact ``0.0`` insertion diff on ``m_t``, 1/3/5-step ``z_hat``, ``V_hat``, ``D_hat``, ``pi_hat``, and MPC actions."""
        was_tr = self.training
        self.eval()
        snap = self.snapshot_state()
        try:
            dev, dt = self.device, self.dtype
            o_t = torch.as_tensor(obs_seq, device=dev, dtype=dt)
            if o_t.ndim == 2:
                o_t = o_t.unsqueeze(0)
            a_t = torch.as_tensor(act_seq, device=dev, dtype=dt)
            if a_t.ndim == 2:
                a_t = a_t.unsqueeze(0)
            g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt)
            if g_t.ndim == 1:
                g_t = g_t.unsqueeze(0).expand(o_t.shape[0], -1)

            _, z_g = self.encode(g_t)
            mask = torch.ones(o_t.shape[0], a_t.shape[1], device=dev, dtype=torch.bool)

            # Before growing ring
            roll_before = self.forward_sequence(o_t, a_t)
            m_before = roll_before["m_seq"]
            pred_before = compute_multistep_jepa_errors(self, roll_before["z_seq"], m_before, a_t, mask)
            z_step = roll_before["z_seq"][:, :-1]
            m_step = m_before[:, :-1]
            zg_step = z_g.unsqueeze(1).expand_as(z_step)
            prev_a_step = torch.cat([torch.zeros_like(a_t[:, :1]), a_t[:, :-1]], dim=1)
            v_before, d_before = self.predict_value_outcomes(z_step, m_step, zg_step, a_t)
            pi_before = self.propose_action(z_step, m_step, zg_step, prev_a_step)

            mpc_before = CandidateMPCController(self)
            mpc_act_before, mpc_info_before = mpc_before.evaluate_candidates(
                z_step[:, -1], m_step[:, -1], z_g, prev_a_step[:, -1]
            )

            # Grow ring (B_new == 0)
            new_idx = self.grow_ring(seed=ring_seed)
            b_norm = float(torch.linalg.norm(self.ring_projections[new_idx].weight).item())

            # After growing ring
            roll_after = self.forward_sequence(o_t, a_t)
            m_after = roll_after["m_seq"]
            pred_after = compute_multistep_jepa_errors(self, roll_after["z_seq"], m_after, a_t, mask)
            v_after, d_after = self.predict_value_outcomes(z_step, m_after[:, :-1], zg_step, a_t)
            pi_after = self.propose_action(z_step, m_after[:, :-1], zg_step, prev_a_step)

            mpc_after = CandidateMPCController(self)
            mpc_act_after, mpc_info_after = mpc_after.evaluate_candidates(
                z_step[:, -1], m_after[:, :-1][:, -1], z_g, prev_a_step[:, -1]
            )

            out = {
                "grown_ring_idx": float(new_idx),
                "grown_B_fro_norm": b_norm,
                "max_diff_m_t": float((m_after - m_before).abs().max().item()),
                "max_diff_pred_1": float((pred_after[1][2] - pred_before[1][2]).abs().max().item()),
                "max_diff_pred_3": float((pred_after[3][2] - pred_before[3][2]).abs().max().item()),
                "max_diff_pred_5": float((pred_after[5][2] - pred_before[5][2]).abs().max().item()),
                "max_diff_V": float((v_after - v_before).abs().max().item()),
                "max_diff_D": float((d_after - d_before).abs().max().item()),
                "max_diff_pi": float((pi_after - pi_before).abs().max().item()),
                "max_diff_mpc_scores": float((mpc_info_after["scores"] - mpc_info_before["scores"]).abs().max().item()),
                "max_diff_mpc_action": float((mpc_act_after - mpc_act_before).abs().max().item()),
            }
            out["exact_zero_passed"] = float(
                max(
                    out["grown_B_fro_norm"],
                    out["max_diff_m_t"],
                    out["max_diff_pred_1"],
                    out["max_diff_pred_3"],
                    out["max_diff_pred_5"],
                    out["max_diff_V"],
                    out["max_diff_D"],
                    out["max_diff_pi"],
                    out["max_diff_mpc_scores"],
                    out["max_diff_mpc_action"],
                )
                == 0.0
            )
            return out
        finally:
            self.restore_state(snap)
            self.train(was_tr)


# ---------------------------------------------------------------------------
# Multi-Step (1 / 3 / 5) Open-Loop JEPA Latent Prediction Evaluation & Loss
# ---------------------------------------------------------------------------


def prediction_origin_mask(batch: Dict[str, torch.Tensor], stride: int) -> torch.Tensor:
    """Select [B,T] prediction starts. Sampling never invalidates intervening transitions."""
    if stride < 1:
        raise ValueError("Prediction origin stride must be positive")
    valid = batch["valid_mask"] > 0.5
    positions = torch.arange(valid.shape[1], device=valid.device)
    elapsed = positions[None, :] - batch["control_starts"][:, None]
    return valid & ((elapsed < 0) | (elapsed.remainder(stride) == 0))


def compute_multistep_jepa_errors(
    model: BidirectionalMQRJEPAWorldModel,
    z_seq: torch.Tensor,
    m_seq: torch.Tensor,
    act_seq: torch.Tensor,
    mask: torch.Tensor,
    *,
    origin_mask: Optional[torch.Tensor] = None,
    horizons: Sequence[int] = HORIZONS_135,
    detach_targets: bool = True,
    detach_origins: bool = False,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute recursive open-loop multi-step JEPA prediction errors holding origin ``m_t`` fixed.

    ``mask`` marks physical transitions, excluding padding and simulator resets.
    ``origin_mask`` optionally subsamples starts only. Both have shape [B,T].

    Returns:
        ``{h: (per_episode_mse [B], valid_origin_counts [B], raw_predictions_at_h [N_valid, D_z])}``
    """
    bsz, steps = mask.shape
    mask_b = mask > 0.5
    if origin_mask is not None and origin_mask.shape != mask.shape:
        raise ValueError("origin_mask and mask must have identical [B,T] shape")
    starts = mask_b if origin_mask is None else mask_b & (origin_mask > 0.5)
    batch_idx, start_idx = starts.nonzero(as_tuple=True)
    pred = z_seq[batch_idx, start_idx]
    if detach_origins:
        pred = pred.detach()
    mem = m_seq[batch_idx, start_idx]
    max_h = max(int(h) for h in horizons)
    h_set = {int(h) for h in horizons}
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for h in range(1, max_h + 1):
        if h > 1:
            pos = start_idx + h - 1
            keep = (pos < steps) & mask_b[batch_idx, pos.clamp_max(steps - 1)]
            batch_idx = batch_idx[keep]
            start_idx = start_idx[keep]
            pred = pred[keep]
            mem = mem[keep]
        if batch_idx.numel() == 0:
            z_empty = z_seq.new_zeros(bsz)
            c_empty = torch.zeros(bsz, device=z_seq.device, dtype=torch.long)
            if h in h_set:
                out[h] = (z_empty, c_empty, z_seq.new_zeros(0, z_seq.shape[-1]))
            continue
        pred = model.predict_next(pred, mem, act_seq[batch_idx, start_idx + h - 1])
        if h in h_set:
            tgt = z_seq[batch_idx, start_idx + h]
            if detach_targets:
                tgt = tgt.detach()
            errs = (pred - tgt).pow(2).mean(dim=-1)
            counts = torch.bincount(batch_idx, minlength=bsz)
            sums = errs.new_zeros(bsz).index_add(0, batch_idx, errs)
            out[h] = (sums / counts.clamp_min(1), counts, pred)
    return out


# ---------------------------------------------------------------------------
# Deployment Candidate Action Evaluator (CandidateMPCController - NO ContactServo!)
# ---------------------------------------------------------------------------


def _rotate_2d_actions(act_seq: torch.Tensor, angle_rad: float, gain: float = 1.0) -> torch.Tensor:
    """Rotate 2D action components ``(..., :2)`` by ``angle_rad`` and clamp to ``[-1, 1]``."""
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    out = act_seq.clone()
    ax = act_seq[..., 0]
    ay = act_seq[..., 1]
    out[..., 0] = gain * (ca * ax - sa * ay)
    out[..., 1] = gain * (sa * ax + ca * ay)
    return out.clamp(-1.0, 1.0)


class CandidateMPCController:
    """Deployment short-horizon Candidate Action Evaluator using ``P_phi`` + ``V_psi`` around ``pi_theta``.

    Operates 100% in neural latent space ``(z_t, m_t, z_g)`` with ZERO ``ContactServo`` and ZERO
    privileged simulator coordinates.
    """

    def __init__(
        self,
        model: BidirectionalMQRJEPAWorldModel,
        *,
        horizon: Optional[int] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        self.model = model
        c = model.cfg
        self.horizon = int(horizon if horizon is not None else c.mpc_horizon)
        self.active_ring_mask = None if active_ring_mask is None else tuple(bool(x) for x in active_ring_mask)

    def _apply_candidate_modes(
        self,
        a_base_bc: torch.Tensor,
        a0_unit_b: torch.Tensor,
        step_k: int,
    ) -> torch.Tensor:
        """Transform base policy proposals ``a_base_bc [B, 13, A]`` at imagination step ``step_k``."""
        bsz, _, act_dim = a_base_bc.shape
        out = torch.empty_like(a_base_bc)

        # 0: nominal 1.0x pi_theta
        out[:, 0] = a_base_bc[:, 0]
        # 1: 0.12x ultra-gentle micro-drive (slippery_light low-friction controlled tap!)
        out[:, 1] = (0.12 * a_base_bc[:, 1]).clamp(-1.0, 1.0)
        # 2: 0.28x gentle modulation (slippery_light moderate drive)
        out[:, 2] = (0.28 * a_base_bc[:, 2]).clamp(-1.0, 1.0)
        # 3: active reverse brake -> settle hold
        b3 = -0.50 if step_k == 0 else (-0.20 if step_k == 1 else 0.0)
        out[:, 3] = (b3 * a0_unit_b).clamp(-1.0, 1.0)
        # 4 & 5: stiction-breaking longitudinal high-thrust boost (heavy_sticky stiction break!)
        if act_dim >= 2:
            b4 = a_base_bc[:, 4].clone()
            ax_s = torch.where(b4[:, 0] >= -0.05, torch.ones_like(b4[:, 0]), -torch.ones_like(b4[:, 0]))
            b4[:, 0] = torch.where(b4[:, 0].abs() > 0.08, 0.96 * ax_s, 1.85 * b4[:, 0]).clamp(-1.0, 1.0)
            b4[:, 1] = (1.45 * b4[:, 1]).clamp(-1.0, 1.0)
            out[:, 4] = b4
            b5 = a_base_bc[:, 5].clone()
            b5[:, 0] = (2.35 * b5[:, 0]).clamp(-1.0, 1.0)
            b5[:, 1] = (1.50 * b5[:, 1]).clamp(-1.0, 1.0)
            out[:, 5] = b5
        else:
            out[:, 4] = (1.95 * a_base_bc[:, 4]).clamp(-1.0, 1.0)
            out[:, 5] = (2.40 * a_base_bc[:, 5]).clamp(-1.0, 1.0)

        if act_dim >= 2:
            # 6: exact y-axis reflection [a_x, -a_y] (aniso_lateral_skew gear_ratio_y = -1.0!)
            yf = a_base_bc[:, 6].clone()
            yf[:, 1] = (-1.05 * yf[:, 1]).clamp(-1.0, 1.0)
            out[:, 6] = yf
            # 7: y-reflection + negative y drag bias
            yf_n = a_base_bc[:, 7].clone()
            yf_n[:, 0] = (1.20 * yf_n[:, 0]).clamp(-1.0, 1.0)
            yf_n[:, 1] = (-1.10 * yf_n[:, 1] - 0.25).clamp(-1.0, 1.0)
            out[:, 7] = yf_n
            # 8: y-reflection + positive y drag bias
            yf_p = a_base_bc[:, 8].clone()
            yf_p[:, 0] = (1.20 * yf_p[:, 0]).clamp(-1.0, 1.0)
            yf_p[:, 1] = (-1.10 * yf_p[:, 1] + 0.25).clamp(-1.0, 1.0)
            out[:, 8] = yf_p
            # 9 & 10: +/- 28 deg lateral counter-steer
            out[:, 9] = _rotate_2d_actions(a_base_bc[:, 9], 0.49, gain=1.12)
            out[:, 10] = _rotate_2d_actions(a_base_bc[:, 10], -0.49, gain=1.12)
        else:
            out[:, 6] = (-a_base_bc[:, 6]).clamp(-1.0, 1.0)
            out[:, 7] = (a_base_bc[:, 7] - 0.30).clamp(-1.0, 1.0)
            out[:, 8] = (a_base_bc[:, 8] + 0.30).clamp(-1.0, 1.0)
            out[:, 9] = (1.20 * a_base_bc[:, 9]).clamp(-1.0, 1.0)
            out[:, 10] = (0.75 * a_base_bc[:, 10]).clamp(-1.0, 1.0)

        # 11: 0.55x moderate approach/deceleration drive (avoids unbraked unit-slam near goal!)
        out[:, 11] = (0.55 * a_base_bc[:, 11]).clamp(-1.0, 1.0)
        # 12: zero coast / settle hold
        out[:, 12] = 0.0
        return out

    def _rollout_closed_loop_candidates(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized ``H``-step closed-loop imagination rollout for all ``C = 13`` candidate modes.

        Returns:
            ``(cands [B, 13, H, A], z_pred_seq [B*13, H, D_z])``
        """
        bsz = z_t.shape[0]
        n_c = 13
        h = self.horizon
        act_dim = self.model.cfg.action_dim

        a0_base = self.model.propose_action(z_t, m_t, z_g, prev_action, ring_readouts=ring_readouts)
        a0_norm = torch.linalg.norm(a0_base, dim=-1, keepdim=True).clamp_min(0.22)
        a0_unit_b = (a0_base / a0_norm).clamp(-1.0, 1.0)

        z_cur = z_t.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        m_flat = m_t.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        zg_flat = z_g.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        pa_cur = prev_action.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        ro_flat: Optional[List[torch.Tensor]] = (
            [r.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1) for r in ring_readouts]
            if ring_readouts is not None
            else None
        )

        cand_steps: List[torch.Tensor] = []
        z_steps: List[torch.Tensor] = []
        for k in range(h):
            if k == 0:
                a_raw_bc = a0_base.unsqueeze(1).expand(bsz, n_c, act_dim)
            else:
                a_raw_bc = self.model.propose_action(
                    z_cur, m_flat, zg_flat, pa_cur, ring_readouts=ro_flat
                ).reshape(bsz, n_c, act_dim)
            a_k_bc = self._apply_candidate_modes(a_raw_bc, a0_unit_b, k)
            cand_steps.append(a_k_bc)
            a_k_flat = a_k_bc.reshape(bsz * n_c, act_dim)
            z_cur = self.model.predict_next(z_cur, m_flat, a_k_flat)
            z_steps.append(z_cur)
            pa_cur = a_k_flat

        return torch.stack(cand_steps, dim=2), torch.stack(z_steps, dim=1)

    @torch.no_grad()
    def score_action_sequences(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        cands: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        precomputed_z_pred_flat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Roll out and score ``cands [B, C, H, A]`` via ``P_phi``, ``T_omega``, and ``V_psi``.

        Returns:
            ``(scores [B, C], z_pred_seq [B, C, H, D_z])``
        """
        self.model.eval()
        c = self.model.cfg
        bsz, n_c, h, act_dim = cands.shape

        z_ref_cur = z_t
        z_ideal_steps: List[torch.Tensor] = []
        for _ in range(h):
            z_ref_cur = self.model.predict_ideal_next(z_ref_cur, z_g)
            z_ideal_steps.append(z_ref_cur)
        z_ideal_seq = torch.stack(z_ideal_steps, dim=1)  # [B, H, D_z]
        z_ideal_flat = z_ideal_seq.unsqueeze(1).expand(bsz, n_c, h, -1).reshape(bsz * n_c, h, -1)

        z0_flat = z_t.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        m_flat = m_t.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        zg_flat = z_g.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
        act_flat = cands.reshape(bsz * n_c, h, act_dim)

        ro_flat: Optional[List[torch.Tensor]] = None
        if ring_readouts is not None:
            ro_flat = [
                r.unsqueeze(1).expand(bsz, n_c, -1).reshape(bsz * n_c, -1)
                for r in ring_readouts
            ]

        z_pred_seq = (
            precomputed_z_pred_flat
            if precomputed_z_pred_flat is not None
            else self.model.predict_open_loop(z0_flat, m_flat, act_flat)
        )  # [B*C, H, D_z]
        track_err_sq = (z_pred_seq - z_ideal_flat).pow(2).sum(dim=-1)         # [B*C, H]

        ga_0 = self.model.goal_align_head(z0_flat)                            # [B*C, D_ga]
        ga_g = self.model.goal_align_head(zg_flat)                            # [B*C, D_ga]
        ga_pred = self.model.goal_align_head(z_pred_seq)                      # [B*C, H, D_ga]

        base_dist_sq = (ga_0 - ga_g).pow(2).sum(dim=-1, keepdim=True)         # [B*C, 1]
        zg_3d = zg_flat.unsqueeze(1).expand_as(z_pred_seq)
        ga_g_3d = ga_g.unsqueeze(1).expand_as(ga_pred)
        m_3d = m_flat.unsqueeze(1).expand(bsz * n_c, h, -1)
        ro_3d: Optional[List[torch.Tensor]] = (
            [r.unsqueeze(1).expand(bsz * n_c, h, -1) for r in ro_flat] if ro_flat is not None else None
        )

        dist_sq = (ga_pred - ga_g_3d).pow(2).sum(dim=-1)                      # [B*C, H]
        progress = base_dist_sq - dist_sq
        v_prob, d_prob = self.model.predict_value_outcomes(z_pred_seq, m_3d, zg_3d, act_flat, ring_readouts=ro_3d)
        v_s = v_prob.squeeze(-1)  # [B*C, H]
        d_s = d_prob.squeeze(-1)  # [B*C, H]

        ga_prev_seq = torch.cat([ga_0.unsqueeze(1), ga_pred[:, :-1]], dim=1)
        lat_speed_sq = (ga_pred - ga_prev_seq).pow(2).sum(dim=-1)
        near_goal_w = torch.exp(-c.mpc_overshoot_beta * dist_sq)
        overshoot_pen = near_goal_w * lat_speed_sq

        step_scores = (
            -c.mpc_w_track * track_err_sq
            + c.mpc_w_goal * progress
            + c.mpc_w_value * v_s
            + c.mpc_w_delivery * d_s
            - c.mpc_w_overshoot * overshoot_pen
        )
        disc_weights = torch.tensor(
            [c.mpc_discount ** k for k in range(h)], device=z_t.device, dtype=z_t.dtype
        ).unsqueeze(0)
        scores = (step_scores * disc_weights).sum(dim=-1)

        a_pi_ref = cands[:, 0:1].expand_as(cands).reshape(bsz * n_c, h, act_dim)
        prior_pen = (act_flat - a_pi_ref).pow(2).mean(dim=(-2, -1))
        scores = scores - c.mpc_w_prior * prior_pen
        return scores.reshape(bsz, n_c), z_pred_seq.reshape(bsz, n_c, h, -1)

    @torch.no_grad()
    def evaluate_candidates(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_g: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Roll out and score all ``C`` closed-loop candidates via ``P_phi``, ``T_omega``, and ``V_psi``."""
        self.model.eval()
        bsz = z_t.shape[0]
        cands, z_pred_flat = self._rollout_closed_loop_candidates(
            z_t, m_t, z_g, prev_action, ring_readouts=ring_readouts
        )
        scores_bc, z_pred_4d = self.score_action_sequences(
            z_t, m_t, z_g, cands, ring_readouts=ring_readouts, precomputed_z_pred_flat=z_pred_flat
        )
        best_idx = scores_bc.argmax(dim=-1)  # [B]
        batch_arange = torch.arange(bsz, device=z_t.device)
        best_act = cands[batch_arange, best_idx, 0]  # [B, A]
        return best_act, {
            "candidates": cands,                                      # [B, C, H, A]
            "scores": scores_bc,                                      # [B, C]
            "best_idx": best_idx,                                     # [B]
            "z_pred_seq": z_pred_4d,                                  # [B, C, H, D_z]
            "pi_proposal": cands[:, 0, 0],                            # [B, A]
        }

    def make_policy(
        self,
        goal_obs: np.ndarray | torch.Tensor,
        *,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        candidate_goal_obs: Optional[np.ndarray | torch.Tensor] = None,
        use_direct_actor: bool = False,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Create stateful closed-loop policy ``policy_fn(obs, step, prev_a) -> action`` for ``PushCubeV4Env``."""
        dev, dt = self.model.device, self.model.dtype
        self.model.eval()
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).reshape(1, -1)
        with torch.no_grad():
            _, z_g = self.model.encode(g_t)
            cand_z_g: Optional[torch.Tensor] = None
            if candidate_goal_obs is not None:
                cg_t = torch.as_tensor(candidate_goal_obs, device=dev, dtype=dt)
                _, cand_z_g = self.model.encode(cg_t)  # [K_g, D_z]

        state = self.model.reset_online_state(1)
        if pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
            n_frames = int(pre_o.shape[0])
            if n_frames > 1:
                n_pre = n_frames - 1
                zeros_a = torch.zeros(1, self.model.cfg.action_dim, device=dev, dtype=dt)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                with torch.no_grad():
                    for t_p in range(n_pre):
                        pa_step = zeros_a if (pre_a is None or t_p == 0) else pre_a[min(t_p - 1, pre_a.shape[0] - 1) : min(t_p - 1, pre_a.shape[0] - 1) + 1]
                        _, _, state, _ = self.model.step_online_rings(
                            pre_o[t_p : t_p + 1], pa_step, state, active_ring_mask=self.active_ring_mask
                        )

        holder: Dict[str, Any] = {"state": state, "trace": []}

        @torch.no_grad()
        def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            _, z_t, next_state, _ = self.model.step_online_rings(
                obs_np, prev_a_np, holder["state"], active_ring_mask=self.active_ring_mask
            )
            holder["state"] = next_state
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).reshape(1, -1)

            if cand_z_g is not None:
                best_score = -float("inf")
                best_act_t: Optional[torch.Tensor] = None
                best_goal_k = 0
                for k_g in range(int(cand_z_g.shape[0])):
                    zg_k = cand_z_g[k_g : k_g + 1]
                    if use_direct_actor:
                        a_k = self.model.propose_action(
                            z_t, next_state.m_t, zg_k, pa_t, ring_readouts=next_state.ring_readouts
                        )
                        v_k, _ = self.model.predict_value_outcomes(
                            self.model.predict_next(z_t, next_state.m_t, a_k),
                            next_state.m_t,
                            zg_k,
                            a_k,
                            ring_readouts=next_state.ring_readouts,
                        )
                        sc_k = float(v_k.item())
                    else:
                        a_k, info_k = self.evaluate_candidates(
                            z_t, next_state.m_t, zg_k, pa_t, ring_readouts=next_state.ring_readouts
                        )
                        sc_k = float(info_k["scores"].max().item())
                    if sc_k > best_score or best_act_t is None:
                        best_score = sc_k
                        best_act_t = a_k
                        best_goal_k = k_g
                assert best_act_t is not None
                holder["trace"].append({"step": int(step_idx), "chosen_goal_idx": best_goal_k, "score": best_score})
                return best_act_t[0].detach().cpu().numpy().astype(np.float32)

            if use_direct_actor:
                act_t = self.model.propose_action(
                    z_t, next_state.m_t, z_g, pa_t, ring_readouts=next_state.ring_readouts
                )
                holder["trace"].append({"step": int(step_idx), "best_idx": 0})
                return act_t[0].detach().cpu().numpy().astype(np.float32)

            act_t, info = self.evaluate_candidates(
                z_t, next_state.m_t, z_g, pa_t, ring_readouts=next_state.ring_readouts
            )
            holder["trace"].append(
                {
                    "step": int(step_idx),
                    "best_idx": int(info["best_idx"][0].item()),
                    "top_score": float(info["scores"][0].max().item()),
                }
            )
            return act_t[0].detach().cpu().numpy().astype(np.float32)

        _policy.holder = holder  # type: ignore[attr-defined]
        return _policy


# ---------------------------------------------------------------------------
# Phase-0 Source Training (Joint 3D OfficialSADL + 1/3/5-Step JEPA + Value + Actor)
# ---------------------------------------------------------------------------


def _compute_batch_losses(
    model: BidirectionalMQRJEPAWorldModel,
    batch: Dict[str, torch.Tensor],
    *,
    counterfactual_branches: Optional[Dict[str, torch.Tensor]] = None,
    w_pred: float = 1.0,
    w_value: float = 0.65,
    w_delivery: float = 0.35,
    w_act: float = 1.0,
    w_sadl: float = 1.0,
    w_progress: float = 0.35,
    w_gate_reg: float = 0.01,
    detach_backbone: bool = False,
    include_actor_outcome_reinforce: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute unified multi-step JEPA + SADL + Value/Delivery + Actor losses on a collated batch."""
    obs_seq = batch["obs_seq"]
    act_seq = batch["act_seq"]
    goal_obs = batch["goal_obs"]
    valid_mask = batch["valid_mask"]
    control_mask = batch["control_mask"]
    expert_mask = batch["expert_mask"]
    y_succ = batch["success"]
    y_deliv = batch["delivered"]

    roll = model.forward_sequence(obs_seq, act_seq, detach_backbone=detach_backbone)
    h_seq = roll["h_enc_seq"]
    z_seq = roll["z_seq"]
    m_seq = roll["m_seq"]
    ro_seq = roll["ring_readouts_seq"]

    if detach_backbone:
        with torch.no_grad():
            _, z_g = model.encode(goal_obs)
    else:
        _, z_g = model.encode(goal_obs)

    # 1) Official 3D SADL anti-collapse loss + covariance feature balance (only when backbone is trainable)
    if (not detach_backbone) and w_sadl > 0.0:
        # Padded observations are copies of the terminal state. Only equal-length
        # real trajectories can use a rectangular [B,T,D] regularizer directly.
        keep = valid_mask.bool()
        if not bool(keep.any()):
            raise ValueError("Source regularization needs at least one valid transition")
        l_sadl_raw, sadl_info = model.sadl(h_seq[:, :-1][keep], z_seq[:, :-1][keep])
        l_fb = (
            model.cfg.w_feature_balance * control_feature_balance(
                h_seq[:, :-1], z_seq[:, :-1], control_mask.bool() & keep
            )
            if model.cfg.w_feature_balance > 0.0
            else z_seq.new_zeros(())
        )
        l_sadl = l_sadl_raw + l_fb
    else:
        l_sadl = z_seq.new_zeros(())
        sadl_info = {"eff_rank_h": 0.0, "eff_rank_z": 0.0}

    # 2) Multi-step 1/3/5-step JEPA latent prediction loss across ALL valid physical transitions
    # Detach origin & target latents so P_phi + rings learn exact dynamics without collapsing Z variance!
    if w_pred > 0.0:
        ms_errs = compute_multistep_jepa_errors(
            model,
            z_seq,
            m_seq,
            act_seq,
            valid_mask,
            horizons=HORIZONS_135,
            detach_targets=True,
            detach_origins=True,
        )
        h_weights = {1: 2.2, 3: 1.0, 5: 0.7}
        h_losses: List[torch.Tensor] = []
        w_sum = 0.0
        for h in HORIZONS_135:
            ep_mse, ep_cnt, _ = ms_errs[h]
            has_h = ep_cnt > 0
            if bool(has_h.any()):
                wh = h_weights.get(int(h), 1.0)
                h_losses.append(wh * ep_mse[has_h].mean())
                w_sum += wh
        l_pred = (torch.stack(h_losses).sum() / max(w_sum, 1.0)) if h_losses else z_seq.new_zeros(())

        # Explicit zero-action rest equilibrium consistency (observable from ||a_t|| < 1e-4 & ||z_{t+1}-z_t|| < 1e-4)
        rest_mask = (
            (valid_mask > 0.5)
            & (act_seq.abs().max(dim=-1).values < 1e-4)
            & ((z_seq[:, 1:].detach() - z_seq[:, :-1].detach()).abs().max(dim=-1).values < 1e-4)
        )
        if bool(rest_mask.any()):
            z_rest = z_seq[:, :-1].detach()[rest_mask]
            m_rest = m_seq[:, :-1][rest_mask]
            a_rest = act_seq[rest_mask]
            z_rest_pred = model.predict_next(z_rest, m_rest, a_rest)
            l_pred = l_pred + 1.50 * (z_rest_pred - z_rest).pow(2).mean()

        # Penalize nominal action modulation and sensitivity to memory perturbations.
        # Use realized transitions only, including for the stochastic auxiliary losses.
        if not detach_backbone:
            keep = valid_mask.bool()
            m_live = m_seq[:, :-1][keep]
            l_gauge_nom = (
                model.predictor.act_mem_bilinear(m_live).pow(2).mean()
                + model.predictor.amp_mem_proj(m_live).pow(2).mean()
                + model.predictor.diag_amp_proj(m_live).pow(2).mean()
                + 0.5 * model.predictor.coast_mem_proj(m_live).pow(2).mean()
            )
            z_d = z_seq[:, :-1].detach()[keep]
            m_d = m_live.detach()
            a_d = act_seq[keep]
            a_eff_d = model.predictor.effective_action(m_d, a_d).detach()
            zm_base = z_d if model.predictor.z_to_mem is None else model.predictor.z_to_mem(z_d)
            xi_m = 0.90 * torch.randn_like(m_d)
            mb_0 = torch.tanh(m_d)
            mb_j = torch.tanh(m_d + xi_m)
            dz_0 = model.predictor.mlp(torch.cat([z_d, mb_0, a_eff_d, zm_base * mb_0, model.predictor.act_proj(a_eff_d) * mb_0], dim=-1))
            dz_j = model.predictor.mlp(torch.cat([z_d, mb_j, a_eff_d, zm_base * mb_j, model.predictor.act_proj(a_eff_d) * mb_j], dim=-1))
            l_null_inv = (dz_j - dz_0.detach()).pow(2).mean()

            # Also keep pi_theta's base proposal invariant to pure dynamics-impedance directions of m_t
            # (last 8 dims of m_t, orthogonal to B_0) so dynamics shifts in m_t never corrupt a0_base!
            with torch.no_grad():
                n_imp = min(8, max(model.cfg.action_dim * model.cfg.action_dim + 1, model.cfg.mem_dim // 2))
                xi_imp = torch.zeros_like(m_d)
                xi_imp[..., model.cfg.mem_dim - n_imp :] = 1.15 * torch.randn_like(m_d[..., model.cfg.mem_dim - n_imp :])
            zg_d = z_g.detach().unsqueeze(1).expand_as(z_seq[:, :-1])[keep]
            pa_d = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)[keep]
            pi_0 = model.actor_head(z_d, m_d, zg_d, pa_d).detach()
            pi_j = model.actor_head(z_d, m_d + xi_imp, zg_d, pa_d)
            v_0, d_0 = model.value_head.forward_logits(z_d, m_d, zg_d, a_d)
            v_j, d_j = model.value_head.forward_logits(z_d, m_d + xi_imp, zg_d, a_d)
            l_head_imp_inv = (
                (pi_j - pi_0).pow(2).mean()
                + 0.15 * (v_j - v_0.detach()).pow(2).mean()
                + 0.15 * (d_j - d_0.detach()).pow(2).mean()
            )
            l_pred = l_pred + 0.25 * l_gauge_nom + 0.85 * l_null_inv + 0.75 * l_head_imp_inv

        if counterfactual_branches is not None:
            with torch.no_grad():
                _, cf_z0 = model.encode(counterfactual_branches["obs_t"])
                _, cf_z1 = model.encode(counterfactual_branches["next_obs"])
            cf_m = counterfactual_branches.get("m_t")
            if cf_m is None:
                h0 = [r.init_state(cf_z0.shape[0], device=cf_z0.device, dtype=cf_z0.dtype) for r in model.rings]
                hd0 = model.surprise_ring.init_state(cf_z0.shape[0], device=cf_z0.device, dtype=cf_z0.dtype)
                cf_m, _, _, _, _ = model.aggregate_shared_memory(h0, hd0, cf_z0, torch.zeros_like(cf_z0))
            cf_pred = model.predict_next(cf_z0.detach(), cf_m, counterfactual_branches["action"])
            l_pred = l_pred + 0.75 * (cf_pred - cf_z1.detach()).pow(2).mean()
    else:
        l_pred = z_seq.new_zeros(())

    # 3) History-conditioned Goal-Value & Physical-Delivery BCE losses on control steps (pre & post step)
    z_ctrl = z_seq[:, :-1]
    z_next_true = z_seq[:, 1:]
    m_ctrl = m_seq[:, :-1]
    zg_ctrl = z_g.unsqueeze(1).expand_as(z_ctrl)
    ro_ctrl = [r[:, :-1] for r in ro_seq]
    v_log_pre, d_log_pre = model.predict_value_outcomes(
        z_ctrl, m_ctrl, zg_ctrl, act_seq, ring_readouts=ro_ctrl, return_logits=True
    )
    v_log_post, d_log_post = model.predict_value_outcomes(
        z_next_true, m_ctrl, zg_ctrl, act_seq, ring_readouts=ro_ctrl, return_logits=True
    )
    cm_denom = control_mask.sum().clamp_min(1.0)
    y_succ_exp = y_succ.unsqueeze(1).expand_as(control_mask)
    y_deliv_exp = y_deliv.unsqueeze(1).expand_as(control_mask)

    bce_v = 0.5 * (
        F.binary_cross_entropy_with_logits(v_log_pre.squeeze(-1), y_succ_exp, reduction="none")
        + F.binary_cross_entropy_with_logits(v_log_post.squeeze(-1), y_succ_exp, reduction="none")
    )
    bce_d = 0.5 * (
        F.binary_cross_entropy_with_logits(d_log_pre.squeeze(-1), y_deliv_exp, reduction="none")
        + F.binary_cross_entropy_with_logits(d_log_post.squeeze(-1), y_deliv_exp, reduction="none")
    )
    l_value = (bce_v * control_mask).sum() / cm_denom
    l_deliv = (bce_d * control_mask).sum() / cm_denom

    # Bounded off-policy post-state calibration on V_psi and Lyapunov bowl g_omega (NEVER unbounded margins!)
    l_bowl_offpolicy = z_seq.new_zeros(())
    if (not detach_backbone) and float(expert_mask.sum().item()) > 0.0:
        z_c_det = z_ctrl.detach()
        m_c_det = m_ctrl.detach()
        zg_c_det = zg_ctrl.detach()
        cs_idx = batch["control_starts"].clamp(0, max(0, act_seq.shape[1] - 1))
        init_act = act_seq[torch.arange(act_seq.shape[0], device=act_seq.device), cs_idx]
        init_dir = (init_act / torch.linalg.norm(init_act, dim=-1, keepdim=True).clamp_min(0.20)).unsqueeze(1)

        if act_seq.shape[-1] >= 2:
            a_yf = act_seq.clone()
            a_yf[..., 1] = (-1.15 * act_seq[..., 1] + 0.35 * torch.where(act_seq[..., 1] >= 0, -1.0, 1.0)).clamp(-1.0, 1.0)
            bad_actions = [
                (-0.65 * act_seq).clamp(-1.0, 1.0),                             # reverse brake
                (1.75 * act_seq).clamp(-1.0, 1.0),                              # 1.75x over-boost
                (act_seq + 0.78 * init_dir).clamp(-1.0, 1.0),                   # unbraked near-goal slam/overshoot
                (0.32 * act_seq),                                               # under-thrust / stall
                _rotate_2d_actions(act_seq, 0.52, gain=1.15),                   # +30 deg lateral miss
                _rotate_2d_actions(act_seq, -0.52, gain=1.15),                  # -30 deg lateral miss
                a_yf,                                                           # y-flipped lateral miss
            ]
        else:
            bad_actions = [
                (-0.75 * act_seq).clamp(-1.0, 1.0),
                (1.75 * act_seq).clamp(-1.0, 1.0),
                (act_seq + 0.78 * init_dir).clamp(-1.0, 1.0),
                (0.25 * act_seq),
            ]

        with torch.no_grad():
            z_good_nxt = model.predict_next(z_c_det, m_c_det, act_seq).detach()
            d_cur_ref = torch.linalg.norm(
                model.goal_align_head(z_c_det) - model.goal_align_head(zg_c_det), dim=-1
            ).detach()
        ga_goal_det = model.goal_align_head(zg_c_det).detach()
        d_good_pred = torch.linalg.norm(model.goal_align_head(z_good_nxt) - ga_goal_det, dim=-1)
        d_good_tgt = (d_cur_ref - 0.050).clamp(0.0, 1.25)

        vg_log, _ = model.predict_value_outcomes(z_good_nxt, m_c_det, zg_c_det, act_seq, return_logits=True)
        exp_den = expert_mask.sum().clamp_min(1.0)
        v_off_terms: List[torch.Tensor] = [
            (F.binary_cross_entropy_with_logits(vg_log.squeeze(-1), torch.full_like(d_cur_ref, 0.96), reduction="none") * expert_mask).sum() / exp_den
        ]
        bowl_terms: List[torch.Tensor] = [
            ((d_good_pred - d_good_tgt).pow(2) * expert_mask).sum() / exp_den
        ]
        for a_bad in bad_actions:
            with torch.no_grad():
                z_bad_nxt = model.predict_next(z_c_det, m_c_det, a_bad).detach()
            act_dist = torch.linalg.norm(a_bad - act_seq, dim=-1).clamp(0.0, 1.4)
            vb_log, _ = model.predict_value_outcomes(z_bad_nxt, m_c_det, zg_c_det, a_bad, return_logits=True)
            v_bad_tgt = (0.95 - 0.65 * act_dist).clamp(0.04, 0.90)
            v_off_terms.append(
                (F.binary_cross_entropy_with_logits(vb_log.squeeze(-1), v_bad_tgt, reduction="none") * expert_mask).sum() / exp_den
            )
            d_bad_pred = torch.linalg.norm(model.goal_align_head(z_bad_nxt) - ga_goal_det, dim=-1)
            d_bad_tgt = (d_cur_ref - 0.050 + 0.22 * act_dist).clamp(0.0, 1.35)
            bowl_terms.append(((d_bad_pred - d_bad_tgt).pow(2) * expert_mask).sum() / exp_den)

        l_value = l_value + 0.70 * torch.stack(v_off_terms).mean()
        l_bowl_offpolicy = torch.stack(bowl_terms).mean()

    # 4) Neural Action Proposal Loss (expert steps during Phase 0; factual successful actions ONLY during online adapt)
    prev_a_seq = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)
    if model.training and (not detach_backbone) and model.cfg.prev_action_dropout > 0.0:
        drop = batch.get("drop_previous_action")
        if drop is None:
            drop = torch.rand(control_mask.shape, device=control_mask.device) < model.cfg.prev_action_dropout
        prev_a_in = prev_a_seq.masked_fill(drop.unsqueeze(-1), 0.0)
    else:
        prev_a_in = prev_a_seq

    pi_pred = model.propose_action(z_ctrl, m_ctrl, zg_ctrl, prev_a_in, ring_readouts=ro_ctrl)
    act_sq_err = (pi_pred - act_seq).pow(2).mean(dim=-1)
    if float(expert_mask.sum().item()) > 0.0:
        l_act = (act_sq_err * expert_mask).sum() / expert_mask.sum().clamp_min(1.0)
    elif include_actor_outcome_reinforce:
        # Reinforce factual successful actions ONLY (NEVER adversarial lookahead through trainable m_t!)
        succ_mask = control_mask * y_succ_exp
        l_act = (
            (act_sq_err * succ_mask).sum() / succ_mask.sum().clamp_min(1.0)
            if float(succ_mask.sum().item()) > 0.0
            else z_seq.new_zeros(())
        )
    else:
        l_act = z_seq.new_zeros(())

    # 5) Self-supervised Goal-Settle Subspace g_omega(z) calibration (zero privileged coords!)
    if (not detach_backbone) and w_progress > 0.0 and z_seq.shape[1] > 4:
        ga_seq = model.goal_align_head(z_seq)                # [B, T+1, D_ga]
        ga_g = model.goal_align_head(z_g).unsqueeze(1)       # [B, 1, D_ga]
        d_ga = torch.linalg.norm(ga_seq - ga_g, dim=-1)      # [B, T+1]
        prog_terms: List[torch.Tensor] = []

        succ_ep = y_succ > 0.5
        if bool(succ_ep.any()):
            d_s = d_ga[succ_ep]
            cm_s = control_mask[succ_ep]
            cs_s = batch["control_starts"][succ_ep]
            n_ctrl_s = cm_s.sum(dim=1).clamp_min(1.0)
            end_idx_s = (cs_s + n_ctrl_s.long()).clamp_max(d_s.shape[1] - 1)

            # Calibrate normalized time-to-settle tau_t in [0, 1] along successful trajectories
            t_grid = torch.arange(d_s.shape[1], device=d_s.device, dtype=d_s.dtype).unsqueeze(0)
            tau_s = ((end_idx_s.unsqueeze(1).to(d_s.dtype) - t_grid) / n_ctrl_s.unsqueeze(1)).clamp(0.0, 1.0)
            step_mask_s = (t_grid >= cs_s.unsqueeze(1)) & (t_grid <= end_idx_s.unsqueeze(1))
            prog_terms.append(((d_s - tau_s).pow(2)[step_mask_s]).mean())

            # Strict terminal settle anchor ||g_omega(z_T) - g_omega(z_g)||^2 -> 0 & T_omega(z_T, z_g) == z_T
            d_term_s = d_s[torch.arange(d_s.shape[0], device=d_s.device), end_idx_s]
            prog_terms.append(2.0 * d_term_s.pow(2).mean())

            z_term_s = z_seq[succ_ep][torch.arange(d_s.shape[0], device=d_s.device), end_idx_s].detach()
            zg_term_s = z_g[succ_ep].detach()
            prog_terms.append(2.0 * (model.predict_ideal_next(z_term_s, zg_term_s) - z_term_s).pow(2).mean())

        if float(expert_mask.sum().item()) > 0.0:
            exp_d = expert_mask.sum().clamp_min(1.0)
            z_id1 = model.predict_ideal_next(z_ctrl.detach(), zg_ctrl.detach())
            prog_terms.append(3.0 * ((z_id1 - z_next_true.detach()).pow(2).mean(dim=-1) * expert_mask).sum() / exp_d)
            if z_ctrl.shape[1] > 2:
                exp_2 = expert_mask[:, :-1] * expert_mask[:, 1:]
                if float(exp_2.sum().item()) > 0.0:
                    z_id2 = model.predict_ideal_next(z_id1[:, :-1], zg_ctrl[:, :-1].detach())
                    prog_terms.append(
                        2.0 * ((z_id2 - z_seq[:, 2:].detach()).pow(2).mean(dim=-1) * exp_2).sum() / exp_2.sum().clamp_min(1.0)
                    )

        fail_ep = (y_succ <= 0.5) | (batch["collided"] > 0.5)
        if bool(fail_ep.any()):
            d_f = d_ga[fail_ep]
            cm_f = control_mask[fail_ep]
            cs_f = batch["control_starts"][fail_ep]
            end_idx_f = (cs_f + cm_f.sum(dim=1).long()).clamp_max(d_f.shape[1] - 1)
            d_term_f = d_f[torch.arange(d_f.shape[0], device=d_f.device), end_idx_f]
            prog_terms.append(F.relu(0.75 - d_term_f).pow(2).mean())

        l_prog = (torch.stack(prog_terms).mean() if prog_terms else z_seq.new_zeros(())) + 1.25 * l_bowl_offpolicy
    else:
        l_prog = z_seq.new_zeros(())

    # 6) Mild gate sparsity regularization keeping idle frames inside deadzone
    g_means = [gm[:, :-1][valid_mask.bool()].mean() for gm in roll["ring_gate_means"]]
    l_gate = torch.stack(g_means).mean() if g_means else z_seq.new_zeros(())

    total = (
        float(w_pred) * l_pred
        + float(w_value) * l_value
        + float(w_delivery) * l_deliv
        + float(w_act) * l_act
        + float(w_sadl) * l_sadl
        + float(w_progress) * l_prog
        + float(w_gate_reg) * l_gate
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_pred": float(l_pred.detach().item()),
        "loss_value": float(l_value.detach().item()),
        "loss_delivery": float(l_deliv.detach().item()),
        "loss_act": float(l_act.detach().item()),
        "loss_sadl": float(l_sadl.detach().item()),
        "loss_progress": float(l_prog.detach().item()),
        "eff_rank_h": float(sadl_info.get("eff_rank_h", 0.0)),
        "eff_rank_z": float(sadl_info.get("eff_rank_z", 0.0)),
    }


def train_bidirectional_source_model(
    episodes: Sequence[OnlineEpisodeRecord],
    cfg: Optional[RouteAP1Config] = None,
    *,
    counterfactual_transitions: Optional[Dict[str, np.ndarray]] = None,
    seed: int = 0,
    steps: int = 240,
    batch_size: int = 32,
    lr: float = 3e-3,
    device: str | torch.device = "cpu",
) -> Tuple[BidirectionalMQRJEPAWorldModel, Dict[str, Any]]:
    """Deterministically train Phase-0 nominal ``BidirectionalMQRJEPAWorldModel``."""
    dev = torch.device(device)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))

    c = cfg or RouteAP1Config(obs_dim=int(episodes[0].obs_seq.shape[-1]), action_dim=int(episodes[0].act_seq.shape[-1]))
    model = BidirectionalMQRJEPAWorldModel(c).to(dev)
    model.train()

    # Keep isometric action/amplitude/coasting bilinear basis conditioning intact during Phase-0 nominal training!
    frozen_basis_names = {
        "predictor.act_mem_bilinear.weight",
        "predictor.amp_mem_proj.weight",
        "predictor.diag_amp_proj.weight",
        "predictor.coast_mem_proj.weight",
    }
    # Excluding a tensor from AdamW alone leaves accumulated gradients in the
    # clipping norm. Freeze these basis maps for the entire source phase.
    basis = [p for n, p in model.named_parameters() if n in frozen_basis_names and p.requires_grad]
    for p in basis:
        p.requires_grad_(False)
    decay_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4, "lr": float(lr)},
        ],
        lr=float(lr),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.15)

    cf_tensors: Optional[Dict[str, torch.Tensor]] = None
    if counterfactual_transitions is not None:
        cf_tensors = {
            k: torch.as_tensor(v, device=dev, dtype=torch.float32)
            for k, v in counterfactual_transitions.items()
        }

    rng = np.random.default_rng(int(seed) * 131 + 17)
    # Counterfactual sampling must not change the episode order in the no-prediction arm.
    cf_rng = np.random.default_rng(int(seed) * 131 + 19)
    dropout_rng = torch.Generator(device=dev).manual_seed(int(seed) * 131 + 23)
    n_eps = len(episodes)
    cf_n = int(cf_tensors["obs_t"].shape[0]) if cf_tensors is not None else 0
    t0 = time.perf_counter()
    last_info: Dict[str, float] = {}

    for _step in range(int(steps)):
        idx = rng.choice(n_eps, size=min(int(batch_size), n_eps), replace=n_eps < int(batch_size))
        sub_eps = [episodes[int(i)] for i in idx]
        batch = collate_episode_records(sub_eps, device=dev)
        batch["drop_previous_action"] = (
            torch.rand(batch["control_mask"].shape, device=dev, generator=dropout_rng)
            < c.prev_action_dropout
        )

        cf_sub: Optional[Dict[str, torch.Tensor]] = None
        if cf_tensors is not None and cf_n > 0:
            cf_idx = torch.as_tensor(
                cf_rng.choice(cf_n, size=min(128, cf_n), replace=False), device=dev, dtype=torch.long
            )
            cf_sub = {k: v[cf_idx] for k, v in cf_tensors.items()}

        opt.zero_grad(set_to_none=True)
        loss, last_info = _compute_batch_losses(
            model,
            batch,
            counterfactual_branches=cf_sub,
            w_pred=c.w_pred,
            w_value=c.w_value,
            w_delivery=c.w_delivery,
            w_act=c.w_act,
            w_sadl=c.w_sadl,
            w_progress=c.w_progress,
            w_gate_reg=c.w_gate_reg,
            detach_backbone=False,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(decay_params, 5.0)
        opt.step()
        sched.step()

    for p in basis:
        p.requires_grad_(True)
    model.eval()
    return model, {
        "train_seconds": float(time.perf_counter() - t0),
        "steps": int(steps),
        "final_losses": last_info,
        "capacity": model.capacity_summary(),
    }


# ---------------------------------------------------------------------------
# Two-Stage Protected Ring Adaptation (Stage 1 B_i Warmup + Stage 2 Joint OGD)
# ---------------------------------------------------------------------------


@dataclass
class TwoStageOGDConfig:
    """Configuration for ``two_stage_ogd_ring_adapt``."""

    stage1_steps: int = 14
    stage2_steps: int = 14
    stage1_lr: float = 0.45
    stage2_lr: float = 0.14
    ring_gate_lr_ratio: float = 0.65
    ring_internal_lr_ratio: float = 0.45
    b_unfreeze_eps: float = 0.030
    ogd_max_rank: int = 36
    ogd_tolerance: float = 1e-8
    anchor_batches: int = 1
    anchor_loss_slack: float = 0.055
    max_nominal_action_drift: float = 0.055
    max_nominal_mem_drift: float = 0.220
    max_update_norm: float = 0.85
    max_backtracks: int = 2
    adapt_origin_stride: int = 2
    w_pred: float = 3.80
    w_value: float = 0.25
    w_delivery: float = 0.15
    w_act_reinforce: float = 0.30
    w_nominal_gate_suppress: float = 0.0


@dataclass
class _FrozenRingAdaptCache:
    """Precomputed invariant backbone + frozen-ring tensors for exact fast online ring adaptation."""

    batch: Dict[str, torch.Tensor]
    z_seq: torch.Tensor                  # [B, T+1, D_z]
    z_g: torch.Tensor                    # [B, D_z]
    delta_jepa_seq: torch.Tensor         # [B, T+1, D_z]
    m_other_seq: torch.Tensor            # [B, T+1, D_m] sum of all rings j != ring_idx + B_dyn d_t
    frozen_ring_ro: torch.Tensor         # [B, T+1, d_ring] precomputed when theta_{ring_idx} is frozen
    frozen_gate_mean: torch.Tensor       # scalar mean gate of frozen rings
    other_ro_seq: List[torch.Tensor]     # ring_readouts_seq for all rings (entry ring_idx replaced in Stage 2)


@torch.no_grad()
def _build_frozen_ring_cache(
    model: BidirectionalMQRJEPAWorldModel,
    batch: Dict[str, torch.Tensor],
    ring_idx: int,
) -> _FrozenRingAdaptCache:
    """Precompute frozen encoder/projector + prior rings ``j != ring_idx`` + initial ``r_{ring_idx}``."""
    was_tr = model.training
    model.eval()
    try:
        mask_without = [bool(a) and (j != int(ring_idx)) for j, a in enumerate(model.active_ring_mask())]
        roll = model.forward_sequence(
            batch["obs_seq"], batch["act_seq"], active_ring_mask=mask_without, detach_backbone=True
        )
        _, z_g = model.encode(batch["goal_obs"])
        keep = batch["valid_mask"].bool()
        other_gms = [gm[:, :-1][keep].mean() for j, gm in enumerate(roll["ring_gate_means"])
                     if j != int(ring_idx)]
        gm_base = torch.stack(other_gms).mean() if other_gms else roll["z_seq"].new_zeros(())
        return _FrozenRingAdaptCache(
            batch=batch,
            z_seq=roll["z_seq"].detach(),
            z_g=z_g.detach(),
            delta_jepa_seq=roll["delta_jepa_seq"].detach(),
            m_other_seq=roll["m_seq"].detach(),
            frozen_ring_ro=roll["ring_readouts_seq"][ring_idx].detach(),
            frozen_gate_mean=gm_base.detach(),
            other_ro_seq=[r.detach() for r in roll["ring_readouts_seq"]],
        )
    finally:
        model.train(was_tr)


def _forward_ring_from_cache(
    model: BidirectionalMQRJEPAWorldModel,
    cache: _FrozenRingAdaptCache,
    ring_idx: int,
    *,
    recompute_ring_internal: bool,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor]:
    """Compute ``(m_seq, alpha_i_seq, ro_seq, gate_reg)`` exactly from ``_FrozenRingAdaptCache``."""
    idx = int(ring_idx)
    z_seq = cache.z_seq
    dj_seq = cache.delta_jepa_seq
    if not recompute_ring_internal:
        r_i_seq = cache.frozen_ring_ro
        g_reg = cache.frozen_gate_mean
    else:
        ring = model.rings[idx]
        bsz, t_obs, _ = z_seq.shape
        h_cur = ring.init_state(bsz, device=z_seq.device, dtype=z_seq.dtype)
        ro_steps: List[torch.Tensor] = []
        gm_steps: List[torch.Tensor] = []
        for t in range(t_obs):
            h_cur, d_i = ring.step(h_cur, z_seq[:, t], dj_seq[:, t])
            ro_steps.append(ring.readout(h_cur))
            gm_steps.append(d_i["g_mean"])
        r_i_seq = torch.stack(ro_steps, dim=1)
        # Scale ring_idx gate sparsity by ||B_idx||_F so at B_idx == 0 an unattached ring has exact 0.0 gradient!
        b_scale = min(1.0, float(torch.linalg.norm(model.ring_projections[idx].weight.detach()).item()) / 0.01)
        g_live = torch.stack(gm_steps[:-1], dim=1)[cache.batch["valid_mask"].bool()]
        g_reg = cache.frozen_gate_mean + 0.5 * b_scale * g_live.mean()

    if model.active_ring_mask()[idx]:
        gate_in = torch.cat([z_seq, dj_seq, r_i_seq], dim=-1)
        alpha_i = torch.sigmoid(model.ring_gates[idx].net(gate_in))  # [B, T+1, 1]
        m_seq = cache.m_other_seq + alpha_i * model.ring_projections[idx](r_i_seq)
    else:
        alpha_i = z_seq.new_zeros(z_seq.shape[0], z_seq.shape[1], 1)
        m_seq = cache.m_other_seq

    ro_seq = list(cache.other_ro_seq)
    ro_seq[idx] = r_i_seq
    return m_seq, alpha_i.squeeze(-1), ro_seq, g_reg


def _compute_cached_online_loss(
    model: BidirectionalMQRJEPAWorldModel,
    cache: _FrozenRingAdaptCache,
    ring_idx: int,
    *,
    recompute_ring_internal: bool,
    w_pred: float,
    w_value: float,
    w_delivery: float,
    w_act: float,
    w_gate_reg: float,
    origin_stride: int = 2,
) -> torch.Tensor:
    """Exact online target objective evaluated via ``_FrozenRingAdaptCache``."""
    batch = cache.batch
    act_seq = batch["act_seq"]
    valid_mask = batch["valid_mask"]
    control_mask = batch["control_mask"]
    y_succ = batch["success"]
    y_deliv = batch["delivered"]
    z_seq = cache.z_seq
    z_g = cache.z_g

    m_seq, _alpha_i, ro_seq, l_gate = _forward_ring_from_cache(
        model, cache, ring_idx, recompute_ring_internal=recompute_ring_internal
    )

    if w_pred > 0.0:
        ms_errs = compute_multistep_jepa_errors(
            model, z_seq, m_seq, act_seq, valid_mask,
            origin_mask=prediction_origin_mask(batch, origin_stride),
            horizons=HORIZONS_135, detach_targets=True, detach_origins=True,
        )
        h_losses = [ms_errs[h][0][ms_errs[h][1] > 0].mean() for h in HORIZONS_135 if bool((ms_errs[h][1] > 0).any())]
        l_pred = torch.stack(h_losses).mean() if h_losses else z_seq.new_zeros(())
    else:
        l_pred = z_seq.new_zeros(())

    z_ctrl = z_seq[:, :-1]
    m_ctrl = m_seq[:, :-1]
    zg_ctrl = z_g.unsqueeze(1).expand_as(z_ctrl)
    ro_ctrl = [r[:, :-1] for r in ro_seq]
    v_log, d_log = model.predict_value_outcomes(
        z_ctrl, m_ctrl, zg_ctrl, act_seq, ring_readouts=ro_ctrl, return_logits=True
    )
    cm_denom = control_mask.sum().clamp_min(1.0)
    y_succ_exp = y_succ.unsqueeze(1).expand_as(control_mask)
    y_deliv_exp = y_deliv.unsqueeze(1).expand_as(control_mask)

    # Separate physical transport failure (delivered == 0 -> adapt dynamics via L_pred!) from
    # goal-rule mismatch after clean delivery (delivered == 1 -> adapt goal value via L_value!)
    val_gate_mask = control_mask * (0.03 + 0.97 * y_deliv_exp)
    val_den = val_gate_mask.sum().clamp_min(1.0)
    l_value = (
        F.binary_cross_entropy_with_logits(v_log.squeeze(-1), y_succ_exp, reduction="none") * val_gate_mask
    ).sum() / val_den
    l_deliv = 0.15 * (
        F.binary_cross_entropy_with_logits(d_log.squeeze(-1), y_deliv_exp, reduction="none") * control_mask
    ).sum() / cm_denom

    if w_act > 0.0 and (
        float((control_mask * y_succ_exp).sum().item()) > 0.0 or model.separate_b0_readout is not None
    ):
        prev_a_seq = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)
        pi_pred = model.propose_action(z_ctrl, m_ctrl, zg_ctrl, prev_a_seq, ring_readouts=ro_ctrl)
        act_sq_err = (pi_pred - act_seq).pow(2).mean(dim=-1)
        succ_mask = control_mask * y_succ_exp
        # Strictly reinforce factual successful actions ONLY (never adversarial wishful-thinking on m_t!)
        l_act = (
            (act_sq_err * succ_mask).sum() / succ_mask.sum().clamp_min(1.0)
            if float(succ_mask.sum().item()) > 0.0
            else z_seq.new_zeros(())
        )
    else:
        l_act = z_seq.new_zeros(())

    return (
        float(w_pred) * l_pred
        + float(w_value) * l_value
        + float(w_delivery) * l_deliv
        + float(w_act) * l_act
        + float(w_gate_reg) * l_gate
    )


def _eval_cached_nominal_anchor_metrics(
    model: BidirectionalMQRJEPAWorldModel,
    anc_cache: _FrozenRingAdaptCache,
    ref_pi: torch.Tensor,
    ref_z1: torch.Tensor,
    *,
    ring_idx: int = 1,
    recompute_ring_internal: bool = False,
    w_gate_suppress: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Fast exact nominal anchor loss + shared-memory/action/prediction drift using ``_FrozenRingAdaptCache``."""
    ab = anc_cache.batch
    m_seq, alpha_i, ro_seq, _ = _forward_ring_from_cache(
        model, anc_cache, ring_idx, recompute_ring_internal=recompute_ring_internal
    )
    z_ctrl = anc_cache.z_seq[:, :-1]
    m_ctrl = m_seq[:, :-1]
    m_ref_ctrl = anc_cache.m_other_seq[:, :-1]
    ro_ctrl = [r[:, :-1] for r in ro_seq]
    act_seq = ab["act_seq"]
    cm = ab["control_mask"]
    vm = ab["valid_mask"]
    zg_ctrl = anc_cache.z_g.unsqueeze(1).expand_as(z_ctrl)
    prev_a = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)

    pi_cur = model.propose_action(z_ctrl, m_ctrl, zg_ctrl, prev_a, ring_readouts=ro_ctrl)
    z1_cur = model.predict_next(z_ctrl, m_ctrl, act_seq)

    cm_den = cm.sum().clamp_min(1.0)
    vm_den = vm.sum().clamp_min(1.0)
    mem_drift_sq = ((m_ctrl - m_ref_ctrl).pow(2).mean(dim=-1) * vm).sum() / vm_den
    act_drift_sq = ((pi_cur - ref_pi).pow(2).mean(dim=-1) * cm).sum() / cm_den
    pred_drift_sq = ((z1_cur - ref_z1).pow(2).mean(dim=-1) * vm).sum() / vm_den
    pred_true_sq = ((z1_cur - anc_cache.z_seq[:, 1:]).pow(2).mean(dim=-1) * vm).sum() / vm_den
    act_true_sq = ((pi_cur - act_seq).pow(2).mean(dim=-1) * cm).sum() / cm_den

    gate_pen = (alpha_i[:, :-1].pow(2) * vm).sum() / vm_den if w_gate_suppress > 0.0 else z_ctrl.new_zeros(())
    anchor_loss = (
        pred_true_sq
        + act_true_sq
        + 2.0 * (mem_drift_sq + act_drift_sq + pred_drift_sq)
        + w_gate_suppress * gate_pen
    )
    return anchor_loss, {
        "anchor_loss": float(anchor_loss.detach().item()),
        "mem_drift_l2": float(torch.sqrt(mem_drift_sq.detach().clamp_min(0.0)).item()),
        "act_drift_l2": float(torch.sqrt(act_drift_sq.detach().clamp_min(0.0)).item()),
        "pred_drift_mse": float(pred_drift_sq.detach().item()),
    }


@dataclass
class TwoStageAdaptationResult:
    """Structured telemetry returned by ``two_stage_ogd_ring_adapt`` and single-factor ablations."""

    ring_idx: int
    stage1_steps_run: int
    stage2_steps_run: int
    b_norm_after_stage1: float
    b_norm_final: float
    step0_ring_internal_grad_norm: float
    ogd_rank_total: int
    ogd_max_abs_inner_product: float
    ogd_basis_ortho_error: float
    halfspace_projections: int
    backtracks: int
    rollbacks: int
    nominal_anchor_loss_before: float
    nominal_anchor_loss_after: float
    nominal_action_drift_l2: float
    adapt_ms: float
    control_prediction_windows: Dict[int, int] = field(default_factory=dict)


def _control_windows(batch: Dict[str, torch.Tensor], stride: int) -> Dict[int, int]:
    """Count sampled windows fully contained in valid control transitions."""
    valid = (batch["valid_mask"] > 0.5) & (batch["control_mask"] > 0.5)
    starts = prediction_origin_mask(batch, stride)
    return {
        h: int((valid.unfold(1, h, 1).all(-1) & starts[:, :valid.shape[1] - h + 1]).sum().item())
        if valid.shape[1] >= h else 0
        for h in HORIZONS_135
    }


def _set_trainable_only(model: nn.Module, active_params: Sequence[nn.Parameter]) -> None:
    active_ids = {id(p) for p in active_params}
    for p in model.parameters():
        p.requires_grad_(id(p) in active_ids)


def _eval_nominal_anchor_metrics(
    model: BidirectionalMQRJEPAWorldModel,
    anchor_batch: Dict[str, torch.Tensor],
    ref_pi: torch.Tensor,
    ref_z1: torch.Tensor,
    *,
    ring_idx: int = 1,
    w_gate_suppress: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Differentiable nominal anchor loss + action/prediction drift wrt frozen nominal reference."""
    roll = model.forward_sequence(anchor_batch["obs_seq"], anchor_batch["act_seq"], detach_backbone=True)
    z_ctrl = roll["z_seq"][:, :-1]
    m_ctrl = roll["m_seq"][:, :-1]
    ro_ctrl = [r[:, :-1] for r in roll["ring_readouts_seq"]]
    act_seq = anchor_batch["act_seq"]
    cm = anchor_batch["control_mask"]
    vm = anchor_batch["valid_mask"]

    with torch.no_grad():
        _, z_g = model.encode(anchor_batch["goal_obs"])
    zg_ctrl = z_g.unsqueeze(1).expand_as(z_ctrl)
    prev_a = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)

    pi_cur = model.propose_action(z_ctrl, m_ctrl, zg_ctrl, prev_a, ring_readouts=ro_ctrl)
    z1_cur = model.predict_next(z_ctrl, m_ctrl, act_seq)

    cm_den = cm.sum().clamp_min(1.0)
    vm_den = vm.sum().clamp_min(1.0)
    act_drift_sq = ((pi_cur - ref_pi).pow(2).mean(dim=-1) * cm).sum() / cm_den
    pred_drift_sq = ((z1_cur - ref_z1).pow(2).mean(dim=-1) * vm).sum() / vm_den

    # Nominal loss (non-zero gradient even at B_1 = 0!)
    pred_true_sq = ((z1_cur - roll["z_seq"][:, 1:].detach()).pow(2).mean(dim=-1) * vm).sum() / vm_den
    act_true_sq = ((pi_cur - act_seq).pow(2).mean(dim=-1) * cm).sum() / cm_den

    gate_pen = z_ctrl.new_zeros(())
    if 0 < ring_idx < roll["alpha_seq"].shape[-1] and w_gate_suppress > 0.0:
        alpha_nom = roll["alpha_seq"][:, :-1, ring_idx]
        gate_pen = (alpha_nom.pow(2) * vm).sum() / vm_den

    anchor_loss = pred_true_sq + act_true_sq + 1.5 * (act_drift_sq + pred_drift_sq) + w_gate_suppress * gate_pen
    act_l2 = float(torch.sqrt(act_drift_sq.detach().clamp_min(0.0)).item())
    return anchor_loss, {
        "anchor_loss": float(anchor_loss.detach().item()),
        "act_drift_l2": act_l2,
        "pred_drift_mse": float(pred_drift_sq.detach().item()),
    }


def _register_nominal_ogd_anchors(
    model: BidirectionalMQRJEPAWorldModel,
    ogd: PreconditionedOGDManager,
    nominal_anchors: Sequence[OnlineEpisodeRecord],
    groups: Dict[str, List[Tuple[str, nn.Parameter, float]]],
    *,
    ring_idx: int = 1,
    recompute_ring_internal: bool = False,
    n_batches: int = 1,
    precomputed_cache: Optional[_FrozenRingAdaptCache] = None,
) -> None:
    """Observe nominal output-Jacobian & loss sensitivity gradients into ``PreconditionedOGDManager``.

    Uses a single forward unroll per slice with ``torch.autograd.grad(..., retain_graph=True)`` for
    sub-20ms exact nominal subspace registration even at ``B_i = 0``!
    """
    if (not nominal_anchors and precomputed_cache is None) or not groups:
        return
    dev = model.device
    active_params = [p for items in groups.values() for _, p, _ in items]
    _set_trainable_only(model, active_params)

    if precomputed_cache is not None and int(n_batches) <= 1:
        caches = [precomputed_cache]
    else:
        chunk = max(1, len(nominal_anchors) // max(1, int(n_batches)))
        slices = [
            nominal_anchors[i * chunk : (i + 1) * chunk]
            for i in range(int(n_batches))
            if nominal_anchors[i * chunk : (i + 1) * chunk]
        ] or [nominal_anchors]
        caches = [_build_frozen_ring_cache(model, collate_episode_records(sub_eps, device=dev), ring_idx) for sub_eps in slices]

    for b_idx, sub_cache in enumerate(caches):
        ab = sub_cache.batch
        m_seq, _, ro_seq, _ = _forward_ring_from_cache(
            model, sub_cache, ring_idx, recompute_ring_internal=recompute_ring_internal
        )
        z_c = sub_cache.z_seq[:, :-1]
        m_c = m_seq[:, :-1]
        ro_c = [r[:, :-1] for r in ro_seq]
        zg_c = sub_cache.z_g.unsqueeze(1).expand_as(z_c)
        pa_c = torch.cat([torch.zeros_like(ab["act_seq"][:, :1]), ab["act_seq"][:, :-1]], dim=1)
        cm = ab["control_mask"]
        vm = ab["valid_mask"]
        cm_den = cm.sum().clamp_min(1.0)
        vm_den = vm.sum().clamp_min(1.0)

        pi_c = model.propose_action(z_c, m_c, zg_c, pa_c, ring_readouts=ro_c)
        z1_c = model.predict_next(z_c, m_c, ab["act_seq"])
        idx_y = min(1, pi_c.shape[-1] - 1)

        is_proj_only = (not recompute_ring_internal) and all(k.startswith("ring_proj_") for k in groups)
        scalars: List[torch.Tensor] = []
        if is_proj_only:
            # Register ALL mem_dim canonical coordinate gradients across both staging/approach and contact windows
            # so B_i r_{i, nom}(t) == 0 across the entire nominal trajectory!
            t_mid = min(20, int(vm.shape[1]) // 2)
            vm_early = vm.clone()
            vm_early[:, t_mid:] = 0.0
            vm_late = vm.clone()
            vm_late[:, :t_mid] = 0.0
            den_e = vm_early.sum().clamp_min(1.0)
            den_l = vm_late.sum().clamp_min(1.0)
            for m_k in range(int(m_c.shape[-1])):
                scalars.append((m_c[..., m_k] * vm_early).sum() / den_e)
            for m_k in range(int(m_c.shape[-1])):
                scalars.append((m_c[..., m_k] * vm_late).sum() / den_l)
        else:
            scalars.extend(
                [
                    (pi_c[..., 0] * cm).sum() / cm_den,
                    (pi_c[..., idx_y] * cm).sum() / cm_den,
                ]
            )
            for p_k in range(2):
                gen_m = torch.Generator(device="cpu").manual_seed(7717 + b_idx * 97 + p_k * 13)
                u_m = torch.randn(m_c.shape[-1], generator=gen_m, dtype=torch.float32).to(device=dev, dtype=m_c.dtype)
                u_m = u_m / u_m.norm().clamp_min(1e-8)
                scalars.append(((m_c @ u_m) * vm).sum() / vm_den)

            gen_z = torch.Generator(device="cpu").manual_seed(9109 + b_idx * 37)
            u_dir = torch.randn(z1_c.shape[-1], generator=gen_z, dtype=torch.float32).to(device=dev, dtype=z1_c.dtype)
            u_dir = u_dir / u_dir.norm().clamp_min(1e-8)
            scalars.append(((z1_c @ u_dir) * vm).sum() / vm_den)

        for s_i, sc in enumerate(scalars):
            grads = torch.autograd.grad(
                sc,
                active_params,
                retain_graph=(s_i < len(scalars) - 1),
                allow_unused=True,
            )
            grad_by_id = {id(p): g for p, g in zip(active_params, grads)}
            grouped_entries: Dict[str, List[GradientEntry]] = {}
            for g_key, items in groups.items():
                entries: List[GradientEntry] = []
                has_nz = False
                for name, p, step in items:
                    g_raw = grad_by_id.get(id(p))
                    g = torch.zeros_like(p) if g_raw is None else g_raw.detach().clone()
                    if float(g.abs().max().item()) > 1e-11:
                        has_nz = True
                    entries.append((name, g, step))
                if has_nz:
                    grouped_entries[g_key] = entries
            if grouped_entries:
                ogd.observe_grouped(grouped_entries)


def two_stage_ogd_ring_adapt(
    model: BidirectionalMQRJEPAWorldModel,
    ring_idx: int,
    target_episodes: Sequence[OnlineEpisodeRecord],
    nominal_anchors: Sequence[OnlineEpisodeRecord],
    *,
    cfg: Optional[TwoStageOGDConfig] = None,
    ogd_manager: Optional[PreconditionedOGDManager] = None,
) -> TwoStageAdaptationResult:
    """Two-Stage Protected Unfreezing of Grown Ring ``ring_idx`` into Shared Memory ``m_t``.

    - **Stage 1 (Projection Warmup)**: Freezes backbone, prior rings ``0..ring_idx-1``, surprise ring,
      heads, and ``theta_{ring_idx}``; optimizes ``(B_{ring_idx}, W_{gate, ring_idx})`` under
      ``PreconditionedOGDManager`` + ``project_halfspaces``.
    - **Stage 2 (Joint Protected Ring + Projection Learning)**: Once ``||B_{ring_idx}||_F > eps``,
      registers nominal anchor sensitivities on ``theta_{ring_idx}`` and jointly optimizes
      ``(B_{ring_idx}, W_{gate, ring_idx}, theta_{ring_idx})`` under OGD + halfspace cone +
      nominal behavioral trust-region rollback.
    """
    t0 = time.perf_counter()
    c = cfg or TwoStageOGDConfig()
    idx = int(ring_idx)
    if not 1 <= idx < model.n_rings:
        raise ValueError(f"ring_idx={idx} must refer to a grown ring in [1, {model.n_rings})")

    dev = model.device
    ogd = ogd_manager or PreconditionedOGDManager(
        mode="per_group",
        max_rank=c.ogd_max_rank,
        tolerance=c.ogd_tolerance,
        track_raw_old_grads=True,
        max_tracked_old_grads=max(48, c.ogd_max_rank * 2),
    )

    saved_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    was_tr = model.training
    model.train()
    model.encoder.eval()
    model.projector.eval()

    try:
        tgt_batch = collate_episode_records(target_episodes, device=dev)
        anc_batch = collate_episode_records(nominal_anchors, device=dev)
        tgt_cache = _build_frozen_ring_cache(model, tgt_batch, idx)
        anc_cache = _build_frozen_ring_cache(model, anc_batch, idx)

        # Measure exact step-0 gradient norm on theta_{ring_idx} while B_{ring_idx} == 0 (verifies block == 0.0!)
        _set_trainable_only(
            model,
            [p for _, p in model.named_ring_projection_parameters(idx)]
            + [p for _, p in model.named_ring_gate_parameters(idx)]
            + [p for _, p in model.named_ring_internal_parameters(idx)],
        )
        model.zero_grad(set_to_none=True)
        loss0 = _compute_cached_online_loss(
            model,
            tgt_cache,
            idx,
            recompute_ring_internal=True,
            w_pred=c.w_pred,
            w_value=c.w_value,
            w_delivery=c.w_delivery,
            w_act=c.w_act_reinforce,
            w_gate_reg=model.cfg.w_gate_reg,
            origin_stride=c.adapt_origin_stride,
        )
        loss0.backward()
        step0_ring_grad_sq = sum(
            float(p.grad.detach().double().pow(2).sum().item())
            for _, p in model.named_ring_internal_parameters(idx)
            if p.grad is not None
        )
        step0_ring_grad_norm = math.sqrt(step0_ring_grad_sq)
        model.zero_grad(set_to_none=True)

        # Frozen nominal reference outputs for exact drift & trust-region verification
        with torch.no_grad():
            m_ref_seq, _, ro_ref_seq, _ = _forward_ring_from_cache(
                model, anc_cache, idx, recompute_ring_internal=False
            )
            zc_ref = anc_cache.z_seq[:, :-1]
            mc_ref = m_ref_seq[:, :-1]
            roc_ref = [r[:, :-1] for r in ro_ref_seq]
            zgc_ref = anc_cache.z_g.unsqueeze(1).expand_as(zc_ref)
            pa_ref = torch.cat([torch.zeros_like(anc_batch["act_seq"][:, :1]), anc_batch["act_seq"][:, :-1]], dim=1)
            ref_pi = model.propose_action(zc_ref, mc_ref, zgc_ref, pa_ref, ring_readouts=roc_ref).detach().clone()
            ref_z1 = model.predict_next(zc_ref, mc_ref, anc_batch["act_seq"]).detach().clone()
            anc_loss_init_t, _ = _eval_cached_nominal_anchor_metrics(
                model, anc_cache, ref_pi, ref_z1, ring_idx=idx, recompute_ring_internal=False, w_gate_suppress=c.w_nominal_gate_suppress
            )
            anc_loss_ref = float(anc_loss_init_t.item())

        # Fixed relative step-size ratios per group (OGD preconditioner invariant!)
        proj_group_key = f"ring_proj_{idx}"
        gate_group_key = f"ring_gate_{idx}"
        ring_group_key = f"ring_{idx}"

        def _build_groups(lr_base: float, include_ring_internal: bool) -> Dict[str, List[Tuple[str, nn.Parameter, float]]]:
            g: Dict[str, List[Tuple[str, nn.Parameter, float]]] = {
                proj_group_key: [
                    (n, p, float(lr_base)) for n, p in model.named_ring_projection_parameters(idx)
                ],
                gate_group_key: [
                    (n, p, float(lr_base) * c.ring_gate_lr_ratio) for n, p in model.named_ring_gate_parameters(idx)
                ],
            }
            if include_ring_internal:
                g[ring_group_key] = [
                    (n, p, float(lr_base) * c.ring_internal_lr_ratio)
                    for n, p in model.named_ring_internal_parameters(idx)
                ]
            return g

        max_ogd_ip = 0.0
        hs_proj_count = 0
        backtracks_total = 0
        rollbacks_total = 0

        def _run_protected_step(
            groups: Dict[str, List[Tuple[str, nn.Parameter, float]]],
            *,
            recompute_ring: bool,
            lr_mult: float = 1.0,
        ) -> bool:
            nonlocal max_ogd_ip, hs_proj_count, backtracks_total, rollbacks_total
            active_ps = [p for items in groups.values() for _, p, _ in items]
            _set_trainable_only(model, active_ps)
            param_map = {n: p for items in groups.values() for n, p, _ in items}
            base_tensors = {n: p.detach().clone() for n, p in param_map.items()}

            # Target gradient ONLY on tgt_cache (nominal gate & drift are protected via OGD + halfspace normal below)
            model.zero_grad(set_to_none=True)
            l_tgt = _compute_cached_online_loss(
                model,
                tgt_cache,
                idx,
                recompute_ring_internal=recompute_ring,
                w_pred=c.w_pred,
                w_value=c.w_value,
                w_delivery=c.w_delivery,
                w_act=c.w_act_reinforce,
                w_gate_reg=model.cfg.w_gate_reg,
                origin_stride=c.adapt_origin_stride,
            )
            l_tgt_before = float(l_tgt.detach().item())
            l_tgt.backward()
            nn.utils.clip_grad_norm_(active_ps, 5.0)
            grouped_grads: Dict[str, List[GradientEntry]] = {}
            for gk, items in groups.items():
                raw_gs = [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for _, p, _ in items]
                g_grp_norm = math.sqrt(sum(float(g.double().pow(2).sum().item()) for g in raw_gs))
                # RMS-damped scaling: bold steps when gradient is active, smooth convergence near optimum!
                inv_scale = float(lr_mult) / max(g_grp_norm, 0.035)
                grouped_grads[gk] = [(n, g * inv_scale, s) for (n, _, s), g in zip(items, raw_gs)]

            # Behavioral anchor halfspace normal G_beh * delta >= b_beh (applied in Stage 2; Stage 1 is exact OGD nullspace!)
            hs_normals: Optional[Dict[str, torch.Tensor]] = None
            hs_bounds: Optional[torch.Tensor] = None
            if recompute_ring:
                model.zero_grad(set_to_none=True)
                l_anc_cur, _ = _eval_cached_nominal_anchor_metrics(
                    model,
                    anc_cache,
                    ref_pi,
                    ref_z1,
                    ring_idx=idx,
                    recompute_ring_internal=recompute_ring,
                    w_gate_suppress=c.w_nominal_gate_suppress,
                )
                l_anc_cur.backward()
                hs_normals = {}
                for items in groups.values():
                    for n, p, _ in items:
                        g_a = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                        hs_normals[n] = (-g_a).unsqueeze(0)
                rem_slack = max(0.0, (anc_loss_ref + c.anchor_loss_slack) - float(l_anc_cur.detach().item()))
                hs_bounds = torch.tensor([-0.90 * rem_slack], device=dev, dtype=torch.float64)

            delta_by_name, audit = ogd.compute_protected_step(
                grouped_grads,
                halfspace_normals_by_name=hs_normals,
                halfspace_bounds=hs_bounds,
                use_ogd=True,
                use_halfspaces=bool(recompute_ring),
                max_update_norm=c.max_update_norm,
            )
            max_ogd_ip = max(max_ogd_ip, float(audit["ogd_max_abs_inner_product"]))
            if audit.get("halfspace_projected", False):
                hs_proj_count += 1

            if float(audit["projected_step_norm"]) <= 1e-12:
                return False

            # Trust-region + monotone target-loss backtracking (scalar halving preserves <g_old, delta> == 0 & cone!)
            scale = 1.0
            accepted = False
            for _bt in range(c.max_backtracks + 1):
                with torch.no_grad():
                    for n, p in param_map.items():
                        p.copy_(base_tensors[n] + scale * delta_by_name[n])
                    l_tgt_try = float(
                        _compute_cached_online_loss(
                            model,
                            tgt_cache,
                            idx,
                            recompute_ring_internal=recompute_ring,
                            w_pred=c.w_pred,
                            w_value=c.w_value,
                            w_delivery=c.w_delivery,
                            w_act=c.w_act_reinforce,
                            w_gate_reg=model.cfg.w_gate_reg,
                            origin_stride=c.adapt_origin_stride,
                        ).item()
                    )
                    _, anc_m = _eval_cached_nominal_anchor_metrics(
                        model,
                        anc_cache,
                        ref_pi,
                        ref_z1,
                        ring_idx=idx,
                        recompute_ring_internal=recompute_ring,
                        w_gate_suppress=c.w_nominal_gate_suppress,
                    )
                if (
                    l_tgt_try <= l_tgt_before + 1e-6
                    and anc_m["anchor_loss"] <= anc_loss_ref + c.anchor_loss_slack + 1e-6
                    and anc_m["act_drift_l2"] <= c.max_nominal_action_drift + 1e-6
                    and anc_m.get("mem_drift_l2", 0.0) <= c.max_nominal_mem_drift + 1e-6
                ):
                    accepted = True
                    break
                scale *= 0.5
                backtracks_total += 1

            if not accepted:
                with torch.no_grad():
                    for n, p in param_map.items():
                        p.copy_(base_tensors[n])
                rollbacks_total += 1
                return False
            return True

        # ---------------- STAGE 1: Projection Warmup (theta_{ring_idx} frozen) ----------------
        s1_groups = _build_groups(c.stage1_lr, include_ring_internal=False)
        _register_nominal_ogd_anchors(
            model,
            ogd,
            nominal_anchors,
            {proj_group_key: s1_groups[proj_group_key]},
            ring_idx=idx,
            recompute_ring_internal=False,
            n_batches=c.anchor_batches,
            precomputed_cache=anc_cache,
        )
        s1_run = 0
        gate_anchor_registered = False
        n_s1 = max(1, int(c.stage1_steps))
        for st_i in range(n_s1):
            cos_m = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * float(st_i) / float(n_s1)))
            _run_protected_step(s1_groups, recompute_ring=False, lr_mult=cos_m)
            s1_run += 1
            b_cur = float(torch.linalg.norm(model.ring_projections[idx].weight).item())
            if (not gate_anchor_registered) and b_cur > 1e-4:
                _register_nominal_ogd_anchors(
                    model,
                    ogd,
                    nominal_anchors,
                    {gate_group_key: s1_groups[gate_group_key]},
                    ring_idx=idx,
                    recompute_ring_internal=False,
                    n_batches=c.anchor_batches,
                    precomputed_cache=anc_cache,
                )
                gate_anchor_registered = True

        b_after_s1 = float(torch.linalg.norm(model.ring_projections[idx].weight).item())

        if b_after_s1 < c.b_unfreeze_eps:
            s1_boost = _build_groups(c.stage1_lr * 1.5, include_ring_internal=False)
            for _ in range(3):
                _run_protected_step(s1_boost, recompute_ring=False)
                s1_run += 1
                b_after_s1 = float(torch.linalg.norm(model.ring_projections[idx].weight).item())
                if b_after_s1 >= c.b_unfreeze_eps:
                    break

        # ---------------- STAGE 2: Joint Protected Ring + Projection Learning ----------------
        s2_run = 0
        if b_after_s1 > 1e-5 and int(c.stage2_steps) > 0:
            s2_groups = _build_groups(c.stage2_lr, include_ring_internal=True)
            if not gate_anchor_registered:
                _register_nominal_ogd_anchors(
                    model,
                    ogd,
                    nominal_anchors,
                    {gate_group_key: s2_groups[gate_group_key]},
                    ring_idx=idx,
                    recompute_ring_internal=False,
                    n_batches=c.anchor_batches,
                    precomputed_cache=anc_cache,
                )
            _register_nominal_ogd_anchors(
                model,
                ogd,
                nominal_anchors,
                {ring_group_key: s2_groups[ring_group_key]},
                ring_idx=idx,
                recompute_ring_internal=True,
                n_batches=c.anchor_batches,
                precomputed_cache=anc_cache,
            )
            n_s2 = max(1, int(c.stage2_steps))
            for st_j in range(n_s2):
                cos_m2 = 0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * float(st_j) / float(n_s2)))
                _run_protected_step(s2_groups, recompute_ring=True, lr_mult=cos_m2)
                s2_run += 1

        b_final = float(torch.linalg.norm(model.ring_projections[idx].weight).item())
        with torch.no_grad():
            _, anc_final = _eval_cached_nominal_anchor_metrics(
                model,
                anc_cache,
                ref_pi,
                ref_z1,
                ring_idx=idx,
                recompute_ring_internal=True,
                w_gate_suppress=c.w_nominal_gate_suppress,
            )

        return TwoStageAdaptationResult(
            ring_idx=idx,
            stage1_steps_run=s1_run,
            stage2_steps_run=s2_run,
            b_norm_after_stage1=b_after_s1,
            b_norm_final=b_final,
            step0_ring_internal_grad_norm=step0_ring_grad_norm,
            ogd_rank_total=ogd.total_rank,
            ogd_max_abs_inner_product=max_ogd_ip,
            ogd_basis_ortho_error=ogd.basis_orthogonality_error(),
            halfspace_projections=hs_proj_count,
            backtracks=backtracks_total,
            rollbacks=rollbacks_total,
            nominal_anchor_loss_before=anc_loss_ref,
            nominal_anchor_loss_after=anc_final["anchor_loss"],
            nominal_action_drift_l2=anc_final["act_drift_l2"],
            control_prediction_windows=_control_windows(tgt_batch, c.adapt_origin_stride) if c.w_pred else {},
            adapt_ms=float((time.perf_counter() - t0) * 1e3),
        )
    finally:
        for n, p in model.named_parameters():
            if n in saved_requires:
                p.requires_grad_(saved_requires[n])
        model.train(was_tr)


# ---------------------------------------------------------------------------
# Single-Factor Ablation Adaptation Routines (Matched Step & Objective Budget!)
# ---------------------------------------------------------------------------


def naive_one_stage_ring_adapt(
    model: BidirectionalMQRJEPAWorldModel,
    ring_idx: int,
    target_episodes: Sequence[OnlineEpisodeRecord],
    nominal_anchors: Sequence[OnlineEpisodeRecord],
    *,
    cfg: Optional[TwoStageOGDConfig] = None,
) -> TwoStageAdaptationResult:
    """Single-factor ablation ``grown_ring_naive_1stage_no_ogd``:

    Unfreezes ``(B_1, W_{gate, 1}, theta_{ring_1})`` simultaneously in 1 stage from ``B_1 = 0``
    WITHOUT Stage-1 projection warmup and WITHOUT OGD / halfspace / nominal trust-region protection.
    """
    t0 = time.perf_counter()
    c = cfg or TwoStageOGDConfig()
    idx = int(ring_idx)
    dev = model.device
    saved_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    was_tr = model.training
    model.train()
    model.encoder.eval()
    model.projector.eval()

    try:
        with torch.no_grad():
            model.ring_gates[idx].net.bias.fill_(2.0)

        tgt_batch = collate_episode_records(target_episodes, device=dev)
        anc_batch = collate_episode_records(nominal_anchors, device=dev)
        tgt_cache = _build_frozen_ring_cache(model, tgt_batch, idx)
        anc_cache = _build_frozen_ring_cache(model, anc_batch, idx)

        with torch.no_grad():
            m_ref_seq, _, ro_ref_seq, _ = _forward_ring_from_cache(
                model, anc_cache, idx, recompute_ring_internal=False
            )
            zc_ref = anc_cache.z_seq[:, :-1]
            mc_ref = m_ref_seq[:, :-1]
            roc_ref = [r[:, :-1] for r in ro_ref_seq]
            zgc_ref = anc_cache.z_g.unsqueeze(1).expand_as(zc_ref)
            pa_ref = torch.cat([torch.zeros_like(anc_batch["act_seq"][:, :1]), anc_batch["act_seq"][:, :-1]], dim=1)
            ref_pi = model.propose_action(zc_ref, mc_ref, zgc_ref, pa_ref, ring_readouts=roc_ref).detach().clone()
            ref_z1 = model.predict_next(zc_ref, mc_ref, anc_batch["act_seq"]).detach().clone()
            anc_before_t, _ = _eval_cached_nominal_anchor_metrics(
                model, anc_cache, ref_pi, ref_z1, ring_idx=idx, recompute_ring_internal=False, w_gate_suppress=0.0
            )
            anc_before = float(anc_before_t.item())

        proj_ps = [p for _, p in model.named_ring_projection_parameters(idx)]
        gate_ps = [p for _, p in model.named_ring_gate_parameters(idx)]
        ring_ps = [p for _, p in model.named_ring_internal_parameters(idx)]
        all_ps = proj_ps + gate_ps + ring_ps
        _set_trainable_only(model, all_ps)

        total_steps = int(c.stage1_steps) + int(c.stage2_steps)
        lr_1stage = float(c.stage2_lr)
        step0_grad_norm = 0.0

        for st in range(total_steps):
            model.zero_grad(set_to_none=True)
            loss = _compute_cached_online_loss(
                model,
                tgt_cache,
                idx,
                recompute_ring_internal=True,
                w_pred=c.w_pred,
                w_value=c.w_value,
                w_delivery=c.w_delivery,
                w_act=c.w_act_reinforce,
                w_gate_reg=model.cfg.w_gate_reg,
                origin_stride=c.adapt_origin_stride,
            )
            loss.backward()
            if st == 0:
                sq = sum(float(p.grad.detach().double().pow(2).sum().item()) for p in ring_ps if p.grad is not None)
                step0_grad_norm = math.sqrt(sq)
            nn.utils.clip_grad_norm_(all_ps, 5.0)
            with torch.no_grad():
                for p in proj_ps:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr_1stage)
                for p in gate_ps:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr_1stage * c.ring_gate_lr_ratio)
                for p in ring_ps:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr_1stage * c.ring_internal_lr_ratio)

        b_final = float(torch.linalg.norm(model.ring_projections[idx].weight).item())
        with torch.no_grad():
            _, anc_after = _eval_cached_nominal_anchor_metrics(
                model, anc_cache, ref_pi, ref_z1, ring_idx=idx, recompute_ring_internal=True, w_gate_suppress=0.0
            )

        return TwoStageAdaptationResult(
            ring_idx=idx,
            stage1_steps_run=0,
            stage2_steps_run=total_steps,
            b_norm_after_stage1=0.0,
            b_norm_final=b_final,
            step0_ring_internal_grad_norm=step0_grad_norm,
            ogd_rank_total=0,
            ogd_max_abs_inner_product=0.0,
            ogd_basis_ortho_error=0.0,
            halfspace_projections=0,
            backtracks=0,
            rollbacks=0,
            nominal_anchor_loss_before=anc_before,
            nominal_anchor_loss_after=anc_after["anchor_loss"],
            nominal_action_drift_l2=anc_after["act_drift_l2"],
            adapt_ms=float((time.perf_counter() - t0) * 1e3),
        )
    finally:
        for n, p in model.named_parameters():
            if n in saved_requires:
                p.requires_grad_(saved_requires[n])
        model.train(was_tr)


def frozen_b0_separate_readout_adapt(
    model: BidirectionalMQRJEPAWorldModel,
    ring_idx: int,
    target_episodes: Sequence[OnlineEpisodeRecord],
    *,
    cfg: Optional[TwoStageOGDConfig] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Single-factor ablation ``grown_ring_B_frozen_zero``:

    Keeps ``B_{ring_idx} == 0`` strictly frozen at zero (so ``m_t`` and 1/3/5-step ``P_phi``
    predictions NEVER see the grown ring) and trains ONLY a separate value/action residual readout.
    """
    t0 = time.perf_counter()
    c = cfg or TwoStageOGDConfig()
    idx = int(ring_idx)
    head = model.attach_separate_b0_readout(idx, seed=seed)
    saved_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    was_tr = model.training
    model.train()
    model.encoder.eval()
    model.projector.eval()

    try:
        active_ps = list(head.parameters())
        _set_trainable_only(model, active_ps)
        opt = torch.optim.AdamW(active_ps, lr=2e-2, weight_decay=1e-4)
        tgt_batch = collate_episode_records(target_episodes, device=model.device)
        tgt_cache = _build_frozen_ring_cache(model, tgt_batch, idx)
        total_steps = int(c.stage1_steps) + int(c.stage2_steps)

        for _ in range(total_steps):
            opt.zero_grad(set_to_none=True)
            loss = _compute_cached_online_loss(
                model,
                tgt_cache,
                idx,
                recompute_ring_internal=False,
                w_pred=0.0,
                w_value=c.w_value,
                w_delivery=c.w_delivery,
                w_act=c.w_act_reinforce,
                w_gate_reg=0.0,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(active_ps, 5.0)
            opt.step()

        b_norm = float(torch.linalg.norm(model.ring_projections[idx].weight).item())
        assert b_norm == 0.0, f"B_{idx} must stay exact 0.0 in grown_ring_B_frozen_zero, got {b_norm}"
        return {
            "ring_idx": idx,
            "b_norm_final": b_norm,
            "steps_run": total_steps,
            "adapt_ms": float((time.perf_counter() - t0) * 1e3),
        }
    finally:
        for n, p in model.named_parameters():
            if n in saved_requires:
                p.requires_grad_(saved_requires[n])
        model.train(was_tr)


def open_loop_gauge_adapt(
    model: BidirectionalMQRJEPAWorldModel,
    target_episodes: Sequence[OnlineEpisodeRecord],
    *,
    cfg: Optional[TwoStageOGDConfig] = None,
) -> Dict[str, Any]:
    """Single-factor baseline ``open_loop_gauge_only``: memoryless static affine action calibration."""
    t0 = time.perf_counter()
    c = cfg or TwoStageOGDConfig()
    gauge = model.attach_open_loop_gauge()
    saved_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    was_tr = model.training
    model.train()
    model.encoder.eval()
    model.projector.eval()

    try:
        active_ps = list(gauge.parameters())
        _set_trainable_only(model, active_ps)
        opt = torch.optim.AdamW(active_ps, lr=1.5e-2, weight_decay=1e-4)
        tgt_batch = collate_episode_records(target_episodes, device=model.device)
        with torch.no_grad():
            was_tr_m = model.training
            model.eval()
            roll = model.forward_sequence(tgt_batch["obs_seq"], tgt_batch["act_seq"], detach_backbone=True)
            _, z_g = model.encode(tgt_batch["goal_obs"])
            model.train(was_tr_m)
            model.encoder.eval()
            model.projector.eval()
            z_seq = roll["z_seq"].detach()
            m_seq = roll["m_seq"].detach()
            ro_ctrl = [r[:, :-1].detach() for r in roll["ring_readouts_seq"]]

        act_seq = tgt_batch["act_seq"]
        valid_mask = tgt_batch["valid_mask"]
        control_mask = tgt_batch["control_mask"]
        y_succ_exp = tgt_batch["success"].unsqueeze(1).expand_as(control_mask)
        y_deliv_exp = tgt_batch["delivered"].unsqueeze(1).expand_as(control_mask)
        cm_denom = control_mask.sum().clamp_min(1.0)
        z_ctrl = z_seq[:, :-1]
        m_ctrl = m_seq[:, :-1]
        zg_ctrl = z_g.detach().unsqueeze(1).expand_as(z_ctrl)
        prev_a_seq = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)
        total_steps = int(c.stage1_steps) + int(c.stage2_steps)

        for _ in range(total_steps):
            opt.zero_grad(set_to_none=True)
            ms_errs = compute_multistep_jepa_errors(
                model, z_seq, m_seq, act_seq, valid_mask, horizons=HORIZONS_135, detach_targets=True
            )
            h_losses = [ms_errs[h][0][ms_errs[h][1] > 0].mean() for h in HORIZONS_135 if bool((ms_errs[h][1] > 0).any())]
            l_pred = torch.stack(h_losses).mean() if h_losses else z_seq.new_zeros(())
            v_log, d_log = model.predict_value_outcomes(z_ctrl, m_ctrl, zg_ctrl, act_seq, ring_readouts=ro_ctrl, return_logits=True)
            l_val = (F.binary_cross_entropy_with_logits(v_log.squeeze(-1), y_succ_exp, reduction="none") * control_mask).sum() / cm_denom
            l_del = (F.binary_cross_entropy_with_logits(d_log.squeeze(-1), y_deliv_exp, reduction="none") * control_mask).sum() / cm_denom
            pi_pred = model.propose_action(z_ctrl, m_ctrl, zg_ctrl, prev_a_seq, ring_readouts=ro_ctrl)
            z_next_pi = model.predict_next(z_ctrl, m_ctrl, pi_pred)
            v_pi, _ = model.predict_value_outcomes(z_next_pi, m_ctrl, zg_ctrl, pi_pred, ring_readouts=ro_ctrl)
            l_look = ((((z_next_pi - zg_ctrl).pow(2).mean(dim=-1) - (z_ctrl - zg_ctrl).pow(2).mean(dim=-1)) - 0.35 * v_pi.squeeze(-1)) * control_mask).sum() / cm_denom
            loss = c.w_pred * l_pred + c.w_value * l_val + c.w_delivery * l_del + 0.25 * l_look
            loss.backward()
            nn.utils.clip_grad_norm_(active_ps, 5.0)
            opt.step()

        return {
            "steps_run": total_steps,
            "gauge_fro_norm": float(
                math.sqrt(sum(float(p.detach().double().pow(2).sum().item()) for p in gauge.parameters()))
            ),
            "adapt_ms": float((time.perf_counter() - t0) * 1e3),
        }
    finally:
        for n, p in model.named_parameters():
            if n in saved_requires:
                p.requires_grad_(saved_requires[n])
        model.train(was_tr)

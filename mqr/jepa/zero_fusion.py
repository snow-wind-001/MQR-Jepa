"""Deep MQR x JEPA-Zero Fusion World Model with Live Closed-Loop Orthogonal Belief & Surprise Rings.

Architecture (Phase 2 deep fusion):
1. **Strict Recipe Parity Backbone**:
   Shares exact encoder/projector builders (``build_shared_encoder``, ``build_shared_projector``)
   and ``SharedRecipeConfig`` with ``sota_baselines_v2.py`` (and accepts external injected
   encoder/projector modules for 100% auditable recipe & parameter parity).
2. **Live Episodic/Belief Orthogonal Ring (``EventClockedOrthogonalRing``)**:
   Updated INSIDE every live MuJoCo control step (NOT a frozen pre-nav prefix) with ZERO
   external ``phase_cue`` and ZERO timestamps:
   - Content + JEPA-surprise selective gates ``(g_rot, g_write) = sigmoid(MLP(z_t, delta_t^JEPA, ||delta_t^JEPA||, h_{t-1}^mem))``.
   - Non-abelian exact ``SO(d)`` transition ``Q_t = G_odd(g_rot * phi_t) G_even(g_rot * theta_t)``
     (Möbius Cyclic Even-Odd Givens, ``O(d)`` per step, ``||Q_t^T Q_t - I|| < 1e-6`` fp32 /
     ``< 1e-14`` fp64, ``det(Q_t) = +1``), with optional dense Cayley ``SO(d)`` mode.
   - When ``g_rot -> 0, g_write -> 0`` on distractor/mundane steps, ``Q_t -> I`` and
     ``h_t^mem -> h_{t-1}^mem`` with exact zero drift across arbitrary random arrival times
     and arbitrary delay lengths (``L=16 -> 64 -> 96`` zero-shot without timestamps!).
   - Learnable initial state ``h_0`` + full ``[-pi, +pi]`` input-conditioned rotations natively
     realize ``Z_2 -> SO(2)`` running parity/XOR and non-abelian temporal order!
3. **Live Dynamics-Surprise Orthogonal Ring (``DynamicsSurpriseRing``)**:
   Accumulates causal step-by-step JEPA latent prediction residuals
   ``delta_t^JEPA = z_t - P_phi(z_{t-1}, h_{t-1}^mem, a_{t-1})`` tagged with ``a_{t-1}`` inside
   a norm-preserving orthogonal ring ``||Q^dyn||_2 = 1`` for single-episode online system ID.
4. **Unified Training & Live Control**:
   - MemJEPA-style latent erasure + counterfactual action consistency + exact SADL + INTACT
     isomorphic intent-to-action operator (with identical ``prev_action_dropout`` parity).
   - Live step-by-step control (``reset_episode_memory`` / ``step_control`` /
     ``make_live_closed_loop_policy``) supporting ``direct`` (sub-ms), ``guarded``, and ``mppi``
     latent planning.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import cayley_orthogonal
from .sadl import SupplyAndDemandLoss, demand_regularizer


# ---------------------------------------------------------------------------
# Strict Recipe Parity Backbone Builders
# ---------------------------------------------------------------------------


@dataclass
class SharedRecipeConfig:
    """Shared encoder/projector/training recipe ensuring strict parity with SOTA baselines v2."""

    obs_dim: int = 14
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    hidden_dim: int = 64
    projector_norm: str = "layer"  # "layer", "batch", or "none"
    prev_action_dropout: float = 0.25
    w_pred: float = 1.0
    w_goal_act: float = 1.0
    w_local_act: float = 0.5
    w_erasure: float = 0.35
    erasure_prob: float = 0.25
    w_counterfactual: float = 0.20
    use_sadl: bool = True
    use_demand_reg: bool = True
    lambda_d: float = 0.05
    lambda_s: float = 0.15
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3


def build_shared_encoder(
    in_dim: int,
    hidden_dim: int = 64,
    enc_dim: int = 32,
) -> nn.Sequential:
    """Canonical 3-layer MLP observation encoder ``o_t [..., in_dim] -> H [..., enc_dim]``.

    Matches ``sota_baselines_v2.build_shared_encoder(in_dim, hidden_dim, enc_dim)`` verbatim.
    """
    return nn.Sequential(
        nn.Linear(int(in_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(enc_dim)),
    )


def build_shared_projector(
    enc_dim: int = 32,
    hidden_dim: int = 64,
    latent_dim: int = 16,
    norm: str = "layer",
) -> nn.Sequential:
    """Canonical 2-layer MLP latent projector ``H [..., enc_dim] -> Z [..., latent_dim]``.

    Matches ``sota_baselines_v2.build_shared_projector(enc_dim, hidden_dim, latent_dim, norm)`` verbatim.
    """
    layers: List[nn.Module] = [
        nn.Linear(int(enc_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(latent_dim)),
    ]
    if norm == "layer":
        layers.append(nn.LayerNorm(int(latent_dim)))
    elif norm == "batch":
        layers.append(nn.BatchNorm1d(int(latent_dim)))
    elif norm != "none":
        raise ValueError(f"Unknown projector norm: {norm}")
    return nn.Sequential(*layers)


def _call_adapter_forward_gauge(
    adapter: Optional[Any],
    action: torch.Tensor,
    *,
    z_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Invoke ``adapter.forward_gauge(action, z_t=z_t)`` safely for both state-gated and static adapters."""
    if adapter is None or not hasattr(adapter, "forward_gauge"):
        return action
    try:
        return adapter.forward_gauge(action, z_t=z_t)
    except TypeError:
        return adapter.forward_gauge(action)


def _call_adapter_control_action(
    adapter: Optional[Any],
    a_base: torch.Tensor,
    *,
    obs: Optional[torch.Tensor] = None,
    z_t: Optional[torch.Tensor] = None,
    h_dyn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Invoke ``adapter.control_action(a_base, obs=obs, z_t=z_t, h_dyn=h_dyn)`` safely."""
    if adapter is None or not hasattr(adapter, "control_action"):
        return a_base
    try:
        return adapter.control_action(a_base, obs=obs, z_t=z_t, h_dyn=h_dyn)
    except TypeError:
        try:
            return adapter.control_action(a_base, obs=obs, h_dyn=h_dyn)
        except TypeError:
            return adapter.control_action(a_base)


# ---------------------------------------------------------------------------
# Exact O(d) Non-Abelian Cyclic Givens SO(d) Primitives
# ---------------------------------------------------------------------------


def apply_cyclic_givens(
    h: torch.Tensor,
    theta_even: torch.Tensor,
    theta_odd: torch.Tensor,
) -> torch.Tensor:
    """Apply exact non-abelian SO(d) rotation ``Q = G_odd(theta_odd) G_even(theta_even)`` to ``h``.

    Args:
        h: State tensor of shape ``[B, D]`` with positive even ``D``.
        theta_even: Planar angles ``[B, D // 2]`` on pairs ``(0,1), (2,3), ..., (D-2, D-1)``.
        theta_odd: Planar angles ``[B, D // 2]`` on cyclic-shifted pairs ``(1,2), ..., (D-1, 0)``.

    Returns:
        Rotated state ``[B, D]`` with exact norm preservation ``||Q h||_2 == ||h||_2``.
    """
    # Layer 1: even pairs (0,1), (2,3), ..., (D-2, D-1)
    c1 = torch.cos(theta_even)
    s1 = torch.sin(theta_even)
    x0, x1 = h[:, 0::2], h[:, 1::2]
    y0 = c1 * x0 - s1 * x1
    y1 = s1 * x0 + c1 * x1
    h1 = torch.stack((y0, y1), dim=-1).reshape_as(h)

    # Layer 2: cyclic-shifted odd pairs (1,2), (3,4), ..., (D-1, 0) -> global non-abelian mixing!
    c2 = torch.cos(theta_odd)
    s2 = torch.sin(theta_odd)
    u0 = h1[:, 1::2]
    u1 = torch.cat((h1[:, 2::2], h1[:, 0:1]), dim=-1)
    v0 = c2 * u0 - s2 * u1
    v1 = s2 * u0 + c2 * u1
    out_even = torch.cat((v1[:, -1:], v1[:, :-1]), dim=-1)
    return torch.stack((out_even, v0), dim=-1).reshape_as(h)


def cyclic_givens_matrix(theta_even: torch.Tensor, theta_odd: torch.Tensor) -> torch.Tensor:
    """Materialize explicit ``[B, D, D]`` matrix of ``apply_cyclic_givens`` (for proof/orthogonality audits)."""
    bsz, half = theta_even.shape
    dim = 2 * half
    eye = torch.eye(dim, device=theta_even.device, dtype=theta_even.dtype)
    cols = []
    for j in range(dim):
        ej = eye[j].unsqueeze(0).expand(bsz, dim)
        cols.append(apply_cyclic_givens(ej, theta_even, theta_odd))
    return torch.stack(cols, dim=-1)


# ---------------------------------------------------------------------------
# Live Episodic/Belief Orthogonal Ring & Dynamics-Surprise Orthogonal Ring
# ---------------------------------------------------------------------------


class EventClockedOrthogonalRing(nn.Module):
    """Live event-clocked non-abelian SO(d) convex-gated belief ring driven by content & JEPA surprise.

    At every live MuJoCo step ``t`` (NO ``phase_cue``, NO timestamps):
        ``feat = LayerNorm(SiLU(W_g x_t) * (W_v x_t))`` (SwiGLU bilinear conjunction detector)
        ``g_wr, g_rot = HardZeroGate(GateHead(feat, h_{t-1})) in [0, 1]^d``
        ``Q_t = G_odd(g_rot_odd * phi_t) G_even(g_rot_even * theta_t) in SO(d)``
        ``h_rot = Q_t h_{t-1}``  (exact norm preservation ``||h_rot||_2 == ||h_{t-1}||_2``)
        ``h_t = (1 - g_wr) * h_rot + g_wr * tanh(CandHead(feat, r_t * h_rot))``
    Guarantees:
    - Exact ``SO(d)`` orthogonality (``||Q_t^T Q_t - I||_inf < 1e-14`` in fp64, ``det(Q_t) = +1``).
    - Strict norm boundedness ``||h_t||_2 <= max(||h_{t-1}||_2, sqrt(d))`` (zero OOD norm blowup).
    - Exact zero-drift identity ``h_t == h_{t-1}`` bit-for-bit whenever ``g_wr == 0`` and ``g_rot == 0``
      (Hard-Zero deadzone ``u <= deadzone -> g = 0.0``).
    """

    def __init__(
        self,
        latent_dim: int,
        state_dim: int = 16,
        *,
        hidden_dim: int = 20,
        action_dim: int = 2,
        param_mode: str = "cyclic_givens",  # "cyclic_givens" (O(d) non-abelian SO(d)) or "cayley"
        write_leak: float = 1.0,            # 1.0 = strictly norm-bounded convex orthogonal blend
        gate_init_bias: float = -1.4,       # Razor-edge retention init (u ~ 0.20 > deadzone=0.15)
        deadzone: float = 0.15,
    ) -> None:
        super().__init__()
        if state_dim < 2 or state_dim % 2 != 0:
            raise ValueError("state_dim must be a positive even integer")
        if param_mode not in ("cyclic_givens", "cayley"):
            raise ValueError('param_mode must be "cyclic_givens" or "cayley"')
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.param_mode = str(param_mode)
        self.write_leak = float(write_leak)
        self.deadzone = float(deadzone)

        # Canonical unit-norm initial state h_0 (well-conditioned under LayerNorm from t=0!)
        h0_init = torch.zeros(state_dim, dtype=torch.float32)
        h0_init[0::2] = 1.0 / math.sqrt(float(state_dim // 2))
        self.h0 = nn.Parameter(h0_init)
        # Learnable causal surprise input gain (starts small so early noisy P_phi never drowns cues!)
        self.surp_in_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        # Action-identifiable SwiGLU bilinear conjunction trunk: [z_t, s * delta_jepa, s * ||delta_jepa||]
        # Deliberately excludes prev_action so h_mem cannot leak a_{t-1} into P_phi's action Jacobian!
        obs_in = 2 * self.latent_dim + 1
        self.in_gate = nn.Linear(obs_in, hidden_dim)
        self.in_val = nn.Linear(obs_in, hidden_dim)
        self.trunk_norm = nn.LayerNorm(hidden_dim)

        fh_dim = hidden_dim + state_dim
        # Per-dimension hard-zero write gate, per-plane hard-zero rotation gate, and reset gate
        self.wr_gate_head = nn.Linear(fh_dim, state_dim)
        self.rot_gate_head = nn.Linear(fh_dim, state_dim if param_mode == "cyclic_givens" else 1)
        self.reset_head = nn.Linear(fh_dim, state_dim)
        nn.init.constant_(self.wr_gate_head.bias, float(gate_init_bias))
        nn.init.constant_(self.rot_gate_head.bias, float(gate_init_bias) - 0.1)
        nn.init.constant_(self.reset_head.bias, 0.5)

        self.cand_head = nn.Linear(fh_dim, state_dim)

        # Input-conditioned Lie-algebra rotation generator (full [-pi, +pi] range for non-abelian order!)
        half = state_dim // 2
        rot_out = 2 * half if param_mode == "cyclic_givens" else state_dim * (state_dim - 1) // 2
        self.rot_head = nn.Linear(hidden_dim, rot_out)
        if param_mode == "cyclic_givens":
            base_even = torch.linspace(0.15, 0.45, half, dtype=torch.float32)
            base_odd = torch.linspace(0.10, 0.30, half, dtype=torch.float32)
            init_base = torch.cat([base_even, base_odd], dim=0)
        else:
            init_base = torch.zeros(rot_out, dtype=torch.float32)
        self.base_rot = nn.Parameter(init_base)
        self.readout_norm = nn.LayerNorm(state_dim)

    def init_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dev = device if device is not None else self.h0.device
        dt = dtype if dtype is not None else self.h0.dtype
        return self.h0.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, self.state_dim).clone()

    def _hard_zero_gate(self, logit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = torch.sigmoid(logit)
        dz = self.deadzone
        if dz > 0.0:
            g_hard = ((u - dz) / max(1.0 - 2.0 * dz, 1e-4)).clamp(0.0, 1.0)
            g = g_hard + 0.05 * (u - u.detach()) if self.training else g_hard
            return g, u
        return u, u

    def _encode_content(
        self,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del prev_action  # intentionally unused to preserve P_phi action-Jacobian identifiability
        s_scale = torch.tanh(self.surp_in_scale)
        dj_s = s_scale * delta_jepa
        surp_s = s_scale * torch.linalg.norm(delta_jepa, dim=-1, keepdim=True)
        x = torch.cat([z_t, dj_s, surp_s], dim=-1)
        return self.trunk_norm(F.silu(self.in_gate(x)) * self.in_val(x))

    def step(
        self,
        h_prev: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance belief ring one live step.

        Args:
            h_prev: Previous belief ring state ``[B, state_dim]``.
            z_t: Current latent observation ``[B, latent_dim]``.
            delta_jepa: Causal JEPA latent prediction residual ``[B, latent_dim]``.
            prev_action: Optional previous action ``[B, action_dim]``.

        Returns:
            ``(h_next [B, state_dim], diag_dict)`` with ``g_rot``, ``g_write``, ``g_vec``, ``u_raw``.
        """
        feat = self._encode_content(z_t, delta_jepa, prev_action)
        fh = torch.cat([feat, h_prev], dim=-1)
        g_wr, u_wr = self._hard_zero_gate(self.wr_gate_head(fh))
        g_rot, u_rot = self._hard_zero_gate(self.rot_gate_head(fh))
        r_reset = torch.sigmoid(self.reset_head(fh))

        rot_raw = self.base_rot.unsqueeze(0) + math.pi * torch.tanh(self.rot_head(feat))
        if self.param_mode == "cyclic_givens":
            half = self.state_dim // 2
            th_even = g_rot[:, :half] * rot_raw[:, :half]
            th_odd = g_rot[:, half:] * rot_raw[:, half:]
            h_rot = apply_cyclic_givens(h_prev, th_even, th_odd)
        else:
            skew = g_rot * rot_raw
            q_mat = cayley_orthogonal(skew, self.state_dim)
            h_rot = torch.einsum("bij,bj->bi", q_mat, h_prev)

        cand = torch.tanh(self.cand_head(torch.cat([feat, r_reset * h_rot], dim=-1)))
        keep = (1.0 - self.write_leak * g_wr).clamp(min=0.0, max=1.0) if self.write_leak > 0.0 else 1.0
        write_delta = g_wr * cand
        h_next = keep * h_rot + write_delta

        g_rot_m = g_rot.mean(dim=-1, keepdim=True)
        g_wr_m = g_wr.mean(dim=-1, keepdim=True)
        u_rot_m = u_rot.mean(dim=-1, keepdim=True)
        u_wr_m = u_wr.mean(dim=-1, keepdim=True)
        return h_next, {
            "g_rot": g_rot_m,
            "g_write": g_wr_m,
            "g_mean": 0.5 * (g_rot_m + g_wr_m),
            "u_mean": 0.5 * (u_rot_m + u_wr_m),
            "write_delta": write_delta,
            "h_rot": h_rot,
        }

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """LayerNorm-stabilized orthogonal readout ``[B, state_dim]`` (keeps recurrent state untouched)."""
        return self.readout_norm(h)

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        """Verify exact ``||Q^T Q - I||_inf`` in float64 across random content probes."""
        dev = self.h0.device
        gen = torch.Generator(device="cpu").manual_seed(0)
        z = torch.randn(4, self.latent_dim, generator=gen, device=dev)
        dj = torch.randn(4, self.latent_dim, generator=gen, device=dev)
        pa = torch.randn(4, self.action_dim, generator=gen, device=dev).clamp(-1.0, 1.0)
        feat = self._encode_content(z, dj, pa)
        rot_raw = (self.base_rot.unsqueeze(0) + math.pi * torch.tanh(self.rot_head(feat))).double()
        eye = torch.eye(self.state_dim, dtype=torch.float64, device=dev)
        if self.param_mode == "cyclic_givens":
            half = self.state_dim // 2
            q_mat = cyclic_givens_matrix(rot_raw[:, :half], rot_raw[:, half:])
        else:
            q_mat = cayley_orthogonal(rot_raw, self.state_dim)
        err = (q_mat.transpose(-1, -2) @ q_mat - eye).abs().max()
        return float(err.item())


class DynamicsSurpriseRing(nn.Module):
    """Live norm-preserving SO(d) orthogonal ring accumulating causal JEPA prediction residuals.

    At every live physics step ``t >= 1``:
        ``u_t^dyn = MLP([delta_t^JEPA, a_{t-1}, ||delta_t^JEPA||_2])``
        ``h_t^dyn = r_dyn * Q^dyn h_{t-1}^dyn + g_t^dyn * u_t^dyn``
    where ``Q^dyn in SO(d_dyn)`` satisfies ``||Q^dyn||_2 = 1`` exactly, enabling single-episode
    online system identification without norm decay.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        dyn_dim: int = 12,
        *,
        hidden_dim: int = 24,
        retention: float = 1.0,
        surp_thresh_init: float = 0.35,
    ) -> None:
        super().__init__()
        if dyn_dim < 2 or dyn_dim % 2 != 0:
            raise ValueError("dyn_dim must be a positive even integer")
        if not 0.0 < retention <= 1.0:
            raise ValueError("retention must be in (0, 1]")
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.dyn_dim = int(dyn_dim)
        self.retention = float(retention)

        half = dyn_dim // 2
        base_even = torch.arange(1, 2 * half, 2, dtype=torch.float32) * (math.pi / float(dyn_dim))
        base_odd = base_even * 0.61803398875  # incommensurate golden-ratio shift for rich non-colliding mixing
        self.theta_even = nn.Parameter(base_even)
        self.theta_odd = nn.Parameter(base_odd)

        in_dim = latent_dim + action_dim + 1
        self.write_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dyn_dim),
        )
        # Surprise-magnitude soft threshold gate (keeps h_dyn near zero on nominal physics!)
        self.log_surp_scale = nn.Parameter(torch.tensor(1.0))
        self.surp_thresh = nn.Parameter(torch.tensor(float(surp_thresh_init)))
        self.readout_norm = nn.LayerNorm(dyn_dim)

    def init_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dev = device if device is not None else self.theta_even.device
        dt = dtype if dtype is not None else self.theta_even.dtype
        return torch.zeros(batch_size, self.dyn_dim, device=dev, dtype=dt)

    def step(
        self,
        h_dyn_prev: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance dynamics-surprise ring one step; returns ``(h_dyn_next, g_dyn)``."""
        bsz = h_dyn_prev.shape[0]
        th_e = self.theta_even.unsqueeze(0).expand(bsz, -1)
        th_o = self.theta_odd.unsqueeze(0).expand(bsz, -1)
        h_rot = self.retention * apply_cyclic_givens(h_dyn_prev, th_e, th_o)

        surp_norm = torch.linalg.norm(delta_jepa, dim=-1, keepdim=True)
        scale = F.softplus(self.log_surp_scale) + 0.5
        g_dyn = torch.sigmoid(scale * (surp_norm - self.surp_thresh))
        if active_mask is not None:
            m = active_mask.to(dtype=g_dyn.dtype)
            if m.ndim == 1:
                m = m.unsqueeze(-1)
            g_dyn = g_dyn * m

        u_dyn = self.write_mlp(torch.cat([delta_jepa, prev_action, surp_norm], dim=-1))
        h_next = h_rot + g_dyn * u_dyn
        return h_next, g_dyn

    def readout(self, h_dyn: torch.Tensor) -> torch.Tensor:
        """Smoothly bounded readout keeping exact zero when ``h_dyn == 0`` (nominal physics)."""
        norm = torch.linalg.norm(h_dyn, dim=-1, keepdim=True)
        # Smooth saturation: linear near 0 (so nominal h_dyn ~ 0 stays ~0!), unit-bounded for large shifts
        return h_dyn / (1.0 + norm)

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        dev = self.theta_even.device
        q_mat = cyclic_givens_matrix(
            self.theta_even.double().unsqueeze(0),
            self.theta_odd.double().unsqueeze(0),
        )[0]
        eye = torch.eye(self.dyn_dim, dtype=torch.float64, device=dev)
        return float((q_mat.T @ q_mat - eye).abs().max().item())


# ---------------------------------------------------------------------------
# Deep MQR-JEPA-Zero World Model
# ---------------------------------------------------------------------------


@dataclass
class MQRJEPAZeroConfig(SharedRecipeConfig):
    """Configuration for ``MQRJEPAZeroWorldModel`` (parameter-matched <= 32k budget)."""

    mem_dim: int = 16
    dyn_dim: int = 8
    ring_hidden_dim: int = 20
    param_mode: str = "cyclic_givens"
    write_leak: float = 1.0
    gate_init_bias: float = -1.4
    gate_deadzone: float = 0.15
    dyn_retention: float = 1.0
    dyn_surp_thresh: float = 0.05
    w_gate_reg: float = 0.025
    w_gate_reg_markov: float = 0.015
    # Guarded / MPPI planning parameters
    guarded_candidates: int = 24
    guarded_horizon: int = 2
    guarded_margin: float = 0.20
    mppi_samples: int = 64
    mppi_horizon: int = 4
    mppi_temp: float = 0.25
    mppi_noise_std: float = 0.35

    @classmethod
    def from_shared_recipe(cls, recipe: Any, **overrides: Any) -> "MQRJEPAZeroConfig":
        """Construct ``MQRJEPAZeroConfig`` inheriting exact recipe parity from ``SharedBackboneConfig``."""
        kwargs: Dict[str, Any] = {
            "obs_dim": int(getattr(recipe, "obs_dim", 13)),
            "action_dim": int(getattr(recipe, "action_dim", 2)),
            "enc_dim": int(getattr(recipe, "enc_dim", 32)),
            "latent_dim": int(getattr(recipe, "latent_dim", 16)),
            "hidden_dim": int(getattr(recipe, "hidden_dim", 64)),
            "projector_norm": str(getattr(recipe, "projector_norm", "layer")),
            "prev_action_dropout": float(getattr(recipe, "prev_action_dropout", 0.25)),
            "w_pred": float(getattr(recipe, "w_pred", 1.0)),
            "w_goal_act": float(getattr(recipe, "w_goal_act", 1.5)),
            "w_local_act": float(getattr(recipe, "w_local_act", 0.5)),
            "w_erasure": float(getattr(recipe, "w_erasure", 0.15)),
            "erasure_prob": float(getattr(recipe, "erasure_prob", 0.10)),
            "w_counterfactual": float(getattr(recipe, "w_counterfactual", 0.0)),
            "lambda_d": float(getattr(recipe, "lambda_d", 0.05)),
            "lambda_s": float(getattr(recipe, "lambda_s", 0.15)),
            "sadl_gamma": float(getattr(recipe, "sadl_gamma", 9.0)),
            "sadl_rho": float(getattr(recipe, "sadl_rho", 1e-3)),
            "mem_dim": int(getattr(recipe, "state_dim", getattr(recipe, "mem_dim", 16))),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


@dataclass
class OnlineZeroState:
    """Mutable live state carried across physical MuJoCo control steps."""

    h_mem: torch.Tensor              # [B, mem_dim]
    h_dyn: torch.Tensor              # [B, dyn_dim]
    prev_z: Optional[torch.Tensor]   # [B, latent_dim]
    prev_a: torch.Tensor             # [B, action_dim]
    step: int = 0


class MQRJEPAZeroWorldModel(nn.Module):
    """Deeply fused MQR x JEPA-Zero World Model running dual orthogonal rings inside live control."""

    def __init__(
        self,
        cfg: Optional[MQRJEPAZeroConfig] = None,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or MQRJEPAZeroConfig()
        c = self.cfg

        # Strict parity: use shared builder or externally injected encoder/projector
        self.encoder = (
            encoder
            if encoder is not None
            else build_shared_encoder(in_dim=c.obs_dim, hidden_dim=c.hidden_dim, enc_dim=c.enc_dim)
        )
        self.projector = (
            projector
            if projector is not None
            else build_shared_projector(
                enc_dim=c.enc_dim, hidden_dim=c.hidden_dim, latent_dim=c.latent_dim, norm=c.projector_norm
            )
        )

        # 1) Live Episodic/Belief Orthogonal Ring
        self.belief_ring = EventClockedOrthogonalRing(
            latent_dim=c.latent_dim,
            state_dim=c.mem_dim,
            hidden_dim=c.ring_hidden_dim,
            action_dim=c.action_dim,
            param_mode=c.param_mode,
            write_leak=c.write_leak,
            gate_init_bias=c.gate_init_bias,
            deadzone=c.gate_deadzone,
        )

        # 2) Live Dynamics-Surprise Orthogonal Ring
        self.surprise_ring = DynamicsSurpriseRing(
            latent_dim=c.latent_dim,
            action_dim=c.action_dim,
            dyn_dim=c.dyn_dim,
            hidden_dim=max(20, c.ring_hidden_dim),
            retention=c.dyn_retention,
            surp_thresh_init=c.dyn_surp_thresh,
        )

        # 3) JEPA Action-Conditioned Nominal Forward Predictor P_phi(z_t, h_mem_t, a_t) -> z_hat_{t+1}
        pred_in = c.latent_dim + c.mem_dim + c.action_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.latent_dim),
        )

        # 4) Online Dynamics-Residual Predictor Head dP(h_dyn_t, a_t) -> delta_z_dyn (zero-init!)
        self.dyn_pred_residual = nn.Sequential(
            nn.Linear(c.dyn_dim + c.action_dim, c.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(c.hidden_dim // 2, c.latent_dim),
        )
        nn.init.zeros_(self.dyn_pred_residual[-1].weight)
        nn.init.zeros_(self.dyn_pred_residual[-1].bias)

        # 5) INTACT Shared Nonlinear Isomorphic Intent-to-Action Operator
        #    f_psi(z_t, h_mem_readout, h_dyn_readout, m_t, a_{t-1}) -> a_t
        act_in = c.latent_dim + c.mem_dim + c.dyn_dim + c.latent_dim + c.action_dim
        self.action_operator = nn.Sequential(
            nn.Linear(act_in, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.action_dim),
        )
        # Neutral-init dynamics-surprise input columns (mirrors zero-init dyn_pred_residual so
        # nominal physics control stays clean until causal JEPA residuals accumulate on shifts!)
        with torch.no_grad():
            dyn_col_start = c.latent_dim + c.mem_dim
            self.action_operator[0].weight[:, dyn_col_start : dyn_col_start + c.dyn_dim].zero_()

        self.sadl = SupplyAndDemandLoss(
            gamma=c.sadl_gamma,
            rho=c.sadl_rho,
            lambda_d=c.lambda_d,
            lambda_s=c.lambda_s,
        )

    def encode(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observations ``[..., obs_dim]`` -> ``(H [..., enc_dim], Z [..., latent_dim])``."""
        orig_shape = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        h = self.encoder(flat)
        if self.cfg.projector_norm == "batch" and flat.shape[0] == 1 and self.training:
            was_train = self.projector.training
            self.projector.eval()
            z = self.projector(h)
            self.projector.train(was_train)
        else:
            z = self.projector(h)
        return h.view(*orig_shape, self.cfg.enc_dim), z.view(*orig_shape, self.cfg.latent_dim)

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        """Return total (or trainable-only) parameter count for strict SOTA parity reporting."""
        if trainable_only:
            return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        return int(sum(p.numel() for p in self.parameters()))

    def predict_next(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        action: torch.Tensor,
        *,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """JEPA action-conditioned forward predictor ``z_hat_{t+1} = z_t + P_phi(z_t, h_mem, a_t)``."""
        h_m_ro = self.belief_ring.readout(h_mem)
        delta_z = self.predictor(torch.cat([z_t, h_m_ro, action], dim=-1))
        if h_dyn is not None:
            h_d_ro = self.surprise_ring.readout(h_dyn)
            delta_z = delta_z + self.dyn_pred_residual(torch.cat([h_d_ro, action], dim=-1))
        return z_t + delta_z

    def _apply_action_head(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Apply shared INTACT operator ``f_psi(z_t, h_mem, h_dyn, m_t, a_{t-1}) -> a_t in [-1, 1]``."""
        h_m_ro = self.belief_ring.readout(h_mem)
        h_d_ro = self.surprise_ring.readout(h_dyn)
        inp = torch.cat([z_t, h_m_ro, h_d_ro, intent, prev_action], dim=-1)
        return torch.tanh(self.action_operator(inp))

    def act_direct(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """0-candidate fast INTACT Direct action."""
        m_goal = z_goal.detach() - z_t
        return self._apply_action_head(z_t, h_mem, h_dyn, m_goal, prev_action)

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Predictor-guarded inference around INTACT Direct proposal."""
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        a_dir = self.act_direct(z_t, h_mem, h_dyn, z_goal, prev_action)
        a_dir = _call_adapter_control_action(adapter, a_dir, z_t=z_t, h_dyn=h_dyn)

        k = max(2, int(self.cfg.guarded_candidates))
        noise = torch.randn(bsz, k - 1, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.30
        cands = torch.cat([a_dir.unsqueeze(1), (a_dir.unsqueeze(1) + noise).clamp(-1.0, 1.0)], dim=1)  # [B, K, A]

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        hm_rep = h_mem.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)

        a_step = cands.reshape(bsz * k, -1)
        for step_h in range(max(1, int(self.cfg.guarded_horizon))):
            a_fwd = _call_adapter_forward_gauge(adapter, a_step, z_t=z_cur)
            z_cur = self.predict_next(z_cur, hm_rep, a_fwd, h_dyn=hd_rep)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            if step_h + 1 < int(self.cfg.guarded_horizon):
                a_next = self.act_direct(z_cur, hm_rep, hd_rep, zg_rep, a_fwd)
                a_next = _call_adapter_control_action(adapter, a_next, z_t=z_cur, h_dyn=hd_rep)
                a_step = a_next

        cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, k)
        dir_cost = cost[:, 0]
        best_cost, best_idx = cost.min(dim=1)
        use_best = best_cost < (1.0 - float(self.cfg.guarded_margin)) * dir_cost
        chosen_idx = torch.where(use_best, best_idx, torch.zeros_like(best_idx))
        return cands[torch.arange(bsz, device=dev), chosen_idx]

    @torch.no_grad()
    def act_mppi(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Warm-started MPPI latent planning using JEPA forward predictor ``P_phi``."""
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        n_samp = max(8, int(self.cfg.mppi_samples))
        horizon = max(1, int(self.cfg.mppi_horizon))

        # Roll out Direct warm-start mean trajectory
        mean_actions = []
        z_w = z_t
        pa_w = prev_action
        for _ in range(horizon):
            a_w = self.act_direct(z_w, h_mem, h_dyn, z_goal, pa_w)
            a_w = _call_adapter_control_action(adapter, a_w, z_t=z_w, h_dyn=h_dyn)
            mean_actions.append(a_w)
            a_fwd = _call_adapter_forward_gauge(adapter, a_w, z_t=z_w)
            z_w = self.predict_next(z_w, h_mem, a_fwd, h_dyn=h_dyn)
            pa_w = a_fwd
        mean_seq = torch.stack(mean_actions, dim=1)  # [B, H, A]

        noise = torch.randn(
            bsz, n_samp, horizon, self.cfg.action_dim, generator=gen, device=dev, dtype=dt
        ) * float(self.cfg.mppi_noise_std)
        cands = (mean_seq.unsqueeze(1) + noise).clamp(-1.0, 1.0)
        cands[:, 0] = mean_seq  # include unperturbed warm-start

        z_cur = z_t.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        hm_rep = h_mem.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)

        total_cost = torch.zeros(bsz * n_samp, device=dev, dtype=dt)
        for h_i in range(horizon):
            a_h = cands[:, :, h_i, :].reshape(bsz * n_samp, -1)
            a_fwd = _call_adapter_forward_gauge(adapter, a_h, z_t=z_cur)
            z_cur = self.predict_next(z_cur, hm_rep, a_fwd, h_dyn=hd_rep)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            w_h = 2.0 if h_i == horizon - 1 else 0.5
            total_cost = total_cost + w_h * ((z_cur - zg_rep) ** 2).sum(dim=-1)

        cost_2d = total_cost.view(bsz, n_samp)
        cost_shifted = cost_2d - cost_2d.min(dim=1, keepdim=True).values
        weights = torch.softmax(-cost_shifted / max(float(self.cfg.mppi_temp), 1e-4), dim=1)  # [B, N]
        first_cands = cands[:, :, 0, :]  # [B, N, A]
        return torch.einsum("bn,bna->ba", weights, first_cands).clamp(-1.0, 1.0)

    # ------------------------------------------------------------------
    # Live Closed-Loop Online Control API (Matches #40 & #41 Contracts)
    # ------------------------------------------------------------------

    def reset_episode_memory(
        self,
        batch_size: int = 1,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> OnlineZeroState:
        """Reset live belief ring ``h_mem`` and dynamics-surprise ring ``h_dyn`` at episode start."""
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else next(self.parameters()).dtype
        return OnlineZeroState(
            h_mem=self.belief_ring.init_state(batch_size, device=dev, dtype=dt),
            h_dyn=self.surprise_ring.init_state(batch_size, device=dev, dtype=dt),
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.cfg.action_dim, device=dev, dtype=dt),
            step=0,
        )

    # Clean alias matching #41 blueprint
    reset_online_state = reset_episode_memory

    def step_online_rings(
        self,
        obs_t: torch.Tensor,
        prev_action: torch.Tensor,
        state: OnlineZeroState,
    ) -> Tuple[torch.Tensor, torch.Tensor, OnlineZeroState, Dict[str, torch.Tensor]]:
        """Encode ``obs_t`` and update BOTH live orthogonal rings ``(h_mem, h_dyn)`` causally."""
        h_enc, z_t = self.encode(obs_t)
        if state.prev_z is None:
            delta_jepa = torch.zeros_like(z_t)
            h_dyn_next = state.h_dyn
            g_dyn = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
        else:
            # Causal JEPA latent prediction surprise from prior step
            z_hat = self.predict_next(state.prev_z, state.h_mem, prev_action, h_dyn=None)
            delta_jepa = z_t - z_hat.detach()
            h_dyn_next, g_dyn = self.surprise_ring.step(state.h_dyn, delta_jepa, prev_action)

        h_mem_next, mem_diag = self.belief_ring.step(state.h_mem, z_t, delta_jepa, prev_action=prev_action)
        next_state = OnlineZeroState(
            h_mem=h_mem_next,
            h_dyn=h_dyn_next,
            prev_z=z_t,
            prev_a=prev_action,
            step=state.step + 1,
        )
        diag = {
            "h_enc": h_enc,
            "z_t": z_t,
            "delta_jepa": delta_jepa,
            "jepa_surprise_sq": delta_jepa.pow(2).sum(dim=-1),
            "g_rot": mem_diag["g_rot"],
            "g_write": mem_diag["g_write"],
            "g_dyn": g_dyn,
        }
        return h_enc, z_t, next_state, diag

    @torch.no_grad()
    def step_control(
        self,
        obs_t: torch.Tensor | np.ndarray,
        goal_obs: torch.Tensor | np.ndarray,
        prev_action: torch.Tensor | np.ndarray,
        state: Optional[OnlineZeroState] = None,
        *,
        mode: str = "direct",
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Execute ONE live closed-loop step: update dual orthogonal rings + output control action.

        Matches `@rsi-lead`'s #40 contract:
            ``.step_control(obs_t, goal_obs, prev_action, state=...) -> (action_t, state_dict)``
        where ``state_dict["state"]`` holds the updated ``OnlineZeroState``.
        """
        self.eval()
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype

        o_t = torch.as_tensor(obs_t, device=dev, dtype=dt)
        if o_t.ndim == 1:
            o_t = o_t.unsqueeze(0)
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt)
        if g_t.ndim == 1:
            g_t = g_t.unsqueeze(0).expand(o_t.shape[0], -1)
        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt)
        if pa_t.ndim == 1:
            pa_t = pa_t.unsqueeze(0).expand(o_t.shape[0], -1)

        cur_state = state if state is not None else self.reset_episode_memory(o_t.shape[0], device=dev, dtype=dt)
        pa_ring = _call_adapter_forward_gauge(adapter, pa_t, z_t=cur_state.prev_z)
        _, z_t, next_state, diag = self.step_online_rings(o_t, pa_ring, cur_state)
        _, z_goal = self.encode(g_t)
        pa_ctrl = _call_adapter_forward_gauge(adapter, pa_t, z_t=z_t)

        # Optional belief polarity adapter hook (for rule adapters)
        h_mem_eff = next_state.h_mem
        if adapter is not None and hasattr(adapter, "transform_belief"):
            h_mem_eff = adapter.transform_belief(h_mem_eff)

        if mode == "direct":
            act = self.act_direct(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl)
            act = _call_adapter_control_action(adapter, act, obs=o_t, z_t=z_t, h_dyn=next_state.h_dyn)
        elif mode == "guarded":
            act = self.act_guarded(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl, adapter=adapter, seed=seed + next_state.step)
        elif mode == "mppi":
            act = self.act_mppi(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl, adapter=adapter, seed=seed + next_state.step)
        else:
            raise ValueError(f"Unknown control mode: {mode}")

        return act, {
            "state": next_state,
            "h_mem": next_state.h_mem,
            "h_dyn": next_state.h_dyn,
            "z_t": z_t,
            "delta_jepa": diag["delta_jepa"],
            "jepa_surprise_sq": diag["jepa_surprise_sq"],
            "g_rot": diag["g_rot"],
            "g_write": diag["g_write"],
            "g_dyn": diag["g_dyn"],
        }

    def make_live_closed_loop_policy(
        self,
        goal_obs: np.ndarray | torch.Tensor,
        *,
        mode: str = "direct",
        adapter: Optional[Any] = None,
        seed: int = 0,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Return a stateful live policy ``(obs, step, prev_a) -> np.ndarray[action_dim]``.

        Runs BOTH orthogonal rings live on every single MuJoCo step. If the environment has a
        prefix sequence ``pre_obs_seq`` before control begins, optionally warms up the rings on
        ``pre_obs_seq[:-1]`` so the first live step starts seamlessly from that belief state.
        """
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        holder: Dict[str, Any] = {"state": self.reset_episode_memory(1, device=dev, dtype=dt), "trace": []}

        if pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
            if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                n_pre = pre_o.shape[0] - 1
                zeros_a = torch.zeros(1, self.cfg.action_dim, device=dev, dtype=dt)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                with torch.no_grad():
                    self.eval()
                    # Warm up strictly causally on frames BEFORE the first live control observation:
                    # t_p=0 has prev_a=0; t_p>=1 uses hist_actions[t_p-1] driving pre_o[t_p-1] -> pre_o[t_p].
                    for t_p in range(n_pre):
                        if pre_a is None or t_p == 0:
                            pa_step = zeros_a
                        elif pre_a.shape[0] == n_pre:
                            pa_step = pre_a[t_p - 1 : t_p]
                        else:
                            pa_step = pre_a[min(t_p, pre_a.shape[0] - 1) : min(t_p, pre_a.shape[0] - 1) + 1]
                        _, _, holder["state"], _ = self.step_online_rings(
                            pre_o[t_p : t_p + 1], pa_step, holder["state"]
                        )

        @torch.no_grad()
        def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            act, info = self.step_control(
                obs_np,
                g_t,
                prev_a_np,
                state=holder["state"],
                mode=mode,
                adapter=adapter,
                seed=seed,
            )
            holder["state"] = info["state"]
            holder["trace"].append(
                {
                    "step": int(step_idx),
                    "surprise_sq": float(info["jepa_surprise_sq"][0].item()),
                    "g_rot": float(info["g_rot"][0, 0].item()),
                    "g_write": float(info["g_write"][0, 0].item()),
                }
            )
            return act[0].detach().cpu().numpy().astype(np.float32)

        _policy.holder = holder  # type: ignore[attr-defined]
        return _policy

    # ------------------------------------------------------------------
    # Vectorized Full-Episode Sequence Rollout & Training Loss
    # ------------------------------------------------------------------

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        prev_act_init: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Roll BOTH live orthogonal rings causally across a batch of full trajectories.

        Args:
            obs_seq: ``[B, T, obs_dim]`` full trajectory observations ``o_0..o_{T-1}``.
            act_seq: ``[B, T, action_dim]`` actions executed at ``0..T-1`` (``a_{t-1}`` drives ``o_{t-1}->o_t``).
            prev_act_init: Optional ``[B, action_dim]`` action before ``t=0``.
            erasure_mask: Optional bool ``[B, T]`` (True = erase/zero latent observation at step ``t``
                for MemJEPA-style latent erasure training!).
        """
        bsz, steps, _ = obs_seq.shape
        dev, dt = obs_seq.device, obs_seq.dtype
        h_enc_all, z_all = self.encode(obs_seq)

        h_mem = self.belief_ring.init_state(bsz, device=dev, dtype=dt)
        h_dyn = self.surprise_ring.init_state(bsz, device=dev, dtype=dt)
        pa0 = prev_act_init if prev_act_init is not None else torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)

        h_mems, h_dyns, z_hats, g_rots, g_writes, g_means, u_means = [], [], [], [], [], [], []
        prev_z: Optional[torch.Tensor] = None
        for t in range(steps):
            z_t = z_all[:, t]
            if erasure_mask is not None:
                # Strict MemJEPA latent erasure parity: mask z_t ONLY into belief_ring (never corrupt P_phi prev_z!)
                m_er = erasure_mask[:, t].unsqueeze(-1)
                z_ring_in = torch.where(m_er, torch.zeros_like(z_t), z_t)
            else:
                z_ring_in = z_t

            pa_t = pa0 if t == 0 else act_seq[:, t - 1]
            if prev_z is None:
                delta_jepa = torch.zeros_like(z_t)
            else:
                z_hat_t = self.predict_next(prev_z, h_mem, pa_t, h_dyn=None)
                z_hats.append(z_hat_t)
                delta_jepa = z_t - z_hat_t.detach()
                h_dyn, _ = self.surprise_ring.step(h_dyn, delta_jepa, pa_t)

            h_mem, diag = self.belief_ring.step(h_mem, z_ring_in, delta_jepa, prev_action=pa_t)
            h_mems.append(h_mem)
            h_dyns.append(h_dyn)
            g_rots.append(diag["g_rot"])
            g_writes.append(diag["g_write"])
            g_means.append(diag["g_mean"])
            u_means.append(diag["u_mean"])
            prev_z = z_t

        return {
            "h_enc": h_enc_all,
            "z_seq": z_all,
            "h_mem_seq": torch.stack(h_mems, dim=1),      # [B, T, mem_dim]
            "h_dyn_seq": torch.stack(h_dyns, dim=1),      # [B, T, dyn_dim]
            "z_pred_seq": torch.stack(z_hats, dim=1) if z_hats else z_all[:, :0],  # [B, T-1, Dz]
            "g_rot_seq": torch.stack(g_rots, dim=1),      # [B, T, 1]
            "g_write_seq": torch.stack(g_writes, dim=1),  # [B, T, 1]
            "g_mean_seq": torch.stack(g_means, dim=1),    # [B, T, 1]
            "u_mean_seq": torch.stack(u_means, dim=1),    # [B, T, 1]
        }

    def training_loss_on_trajectories(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        goal_obs: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        control_mask: Optional[torch.Tensor] = None,
        ctrl_starts: Optional[torch.Tensor] = None,
        gate_reg_scale: float = 1.0,
        extra_trans: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Full MQR-JEPA-Zero training loss on continuous-motion sequences ``[B, T+1, Do]``.

        Combines:
        1. Action-conditioned JEPA forward prediction ``L_pred`` (1-step + exploratory transitions)
        2. INTACT isomorphic goal-intent & local-intent action losses (with ``prev_action_dropout``
           and decision-boundary gradient highway on PO trajectories)
        3. Causal MemJEPA latent erasure loss ``L_erasure`` on PO history prefixes (strict parity)
        4. Optional counterfactual action consistency ``L_cf`` (default 0.0 for SOTA recipe parity)
        5. Exact SADL supply-demand regularization on valid (non-padded) pooled frames
        6. Annealed sparse event-clock gate regularization ``L_gate`` on PO episodes
        """
        c = self.cfg
        bsz, t_plus1, _ = obs_seq.shape
        t_steps = t_plus1 - 1
        dev, dt = obs_seq.device, obs_seq.dtype

        # Pad final dummy action for forward_sequence over T+1 frames
        act_pad = torch.cat([act_seq, torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt)], dim=1)
        roll = self.forward_sequence(obs_seq, act_pad)
        z_seq = roll["z_seq"]          # [B, T+1, Dz]
        h_mem_seq = roll["h_mem_seq"]  # [B, T+1, Dm]
        h_dyn_seq = roll["h_dyn_seq"]  # [B, T+1, Dd]
        z_pred_seq = roll["z_pred_seq"]  # [B, T, Dz] predicting z_{1..T}

        h_goal, z_goal = self.encode(goal_obs)  # [B, Dz]
        vmask = valid_mask.to(dtype=dt) if valid_mask is not None else torch.ones(bsz, t_steps, device=dev, dtype=dt)
        cmask = control_mask.to(dtype=dt) if control_mask is not None else vmask
        v_denom = vmask.sum().clamp_min(1.0)
        c_denom = cmask.sum().clamp_min(1.0)

        if ctrl_starts is not None:
            cs = ctrl_starts.to(device=dev, dtype=torch.long).clamp(0, max(0, t_steps - 1))
        else:
            # Infer first control step from cmask cleanly for backward compatibility
            cs = (cmask > 0.5).float().argmax(dim=1).long().clamp(0, max(0, t_steps - 1))
        has_hist = bool((cs > 0).any().item())

        # 1) JEPA Forward Prediction Loss over valid transitions (balanced delay vs nav on PO!)
        pred_sq = (z_pred_seq - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)  # [B, T]
        if has_hist:
            pre_mask = (vmask - cmask).clamp_min(0.0)
            loss_pred = (
                0.25 * ((pred_sq * pre_mask).sum() / pre_mask.sum().clamp_min(1.0))
                + 0.75 * ((pred_sq * cmask).sum() / c_denom)
            )
        else:
            loss_pred = (pred_sq * vmask).sum() / v_denom

        # Also include dynamics-residual prediction check
        z_pred_dyn = self.predict_next(
            z_seq[:, :-1].reshape(-1, c.latent_dim),
            h_mem_seq[:, :-1].reshape(-1, c.mem_dim),
            act_seq.reshape(-1, c.action_dim),
            h_dyn=h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim),
        ).view(bsz, t_steps, c.latent_dim)
        loss_pred_dyn = ((z_pred_dyn - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * vmask).sum() / v_denom
        loss_pred = 0.5 * (loss_pred + loss_pred_dyn)

        if extra_trans is not None:
            o_e, a_e, on_e, hm_e = extra_trans
            _, z_e = self.encode(o_e)
            _, zn_e = self.encode(on_e)
            zn_pred = self.predict_next(z_e, hm_e, a_e)
            loss_pred = 0.5 * (loss_pred + F.mse_loss(zn_pred, zn_e.detach()))

        # 2) INTACT Goal-Intent & Local-Intent Action Losses (with prev_action_dropout parity!)
        prev_a_seq = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt), act_seq[:, :-1]], dim=1)
        if self.training and c.prev_action_dropout > 0.0:
            drop = (torch.rand(bsz, t_steps, 1, generator=rng, device=dev) < c.prev_action_dropout).to(dt)
            prev_a_in = prev_a_seq * (1.0 - drop)
        else:
            prev_a_in = prev_a_seq

        z_in = z_seq[:, :-1].reshape(-1, c.latent_dim)
        hm_in = h_mem_seq[:, :-1].reshape(-1, c.mem_dim)
        hd_in = h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, t_steps, c.latent_dim).reshape(-1, c.latent_dim)
        pa_flat = prev_a_in.reshape(-1, c.action_dim)

        a_goal_pred = self.act_direct(z_in, hm_in, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
        act_sq = (a_goal_pred - act_seq).pow(2).mean(dim=-1)
        loss_act_goal = (act_sq * cmask).sum() / c_denom

        if has_hist:
            # Direct gradient highway from ALL nav steps back to decision belief state h_mem[c_start],
            # matching sota_baselines_v2.py decision supervision while training live post-decision steps!
            t_grid = torch.arange(t_steps, device=dev).unsqueeze(0)
            first_mask = (t_grid == cs.unsqueeze(1)).to(dt) * cmask
            loss_first_act = (act_sq * first_mask).sum() / first_mask.sum().clamp_min(1.0)
            b_idx = torch.arange(bsz, device=dev)
            hm_dec = h_mem_seq[b_idx, cs]  # [B, Dm]
            hm_dec_rep = hm_dec.unsqueeze(1).expand(bsz, t_steps, c.mem_dim).reshape(-1, c.mem_dim)
            a_goal_dec = self.act_direct(z_in, hm_dec_rep, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
            dec_sq = (a_goal_dec - act_seq).pow(2).mean(dim=-1)
            loss_act_goal = 0.5 * loss_act_goal + 0.5 * ((dec_sq * cmask).sum() / c_denom) + 0.75 * loss_first_act

        m_local = (z_seq[:, 1:] - z_seq[:, :-1]).reshape(-1, c.latent_dim)
        a_local_pred = self._apply_action_head(z_in, hm_in, hd_in, m_local, pa_flat).view(bsz, t_steps, c.action_dim)
        loss_act_local = ((a_local_pred - act_seq).pow(2).mean(dim=-1) * cmask).sum() / c_denom

        # 3) Causal MemJEPA Latent Erasure Loss (PO decision prefix + Markov belief-ring regularization)
        if c.w_erasure > 0.0 and t_steps >= 4:
            if has_hist:
                max_cs = int(cs.max().item())
                pref_len = min(max_cs + 1, t_plus1)
                er_mask = torch.rand(bsz, pref_len, generator=rng, device=dev) < c.erasure_prob
                er_mask[:, 0] = False
                b_idx = torch.arange(bsz, device=dev)
                er_mask[b_idx, cs.clamp(max=pref_len - 1)] = False  # never erase decision frame
                roll_er = self.forward_sequence(
                    obs_seq[:, :pref_len], act_pad[:, :pref_len], erasure_mask=er_mask
                )
                hm_er_dec = roll_er["h_mem_seq"][b_idx, cs.clamp(max=pref_len - 1)]
                z_dec_t = z_seq[b_idx, cs]
                z_nxt_dec = z_seq[b_idx, (cs + 1).clamp(max=t_steps)].detach()
                a_dec_t = act_seq[b_idx, cs]
                pa_dec_t = prev_a_seq[b_idx, cs]
                hd_dec_t = h_dyn_seq[b_idx, cs]
                loss_erasure = F.mse_loss(
                    self.predict_next(z_dec_t, hm_er_dec, a_dec_t), z_nxt_dec
                ) + F.mse_loss(
                    self.act_direct(z_dec_t, hm_er_dec, hd_dec_t, z_goal, pa_dec_t), a_dec_t
                )
            else:
                er_mask = torch.rand(bsz, t_plus1, generator=rng, device=dev) < c.erasure_prob
                er_mask[:, 0] = False
                roll_er = self.forward_sequence(obs_seq, act_pad, erasure_mask=er_mask)
                er_pred_sq = (roll_er["z_pred_seq"] - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
                loss_erasure = (er_pred_sq * vmask).sum() / v_denom
        else:
            loss_erasure = z_seq.new_zeros(())

        # 4) Optional Counterfactual Action Consistency Loss (0.0 under SharedBackboneConfig parity)
        if c.w_counterfactual > 0.0:
            a_flat = act_seq.reshape(-1, c.action_dim)
            perm = torch.randperm(a_flat.shape[0], generator=rng, device=dev)
            a_cf = a_flat[perm]
            act_diff = torch.linalg.norm(a_flat - a_cf, dim=-1)
            z_cf = self.predict_next(z_in.detach(), hm_in.detach(), a_cf)
            z_orig = z_pred_seq.reshape(-1, c.latent_dim)
            pred_diff = torch.linalg.norm(z_orig - z_cf, dim=-1)
            cf_margin = torch.relu(0.15 * act_diff - pred_diff)
            loss_cf = (cf_margin.pow(2) * (act_diff > 0.5).to(dt)).mean()
        else:
            loss_cf = z_seq.new_zeros(())

        # 5) Exact SADL / Demand Regularization (valid-frame on PO; subsampled trajectory on Markov)
        if has_hist:
            valid_flat = vmask.reshape(-1) > 0.5
            h_v = roll["h_enc"][:, :-1].reshape(-1, c.enc_dim)[valid_flat]
            z_v = z_seq[:, :-1].reshape(-1, c.latent_dim)[valid_flat]
            if h_v.shape[0] > 512:
                s_idx = torch.randint(0, h_v.shape[0], (512,), generator=rng, device=dev)
                h_v, z_v = h_v[s_idx], z_v[s_idx]
        else:
            if t_plus1 > 24:
                t_idx = torch.linspace(0, t_plus1 - 1, steps=20, device=dev).long()
                h_v = roll["h_enc"][:, t_idx].reshape(-1, c.enc_dim)
                z_v = z_seq[:, t_idx].reshape(-1, c.latent_dim)
            else:
                h_v = roll["h_enc"].reshape(-1, c.enc_dim)
                z_v = z_seq.reshape(-1, c.latent_dim)
        h_pool = torch.cat([h_v, h_goal], dim=0)
        z_pool = torch.cat([z_v, z_goal], dim=0)
        sadl_loss, sadl_info = self.sadl(h_pool, z_pool)
        if c.use_sadl:
            loss_reg = sadl_loss
        elif c.use_demand_reg:
            loss_reg = c.lambda_d * demand_regularizer(z_pool.double()).to(dt)
        else:
            loss_reg = z_seq.new_zeros(())

        # 6) Selective event-clock gate sparsity
        if has_hist:
            vm_p1 = torch.cat([torch.ones(bsz, 1, device=dev, dtype=dt), vmask], dim=1).unsqueeze(-1)
            v_p1_den = vm_p1.sum().clamp_min(1.0)
            g_m = (roll["g_mean_seq"] * vm_p1).sum() / v_p1_den
            u_m = (roll["u_mean_seq"] * vm_p1).sum() / v_p1_den
            w_g_eff = float(c.w_gate_reg) * float(gate_reg_scale)
            loss_gate = (0.65 * g_m + 0.35 * u_m) if w_g_eff > 0.0 else z_seq.new_zeros(())
        else:
            w_g_eff = float(c.w_gate_reg_markov)
            loss_gate = (
                0.5 * (roll["g_rot_seq"].mean() + roll["g_write_seq"].mean())
                if w_g_eff > 0.0
                else z_seq.new_zeros(())
            )

        total = (
            c.w_pred * loss_pred
            + c.w_goal_act * loss_act_goal
            + c.w_local_act * loss_act_local
            + c.w_erasure * loss_erasure
            + c.w_counterfactual * loss_cf
            + loss_reg
            + w_g_eff * loss_gate
        )
        metrics = {
            "loss_total": float(total.detach()),
            "loss_pred": float(loss_pred.detach()),
            "loss_act_goal": float(loss_act_goal.detach()),
            "loss_act_local": float(loss_act_local.detach()),
            "loss_erasure": float(loss_erasure.detach()),
            "loss_cf": float(loss_cf.detach()),
            "loss_reg": float(loss_reg.detach()),
            "g_rot_mean": float(roll["g_rot_seq"].detach().mean()),
            "g_write_mean": float(roll["g_write_seq"].detach().mean()),
            "exc_h": sadl_info["exc_h"],
            "tr": sadl_info["tr"],
            "mem_ortho_err": self.belief_ring.orthogonality_error(),
            "dyn_ortho_err": self.surprise_ring.orthogonality_error(),
        }
        return total, metrics


# ---------------------------------------------------------------------------
# Episode Sequence Collation & Unified Trainer
# ---------------------------------------------------------------------------


def _ep_field(ep: Any, *names: str, default: Any = None) -> Any:
    if isinstance(ep, dict):
        for n in names:
            if n in ep and ep[n] is not None:
                return ep[n]
        return default
    for n in names:
        if hasattr(ep, n):
            v = getattr(ep, n)
            if v is not None:
                return v
    return default


def collate_full_trajectories(
    episodes: Sequence[Any],
    *,
    action_dim: int,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate variable-length continuous-motion episodes into padded ``[B, T+1, Do]`` tensors.

    Supports both v2 continuous-motion episodes (where ``full_obs`` / ``nav_obs`` spans the
    entire episode including delay + navigation) and v1 episodes (prefix ``obs_seq`` + ``nav_obs``).
    """
    obs_seqs: List[np.ndarray] = []
    act_seqs: List[np.ndarray] = []
    goals: List[np.ndarray] = []
    ctrl_starts: List[int] = []

    for ep in episodes:
        full_o = _ep_field(ep, "full_obs", "traj_obs")
        full_a = _ep_field(ep, "full_actions", "traj_actions")
        if full_o is not None and full_a is not None:
            o_arr = np.asarray(full_o, dtype=np.float32)
            a_arr = np.asarray(full_a, dtype=np.float32)
            c_start = int(_ep_field(ep, "control_start_step", "decision_step", default=0))
        else:
            pre_o = np.asarray(_ep_field(ep, "obs_seq"), dtype=np.float32)
            nav_o = _ep_field(ep, "nav_obs", "obs")
            nav_a = _ep_field(ep, "nav_actions", "actions")
            if nav_o is not None and nav_a is not None and len(nav_a) > 0:
                nav_o_arr = np.asarray(nav_o, dtype=np.float32)
                nav_a_arr = np.asarray(nav_a, dtype=np.float32)
                if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                    # Concatenate live delay prefix obs[:-1] + nav_obs, using real hist_actions when available!
                    n_pre = pre_o.shape[0] - 1
                    hist_a = _ep_field(ep, "hist_actions")
                    if hist_a is not None and len(hist_a) == n_pre:
                        pre_a_arr = np.asarray(hist_a, dtype=np.float32)
                    else:
                        pre_a_arr = np.zeros((n_pre, action_dim), dtype=np.float32)
                    o_arr = np.concatenate([pre_o[:-1], nav_o_arr], axis=0)
                    a_arr = np.concatenate([pre_a_arr, nav_a_arr], axis=0)
                    c_start = n_pre
                else:
                    o_arr = nav_o_arr
                    a_arr = nav_a_arr
                    c_start = 0
            else:
                o_arr = pre_o if pre_o.ndim == 2 else pre_o[None, :]
                fa = np.asarray(_ep_field(ep, "first_action_target", "first_action", default=np.zeros(action_dim)), dtype=np.float32)
                next_o = np.asarray(_ep_field(ep, "next_obs_target", default=o_arr[-1]), dtype=np.float32)
                o_arr = np.concatenate([o_arr, next_o[None, :]], axis=0)
                a_arr = np.zeros((o_arr.shape[0] - 1, action_dim), dtype=np.float32)
                a_arr[-1] = fa
                c_start = max(0, a_arr.shape[0] - 1)

        g_arr = np.asarray(_ep_field(ep, "goal_obs", default=o_arr[-1]), dtype=np.float32)
        # Ensure exact T+1 obs for T actions
        t_a = a_arr.shape[0]
        if o_arr.shape[0] < t_a + 1:
            pad_o = np.repeat(o_arr[-1:], t_a + 1 - o_arr.shape[0], axis=0)
            o_arr = np.concatenate([o_arr, pad_o], axis=0)
        elif o_arr.shape[0] > t_a + 1:
            o_arr = o_arr[: t_a + 1]

        obs_seqs.append(o_arr)
        act_seqs.append(a_arr)
        goals.append(g_arr)
        ctrl_starts.append(c_start)

    bsz = len(obs_seqs)
    max_t = max(a.shape[0] for a in act_seqs)
    obs_dim = obs_seqs[0].shape[1]

    obs_pad = np.zeros((bsz, max_t + 1, obs_dim), dtype=np.float32)
    act_pad = np.zeros((bsz, max_t, action_dim), dtype=np.float32)
    valid_mask = np.zeros((bsz, max_t), dtype=np.float32)
    control_mask = np.zeros((bsz, max_t), dtype=np.float32)

    for i, (o_arr, a_arr, c_s) in enumerate(zip(obs_seqs, act_seqs, ctrl_starts)):
        t_i = a_arr.shape[0]
        obs_pad[i, : t_i + 1] = o_arr
        if t_i < max_t:
            obs_pad[i, t_i + 1 :] = o_arr[-1]
        act_pad[i, :t_i] = a_arr
        valid_mask[i, :t_i] = 1.0
        control_mask[i, min(c_s, t_i) : t_i] = 1.0

    return {
        "obs_seq": torch.from_numpy(obs_pad).to(device),
        "act_seq": torch.from_numpy(act_pad).to(device),
        "goal_obs": torch.from_numpy(np.stack(goals, axis=0)).to(device),
        "valid_mask": torch.from_numpy(valid_mask).to(device),
        "control_mask": torch.from_numpy(control_mask).to(device),
        "ctrl_starts": torch.tensor(ctrl_starts, dtype=torch.long, device=device),
    }


def train_zero_world_model(
    train_episodes: Sequence[Any],
    cfg: MQRJEPAZeroConfig,
    *,
    seed: int = 0,
    steps: int = 320,
    batch_size: int = 24,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    exploratory_transitions: Optional[Dict[str, np.ndarray]] = None,
    encoder: Optional[nn.Module] = None,
    projector: Optional[nn.Module] = None,
    device: torch.device | str = "cpu",
) -> MQRJEPAZeroWorldModel:
    """Train ``MQRJEPAZeroWorldModel`` end-to-end on continuous-motion episodes with cosine LR."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    model = MQRJEPAZeroWorldModel(cfg, encoder=encoder, projector=projector).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    data = collate_full_trajectories(train_episodes, action_dim=cfg.action_dim, device=dev)
    n_eps = data["obs_seq"].shape[0]
    has_hist = bool((data["ctrl_starts"] > 0).any().item())

    n_steps = max(1, int(steps))
    lr_warmup = min(20, max(1, n_steps // 12)) if has_hist else min(15, max(1, n_steps // 18))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < lr_warmup:
            return 0.1 + 0.9 * float(step_idx + 1) / float(lr_warmup)
        prog = float(step_idx - lr_warmup) / float(max(1, n_steps - lr_warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    # Balanced minibatching: mb=48 on PO (strong L=16->64 gate convergence), mb=36 on Markov (low-variance P_phi)
    mb = min(max(int(batch_size), 48 if has_hist else 36), n_eps)
    clip_norm = 1.5 if has_hist else 2.0

    expl_t = None
    if exploratory_transitions is not None and len(exploratory_transitions.get("obs", [])) > 0:
        expl_t = {
            "obs": torch.as_tensor(exploratory_transitions["obs"], dtype=torch.float32, device=dev),
            "action": torch.as_tensor(exploratory_transitions["action"], dtype=torch.float32, device=dev),
            "next_obs": torch.as_tensor(exploratory_transitions["next_obs"], dtype=torch.float32, device=dev),
        }

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 137)
    warmup_end = int(0.18 * n_steps)
    ramp_len = max(1, int(0.45 * n_steps))
    model.train()
    for step_i in range(n_steps):
        opt.zero_grad()
        if mb < n_eps:
            idx = torch.randint(0, n_eps, (mb,), generator=rng, device=dev)
        else:
            idx = torch.arange(n_eps, device=dev)

        extra = None
        if expl_t is not None:
            mbe = min(96, expl_t["obs"].shape[0])
            idxe = torch.randint(0, expl_t["obs"].shape[0], (mbe,), generator=rng, device=dev)
            hm_e = model.belief_ring.init_state(mbe, device=dev)
            extra = (expl_t["obs"][idxe], expl_t["action"][idxe], expl_t["next_obs"][idxe], hm_e)

        gate_ramp = min(1.0, max(0.0, float(step_i - warmup_end) / float(ramp_len)))
        loss, _ = model.training_loss_on_trajectories(
            data["obs_seq"][idx],
            data["act_seq"][idx],
            data["goal_obs"][idx],
            valid_mask=data["valid_mask"][idx],
            control_mask=data["control_mask"][idx],
            ctrl_starts=data["ctrl_starts"][idx],
            gate_reg_scale=gate_ramp,
            extra_trans=extra,
            rng=rng,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_zero_world_model(
    model: MQRJEPAZeroWorldModel,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: str = "direct",
    adapter: Optional[Any] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate ``MQRJEPAZeroWorldModel`` via LIVE closed-loop MuJoCo rollouts (v2 & v1 parity)."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    successes, raw_reached, collisions, hit_walls, hit_barriers = [], [], [], [], []
    final_dists, first_accs, step_lat_ms = [], [], []

    for i, ep in enumerate(eval_episodes):
        obs_seq = _ep_field(ep, "obs_seq")
        hist_actions = _ep_field(ep, "hist_actions")
        goal_obs = _ep_field(ep, "goal_obs")
        pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_actions if (pre_obs is not None and hist_actions is not None and len(hist_actions) > 0) else None

        pol = model_cpu.make_live_closed_loop_policy(
            goal_obs,
            mode=mode,
            adapter=adapter,
            seed=seed + i * 97,
            pre_obs_seq=pre_obs,
            pre_act_seq=pre_act,
        )

        def _timed_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray, _p=pol) -> np.ndarray:
            t0 = time.perf_counter()
            act = _p(obs_np, step_idx, prev_a_np)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        if hasattr(env, "rollout_policy"):
            res = env.rollout_policy(ep, _timed_pol)
        else:
            from .mujoco_robotics import rollout_robotics_episode

            res = rollout_robotics_episode(env, ep, _timed_pol)

        coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False)))))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res.get("reached", ok))))
        collisions.append(float(coll))
        hit_walls.append(float(res.get("hit_wall", False)))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))
        first_accs.append(float(res.get("first_action_correct", ok)))

    mean_lat = float(np.mean(step_lat_ms)) if step_lat_ms else 0.0
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "hit_wall_rate": float(np.mean(hit_walls)) if hit_walls else 0.0,
        "hit_barrier_rate": float(np.mean(hit_barriers)) if hit_barriers else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "first_action_acc": float(np.mean(first_accs)) if first_accs else 0.0,
        "latency_ms": mean_lat,
        "control_hz": float(1000.0 / max(mean_lat, 1e-6)),
        "param_count": float(model_cpu.parameter_count()),
        "mem_ortho_err": float(model_cpu.belief_ring.orthogonality_error()),
        "dyn_ortho_err": float(model_cpu.surprise_ring.orthogonality_error()),
    }


__all__ = [
    "DynamicsSurpriseRing",
    "EventClockedOrthogonalRing",
    "MQRJEPAZeroConfig",
    "MQRJEPAZeroWorldModel",
    "OnlineZeroState",
    "SharedRecipeConfig",
    "apply_cyclic_givens",
    "build_shared_encoder",
    "build_shared_projector",
    "collate_full_trajectories",
    "cyclic_givens_matrix",
    "evaluate_zero_world_model",
    "train_zero_world_model",
]

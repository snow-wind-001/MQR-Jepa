"""Task-ID-Free Continual Learning & Automatic JEPA-Surprise Regime Routing.

Implements ``SurpriseRoutedContinualBank`` and ``CompactRegimeAdapter`` (Phase 2):
- Maintains a compact bank of lightweight dynamics/rule adapters (each strictly ``<= 128``
  parameters, e.g. 14–48 params = 56–192 bytes!) alongside frozen base slot ``0`` (nominal).
- At test time on mixed old + new + shifted episode streams with **ZERO task ID provided**,
  starts conservatively on nominal base ``j = 0`` and scores EVERY registered adapter online
  at every live MuJoCo step via discounted JEPA latent prediction surprise:
      ``S_t^(j) = gamma * S_{t-1}^(j) + ||z_t - P_hat_j(z_{t-1}, h_{t-1}, a_{t-1})||_2^2``
- Switches from base ``0`` to the winning adapter ``j*`` only when enough evidence has
  accumulated (``t >= min_switch_step`` or high-confidence early spike) AND relative surprise
  reduction exceeds a calibrated conservative threshold ``tau_switch`` (keeping old-task false
  activation low and measuring **true, symmetric, task-ID-free ``F_old``**!).
- Plugs seamlessly into both ``MQRJEPAZeroWorldModel`` (``zero_fusion.py``) and v1
  ``MQRJEPAWorldModel`` (``world_model.py``), and wraps external adapters from ``zero_adapt.py``.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mujoco_robotics import MuJoCoPushCubeEnv, MuJoCoReacherEnv, rollout_robotics_episode
from .zero_fusion import MQRJEPAZeroWorldModel, OnlineZeroState, _ep_field


# ---------------------------------------------------------------------------
# Compact Regime Adapter (<= 128 Parameters per Regime)
# ---------------------------------------------------------------------------


@dataclass
class CompactRegimeAdapter:
    """Lightweight dynamics/rule adapter (strictly ``<= 128`` parameters) for continual routing.

    Parameterizes:
    - Forward dynamics gauge ``a_src = a_tgt @ M_fwd^T + d_fwd`` (used by JEPA predictor ``P_phi``
      to score how well this regime explains live physical transitions ``z_{t-1} -> z_t``!).
    - Control action map ``a_tgt = clip(a_base @ W_ctrl^T + b_ctrl + deadzone_tau * tanh(a_base / 0.15), -1, 1)``.
    - Optional compact latent prediction residual bias ``dz_bias [latent_dim]`` (handles friction/
      damping/contact latent drift not captured by actuator gauge alone!).
    - Optional belief-ring polarity scalar ``belief_polarity`` (``+1`` nominal, ``-1`` reversed).
    - Optional ``external_policy_fn`` / ``external_control_fn`` hook for wrapping ``zero_adapt.py``
      adapters while still auditing exact parameter counts!
    """

    name: str
    action_dim: int = 2
    latent_dim: int = 16
    m_fwd: torch.Tensor = field(default_factory=lambda: torch.eye(2, dtype=torch.float32))
    d_fwd: torch.Tensor = field(default_factory=lambda: torch.zeros(2, dtype=torch.float32))
    w_ctrl: torch.Tensor = field(default_factory=lambda: torch.eye(2, dtype=torch.float32))
    b_ctrl: torch.Tensor = field(default_factory=lambda: torch.zeros(2, dtype=torch.float32))
    deadzone_tau: torch.Tensor = field(default_factory=lambda: torch.zeros(2, dtype=torch.float32))
    dz_bias: Optional[torch.Tensor] = None
    belief_polarity: float = 1.0
    extra_param_count: int = 0
    external_forward_gauge_fn: Optional[Callable[..., torch.Tensor]] = None
    external_control_fn: Optional[Callable[..., torch.Tensor]] = None

    @staticmethod
    def identity(name: str = "nominal", action_dim: int = 2, latent_dim: int = 16) -> "CompactRegimeAdapter":
        return CompactRegimeAdapter(
            name=name,
            action_dim=action_dim,
            latent_dim=latent_dim,
            m_fwd=torch.eye(action_dim, dtype=torch.float32),
            d_fwd=torch.zeros(action_dim, dtype=torch.float32),
            w_ctrl=torch.eye(action_dim, dtype=torch.float32),
            b_ctrl=torch.zeros(action_dim, dtype=torch.float32),
            deadzone_tau=torch.zeros(action_dim, dtype=torch.float32),
            dz_bias=None,
            belief_polarity=1.0,
        )

    def param_count(self) -> int:
        n = (
            self.m_fwd.numel()
            + self.d_fwd.numel()
            + self.w_ctrl.numel()
            + self.b_ctrl.numel()
            + self.deadzone_tau.numel()
            + (self.dz_bias.numel() if self.dz_bias is not None else 0)
            + 1  # belief_polarity
            + int(self.extra_param_count)
        )
        return int(n)

    def storage_bytes(self) -> int:
        return 4 * self.param_count()

    def forward_gauge(
        self,
        action_tgt: torch.Tensor,
        *,
        z_t: Optional[torch.Tensor] = None,
        mob_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map executed target action ``[B, A]`` to equivalent nominal source action for ``P_phi``."""
        if self.external_forward_gauge_fn is not None:
            try:
                return self.external_forward_gauge_fn(action_tgt, z_t, mob_feat).clamp(-1.5, 1.5)
            except TypeError:
                return self.external_forward_gauge_fn(action_tgt, z_t).clamp(-1.5, 1.5)
        m = self.m_fwd.to(device=action_tgt.device, dtype=action_tgt.dtype)
        d = self.d_fwd.to(device=action_tgt.device, dtype=action_tgt.dtype)
        return (action_tgt @ m.T + d.unsqueeze(0)).clamp(-1.5, 1.5)

    def control_action(
        self,
        a_base: torch.Tensor,
        *,
        obs: Optional[torch.Tensor] = None,
        z_t: Optional[torch.Tensor] = None,
        h_dyn: Optional[torch.Tensor] = None,
        mob_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map nominal INTACT action ``a_base [B, A]`` to target-regime physical command."""
        if self.external_control_fn is not None:
            try:
                return self.external_control_fn(
                    a_base, obs=obs, z_t=z_t, h_dyn=h_dyn, mob_feat=mob_feat
                ).clamp(-1.0, 1.0)
            except TypeError:
                return self.external_control_fn(a_base, obs=obs, z_t=z_t, h_dyn=h_dyn).clamp(-1.0, 1.0)
        w = self.w_ctrl.to(device=a_base.device, dtype=a_base.dtype)
        b = self.b_ctrl.to(device=a_base.device, dtype=a_base.dtype)
        tau = self.deadzone_tau.to(device=a_base.device, dtype=a_base.dtype)
        stiction = tau.unsqueeze(0) * torch.tanh(a_base / 0.15)
        return (a_base @ w.T + b.unsqueeze(0) + stiction).clamp(-1.0, 1.0)

    def latent_bias(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.dz_bias is None:
            return torch.zeros(1, self.latent_dim, device=device, dtype=dtype)
        return self.dz_bias.to(device=device, dtype=dtype).view(1, -1)

    def transform_belief(self, h_mem: torch.Tensor) -> torch.Tensor:
        return float(self.belief_polarity) * h_mem

    @staticmethod
    def from_external_adapter(
        name: str,
        ext_adapter: Any,
        *,
        action_dim: int = 2,
        latent_dim: int = 16,
    ) -> "CompactRegimeAdapter":
        """Wrap an external adapter (e.g. from ``zero_adapt.py`` or ``transfer.py``) into the bank contract."""
        # Extract forward gauge (M_fwd, d_fwd) if exposed
        m_fwd = getattr(ext_adapter, "m_fwd", getattr(ext_adapter, "M_fwd", None))
        d_fwd = getattr(ext_adapter, "d_fwd", None)
        w_ctrl = getattr(ext_adapter, "w_ctrl", getattr(ext_adapter, "W_ctrl", None))
        b_ctrl = getattr(ext_adapter, "b_ctrl", None)
        tau = getattr(ext_adapter, "deadzone_tau", getattr(ext_adapter, "stiction_tau", None))
        dz = getattr(ext_adapter, "dz_bias", None)

        # Compatibility with v1 PhysicsShiftAdapter (conj_W, conj_b)
        if w_ctrl is None and hasattr(ext_adapter, "conj_W") and ext_adapter.conj_W is not None:
            w_t = torch.as_tensor(ext_adapter.conj_W, dtype=torch.float32)
            b_t = torch.as_tensor(ext_adapter.conj_b, dtype=torch.float32)
            # In transfer.py: a_tgt = a_base @ W_ctrl + b_ctrl (or a_src = a_tgt @ M + d)
            w_ctrl = w_t.T if w_t.shape == (action_dim, action_dim) else torch.eye(action_dim)
            b_ctrl = b_t.reshape(-1) if b_t.numel() == action_dim else torch.zeros(action_dim)
            if m_fwd is None:
                m_fwd = torch.linalg.pinv(w_ctrl)
                d_fwd = -(m_fwd @ b_ctrl)

        m_fwd_t = torch.as_tensor(m_fwd, dtype=torch.float32).view(action_dim, action_dim) if m_fwd is not None else torch.eye(action_dim)
        d_fwd_t = torch.as_tensor(d_fwd, dtype=torch.float32).view(action_dim) if d_fwd is not None else torch.zeros(action_dim)
        w_ctrl_t = torch.as_tensor(w_ctrl, dtype=torch.float32).view(action_dim, action_dim) if w_ctrl is not None else torch.linalg.pinv(m_fwd_t)
        b_ctrl_t = torch.as_tensor(b_ctrl, dtype=torch.float32).view(action_dim) if b_ctrl is not None else -(w_ctrl_t @ d_fwd_t)
        tau_t = torch.as_tensor(tau, dtype=torch.float32).view(action_dim) if tau is not None else torch.zeros(action_dim)
        dz_t = torch.as_tensor(dz, dtype=torch.float32).view(latent_dim) if dz is not None else None

        ext_fwd = None
        if hasattr(ext_adapter, "forward_gauge"):
            def _fwd_wrap(
                a_t: torch.Tensor,
                z_in: Optional[torch.Tensor] = None,
                mob_feat: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                try:
                    return ext_adapter.forward_gauge(a_t, z_t=z_in, mob_feat=mob_feat)
                except TypeError:
                    try:
                        return ext_adapter.forward_gauge(a_t, z_t=z_in)
                    except TypeError:
                        return ext_adapter.forward_gauge(a_t)
            ext_fwd = _fwd_wrap

        ext_ctrl = None
        if hasattr(ext_adapter, "control_action"):
            def _ctrl_wrap(
                a_b: torch.Tensor,
                obs: Optional[torch.Tensor] = None,
                z_t: Optional[torch.Tensor] = None,
                h_dyn: Optional[torch.Tensor] = None,
                mob_feat: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                try:
                    return ext_adapter.control_action(a_b, obs=obs, z_t=z_t, h_dyn=h_dyn, mob_feat=mob_feat)
                except TypeError:
                    try:
                        return ext_adapter.control_action(a_b, obs=obs, z_t=z_t, h_dyn=h_dyn)
                    except TypeError:
                        return ext_adapter.control_action(a_b)
            ext_ctrl = _ctrl_wrap

        extra_p = int(getattr(ext_adapter, "extra_param_count", 0))
        return CompactRegimeAdapter(
            name=name,
            action_dim=action_dim,
            latent_dim=latent_dim,
            m_fwd=m_fwd_t.detach().clone(),
            d_fwd=d_fwd_t.detach().clone(),
            w_ctrl=w_ctrl_t.detach().clone(),
            b_ctrl=b_ctrl_t.detach().clone(),
            deadzone_tau=tau_t.detach().clone(),
            dz_bias=dz_t.detach().clone() if dz_t is not None else None,
            extra_param_count=extra_p,
            external_forward_gauge_fn=ext_fwd,
            external_control_fn=ext_ctrl,
        )


def fit_compact_adapter_self_supervised(
    base_model: Any,
    obs_t: np.ndarray | torch.Tensor,
    act_t: np.ndarray | torch.Tensor,
    next_obs_t: np.ndarray | torch.Tensor,
    *,
    name: str,
    h_mem_t: Optional[np.ndarray | torch.Tensor] = None,
    steps: int = 90,
    lr: float = 0.08,
    fit_latent_bias: bool = False,
    reg_identity: float = 1e-3,
    seed: int = 0,
) -> Tuple[CompactRegimeAdapter, Dict[str, float]]:
    """Zero-expert (``K_expert = 0``) self-supervised dynamics gauge fitter using ONLY frozen ``P_phi``.

    Given unlabeled physical transitions ``(o_t, a_t, o_{t+1})`` from autonomous exploration or
    failed nominal rollouts in a shifted target environment, fits ``(M_fwd, d_fwd[, dz_bias])`` by
    minimizing JEPA forward prediction error ``||z_{t+1} - (P_phi(z_t, h_t, M_fwd a_t + d_fwd) + dz_bias)||^2``
    using multi-start Lie-group initializations (identity, polarity flip, ±90deg cross-coupling),
    and derives the exact conjugate control inverse ``(W_ctrl, b_ctrl)`` with ``<= 31`` parameters!
    """
    torch.manual_seed(int(seed))
    base_model.eval()
    dev = next(base_model.parameters()).device
    dt = next(base_model.parameters()).dtype

    o_tr = torch.as_tensor(obs_t, device=dev, dtype=dt)
    a_tr = torch.as_tensor(act_t, device=dev, dtype=dt)
    on_tr = torch.as_tensor(next_obs_t, device=dev, dtype=dt)
    n_tr, act_dim = a_tr.shape
    lat_dim = int(base_model.cfg.latent_dim)

    with torch.no_grad():
        _, z_tr = base_model.encode(o_tr)
        _, zn_tr = base_model.encode(on_tr)
        if h_mem_t is not None:
            h_ref = torch.as_tensor(h_mem_t, device=dev, dtype=dt)
        elif isinstance(base_model, MQRJEPAZeroWorldModel):
            h_ref = base_model.belief_ring.init_state(n_tr, device=dev, dtype=dt)
        else:
            h_ref = torch.zeros(n_tr, base_model.cfg.state_dim, device=dev, dtype=dt)
        z_nom = base_model.predict_next(z_tr, h_ref, a_tr)
        nom_mse = float(F.mse_loss(z_nom, zn_tr).item())

    m_fwd = nn.Parameter(torch.eye(act_dim, device=dev, dtype=dt))
    d_fwd = nn.Parameter(torch.zeros(act_dim, device=dev, dtype=dt))
    dz_bias = nn.Parameter(torch.zeros(lat_dim, device=dev, dtype=dt)) if fit_latent_bias else None

    params = [m_fwd, d_fwd] + ([dz_bias] if dz_bias is not None else [])
    eye_a = torch.eye(act_dim, device=dev, dtype=dt)

    # Multi-start SO(2) / polarity initializations handle polarity inversion & strong actuator cross-coupling!
    inits: List[torch.Tensor] = [eye_a.clone(), -eye_a.clone()]
    if act_dim == 2:
        rot_pos = torch.tensor([[0.6, 0.8], [-0.8, 0.6]], device=dev, dtype=dt)
        rot_neg = torch.tensor([[0.6, -0.8], [0.8, 0.6]], device=dev, dtype=dt)
        inits.extend([rot_pos, rot_neg])

    best_loss = float("inf")
    best_state = (eye_a.clone(), torch.zeros(act_dim, device=dev, dtype=dt), torch.zeros(lat_dim, device=dev, dtype=dt) if fit_latent_bias else None)

    for m_init in inits:
        with torch.no_grad():
            m_fwd.copy_(m_init)
            d_fwd.zero_()
            if dz_bias is not None:
                dz_bias.zero_()
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(int(steps)):
            opt.zero_grad()
            a_src = (a_tr @ m_fwd.T + d_fwd.unsqueeze(0)).clamp(-1.5, 1.5)
            z_pred = base_model.predict_next(z_tr, h_ref, a_src)
            if dz_bias is not None:
                z_pred = z_pred + dz_bias.unsqueeze(0)
            loss_dyn = F.mse_loss(z_pred, zn_tr)
            loss_reg = reg_identity * (m_fwd.pow(2).mean() + d_fwd.pow(2).mean())
            if dz_bias is not None:
                loss_reg = loss_reg + 2.0 * reg_identity * dz_bias.pow(2).mean()
            (loss_dyn + loss_reg).backward()
            opt.step()
        with torch.no_grad():
            a_src = (a_tr @ m_fwd.T + d_fwd.unsqueeze(0)).clamp(-1.5, 1.5)
            z_pred = base_model.predict_next(z_tr, h_ref, a_src) + (dz_bias.unsqueeze(0) if dz_bias is not None else 0.0)
            cur_mse = float(F.mse_loss(z_pred, zn_tr).item())
            if cur_mse < best_loss:
                best_loss = cur_mse
                best_state = (
                    m_fwd.detach().clone(),
                    d_fwd.detach().clone(),
                    dz_bias.detach().clone() if dz_bias is not None else None,
                )

    m_best, d_best, dz_best = best_state
    damp = 0.04 * eye_a
    w_ctrl = torch.linalg.solve(m_best.T @ m_best + damp, m_best.T)
    b_ctrl = -(w_ctrl @ d_best)

    adapter = CompactRegimeAdapter(
        name=name,
        action_dim=act_dim,
        latent_dim=lat_dim,
        m_fwd=m_best.cpu(),
        d_fwd=d_best.cpu(),
        w_ctrl=w_ctrl.cpu(),
        b_ctrl=b_ctrl.cpu(),
        deadzone_tau=torch.zeros(act_dim, dtype=torch.float32),
        dz_bias=dz_best.cpu() if dz_best is not None else None,
    )
    return adapter, {
        "nominal_jepa_mse": nom_mse,
        "adapted_jepa_mse": best_loss,
        "rel_mse_reduction": (nom_mse - best_loss) / max(nom_mse, 1e-8),
        "param_count": float(adapter.param_count()),
    }


# ---------------------------------------------------------------------------
# Surprise-Routed Task-ID-Free Continual Bank
# ---------------------------------------------------------------------------


@dataclass
class ContinualBankConfig:
    """Configuration for ``SurpriseRoutedContinualBank``."""

    max_adapter_params: int = 128
    discount_gamma: float = 0.90      # fast exponential discount for online JEPA surprise S_t^(j)
    long_gamma: float = 0.99          # slow-timescale evidence anchor preventing late-episode false triggers
    long_rel_gain_frac: float = 0.70  # required slow-timescale relative surprise gain fraction of tau_switch
    min_switch_step: int = 2          # wait at least 2 transitions before routine switch (prevents noise triggers)
    early_spike_step: int = 1         # allow step-1 emergency switch only on extreme >3x surprise spikes
    early_spike_max_step: int = 4     # restrict emergency 1-step trigger to early episode steps (blocks late hover noise!)
    early_spike_rel_gain: float = 0.65
    tau_switch: float = 0.28          # minimum relative surprise reduction vs nominal base to activate adapter
    tau_hysteresis: float = 0.12      # extra margin required to switch between two non-base adapters
    nominal_anom_mult: float = 1.60   # nominal mean surprise multiplier above calibrated floor before switching
    reset_hdyn_on_switch: bool = True  # clear stale pre-switch dynamics-surprise ring upon adapter switch
    use_radial_jepa_verify: bool = True
    radial_jepa_alphas: Tuple[float, ...] = (1.0, 1.30, 1.70, 2.15)
    radial_jepa_margin: float = 0.04
    radial_jepa_max_smin_boost: float = 1.25
    nom_anomaly_verify_mult: float = 2.05
    nom_stall_verify_steps: int = 3
    nom_stall_obs_tol: float = 0.012
    nom_stall_act_min: float = 0.30
    control_mode: str = "direct"      # "direct", "guarded", or "mppi"


class SurpriseRoutedContinualBank:
    """Task-ID-free continual adapter bank routed online by live JEPA latent prediction surprise.

    At test time, receives **ZERO task ID**. Every episode starts conservatively on nominal base
    ``j = 0`` and evaluates all registered adapters ``j in {0..M}`` in parallel via a single batched
    forward pass of the frozen JEPA predictor ``P_phi``.
    """

    def __init__(
        self,
        base_model: Any,
        cfg: Optional[ContinualBankConfig] = None,
    ) -> None:
        self.base_model = base_model
        self.cfg = cfg or ContinualBankConfig()
        self.action_dim = int(base_model.cfg.action_dim)
        self.latent_dim = int(base_model.cfg.latent_dim)
        self.is_zero_model = isinstance(base_model, MQRJEPAZeroWorldModel)

        # Slot 0 is ALWAYS the exact identity nominal source regime
        self.adapters: List[CompactRegimeAdapter] = [
            CompactRegimeAdapter.identity("nominal", action_dim=self.action_dim, latent_dim=self.latent_dim)
        ]
        self.name_to_idx: Dict[str, int] = {"nominal": 0}

        # Calibrated nominal surprise statistics (set via calibrate_nominal_surprise on source data ONLY)
        self.nominal_mean_e0: float = 0.02
        self.nominal_std_e0: float = 0.02
        self.nominal_p95_e0: float = 0.06
        self.calibrated: bool = False

    def register_adapter(self, name: str, adapter: Any) -> int:
        """Register a compact regime adapter (enforcing ``param_count <= max_adapter_params``)."""
        if isinstance(adapter, CompactRegimeAdapter):
            comp = adapter
            comp.name = str(name)
        else:
            comp = CompactRegimeAdapter.from_external_adapter(
                str(name), adapter, action_dim=self.action_dim, latent_dim=self.latent_dim
            )
        p_cnt = comp.param_count()
        if p_cnt > int(self.cfg.max_adapter_params):
            raise ValueError(
                f"Adapter '{name}' has {p_cnt} params exceeding max_adapter_params={self.cfg.max_adapter_params}"
            )
        if name in self.name_to_idx:
            idx = self.name_to_idx[name]
            self.adapters[idx] = comp
            return idx
        idx = len(self.adapters)
        self.adapters.append(comp)
        self.name_to_idx[str(name)] = idx
        return idx

    def total_adapter_params(self) -> int:
        """Sum of parameters across all non-nominal learned adapters in the bank."""
        return sum(a.param_count() for a in self.adapters[1:])

    def storage_bytes(self) -> int:
        return sum(a.storage_bytes() for a in self.adapters[1:])

    @torch.no_grad()
    def calibrate_nominal_surprise(
        self,
        nominal_episodes: Sequence[Any],
    ) -> Dict[str, float]:
        """Calibrate nominal per-step JEPA surprise distribution strictly on source training episodes."""
        self.base_model.eval()
        dev = next(self.base_model.parameters()).device
        dt = next(self.base_model.parameters()).dtype
        surprises: List[float] = []

        for ep in nominal_episodes:
            nav_o = _ep_field(ep, "full_obs", "nav_obs", "obs")
            nav_a = _ep_field(ep, "full_actions", "nav_actions", "actions")
            if nav_o is None or nav_a is None or len(nav_a) == 0:
                continue
            o_arr = torch.as_tensor(nav_o, device=dev, dtype=dt)
            a_arr = torch.as_tensor(nav_a, device=dev, dtype=dt)
            t_steps = min(a_arr.shape[0], o_arr.shape[0] - 1)
            if t_steps <= 0:
                continue
            if self.is_zero_model:
                st = self.base_model.reset_episode_memory(1, device=dev, dtype=dt)
                pa0 = torch.zeros(1, self.action_dim, device=dev, dtype=dt)
                _, _, st, _ = self.base_model.step_online_rings(o_arr[0:1], pa0, st)
                for t in range(t_steps):
                    _, _, st, diag = self.base_model.step_online_rings(o_arr[t + 1 : t + 2], a_arr[t : t + 1], st)
                    surprises.append(float(diag["jepa_surprise_sq"][0].item()))
            else:
                _, z_all = self.base_model.encode(o_arr[: t_steps + 1])
                r_zero = torch.zeros(t_steps, self.base_model.cfg.state_dim, device=dev, dtype=dt)
                z_hat = self.base_model.predict_next(z_all[:-1], r_zero, a_arr[:t_steps])
                errs = (z_all[1:] - z_hat).pow(2).sum(dim=-1).cpu().tolist()
                surprises.extend(float(x) for x in errs)

        if surprises:
            arr = np.asarray(surprises, dtype=np.float64)
            self.nominal_mean_e0 = float(arr.mean())
            self.nominal_std_e0 = float(arr.std(ddof=1)) if len(arr) > 1 else 0.01
            self.nominal_p95_e0 = float(np.percentile(arr, 95))
            self.calibrated = True
        return {
            "n_transitions": float(len(surprises)),
            "nominal_mean_e0": self.nominal_mean_e0,
            "nominal_std_e0": self.nominal_std_e0,
            "nominal_p95_e0": self.nominal_p95_e0,
        }

    @torch.no_grad()
    def _compute_causal_mob_feat(
        self,
        z_prev: torch.Tensor,
        h_mem_prev: torch.Tensor,
        a_prev: torch.Tensor,
        z_cur: torch.Tensor,
    ) -> torch.Tensor:
        """Purely causal 2D JEPA mobility feature ``[log(rho_mob + 0.1), s_prog]`` for live adapter hooks."""
        dz_real = z_cur - z_prev
        if self.is_zero_model:
            dz_nom = self.base_model.predict_next(z_prev, h_mem_prev, a_prev, h_dyn=None) - z_prev
        else:
            dz_nom = self.base_model.predict_next(z_prev, h_mem_prev, a_prev) - z_prev
        n_real = dz_real.norm(dim=-1, keepdim=True)
        n_nom = dz_nom.norm(dim=-1, keepdim=True).clamp_min(0.05)
        rho_mob = (n_real / n_nom).clamp(0.0, 5.0)
        s_prog = ((dz_real * dz_nom).sum(dim=-1, keepdim=True) / (n_nom * n_nom)).clamp(-2.0, 4.0)
        return torch.cat([torch.log(rho_mob + 0.1), s_prog], dim=-1)

    @torch.no_grad()
    def _score_all_adapters_step(
        self,
        z_prev: torch.Tensor,
        h_mem_prev: torch.Tensor,
        a_prev: torch.Tensor,
        z_cur: torch.Tensor,
        mob_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute instantaneous JEPA surprise ``e_t^(j) = ||z_cur - P_hat_j||_2^2`` for all adapters in 1 batch."""
        m_all = len(self.adapters)
        dev, dt = z_cur.device, z_cur.dtype
        z_rep = z_prev.expand(m_all, -1)
        hm_rep = h_mem_prev.expand(m_all, -1)
        a_gauged = torch.cat(
            [ad.forward_gauge(a_prev, z_t=z_prev, mob_feat=mob_feat) for ad in self.adapters], dim=0
        )  # [M, A]
        dz_all = torch.cat([ad.latent_bias(dev, dt) for ad in self.adapters], dim=0)                 # [M, Dz]
        z_pred = self.base_model.predict_next(z_rep, hm_rep, a_gauged) + dz_all
        return (z_cur.expand(m_all, -1) - z_pred).pow(2).sum(dim=-1)  # [M]

    def make_task_id_free_policy(
        self,
        goal_obs: np.ndarray | torch.Tensor,
        *,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        r_fixed: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Construct a stateful live policy routed strictly by online JEPA surprise (ZERO task ID!)."""
        dev = next(self.base_model.parameters()).device
        dt = next(self.base_model.parameters()).dtype
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        _, z_goal = self.base_model.encode(g_t)
        m_all = len(self.adapters)

        # Precompute 1D radial JEPA verification ray & per-adapter minimum singular value (0 extra params)
        use_radial = bool(self.cfg.use_radial_jepa_verify) and (
            getattr(self.base_model.cfg, "action_space", "continuous") == "continuous"
        )
        rad_alphas_seq = tuple(float(x) for x in self.cfg.radial_jepa_alphas)
        if 1.0 not in rad_alphas_seq:
            rad_alphas_seq = (1.0,) + rad_alphas_seq
        rad_alpha_t = torch.tensor(rad_alphas_seq, device=dev, dtype=dt).view(-1, 1)
        rad_base_idx = rad_alphas_seq.index(1.0)
        ad_smin = [float(torch.linalg.svdvals(ad.m_fwd.float()).min().item()) for ad in self.adapters]

        state_box: Dict[str, Any] = {
            "active_idx": 0,  # ALWAYS starts conservatively on nominal base j=0!
            "cum_surprise": torch.zeros(m_all, device=dev, dtype=torch.float64),
            "eff_weight": 0.0,
            "cum_surprise_long": torch.zeros(m_all, device=dev, dtype=torch.float64),
            "eff_weight_long": 0.0,
            "prev_z": None,
            "prev_h_mem": None,
            "prev_o": None,
            "stall_steps": 0,
            "switch_step": None,
            "ever_switched": False,
            "routing_trace": [],
            "step_lat_ms": [],
            "zero_state": self.base_model.reset_episode_memory(1, device=dev, dtype=dt) if self.is_zero_model else None,
            "r_fixed": (
                r_fixed.to(device=dev, dtype=dt).view(1, -1)
                if r_fixed is not None
                else (
                    None
                    if self.is_zero_model
                    else torch.zeros(1, self.base_model.cfg.state_dim, device=dev, dtype=dt)
                )
            ),
        }

        if self.is_zero_model and pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
            if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                n_pre = pre_o.shape[0] - 1
                zeros_a = torch.zeros(1, self.action_dim, device=dev, dtype=dt)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                with torch.no_grad():
                    self.base_model.eval()
                    for t_p in range(n_pre):
                        if pre_a is None or t_p == 0:
                            pa_step = zeros_a
                        elif pre_a.shape[0] == n_pre:
                            pa_step = pre_a[t_p - 1 : t_p]
                        else:
                            pa_step = pre_a[min(t_p, pre_a.shape[0] - 1) : min(t_p, pre_a.shape[0] - 1) + 1]
                        _, _, state_box["zero_state"], _ = self.base_model.step_online_rings(
                            pre_o[t_p : t_p + 1], pa_step, state_box["zero_state"]
                        )

        @torch.no_grad()
        def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            self.base_model.eval()
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            is_zero_pa = bool(pa_t.abs().sum().item() < 1e-8)

            # Purely causal physical stall counter (uses only consecutive observed states & executed action)
            if state_box["prev_o"] is not None and float(pa_t.norm().item()) > float(self.cfg.nom_stall_act_min):
                if float((o_t - state_box["prev_o"]).norm().item()) < float(self.cfg.nom_stall_obs_tol):
                    state_box["stall_steps"] += 1
                else:
                    state_box["stall_steps"] = 0
            else:
                state_box["stall_steps"] = 0
            state_box["prev_o"] = o_t

            # Live causal JEPA mobility features for bimodal/external adapter hooks
            if state_box["prev_z"] is None or step_idx == 0 or is_zero_pa:
                mob_feat = torch.tensor([[0.1, 1.0]], device=dev, dtype=dt)
            else:
                _, z_probe = self.base_model.encode(o_t)
                mob_feat = self._compute_causal_mob_feat(
                    state_box["prev_z"], state_box["prev_h_mem"], pa_t, z_probe
                )

            if self.is_zero_model:
                prev_ad = self.adapters[int(state_box["active_idx"])]
                pa_for_ring = prev_ad.forward_gauge(pa_t, z_t=state_box["prev_z"], mob_feat=mob_feat)
                _, z_cur, next_zstate, _ = self.base_model.step_online_rings(o_t, pa_for_ring, state_box["zero_state"])
                state_box["zero_state"] = next_zstate
                h_mem_cur = next_zstate.h_mem
                h_dyn_cur = next_zstate.h_dyn
            else:
                _, z_cur = self.base_model.encode(o_t)
                h_mem_cur = state_box["r_fixed"]
                h_dyn_cur = None

            # 1) Update dual-timescale online JEPA prediction surprise across ALL M+1 adapters (step >= 1)
            mean_s0 = 0.0
            if state_box["prev_z"] is not None and m_all > 1:
                inst_err = self._score_all_adapters_step(
                    state_box["prev_z"], state_box["prev_h_mem"], pa_t, z_cur, mob_feat=mob_feat
                ).double()
                g = float(self.cfg.discount_gamma)
                g_long = float(self.cfg.long_gamma)
                state_box["cum_surprise"] = g * state_box["cum_surprise"] + inst_err
                state_box["eff_weight"] = g * state_box["eff_weight"] + 1.0
                state_box["cum_surprise_long"] = g_long * state_box["cum_surprise_long"] + inst_err
                state_box["eff_weight_long"] = g_long * state_box["eff_weight_long"] + 1.0

                s_vec = state_box["cum_surprise"]
                s0 = float(s_vec[0].item())
                mean_s0 = s0 / max(state_box["eff_weight"], 1.0)
                best_nonbase_rel = int(torch.argmin(s_vec[1:]).item())
                j_best = 1 + best_nonbase_rel
                s_best = float(s_vec[j_best].item())

                eps_cal = max(self.nominal_mean_e0 * max(state_box["eff_weight"], 1.0) * 0.25, 1e-4)
                rel_gain = (s0 - s_best) / (s0 + eps_cal)

                # Slow-timescale evidence anchor blocks late-episode transient spikes on nominal episodes
                sl_vec = state_box["cum_surprise_long"]
                sl0 = float(sl_vec[0].item())
                mean_sl0 = sl0 / max(state_box["eff_weight_long"], 1.0)
                sl_best = float(sl_vec[j_best].item())
                eps_l = max(self.nominal_mean_e0 * max(state_box["eff_weight_long"], 1.0) * 0.25, 1e-4)
                rel_gain_long = (sl0 - sl_best) / (sl0 + eps_l)

                cur_idx = int(state_box["active_idx"])
                # Calibrated dual-timescale anomaly check prevents late-episode false activations on nominal
                anom_ok = (not self.calibrated) or (
                    mean_s0 > self.cfg.nominal_anom_mult * self.nominal_mean_e0
                    and mean_sl0 > (0.92 * self.cfg.nominal_anom_mult) * self.nominal_mean_e0
                )
                can_early = (
                    self.cfg.early_spike_step <= step_idx <= self.cfg.early_spike_max_step
                    and rel_gain > self.cfg.early_spike_rel_gain
                    and (not self.calibrated or float(inst_err[0].item()) > 3.0 * self.nominal_p95_e0)
                )
                can_regular = (
                    step_idx >= self.cfg.min_switch_step
                    and rel_gain > self.cfg.tau_switch
                    and rel_gain_long > float(self.cfg.long_rel_gain_frac) * self.cfg.tau_switch
                    and anom_ok
                )

                new_idx = cur_idx
                if cur_idx == 0:
                    if can_early or can_regular:
                        new_idx = j_best
                        state_box["ever_switched"] = True
                        if state_box["switch_step"] is None:
                            state_box["switch_step"] = int(step_idx)
                else:
                    # Hysteresis: switch back to nominal if base is clearly best, or to another adapter on clear gain
                    s_cur = float(s_vec[cur_idx].item())
                    if s0 < s_cur * (1.0 - self.cfg.tau_hysteresis):
                        new_idx = 0
                    elif j_best != cur_idx and s_best < s_cur * (1.0 - self.cfg.tau_hysteresis):
                        new_idx = j_best

                if new_idx != cur_idx:
                    state_box["active_idx"] = new_idx
                    if self.is_zero_model and self.cfg.reset_hdyn_on_switch:
                        state_box["zero_state"].h_dyn = self.base_model.surprise_ring.init_state(
                            1, device=dev, dtype=dt
                        )
                        h_dyn_cur = state_box["zero_state"].h_dyn

            # Align prev_z and prev_h_mem strictly at step t for scoring step t+1
            state_box["prev_z"] = z_cur
            state_box["prev_h_mem"] = h_mem_cur

            # 2) Compute control action via currently routed adapter using conjugated nominal-gauge prev_action!
            idx_a = int(state_box["active_idx"])
            active_ad = self.adapters[idx_a]
            pa_eff = active_ad.forward_gauge(pa_t, z_t=z_cur, mob_feat=mob_feat)
            if self.is_zero_model:
                hm_eff = active_ad.transform_belief(h_mem_cur)
                if self.cfg.control_mode == "direct":
                    a_base = self.base_model.act_direct(z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff)
                    act = active_ad.control_action(
                        a_base, obs=o_t, z_t=z_cur, h_dyn=h_dyn_cur, mob_feat=mob_feat
                    )
                elif self.cfg.control_mode == "guarded":
                    act = self.base_model.act_guarded(z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff, adapter=active_ad, seed=seed + step_idx)
                else:
                    act = self.base_model.act_mppi(z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff, adapter=active_ad, seed=seed + step_idx)
            else:
                hm_eff = h_mem_cur
                a_base = self.base_model.act_direct(z_cur, h_mem_cur, z_goal, pa_eff)
                act = active_ad.control_action(a_base, obs=o_t, z_t=z_cur, mob_feat=mob_feat)

            # 3) Gauge-conditioned 1D Radial JEPA Energy Verification on shifted regimes or causal anomaly/stall
            if use_radial and self.cfg.control_mode == "direct":
                is_shifted = idx_a > 0
                is_nom_anom = (not is_shifted) and (
                    state_box["stall_steps"] >= int(self.cfg.nom_stall_verify_steps)
                    or (
                        self.calibrated
                        and step_idx >= 3
                        and mean_s0 > float(self.cfg.nom_anomaly_verify_mult) * self.nominal_mean_e0
                    )
                )
                if is_shifted or is_nom_anom:
                    if is_shifted and state_box["stall_steps"] >= 1:
                        act = (act * (1.0 + 0.25 * min(state_box["stall_steps"], 4))).clamp(-1.0, 1.0)
                    if (
                        ad_smin[idx_a] <= float(self.cfg.radial_jepa_max_smin_boost)
                        and float(act.abs().max().item()) < 0.98
                    ):
                        n_a = rad_alpha_t.shape[0]
                        a_cands = (rad_alpha_t * act).clamp(-1.0, 1.0)
                        z_rep = z_cur.expand(n_a, -1)
                        hm_rep = hm_eff.expand(n_a, -1)
                        a_fg = active_ad.forward_gauge(a_cands, z_t=z_rep, mob_feat=mob_feat.expand(n_a, -1))
                        if self.is_zero_model:
                            zp = self.base_model.predict_next(
                                z_rep, hm_rep, a_fg, h_dyn=h_dyn_cur.expand(n_a, -1)
                            )
                        else:
                            zp = self.base_model.predict_next(z_rep, hm_rep, a_fg)
                        zp = zp + active_ad.latent_bias(dev, dt).expand(n_a, -1)
                        e_cands = (zp - z_goal.expand(n_a, -1)).pow(2).sum(dim=-1)
                        e_base = float(e_cands[rad_base_idx].item())
                        best_i = int(torch.argmin(e_cands).item())
                        if best_i != rad_base_idx and float(e_cands[best_i].item()) <= (
                            1.0 - float(self.cfg.radial_jepa_margin)
                        ) * e_base:
                            act = a_cands[best_i : best_i + 1]

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            state_box["step_lat_ms"].append(elapsed_ms)
            state_box["routing_trace"].append(idx_a)
            return act[0].detach().cpu().numpy().astype(np.float32)

        _policy.state_box = state_box  # type: ignore[attr-defined]
        return _policy

    @torch.no_grad()
    def rollout_task_id_free(
        self,
        env: Any,
        episode: Any,
        *,
        true_regime: Optional[str] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Run one closed-loop MuJoCo rollout with ZERO task ID passed to the controller.

        Matches `@rsi-lead`'s #40 contract:
            returns ``{"success", "reached", "collided", "final_dist", "steps", "routed_name",
            "true_regime", "routing_correct", "false_activation", "switch_step", ...}``.
        """
        goal_obs = _ep_field(episode, "goal_obs")
        obs_seq = _ep_field(episode, "obs_seq")
        r_fixed = None
        if not self.is_zero_model and obs_seq is not None:
            dev = next(self.base_model.parameters()).device
            dt = next(self.base_model.parameters()).dtype
            o_t = torch.as_tensor(obs_seq, device=dev, dtype=dt).unsqueeze(0)
            wm = _ep_field(episode, "write_mask")
            wm_t = torch.as_tensor(wm, device=dev, dtype=dt).unsqueeze(0) if wm is not None else None
            r_fixed = self.base_model.rollout_memory(o_t, write_mask=wm_t)["r_last"]

        pre_obs = obs_seq if (self.is_zero_model and obs_seq is not None and len(obs_seq) > 1) else None
        hist_actions = _ep_field(episode, "hist_actions")
        pre_act = hist_actions if (pre_obs is not None and hist_actions is not None and len(hist_actions) > 0) else None
        pol = self.make_task_id_free_policy(
            goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act, r_fixed=r_fixed, seed=seed
        )

        if hasattr(env, "rollout_policy"):
            res = env.rollout_policy(episode, pol)
        else:
            res = rollout_robotics_episode(env, episode, pol)

        sb = pol.state_box  # type: ignore[attr-defined]
        trace = sb["routing_trace"]
        # Majority route after warmup (or final route)
        tail = trace[min(self.cfg.min_switch_step, max(0, len(trace) - 1)) :] if trace else [0]
        final_idx = int(sb["active_idx"])
        routed_name = self.adapters[final_idx].name
        regime_label = str(true_regime) if true_regime is not None else str(_ep_field(episode, "regime_name", default="unknown"))
        is_nominal = regime_label in ("nominal", "source", "source_base", "old")
        false_act = bool(is_nominal and (final_idx != 0 or sb["ever_switched"]))
        reached = bool(res.get("reached", False))
        collided = bool(
            res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False))))
        )
        success = bool(res.get("success", reached and not collided))

        surp_dict = {
            ad.name: float(sb["cum_surprise"][i].item()) for i, ad in enumerate(self.adapters)
        }
        return {
            "success": success,
            "reached": reached,
            "collided": collided,
            "final_dist": float(res.get("final_dist", 0.0)),
            "steps": int(res.get("steps", len(trace))),
            "routed_name": routed_name,
            "true_regime": regime_label,
            "routing_correct": bool(routed_name == ("nominal" if is_nominal else regime_label)),
            "false_activation": false_act,
            "switch_step": sb["switch_step"],
            "surprises": surp_dict,
            "mean_step_latency_ms": float(np.mean(sb["step_lat_ms"])) if sb["step_lat_ms"] else 0.0,
        }

    @torch.no_grad()
    def evaluate_mixed_continual_stream(
        self,
        regime_eval_sets: Dict[str, Tuple[Any, Sequence[Any]]],
        *,
        nominal_key: str = "nominal",
        nominal_solo_success: Optional[float] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate a mixed old + shifted continual test stream with ZERO task ID provided.

        Args:
            regime_eval_sets: Mapping ``regime_name -> (env, episodes)``.
            nominal_key: Key identifying the old/nominal source regime.
            nominal_solo_success: Optional pre-expansion nominal success rate for exact
                ``true_task_id_free_f_old = max(0, nominal_solo_success - old_task_id_free_success)``.
        """
        per_regime: Dict[str, Dict[str, float]] = {}
        all_routing_correct: List[float] = []
        all_latencies: List[float] = []
        old_false_acts: List[float] = []
        old_succs: List[float] = []
        shifted_succs: List[float] = []

        for r_idx, (r_name, (env, eps)) in enumerate(regime_eval_sets.items()):
            rows = [
                self.rollout_task_id_free(env, ep, true_regime=r_name, seed=seed + 100 * r_idx + i)
                for i, ep in enumerate(eps)
            ]
            succ_m = float(np.mean([float(r["success"]) for r in rows]))
            route_m = float(np.mean([float(r["routing_correct"]) for r in rows]))
            fa_m = float(np.mean([float(r["false_activation"]) for r in rows]))
            lat_m = float(np.mean([float(r["mean_step_latency_ms"]) for r in rows]))
            sw_steps = [r["switch_step"] for r in rows if r["switch_step"] is not None]
            per_regime[r_name] = {
                "success_rate": succ_m,
                "routing_acc": route_m,
                "false_activation_rate": fa_m,
                "mean_switch_step": float(np.mean(sw_steps)) if sw_steps else -1.0,
                "mean_step_latency_ms": lat_m,
            }
            all_routing_correct.extend(float(r["routing_correct"]) for r in rows)
            all_latencies.extend(float(r["mean_step_latency_ms"]) for r in rows)
            if r_name == nominal_key:
                old_false_acts.extend(float(r["false_activation"]) for r in rows)
                old_succs.extend(float(r["success"]) for r in rows)
            else:
                shifted_succs.extend(float(r["success"]) for r in rows)

        old_succ_mean = float(np.mean(old_succs)) if old_succs else 1.0
        base_ref = nominal_solo_success if nominal_solo_success is not None else old_succ_mean
        true_f_old = max(0.0, float(base_ref) - old_succ_mean)

        return {
            "regime_routing_acc": float(np.mean(all_routing_correct)) if all_routing_correct else 0.0,
            "old_false_activation_rate": float(np.mean(old_false_acts)) if old_false_acts else 0.0,
            "old_success_task_id_free": old_succ_mean,
            "true_task_id_free_f_old": true_f_old,
            "shifted_success_mean": float(np.mean(shifted_succs)) if shifted_succs else 0.0,
            "n_adapters": len(self.adapters) - 1,
            "total_adapter_params": self.total_adapter_params(),
            "storage_bytes": self.storage_bytes(),
            "mean_step_latency_ms": float(np.mean(all_latencies)) if all_latencies else 0.0,
            "per_regime": per_regime,
        }


__all__ = [
    "CompactRegimeAdapter",
    "ContinualBankConfig",
    "SurpriseRoutedContinualBank",
    "fit_compact_adapter_self_supervised",
]

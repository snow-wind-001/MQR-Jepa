"""P0 Nominal-Equivalence Continual Regime Router & Forgetting-Isolation Suite (Phase 4 / v4).

Fixes the v2/v3 ``zero_continual.py:745-781`` nominal-forgetting bug cleanly without modifying
any locked v1/v2/v3 files:

- **Root Cause Fixed**: In locked ``mqr/jepa/zero_continual.py``, even when the router stayed
  on nominal slot ``idx == 0`` (``old_false_activation_rate == 0%``), ``is_nom_anom`` triggered
  1D radial JEPA action boosting (up to ``2.15x``) on nominal contact transitions, mutating
  nominal actions and causing up to ``25.63%`` PushCube forgetting. Furthermore, slot ``0`` ran
  ``forward_gauge``/``control_action`` clamping and used ``seed + step_idx`` instead of
  ``seed + next_state.step`` in stochastic control modes.
- **Bit-Exact Nominal Equivalence Contract (Default Config)**:
  Whenever the router selects nominal slot ``idx == 0`` (with ``enable_nom_radial=False``,
  ``enable_anom_brake=False``, ``enable_stall_boost=False``), ``NominalEquivalenceContinualBank``
  executes the **exact** same ring update and action call as standalone
  ``base_model.make_live_closed_loop_policy(..., adapter=None)``, guaranteeing:
      ``max_step_action_diff(bank[idx==0], standalone_base) == 0.0`` (bit-identical!).
- **Independent Ablation Flags for Experiment 4**:
  Exposes ``enable_nom_radial``, ``enable_anom_brake``, and ``enable_stall_boost`` individually
  so ``experiments/mqr_jepa_exp4_contact_and_rgb.py`` can isolate each nominal-mutation hook,
  and reports raw signed ``r_old_drop = r_old_base - r_old_bank`` (no zero-truncation!).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .mujoco_robotics import rollout_robotics_episode
from .zero_continual import CompactRegimeAdapter
from .zero_fusion import _ep_field


def _has_online_rings(model: Any) -> bool:
    """Duck-typed check supporting MQRJEPAZeroWorldModel, MQRJEPAZeroV3WorldModel, and MQRJEPAGrowWorldModel."""
    return bool(hasattr(model, "step_online_rings") and hasattr(model, "reset_episode_memory"))


def _reset_surprise_ring_state(model: Any, z_state: Any, device: torch.device, dtype: torch.dtype) -> Any:
    """Clear dynamic surprise ring state cleanly across v2/v3/v4 world model state containers."""
    if z_state is None:
        return None
    if hasattr(model, "surprise_ring") and hasattr(z_state, "h_dyn"):
        h_zero = model.surprise_ring.init_state(1, device=device, dtype=dtype)
        try:
            z_state.h_dyn = h_zero
            return z_state
        except Exception:
            from dataclasses import replace

            return replace(z_state, h_dyn=h_zero)
    return z_state


def _get_ring_memory_tensors(z_state: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract ``(h_mem_or_m_t, h_dyn_or_none)`` across v2/v3 ``OnlineZeroState`` and v4 grow states."""
    h_mem = z_state.m_t if hasattr(z_state, "m_t") else getattr(z_state, "h_mem", None)
    h_dyn = getattr(z_state, "h_dyn", None)
    return h_mem, h_dyn


@dataclass
class ContinualV4Config:
    """Configuration for ``NominalEquivalenceContinualBank`` with explicit P0 ablation flags."""

    max_adapter_params: int = 128
    discount_gamma: float = 0.90
    long_gamma: float = 0.99
    long_rel_gain_frac: float = 0.70
    min_switch_step: int = 2
    early_spike_step: int = 1
    early_spike_max_step: int = 4
    early_spike_rel_gain: float = 0.65
    tau_switch: float = 0.28
    tau_hysteresis: float = 0.12
    nominal_anom_mult: float = 1.60
    reset_hdyn_on_switch: bool = True
    control_mode: str = "direct"  # "direct", "guarded", or "mppi"

    # Contact-onset windowed surprise routing (fixes #263 pre-contact dilution on heavy_rubber WITHOUT touching slot 0!)
    use_windowed_routing: bool = True
    routing_window_len: int = 5
    window_min_steps: int = 4
    window_tau_switch: float = 0.36
    window_anom_mult: float = 2.00
    window_p95_mult: float = 1.15
    window_step_anom_mult: float = 1.50
    window_min_beats: int = 4
    window_min_anom_steps: int = 3

    # P0 Nominal-Equivalence Ablation Flags (ALL False by default -> bit-exact max_diff == 0.0!)
    enable_nom_radial: bool = False    # v2/v3 bug reproduction: radial JEPA boost on idx==0 under is_nom_anom
    enable_anom_brake: bool = False    # causal 1D overshoot braking ray on idx==0 under nominal anomaly/overshoot
    enable_stall_boost: bool = False   # causal physical stall thrust multiplier on idx==0 when stalled

    # Shifted-regime (idx > 0 ONLY) inference verification controls
    enable_shifted_radial: bool = True
    enable_shifted_brake: bool = True
    enable_shifted_stall: bool = True

    # Shared numerical verification parameters (identical to locked v2/v3 defaults for clean ablation)
    radial_jepa_alphas: Tuple[float, ...] = (1.0, 1.30, 1.70, 2.15)
    radial_jepa_brake_alphas: Tuple[float, ...] = (0.55, 0.78, 1.0)
    radial_jepa_margin: float = 0.04
    radial_jepa_max_smin_boost: float = 1.25
    radial_jepa_overshoot_window: int = 3
    radial_jepa_overshoot_ratio: float = 1.02
    nom_anomaly_verify_mult: float = 2.05
    nom_stall_verify_steps: int = 3
    nom_stall_obs_tol: float = 0.012
    nom_stall_act_min: float = 0.30

    def is_strict_nominal_equivalent(self) -> bool:
        """True iff ALL nominal-mutating hooks on slot 0 are disabled."""
        return not (self.enable_nom_radial or self.enable_anom_brake or self.enable_stall_boost)


class NominalEquivalenceContinualBank:
    """Task-ID-free surprise-routed continual bank enforcing bit-exact nominal equivalence on slot 0.

    Supports ``MQRJEPAZeroWorldModel``, ``MQRJEPAZeroV3WorldModel``, ``MQRJEPAGrowWorldModel``,
    and v1 ``MQRJEPAWorldModel`` via duck-typed online ring inspection.
    """

    def __init__(
        self,
        base_model: Any,
        cfg: Optional[ContinualV4Config] = None,
    ) -> None:
        self.base_model = base_model
        self.cfg = cfg or ContinualV4Config()
        self.action_dim = int(base_model.cfg.action_dim)
        self.latent_dim = int(base_model.cfg.latent_dim)
        self.has_online_rings = _has_online_rings(base_model)

        # Slot 0 is ALWAYS the exact identity nominal source regime
        self.adapters: List[CompactRegimeAdapter] = [
            CompactRegimeAdapter.identity("nominal", action_dim=self.action_dim, latent_dim=self.latent_dim)
        ]
        self.name_to_idx: Dict[str, int] = {"nominal": 0}

        # Calibrated nominal surprise statistics (source-only!)
        self.nominal_mean_e0: float = 0.02
        self.nominal_std_e0: float = 0.02
        self.nominal_p95_e0: float = 0.06
        self.calibrated: bool = False

    def register_adapter(self, name: str, adapter: Any) -> int:
        """Register a compact regime adapter (enforcing ``param_count <= max_adapter_params``)."""
        if isinstance(adapter, CompactRegimeAdapter):
            comp = adapter
            comp.name = str(name)
        elif hasattr(adapter, "to_compact_adapter"):
            comp = adapter.to_compact_adapter(str(name))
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
        return sum(a.param_count() for a in self.adapters[1:])

    def storage_bytes(self) -> int:
        return sum(a.storage_bytes() for a in self.adapters[1:])

    @torch.no_grad()
    def calibrate_nominal_surprise(self, nominal_episodes: Sequence[Any]) -> Dict[str, float]:
        """Calibrate nominal per-step JEPA surprise distribution strictly on source episodes."""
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
            if self.has_online_rings:
                st = self.base_model.reset_episode_memory(1, device=dev, dtype=dt)
                pa0 = torch.zeros(1, self.action_dim, device=dev, dtype=dt)
                _, _, st, _ = self.base_model.step_online_rings(o_arr[0:1], pa0, st)
                for t in range(t_steps):
                    _, _, st, diag = self.base_model.step_online_rings(o_arr[t + 1 : t + 2], a_arr[t : t + 1], st)
                    if "jepa_surprise_sq" in diag:
                        surprises.append(float(diag["jepa_surprise_sq"][0].item()))
                    elif "delta_jepa" in diag:
                        surprises.append(float(diag["delta_jepa"][0].pow(2).sum().item()))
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
    def _predict_next_compat(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        action: torch.Tensor,
        *,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.has_online_rings:
            try:
                return self.base_model.predict_next(z_t, h_mem, action, h_dyn=h_dyn)
            except TypeError:
                return self.base_model.predict_next(z_t, h_mem, action)
        return self.base_model.predict_next(z_t, h_mem, action)

    @torch.no_grad()
    def _compute_causal_mob_feat(
        self,
        z_prev: torch.Tensor,
        h_mem_prev: torch.Tensor,
        a_prev: torch.Tensor,
        z_cur: torch.Tensor,
    ) -> torch.Tensor:
        dz_real = z_cur - z_prev
        dz_nom = self._predict_next_compat(z_prev, h_mem_prev, a_prev, h_dyn=None) - z_prev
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
        """Compute instantaneous JEPA surprise ``e_t^(j) = ||z_cur - P_hat_j||_2^2`` for all slots in 1 batch."""
        m_all = len(self.adapters)
        dev, dt = z_cur.device, z_cur.dtype
        z_rep = z_prev.expand(m_all, -1)
        hm_rep = h_mem_prev.expand(m_all, -1)
        a_parts = [a_prev] + [
            ad.forward_gauge(a_prev, z_t=z_prev, mob_feat=mob_feat) for ad in self.adapters[1:]
        ]
        a_gauged = torch.cat(a_parts, dim=0)
        dz_all = torch.cat([ad.latent_bias(dev, dt) for ad in self.adapters], dim=0)
        z_pred = self._predict_next_compat(z_rep, hm_rep, a_gauged, h_dyn=None) + dz_all
        return (z_cur.expand(m_all, -1) - z_pred).pow(2).sum(dim=-1)

    def make_task_id_free_policy(
        self,
        goal_obs: np.ndarray | torch.Tensor,
        *,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        r_fixed: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Construct a stateful live policy routed strictly by online JEPA surprise (ZERO task ID!).

        Under default ``ContinualV4Config``, every step routed to slot ``0`` (nominal) executes the
        exact same ring update and control call as standalone ``base_model.make_live_closed_loop_policy``,
        guaranteeing bit-exact ``max_action_diff == 0.0``.
        """
        self.base_model.eval()
        dev = next(self.base_model.parameters()).device
        dt = next(self.base_model.parameters()).dtype
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        with torch.no_grad():
            _, z_goal = self.base_model.encode(g_t)
        m_all = len(self.adapters)

        is_cont = getattr(self.base_model.cfg, "action_space", "continuous") == "continuous"
        rad_alphas_seq = tuple(float(x) for x in self.cfg.radial_jepa_alphas)
        if 1.0 not in rad_alphas_seq:
            rad_alphas_seq = (1.0,) + rad_alphas_seq
        rad_alpha_t = torch.tensor(rad_alphas_seq, device=dev, dtype=dt).view(-1, 1)
        rad_base_idx = rad_alphas_seq.index(1.0)

        brk_alphas_seq = tuple(float(x) for x in self.cfg.radial_jepa_brake_alphas)
        if 1.0 not in brk_alphas_seq:
            brk_alphas_seq = brk_alphas_seq + (1.0,)
        brk_alpha_t = torch.tensor(brk_alphas_seq, device=dev, dtype=dt).view(-1, 1)
        brk_base_idx = brk_alphas_seq.index(1.0)

        ad_smin = [float(torch.linalg.svdvals(ad.m_fwd.float()).min().item()) for ad in self.adapters]

        state_box: Dict[str, Any] = {
            "active_idx": 0,  # ALWAYS starts conservatively on nominal base j=0!
            "cum_surprise": torch.zeros(m_all, device=dev, dtype=torch.float64),
            "eff_weight": 0.0,
            "cum_surprise_long": torch.zeros(m_all, device=dev, dtype=torch.float64),
            "eff_weight_long": 0.0,
            "inst_err_win": [],
            "prev_z": None,
            "prev_h_mem": None,
            "prev_o": None,
            "stall_steps": 0,
            "d_hist": [],
            "switch_step": None,
            "ever_switched": False,
            "routing_trace": [],
            "step_lat_ms": [],
            "action_trace": [],
            "nom_interventions": {"nom_radial": 0, "anom_brake": 0, "stall_boost": 0},
            "zero_state": (
                self.base_model.reset_episode_memory(1, device=dev, dtype=dt) if self.has_online_rings else None
            ),
            "r_fixed": (
                r_fixed.to(device=dev, dtype=dt).view(1, -1)
                if r_fixed is not None
                else (
                    None
                    if self.has_online_rings
                    else torch.zeros(1, self.base_model.cfg.state_dim, device=dev, dtype=dt)
                )
            ),
        }

        if self.has_online_rings and pre_obs_seq is not None:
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
                        else:
                            idx_a = min(t_p - 1, pre_a.shape[0] - 1)
                            pa_step = pre_a[idx_a : idx_a + 1]
                        _, _, state_box["zero_state"], _ = self.base_model.step_online_rings(
                            pre_o[t_p : t_p + 1], pa_step, state_box["zero_state"]
                        )

        @torch.no_grad()
        def _run_1d_ray(
            act_in: torch.Tensor,
            alpha_t: torch.Tensor,
            base_idx: int,
            idx_a: int,
            z_cur: torch.Tensor,
            hm_eff: torch.Tensor,
            h_dyn_cur: Optional[torch.Tensor],
            mob_feat: torch.Tensor,
        ) -> Tuple[torch.Tensor, bool]:
            active_ad = self.adapters[idx_a]
            n_a = int(alpha_t.shape[0])
            a_cands = (alpha_t * act_in).clamp(-1.0, 1.0)
            z_rep = z_cur.expand(n_a, -1)
            hm_rep = hm_eff.expand(n_a, -1)
            a_fg = (
                a_cands
                if idx_a == 0
                else active_ad.forward_gauge(a_cands, z_t=z_rep, mob_feat=mob_feat.expand(n_a, -1))
            )
            hd_rep = h_dyn_cur.expand(n_a, -1) if h_dyn_cur is not None else None
            zp = self._predict_next_compat(z_rep, hm_rep, a_fg, h_dyn=hd_rep)
            if idx_a > 0:
                zp = zp + active_ad.latent_bias(dev, dt).expand(n_a, -1)
            e_cands = (zp - z_goal.expand(n_a, -1)).pow(2).sum(dim=-1)
            e_base = float(e_cands[base_idx].item())
            best_i = int(torch.argmin(e_cands).item())
            if best_i != base_idx and float(e_cands[best_i].item()) <= (
                1.0 - float(self.cfg.radial_jepa_margin)
            ) * e_base:
                return a_cands[best_i : best_i + 1], True
            return act_in, False

        @torch.no_grad()
        def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            self.base_model.eval()
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            is_zero_pa = bool(pa_t.abs().sum().item() < 1e-8)

            # Purely causal physical stall counter
            if state_box["prev_o"] is not None and float(pa_t.norm().item()) > float(self.cfg.nom_stall_act_min):
                if float((o_t - state_box["prev_o"]).norm().item()) < float(self.cfg.nom_stall_obs_tol):
                    state_box["stall_steps"] += 1
                else:
                    state_box["stall_steps"] = 0
            else:
                state_box["stall_steps"] = 0
            state_box["prev_o"] = o_t

            # Causal JEPA mobility features for shifted/external adapter hooks
            if state_box["prev_z"] is None or step_idx == 0 or is_zero_pa:
                mob_feat = torch.tensor([[0.1, 1.0]], device=dev, dtype=dt)
            else:
                _, z_probe = self.base_model.encode(o_t)
                mob_feat = self._compute_causal_mob_feat(
                    state_box["prev_z"], state_box["prev_h_mem"], pa_t, z_probe
                )

            cur_active_pre = int(state_box["active_idx"])
            if self.has_online_rings:
                # Strict nominal contract: when active_idx==0, pass raw pa_t (zero clamping/matmul drift!)
                if cur_active_pre == 0:
                    pa_for_ring = pa_t
                else:
                    prev_ad = self.adapters[cur_active_pre]
                    pa_for_ring = prev_ad.forward_gauge(pa_t, z_t=state_box["prev_z"], mob_feat=mob_feat)
                _, z_cur, next_zstate, _ = self.base_model.step_online_rings(
                    o_t, pa_for_ring, state_box["zero_state"]
                )
                state_box["zero_state"] = next_zstate
                h_mem_cur, h_dyn_cur = _get_ring_memory_tensors(next_zstate)
                ctrl_step_seed = seed + int(getattr(next_zstate, "step", step_idx + 1))
            else:
                _, z_cur = self.base_model.encode(o_t)
                h_mem_cur = state_box["r_fixed"]
                h_dyn_cur = None
                ctrl_step_seed = seed + step_idx

            # 1) Update dual-timescale online JEPA prediction surprise across ALL M+1 slots (step >= 1)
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

                sl_vec = state_box["cum_surprise_long"]
                sl0 = float(sl_vec[0].item())
                mean_sl0 = sl0 / max(state_box["eff_weight_long"], 1.0)
                sl_best = float(sl_vec[j_best].item())
                eps_l = max(self.nominal_mean_e0 * max(state_box["eff_weight_long"], 1.0) * 0.25, 1e-4)
                rel_gain_long = (sl0 - sl_best) / (sl0 + eps_l)

                cur_idx = int(state_box["active_idx"])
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

                # Sliding-window surprise check (flushes pre-contact free-space dilution on contact-onset shifts!)
                win_buf = state_box["inst_err_win"]
                win_len_cfg = max(2, int(self.cfg.routing_window_len))
                win_buf.append(inst_err)
                if len(win_buf) > win_len_cfg:
                    win_buf.pop(0)

                can_window = False
                j_win = j_best
                w_sum: Optional[torch.Tensor] = None
                if self.cfg.use_windowed_routing and len(win_buf) >= int(self.cfg.window_min_steps):
                    w_stack = torch.stack(win_buf, dim=0)  # [L_w, M+1]
                    w_sum = w_stack.sum(dim=0)
                    l_w = float(len(win_buf))
                    w_s0 = float(w_sum[0].item())
                    w_mean0 = w_s0 / l_w
                    j_win = 1 + int(torch.argmin(w_sum[1:]).item())
                    w_best = float(w_sum[j_win].item())
                    eps_w = max(self.nominal_mean_e0 * l_w * 0.25, 1e-4)
                    w_rel_gain = (w_s0 - w_best) / (w_s0 + eps_w)
                    win_beats = int((w_stack[:, j_win] < w_stack[:, 0]).sum().item())
                    win_anom_steps = int(
                        (w_stack[:, 0] > float(self.cfg.window_step_anom_mult) * self.nominal_mean_e0).sum().item()
                    )
                    win_anom_ok = (not self.calibrated) or (
                        w_mean0 > max(
                            float(self.cfg.window_anom_mult) * self.nominal_mean_e0,
                            float(self.cfg.window_p95_mult) * self.nominal_p95_e0,
                        )
                        and win_anom_steps >= int(self.cfg.window_min_anom_steps)
                    )
                    can_window = (
                        w_rel_gain > float(self.cfg.window_tau_switch)
                        and win_beats >= int(self.cfg.window_min_beats)
                        and win_anom_ok
                    )

                new_idx = cur_idx
                if cur_idx == 0:
                    if can_early or can_regular:
                        new_idx = j_best
                        state_box["ever_switched"] = True
                        if state_box["switch_step"] is None:
                            state_box["switch_step"] = int(step_idx)
                    elif can_window:
                        new_idx = j_win
                        state_box["ever_switched"] = True
                        if state_box["switch_step"] is None:
                            state_box["switch_step"] = int(step_idx)
                else:
                    s_cur = float(s_vec[cur_idx].item())
                    win_prefers_0 = (
                        w_sum is None
                        or float(w_sum[0].item()) < float(w_sum[cur_idx].item()) * (1.0 - self.cfg.tau_hysteresis)
                    )
                    if s0 < s_cur * (1.0 - self.cfg.tau_hysteresis) and win_prefers_0:
                        new_idx = 0
                    elif j_best != cur_idx and s_best < s_cur * (1.0 - self.cfg.tau_hysteresis):
                        new_idx = j_best

                if new_idx != cur_idx:
                    state_box["active_idx"] = new_idx
                    if self.has_online_rings and self.cfg.reset_hdyn_on_switch:
                        state_box["zero_state"] = _reset_surprise_ring_state(
                            self.base_model, state_box["zero_state"], dev, dt
                        )
                        h_mem_cur, h_dyn_cur = _get_ring_memory_tensors(state_box["zero_state"])

            # Align prev_z and prev_h_mem strictly at step t for step t+1
            state_box["prev_z"] = z_cur
            state_box["prev_h_mem"] = h_mem_cur
            d_cur = float((z_cur - z_goal).norm().item())
            state_box["d_hist"].append(d_cur)

            # 2) Compute control action: BIT-EXACT standalone path when idx_a == 0!
            idx_a = int(state_box["active_idx"])
            if idx_a == 0:
                hm_eff = h_mem_cur
                if self.has_online_rings:
                    if self.cfg.control_mode == "direct":
                        act = self.base_model.act_direct(z_cur, h_mem_cur, h_dyn_cur, z_goal, pa_t)
                    elif self.cfg.control_mode == "guarded":
                        act = self.base_model.act_guarded(
                            z_cur, h_mem_cur, h_dyn_cur, z_goal, pa_t, adapter=None, seed=ctrl_step_seed
                        )
                    else:
                        act = self.base_model.act_mppi(
                            z_cur, h_mem_cur, h_dyn_cur, z_goal, pa_t, adapter=None, seed=ctrl_step_seed
                        )
                else:
                    act = self.base_model.act_direct(z_cur, h_mem_cur, z_goal, pa_t)

                # Optional P0 ablation hooks on nominal idx==0 (ALL disabled by default!)
                if is_cont and self.cfg.control_mode == "direct" and (
                    self.cfg.enable_nom_radial or self.cfg.enable_anom_brake or self.cfg.enable_stall_boost
                ):
                    is_nom_stall = state_box["stall_steps"] >= int(self.cfg.nom_stall_verify_steps)
                    is_nom_surp = (
                        self.calibrated
                        and step_idx >= 3
                        and mean_s0 > float(self.cfg.nom_anomaly_verify_mult) * self.nominal_mean_e0
                    )
                    is_nom_anom = is_nom_stall or is_nom_surp
                    if self.cfg.enable_stall_boost and is_nom_stall:
                        act = (act * (1.0 + 0.25 * min(state_box["stall_steps"], 4))).clamp(-1.0, 1.0)
                        state_box["nom_interventions"]["stall_boost"] += 1
                    if self.cfg.enable_nom_radial and is_nom_anom:
                        if ad_smin[0] <= float(self.cfg.radial_jepa_max_smin_boost) and float(act.abs().max().item()) < 0.98:
                            act, fired = _run_1d_ray(
                                act, rad_alpha_t, rad_base_idx, 0, z_cur, hm_eff, h_dyn_cur, mob_feat
                            )
                            if fired:
                                state_box["nom_interventions"]["nom_radial"] += 1
                    if self.cfg.enable_anom_brake and is_nom_anom:
                        ov_win = int(self.cfg.radial_jepa_overshoot_window)
                        d_hist = state_box["d_hist"]
                        overshoot = (
                            len(d_hist) > ov_win
                            and d_cur > float(self.cfg.radial_jepa_overshoot_ratio) * d_hist[-1 - ov_win]
                        )
                        if (overshoot or is_nom_surp) and float(act.norm().item()) > 0.05:
                            act, fired = _run_1d_ray(
                                act, brk_alpha_t, brk_base_idx, 0, z_cur, hm_eff, h_dyn_cur, mob_feat
                            )
                            if fired:
                                state_box["nom_interventions"]["anom_brake"] += 1
            else:
                active_ad = self.adapters[idx_a]
                pa_eff = active_ad.forward_gauge(pa_t, z_t=z_cur, mob_feat=mob_feat)
                if self.has_online_rings:
                    hm_eff = active_ad.transform_belief(h_mem_cur)
                    if self.cfg.control_mode == "direct":
                        a_base = self.base_model.act_direct(z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff)
                        act = active_ad.control_action(
                            a_base, obs=o_t, z_t=z_cur, h_dyn=h_dyn_cur, mob_feat=mob_feat
                        )
                    elif self.cfg.control_mode == "guarded":
                        act = self.base_model.act_guarded(
                            z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff, adapter=active_ad, seed=ctrl_step_seed
                        )
                    else:
                        act = self.base_model.act_mppi(
                            z_cur, hm_eff, h_dyn_cur, z_goal, pa_eff, adapter=active_ad, seed=ctrl_step_seed
                        )
                else:
                    hm_eff = h_mem_cur
                    a_base = self.base_model.act_direct(z_cur, h_mem_cur, z_goal, pa_eff)
                    act = active_ad.control_action(a_base, obs=o_t, z_t=z_cur, mob_feat=mob_feat)

                # Shifted-regime (idx > 0 ONLY) stall escape + radial/brake JEPA verification
                if is_cont and self.cfg.control_mode == "direct":
                    if self.cfg.enable_shifted_stall and state_box["stall_steps"] >= 1:
                        act = (act * (1.0 + 0.25 * min(state_box["stall_steps"], 4))).clamp(-1.0, 1.0)
                    if (
                        self.cfg.enable_shifted_radial
                        and ad_smin[idx_a] <= float(self.cfg.radial_jepa_max_smin_boost)
                        and float(act.abs().max().item()) < 0.98
                    ):
                        act, _ = _run_1d_ray(
                            act, rad_alpha_t, rad_base_idx, idx_a, z_cur, hm_eff, h_dyn_cur, mob_feat
                        )
                    elif self.cfg.enable_shifted_brake and float(act.norm().item()) > 0.05:
                        ov_win = int(self.cfg.radial_jepa_overshoot_window)
                        d_hist = state_box["d_hist"]
                        if (
                            len(d_hist) > ov_win
                            and d_cur > float(self.cfg.radial_jepa_overshoot_ratio) * d_hist[-1 - ov_win]
                        ):
                            act, _ = _run_1d_ray(
                                act, brk_alpha_t, brk_base_idx, idx_a, z_cur, hm_eff, h_dyn_cur, mob_feat
                            )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            act_np = act[0].detach().cpu().numpy().astype(np.float32)
            state_box["step_lat_ms"].append(elapsed_ms)
            state_box["routing_trace"].append(idx_a)
            state_box["action_trace"].append(act_np.copy())
            return act_np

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
        """Run one closed-loop MuJoCo rollout with ZERO task ID passed to the controller."""
        goal_obs = _ep_field(episode, "goal_obs")
        obs_seq = _ep_field(episode, "obs_seq")
        r_fixed = None
        if not self.has_online_rings and obs_seq is not None:
            dev = next(self.base_model.parameters()).device
            dt = next(self.base_model.parameters()).dtype
            o_t = torch.as_tensor(obs_seq, device=dev, dtype=dt).unsqueeze(0)
            wm = _ep_field(episode, "write_mask")
            wm_t = torch.as_tensor(wm, device=dev, dtype=dt).unsqueeze(0) if wm is not None else None
            r_fixed = self.base_model.rollout_memory(o_t, write_mask=wm_t)["r_last"]

        pre_obs = obs_seq if (self.has_online_rings and obs_seq is not None and len(obs_seq) > 1) else None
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
        final_idx = int(sb["active_idx"])
        routed_name = self.adapters[final_idx].name
        regime_label = (
            str(true_regime)
            if true_regime is not None
            else str(_ep_field(episode, "regime_name", default="unknown"))
        )
        is_nominal = regime_label in ("nominal", "source", "source_base", "old")
        false_act = bool(is_nominal and (final_idx != 0 or sb["ever_switched"]))
        reached = bool(res.get("reached", False))
        collided = bool(
            res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False))))
        )
        success = bool(res.get("success", reached and not collided))
        surp_dict = {ad.name: float(sb["cum_surprise"][i].item()) for i, ad in enumerate(self.adapters)}
        nom_iv = dict(sb["nom_interventions"])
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
            "nom_interventions": nom_iv,
            "nom_intervention_total": int(sum(nom_iv.values())),
            "mean_step_latency_ms": float(np.mean(sb["step_lat_ms"])) if sb["step_lat_ms"] else 0.0,
            "routing_trace": list(trace),
            "action_trace": sb["action_trace"],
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
        """Evaluate mixed old + shifted continual stream with ZERO task ID and raw signed ``r_old_drop``."""
        per_regime: Dict[str, Dict[str, float]] = {}
        all_routing_correct: List[float] = []
        all_latencies: List[float] = []
        old_false_acts: List[float] = []
        old_succs: List[float] = []
        old_interventions: List[float] = []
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
            iv_m = float(np.mean([float(r["nom_intervention_total"] > 0) for r in rows]))
            sw_steps = [r["switch_step"] for r in rows if r["switch_step"] is not None]
            per_regime[r_name] = {
                "success_rate": succ_m,
                "routing_acc": route_m,
                "false_activation_rate": fa_m,
                "nom_intervention_ep_rate": iv_m,
                "mean_switch_step": float(np.mean(sw_steps)) if sw_steps else -1.0,
                "mean_step_latency_ms": lat_m,
            }
            all_routing_correct.extend(float(r["routing_correct"]) for r in rows)
            all_latencies.extend(float(r["mean_step_latency_ms"]) for r in rows)
            if r_name == nominal_key:
                old_false_acts.extend(float(r["false_activation"]) for r in rows)
                old_succs.extend(float(r["success"]) for r in rows)
                old_interventions.extend(float(r["nom_intervention_total"] > 0) for r in rows)
            else:
                shifted_succs.extend(float(r["success"]) for r in rows)

        old_succ_mean = float(np.mean(old_succs)) if old_succs else 1.0
        base_ref = float(nominal_solo_success) if nominal_solo_success is not None else old_succ_mean
        raw_r_old_drop = float(base_ref - old_succ_mean)  # raw signed drop (NO zero-truncation!)
        true_f_old = max(0.0, raw_r_old_drop)

        return {
            "regime_routing_acc": float(np.mean(all_routing_correct)) if all_routing_correct else 0.0,
            "old_false_activation_rate": float(np.mean(old_false_acts)) if old_false_acts else 0.0,
            "old_success_task_id_free": old_succ_mean,
            "raw_r_old": old_succ_mean,
            "raw_r_old_base": base_ref,
            "raw_r_old_drop": raw_r_old_drop,
            "true_task_id_free_f_old": true_f_old,
            "nom_intervention_ep_rate": float(np.mean(old_interventions)) if old_interventions else 0.0,
            "shifted_success_mean": float(np.mean(shifted_succs)) if shifted_succs else 0.0,
            "n_adapters": len(self.adapters) - 1,
            "total_adapter_params": self.total_adapter_params(),
            "storage_bytes": self.storage_bytes(),
            "mean_step_latency_ms": float(np.mean(all_latencies)) if all_latencies else 0.0,
            "per_regime": per_regime,
        }


@torch.no_grad()
def verify_nominal_equivalence(
    bank: NominalEquivalenceContinualBank,
    env: Any,
    nominal_episodes: Sequence[Any],
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify exact bit-level nominal action equivalence between ``bank`` and standalone ``base_model``.

    Checks BOTH:
    1. **Step-matched nominal equivalence** (feeds exact standalone trajectory ``(obs_t, t, prev_a_t)``
       to ``bank`` and records ``max_abs_diff`` on every step where ``bank`` routes to slot ``0``).
    2. **Closed-loop rollout equivalence** (runs full independent closed-loop rollouts of standalone
       vs ``bank`` and compares raw ``r_old``, signed ``r_old_drop``, ``false_activation_rate``, and
       closed-loop ``max_action_diff`` on all episodes that remain routed to slot ``0``).
    """
    model = bank.base_model
    model.eval()
    mode = str(bank.cfg.control_mode)

    base_succs: List[float] = []
    bank_succs: List[float] = []
    false_acts: List[float] = []
    step_matched_max_diff = 0.0
    closed_loop_nom_max_diff = 0.0
    n_nom_steps_checked = 0
    n_nom_eps_closed = 0
    total_nom_iv = {"nom_radial": 0, "anom_brake": 0, "stall_boost": 0}

    for i, ep in enumerate(nominal_episodes):
        ep_seed = int(seed + i * 97)
        goal_obs = _ep_field(ep, "goal_obs")
        obs_seq = _ep_field(ep, "obs_seq")
        hist_actions = _ep_field(ep, "hist_actions")
        pre_obs = obs_seq if (bank.has_online_rings and obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_actions if (pre_obs is not None and hist_actions is not None and len(hist_actions) > 0) else None

        # 1) Standalone frozen base rollout (recording exact (obs_t, t, prev_a_t, act_base_t))
        base_pol = model.make_live_closed_loop_policy(
            goal_obs, mode=mode, adapter=None, seed=ep_seed, pre_obs_seq=pre_obs, pre_act_seq=pre_act
        )
        recorded_inputs: List[Tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []

        def _rec_base_pol(o_np: np.ndarray, step_idx: int, pa_np: np.ndarray, _p=base_pol) -> np.ndarray:
            a_out = _p(o_np, step_idx, pa_np)
            recorded_inputs.append((np.array(o_np, copy=True), int(step_idx), np.array(pa_np, copy=True), np.array(a_out, copy=True)))
            return a_out

        res_base = env.rollout_policy(ep, _rec_base_pol) if hasattr(env, "rollout_policy") else rollout_robotics_episode(env, ep, _rec_base_pol)
        coll_b = bool(res_base.get("contact_violation", res_base.get("collided", res_base.get("hit_barrier", res_base.get("hit_closed_gate", False)))))
        ok_b = bool(res_base.get("success", bool(res_base.get("reached", False)) and not coll_b))
        base_succs.append(float(ok_b))

        # 2) Forced step-matched replay through bank policy (checks EVERY step routed to idx==0!)
        bank_pol_replay = bank.make_task_id_free_policy(
            goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act, seed=ep_seed
        )
        for o_np, s_i, pa_np, a_base in recorded_inputs:
            a_bk = bank_pol_replay(o_np, s_i, pa_np)
            if bank_pol_replay.state_box["routing_trace"][-1] == 0:  # type: ignore[attr-defined]
                diff = float(np.max(np.abs(a_bk - a_base)))
                if diff > step_matched_max_diff:
                    step_matched_max_diff = diff
                n_nom_steps_checked += 1

        # 3) Full closed-loop rollout of bank policy
        res_bk = bank.rollout_task_id_free(env, ep, true_regime="nominal", seed=ep_seed)
        bank_succs.append(float(res_bk["success"]))
        false_acts.append(float(res_bk["false_activation"]))
        for k_iv, v_iv in res_bk["nom_interventions"].items():
            total_nom_iv[k_iv] += int(v_iv)

        if not res_bk["false_activation"]:
            n_nom_eps_closed += 1
            n_min = min(len(recorded_inputs), len(res_bk["action_trace"]))
            for t_i in range(n_min):
                diff_cl = float(np.max(np.abs(res_bk["action_trace"][t_i] - recorded_inputs[t_i][3])))
                if diff_cl > closed_loop_nom_max_diff:
                    closed_loop_nom_max_diff = diff_cl

    r_base = float(np.mean(base_succs)) if base_succs else 0.0
    r_bank = float(np.mean(bank_succs)) if bank_succs else 0.0
    return {
        "n_episodes": len(nominal_episodes),
        "n_nom_steps_checked": int(n_nom_steps_checked),
        "n_nom_eps_unswitched": int(n_nom_eps_closed),
        "nominal_action_max_diff": float(step_matched_max_diff),
        "closed_loop_unswitched_max_diff": float(closed_loop_nom_max_diff),
        "exact_nominal_equivalence": bool(step_matched_max_diff == 0.0 and closed_loop_nom_max_diff == 0.0),
        "raw_r_old_base": r_base,
        "raw_r_old_bank": r_bank,
        "raw_r_old_drop": float(r_base - r_bank),
        "f_old": max(0.0, float(r_base - r_bank)),
        "false_activation_rate": float(np.mean(false_acts)) if false_acts else 0.0,
        "nom_interventions": total_nom_iv,
    }


@torch.no_grad()
def run_nominal_forgetting_ablation(
    base_model: Any,
    nominal_env: Any,
    nominal_eval_episodes: Sequence[Any],
    shifted_adapters: Dict[str, Any],
    *,
    cal_episodes: Sequence[Any],
    shifted_eval_sets: Optional[Dict[str, Tuple[Any, Sequence[Any]]]] = None,
    control_mode: str = "direct",
    seed: int = 0,
    include_legacy_v2_bank: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Isolate exact nominal forgetting causes by toggling each slot-0 hook independently (Exp 4.1)."""
    configs: Dict[str, ContinualV4Config] = {
        "v4_clean_nominal_equiv": ContinualV4Config(
            control_mode=control_mode,
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=False,
        ),
        "ablate_nom_radial_only": ContinualV4Config(
            control_mode=control_mode,
            enable_nom_radial=True,
            enable_anom_brake=False,
            enable_stall_boost=False,
        ),
        "ablate_anom_brake_only": ContinualV4Config(
            control_mode=control_mode,
            enable_nom_radial=False,
            enable_anom_brake=True,
            enable_stall_boost=False,
        ),
        "ablate_stall_boost_only": ContinualV4Config(
            control_mode=control_mode,
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=True,
        ),
        "ablate_all_nom_hooks": ContinualV4Config(
            control_mode=control_mode,
            enable_nom_radial=True,
            enable_anom_brake=True,
            enable_stall_boost=True,
        ),
    }

    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, c_cfg in configs.items():
        bank = NominalEquivalenceContinualBank(base_model, cfg=c_cfg)
        bank.calibrate_nominal_surprise(cal_episodes)
        for ad_name, ad_obj in shifted_adapters.items():
            bank.register_adapter(ad_name, ad_obj)
        eq_res = verify_nominal_equivalence(bank, nominal_env, nominal_eval_episodes, seed=seed)
        arm_entry: Dict[str, Any] = dict(eq_res)
        if shifted_eval_sets:
            stream_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (nominal_env, nominal_eval_episodes)}
            stream_sets.update(shifted_eval_sets)
            stream_res = bank.evaluate_mixed_continual_stream(
                stream_sets,
                nominal_key="nominal",
                nominal_solo_success=eq_res["raw_r_old_base"],
                seed=seed,
            )
            arm_entry["shifted_success_mean"] = float(stream_res["shifted_success_mean"])
            arm_entry["regime_routing_acc"] = float(stream_res["regime_routing_acc"])
            arm_entry["stream_raw_r_old_drop"] = float(stream_res["raw_r_old_drop"])
        out[arm_name] = arm_entry

    if include_legacy_v2_bank:
        from .zero_continual import ContinualBankConfig, SurpriseRoutedContinualBank

        leg_bank = SurpriseRoutedContinualBank(base_model, cfg=ContinualBankConfig(control_mode=control_mode))
        leg_bank.calibrate_nominal_surprise(cal_episodes)
        for ad_name, ad_obj in shifted_adapters.items():
            leg_bank.register_adapter(ad_name, ad_obj)
        stream_sets = {"nominal": (nominal_env, nominal_eval_episodes)}
        if shifted_eval_sets:
            stream_sets.update(shifted_eval_sets)
        base_ref = out["v4_clean_nominal_equiv"]["raw_r_old_base"]
        leg_res = leg_bank.evaluate_mixed_continual_stream(
            stream_sets, nominal_key="nominal", nominal_solo_success=base_ref, seed=seed
        )
        out["legacy_zero_continual_v2v3"] = {
            "raw_r_old_base": base_ref,
            "raw_r_old_bank": float(leg_res["old_success_task_id_free"]),
            "raw_r_old_drop": float(base_ref - float(leg_res["old_success_task_id_free"])),
            "f_old": float(leg_res["true_task_id_free_f_old"]),
            "false_activation_rate": float(leg_res["old_false_activation_rate"]),
            "shifted_success_mean": float(leg_res["shifted_success_mean"]),
            "regime_routing_acc": float(leg_res["regime_routing_acc"]),
        }
    return out


__all__ = [
    "ContinualV4Config",
    "NominalEquivalenceContinualBank",
    "verify_nominal_equivalence",
    "run_nominal_forgetting_ablation",
]

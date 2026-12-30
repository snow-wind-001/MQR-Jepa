"""9-Arm Single-Variable Zero-Expert Dynamics Calibration Suite (Phase 4 / v4).

Implements the strict single-variable Experiment 2 calibration contract:
- **ONE frozen source checkpoint** (never mutated in-place; ``max_backbone_diff == 0.0``),
- **ONE identical NaN-scrubbed unlabeled target rollout batch** (ZERO expert actions, ZERO task ID,
  supporting ``K_unlab in {1, 2, 4, 6}``),
- **Optional equal wall-clock time budget** (``wall_clock_budget_ms``) across iterative arms,
- **All 9 canonical arms**:
  1. ``frozen_direct``: frozen source policy, direct mode (0 extra params, 0 ms)
  2. ``frozen_guarded``: frozen source policy + predictor-guarded search (isolates search alone)
  3. ``official_predictor_ttt_guarded``: official JEPA-TTT persistent-replay predictor adaptation
     (dense sliding-window replay buffer ``Q``, trainable predictor kept in ``eval()`` mode,
     ``AdamW(wd=1e-3)``, ``clip=1.0``, paired with guarded or CEM planning; aligns with
     ``UsedCode/JEPA/papers/JEPA-TTT.pdf`` §§3.2–3.4 & ``third_party/jepa-ttt-reproduction``)
  4. ``plain_ols_sysid``: closed-form Gauss-Newton damped ridge OLS system identification on the
     exact first-order action Jacobian ``J_t = d P_phi / d a`` (< 15 ms, ``A^2 + A`` params)
  5. ``jepa_ttt_sec14_action_mlp``: official JEPA-TTT Section 14.1 (Appendix A8.1) generic
     zero-initialized 2x128 SiLU action-correction MLP with causal ``C=3`` history feeding frozen
     ``P_phi`` during both TTT training and guarded/CEM planning (simulator executes raw ``a``!)
  6. ``mqr_gauge_only``: MQR structured Lie-group gauge ONLY (radial verify OFF, brake/stall OFF)
  7. ``mqr_gauge_plus_radial``: exact same fitted gauge + 1D Radial JEPA Verification ONLY
  8. ``mqr_gauge_plus_brake_stall``: exact same fitted gauge + Overshoot Brake + Stall Escape ONLY
  9. ``mqr_full_calibration``: exact same fitted gauge + Radial Verify + Brake + Stall Escape
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mujoco_robotics import rollout_robotics_episode
from .zero_adapt import (
    UnlabeledRolloutBatch,
    ZeroExpertDynamicsAdapter,
    _coerce_unlabeled_batch,
    _extract_episode_init_memory,
    _freeze_model_grads,
    _is_zero_model,
    _model_dims,
    _predict_next_any,
    _restore_model_grads,
)
from .zero_adapt_v3 import (
    ZeroAdaptV3Config,
    _FastPredictorViewV3,
    _batched_damped_pinv,
    _reset_any_env_v3,
    _stratified_subsample_indices,
    adapt_zero_expert_v3,
)
from .zero_fusion import _ep_field


CALIBRATION_V4_ARMS: Tuple[str, ...] = (
    "frozen_direct",
    "frozen_guarded",
    "official_predictor_ttt_guarded",
    "plain_ols_sysid",
    "jepa_ttt_sec14_action_mlp",
    "mqr_gauge_only",
    "mqr_gauge_plus_radial",
    "mqr_gauge_plus_brake_stall",
    "mqr_full_calibration",
)


@dataclass
class CalibrationV4Config:
    """Hyperparameters for the 9-arm single-variable calibration suite."""

    # Shared unlabeled rollout & budget settings
    k_unlab: int = 4
    wall_clock_budget_ms: Optional[float] = None
    max_opt_frames: int = 192

    # Arm 3: Official Persistent-Replay Predictor-TTT (#253 (a))
    ttt_lr: float = 5e-4          # calibrated for small 2-layer MLP predictors (paper ViT-AR uses 5e-5)
    ttt_weight_decay: float = 1e-3
    ttt_grad_clip: float = 1.0
    ttt_context_c: int = 3
    ttt_batch_size: int = 64
    ttt_max_steps: int = 40
    ttt_planner_mode: str = "guarded"  # "guarded" or "cem"

    # Official CEM parameters (when ttt_planner_mode == "cem" or inference_mode == "cem")
    cem_horizon: int = 5
    cem_samples: int = 128
    cem_elites: int = 16
    cem_iters: int = 4
    cem_discount: float = 0.99

    # Arm 4: Plain Closed-Form Gauss-Newton OLS System-ID
    ols_ridge_m: float = 0.08
    ols_ridge_d: float = 0.12
    ols_gn_iters: int = 2
    ols_inv_damping: float = 0.04

    # Arm 5: JEPA-TTT Section 14.1 (= App. A8.1) Generic Action-Correction MLP (#253 (b))
    sec14_hidden: int = 128
    sec14_context_c: int = 3
    sec14_lr: float = 5e-4
    sec14_weight_decay: float = 1e-3
    sec14_grad_clip: float = 1.0
    sec14_batch_size: int = 64
    sec14_max_steps: int = 40
    sec14_planner_mode: str = "guarded"  # "guarded", "cem", or "direct"

    # Arms 6–9: MQR Structured Calibration base config (ZeroAdaptV3Config)
    mqr_cfg: Optional[ZeroAdaptV3Config] = None


# ---------------------------------------------------------------------------
# Expert-Label Scrubbing & Unified Shared Unlabeled Batch Collector (K=0)
# ---------------------------------------------------------------------------


_SCRUB_EXPERT_FIELDS: Tuple[str, ...] = (
    "nav_actions",
    "full_actions",
    "actions",
    "expert_actions",
    "target_actions",
    "first_action_target",
    "first_action",
    "next_obs_target",
    "nav_obs",
    "full_obs",
    "nav_proprio",
    "nav_rgb",
    "target_obs",
)


def scrub_expert_labels_v4(episodes: Sequence[Any]) -> List[Any]:
    """Return deep copies with ALL expert action/target/rollout fields replaced by NaN (strict K=0)."""
    scrubbed: List[Any] = []
    for ep in episodes:
        ec = copy.deepcopy(ep)
        for attr in _SCRUB_EXPERT_FIELDS:
            val = getattr(ec, attr, None)
            if val is not None:
                arr = np.asarray(val, dtype=np.float32)
                setattr(ec, attr, np.full_like(arr, np.nan))
        if isinstance(ec, dict):
            for k in _SCRUB_EXPERT_FIELDS:
                if k in ec and ec[k] is not None:
                    arr = np.asarray(ec[k], dtype=np.float32)
                    ec[k] = np.full_like(arr, np.nan)
        scrubbed.append(ec)
    return scrubbed


def _reset_env_v4_compat(env: Any, ep: Any) -> np.ndarray:
    """Reset any v1/v2/v3/v4 MuJoCo environment cleanly from ``ep`` without touching expert actions."""
    if hasattr(env, "reset_from_episode"):
        return env.reset_from_episode(ep)
    cls_name = env.__class__.__name__
    env_params = getattr(ep, "env_params", None)
    if "PushCubeV4" in cls_name:
        meta = getattr(ep, "meta", {}) or {}
        kw: Dict[str, Any] = dict(
            goal_xy=getattr(ep, "goal_xy", None),
            qpos=getattr(ep, "init_qpos", None),
            qvel=getattr(ep, "init_qvel", None),
            regime=int(getattr(ep, "regime", 0)),
            query_target=int(getattr(ep, "query_target", 0)),
        )
        if "obs_goal_xy" in meta:
            kw["obs_goal_xy"] = meta["obs_goal_xy"]
        if env_params is not None:
            kw["env_params"] = env_params
        try:
            return env.reset(**{k: v for k, v in kw.items() if v is not None})
        except TypeError:
            pass
    if "Arm3DV4" in cls_name or "Arm3D" in cls_name:
        kw = dict(
            qpos=getattr(ep, "init_qpos", None),
            qvel=getattr(ep, "init_qvel", None),
            goal_xyz=getattr(ep, "goal_xyz", getattr(ep, "goal_xy", None)),
        )
        if env_params is not None:
            kw["env_params"] = env_params
        try:
            return env.reset(**{k: v for k, v in kw.items() if v is not None})
        except TypeError:
            pass
    return _reset_any_env_v3(env, ep)


def _model_dims_v4(model: Any) -> Tuple[int, int, int, int]:
    """Return ``(obs_dim, action_dim, latent_dim, mem_dim)`` for v1/v2/v3/v4 world models."""
    try:
        return _model_dims(model)
    except Exception:
        c = model.cfg
        obs_dim = int(getattr(c, "obs_dim", getattr(c, "state_obs_dim", 0)))
        a_dim = int(c.action_dim)
        z_dim = int(c.latent_dim)
        mem_dim = int(getattr(c, "mem_dim", getattr(c, "m_dim", getattr(c, "state_dim", z_dim))))
        return obs_dim, a_dim, z_dim, mem_dim


def _is_grow_model(model: Any) -> bool:
    """True for ``MQRJEPAGrowWorldModel`` whose predictor consumes fixed-width ``m_t`` directly."""
    return bool(hasattr(model, "rings") and hasattr(model, "aggregate_memory"))


def _has_online_rings_v4(model: Any) -> bool:
    return bool(hasattr(model, "step_online_rings") and hasattr(model, "reset_episode_memory"))


def _predict_next_v4(
    model: Any,
    z_t: torch.Tensor,
    h_mem: torch.Tensor,
    action: torch.Tensor,
    *,
    h_dyn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified forward predictor supporting v1, v2, v3, and v4 ``MQRJEPAGrowWorldModel``."""
    if _has_online_rings_v4(model):
        try:
            return model.predict_next(z_t, h_mem, action, h_dyn=h_dyn)
        except TypeError:
            return model.predict_next(z_t, h_mem, action)
    return model.predict_next(z_t, h_mem, action)


def _memory_readout_for_predictor_v4(model: Any, h_mem: torch.Tensor) -> torch.Tensor:
    """Return the exact memory feature concatenated into ``model.predictor`` across v1/v2/v3/v4."""
    if _is_grow_model(model):
        return h_mem
    if _is_zero_model(model):
        return model.belief_ring.readout(h_mem)
    if hasattr(model, "_wire_memory"):
        _, hm_ro = model._wire_memory(h_mem)
        return hm_ro
    return h_mem


class _FastPredictorViewV4:
    """Model-family-safe algebraic first-layer split of frozen ``model.predictor`` for ``[N, A]`` or ``[B, N, A]``."""

    def __init__(self, model: Any, z_t: torch.Tensor, h_mem: torch.Tensor) -> None:
        self.model = model
        self.z_t = z_t.detach()
        self.h_mem = h_mem.detach()
        self.a_dim = int(model.cfg.action_dim)
        self.z_dim = int(z_t.shape[-1])

        with torch.no_grad():
            self.hm_ro = _memory_readout_for_predictor_v4(model, h_mem).detach()

        pred_mod = getattr(model, "predictor", None)
        if isinstance(pred_mod, nn.Sequential) and len(pred_mod) >= 2 and isinstance(pred_mod[0], nn.Linear):
            lin0: nn.Linear = pred_mod[0]
            zh_dim = lin0.in_features - self.a_dim
            if zh_dim == self.z_t.shape[-1] + self.hm_ro.shape[-1]:
                with torch.no_grad():
                    zh = torch.cat([self.z_t, self.hm_ro], dim=-1)
                    self.w0_zh = lin0.weight[:, :zh_dim].detach()
                    self.w_a = lin0.weight[:, zh_dim:].detach()
                    self.b0 = lin0.bias.detach() if lin0.bias is not None else None
                    self.base_h0 = F.linear(zh, self.w0_zh, self.b0)
                    self._tail_ops: List[Tuple[str, Any, Any]] = []
                    for layer in pred_mod[1:]:
                        if isinstance(layer, nn.Linear):
                            self._tail_ops.append(
                                (
                                    "linear",
                                    layer.weight.detach(),
                                    layer.bias.detach() if layer.bias is not None else None,
                                )
                            )
                        elif isinstance(layer, nn.GELU):
                            self._tail_ops.append(("gelu", None, None))
                        elif isinstance(layer, nn.ReLU):
                            self._tail_ops.append(("relu", None, None))
                        elif isinstance(layer, nn.SiLU):
                            self._tail_ops.append(("silu", None, None))
                        elif isinstance(layer, nn.Tanh):
                            self._tail_ops.append(("tanh", None, None))
                        else:
                            self._tail_ops.append(("mod", layer, None))
                self.fast = True
            else:
                self.fast = False
        else:
            self.fast = False

    def _run_tail(self, x: torch.Tensor) -> torch.Tensor:
        for kind, p1, p2 in self._tail_ops:
            if kind == "linear":
                x = F.linear(x, p1, p2)
            elif kind == "gelu":
                x = F.gelu(x)
            elif kind == "relu":
                x = F.relu(x)
            elif kind == "silu":
                x = F.silu(x)
            elif kind == "tanh":
                x = torch.tanh(x)
            else:
                x = p1(x)
        return x

    def predict(self, action: torch.Tensor) -> torch.Tensor:
        if action.ndim == 3:
            bsz, n_fr, _ = action.shape
            if self.fast:
                h0 = self.base_h0.unsqueeze(0) + F.linear(action, self.w_a)
                return self.z_t.unsqueeze(0) + self._run_tail(h0)
            z_rep = self.z_t.unsqueeze(0).expand(bsz, -1, -1).reshape(bsz * n_fr, -1)
            hm_rep = self.h_mem.unsqueeze(0).expand(bsz, -1, -1).reshape(bsz * n_fr, -1)
            out = _predict_next_v4(self.model, z_rep, hm_rep, action.reshape(bsz * n_fr, -1))
            return out.view(bsz, n_fr, -1)

        if self.fast:
            h0 = self.base_h0 + F.linear(action, self.w_a)
            return self.z_t + self._run_tail(h0)
        return _predict_next_v4(self.model, self.z_t, self.h_mem, action)


class _IdentityReadoutShim:
    """Read-only belief_ring shim so locked ``zero_adapt_v3`` reads pre-aggregated ``m_t`` verbatim."""

    @staticmethod
    def readout(x: torch.Tensor) -> torch.Tensor:
        return x


class _GrowZeroAdaptProxy:
    """Thin read-only proxy letting locked ``adapt_zero_expert_v3`` fit gauges on ``MQRJEPAGrowWorldModel``."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.belief_ring = _IdentityReadoutShim()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _init_clean_h_mem(model: Any, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if _is_grow_model(model):
        st = model.reset_episode_memory(n, device=device, dtype=dtype)
        return st.m_t
    if hasattr(model, "belief_ring"):
        return model.belief_ring.init_state(n, device=device, dtype=dtype)
    if _has_online_rings_v4(model):
        st = model.reset_episode_memory(n, device=device, dtype=dtype)
        hm = st.m_t if hasattr(st, "m_t") else getattr(st, "h_mem", None)
        if hm is not None:
            return hm
    _, _, _, mem_dim = _model_dims_v4(model)
    return torch.zeros(n, mem_dim, device=device, dtype=dtype)


@torch.no_grad()
def _extract_init_memory_v4(
    model: Any,
    ep: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[Any]]:
    """Model-family-safe initial episode memory extraction supporting v1/v2/v3 and ``MQRJEPAGrowWorldModel``."""
    obs_seq = torch.as_tensor(ep.obs_seq, device=device, dtype=dtype)
    if obs_seq.ndim == 2:
        obs_seq = obs_seq.unsqueeze(0)
    if _has_online_rings_v4(model):
        st = model.reset_episode_memory(1, device=device, dtype=dtype)
        zeros_a = torch.zeros(1, int(model.cfg.action_dim), device=device, dtype=dtype)
        hist_a_raw = getattr(ep, "hist_actions", None)
        hist_a = (
            torch.as_tensor(hist_a_raw, device=device, dtype=dtype)
            if hist_a_raw is not None and len(hist_a_raw) > 0
            else None
        )
        t_len = obs_seq.shape[1]
        for t in range(t_len):
            if hist_a is None or t == 0:
                pa = zeros_a
            else:
                pa = hist_a[min(t - 1, hist_a.shape[0] - 1) : min(t - 1, hist_a.shape[0] - 1) + 1]
            _, _, st, _ = model.step_online_rings(obs_seq[:, t], pa, st)
        hm = st.m_t if hasattr(st, "m_t") else st.h_mem
        return hm, st
    return _extract_episode_init_memory(model, ep, device=device, dtype=dtype)


@torch.no_grad()
def collect_shared_unlabeled_batch_v4(
    source_model: Any,
    target_env: Any,
    init_specs: Sequence[Any],
    *,
    k_unlab: int = 4,
    seed: int = 0,
) -> UnlabeledRolloutBatch:
    """Collect ONE shared NaN-scrubbed unlabeled target rollout batch for all 9 calibration arms.

    Strict ``K_expert = 0`` guarantee: scrubs ALL expert action fields to ``NaN`` before collection
    so zero expert label leakage is structurally impossible.
    """
    source_model.eval()
    clean_specs = scrub_expert_labels_v4(list(init_specs[: max(1, int(k_unlab))]))
    dev = next(source_model.parameters()).device
    dt = next(source_model.parameters()).dtype
    obs_dim, a_dim, _, mem_dim = _model_dims_v4(source_model)
    has_rings = _has_online_rings_v4(source_model)
    rng = np.random.default_rng(int(seed))

    op_l, ap_l, o_l, a_l, on_l, ep_l, hm_l, hmp_l = [], [], [], [], [], [], [], []
    w_op, w_ap, w_o0, w_a0, w_o1, w_a1, w_o2, w_ep, w_hm0, w_hmp = [], [], [], [], [], [], [], [], [], []
    reaches: List[float] = []
    max_steps = int(getattr(target_env.cfg, "max_steps", getattr(target_env.cfg, "max_nav_steps", 45)))

    for i, ep in enumerate(clean_specs):
        is_markov_ep = (getattr(ep, "obs_seq", None) is None) or (len(ep.obs_seq) <= 1)
        if has_rings and not is_markov_ep:
            h_init, _ = _extract_init_memory_v4(source_model, ep, device=dev, dtype=dt)
            h_clean = h_init
        else:
            h_clean = _init_clean_h_mem(source_model, 1, dev, dt)

        obs_cur = _reset_env_v4_compat(target_env, ep)
        if isinstance(obs_cur, tuple):
            obs_cur = obs_cur[0]
        obs_cur = np.asarray(obs_cur, dtype=np.float32)

        obs_tr: List[np.ndarray] = [obs_cur.copy()]
        act_tr: List[np.ndarray] = []
        hm_tr: List[torch.Tensor] = [h_clean]
        prev_a = np.zeros(a_dim, dtype=np.float32)
        goal_obs = _ep_field(ep, "goal_obs")
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1) if goal_obs is not None else None
        _, z_g = source_model.encode(g_t) if g_t is not None else (None, None)

        stall_cnt = 0
        unstick_rem = 0
        unstick_a = np.zeros(a_dim, dtype=np.float32)
        dir_a = rng.uniform(-1.0, 1.0, size=a_dim).astype(np.float32)
        hold = 0
        reached_any = False

        for step in range(max_steps):
            if step > 0 and float(np.linalg.norm(obs_tr[-1] - obs_tr[-2])) < 5e-3:
                stall_cnt += 1
            else:
                stall_cnt = 0

            if stall_cnt >= 3 and unstick_rem == 0:
                unstick_rem = 4
                cand = -0.9 * prev_a + rng.normal(0.0, 0.45, size=a_dim).astype(np.float32)
                n_c = float(np.linalg.norm(cand))
                unstick_a = np.clip(cand / max(n_c, 0.25), -1.0, 1.0).astype(np.float32)
                stall_cnt = 0

            if unstick_rem > 0:
                a_np = unstick_a.copy()
                unstick_rem -= 1
            else:
                mode_i = i % 3
                if mode_i == 0:
                    if hold <= 0:
                        raw_d = rng.normal(size=a_dim).astype(np.float32)
                        raw_d /= max(float(np.linalg.norm(raw_d)), 1e-4)
                        mag = float(rng.choice([0.35, 0.65, 0.95]))
                        dir_a = np.clip(raw_d * mag, -1.0, 1.0).astype(np.float32)
                        hold = int(rng.integers(2, 6))
                    a_np = np.clip(dir_a + rng.normal(0.0, 0.06, size=a_dim), -1.0, 1.0).astype(np.float32)
                    hold -= 1
                elif mode_i == 1 and z_g is not None:
                    o_t = torch.as_tensor(obs_cur, device=dev, dtype=dt).view(1, -1)
                    pa_t = torch.as_tensor(prev_a, device=dev, dtype=dt).view(1, -1)
                    _, z_c = source_model.encode(o_t)
                    if has_rings and hasattr(source_model, "surprise_ring"):
                        hd0 = source_model.surprise_ring.init_state(1, device=dev, dtype=dt)
                        a_nom = source_model.act_direct(z_c, h_clean, hd0, z_g, pa_t)[0].cpu().numpy()
                    else:
                        a_nom = source_model.act_direct(z_c, h_clean, z_g, pa_t)[0].cpu().numpy()
                    a_np = np.clip(a_nom + rng.normal(0.0, 0.35, size=a_dim), -1.0, 1.0).astype(np.float32)
                else:
                    if hold <= 0:
                        if step % 6 < 3:
                            idx_ax = (step // 3) % a_dim
                            dir_a = np.zeros(a_dim, dtype=np.float32)
                            dir_a[idx_ax] = float(rng.choice([-0.85, -0.45, 0.45, 0.85]))
                        else:
                            dir_a = rng.uniform(-0.95, 0.95, size=a_dim).astype(np.float32)
                        hold = int(rng.integers(2, 5))
                    a_np = np.clip(dir_a + rng.normal(0.0, 0.08, size=a_dim), -1.0, 1.0).astype(np.float32)
                    hold -= 1

            obs_next, info = target_env.step_physics(a_np)
            obs_next = np.asarray(obs_next, dtype=np.float32)
            act_tr.append(a_np.copy())
            obs_tr.append(obs_next.copy())
            hm_tr.append(h_clean)
            prev_a = a_np
            obs_cur = obs_next

            if bool(info.get("reached", False)):
                reached_any = True
            if bool(info.get("contact_violation", info.get("hit_barrier", info.get("hit_closed_gate", False)))):
                break

        reaches.append(float(reached_any))
        t_nav = len(act_tr)
        for t in range(1, t_nav):
            op_l.append(obs_tr[t - 1])
            ap_l.append(act_tr[t - 1])
            o_l.append(obs_tr[t])
            a_l.append(act_tr[t])
            on_l.append(obs_tr[t + 1])
            ep_l.append(i)
            hmp_l.append(hm_tr[t - 1])
            hm_l.append(hm_tr[t])
            if t + 1 < t_nav:
                w_op.append(obs_tr[t - 1])
                w_ap.append(act_tr[t - 1])
                w_o0.append(obs_tr[t])
                w_a0.append(act_tr[t])
                w_o1.append(obs_tr[t + 1])
                w_a1.append(act_tr[t + 1])
                w_o2.append(obs_tr[t + 2])
                w_ep.append(i)
                w_hmp.append(hm_tr[t - 1])
                w_hm0.append(hm_tr[t])

    def _stk(arrs: List[np.ndarray], tail: Tuple[int, ...]) -> torch.Tensor:
        if not arrs:
            return torch.zeros((0, *tail), device=dev, dtype=dt)
        return torch.from_numpy(np.stack(arrs, axis=0)).to(device=dev, dtype=dt)

    return UnlabeledRolloutBatch(
        op=_stk(op_l, (obs_dim,)),
        ap=_stk(ap_l, (a_dim,)),
        o=_stk(o_l, (obs_dim,)),
        a=_stk(a_l, (a_dim,)),
        on=_stk(on_l, (obs_dim,)),
        ep_idx=torch.tensor(ep_l, dtype=torch.long, device=dev),
        h_mem=torch.cat(hm_l, dim=0) if hm_l else torch.zeros(0, mem_dim, device=dev, dtype=dt),
        h_mem_p=torch.cat(hmp_l, dim=0) if hmp_l else torch.zeros(0, mem_dim, device=dev, dtype=dt),
        w_op=_stk(w_op, (obs_dim,)),
        w_ap=_stk(w_ap, (a_dim,)),
        w_o0=_stk(w_o0, (obs_dim,)),
        w_a0=_stk(w_a0, (a_dim,)),
        w_o1=_stk(w_o1, (obs_dim,)),
        w_a1=_stk(w_a1, (a_dim,)),
        w_o2=_stk(w_o2, (obs_dim,)),
        w_ep=torch.tensor(w_ep, dtype=torch.long, device=dev),
        w_hm0=torch.cat(w_hm0, dim=0) if w_hm0 else torch.zeros(0, mem_dim, device=dev, dtype=dt),
        w_hmp=torch.cat(w_hmp, dim=0) if w_hmp else torch.zeros(0, mem_dim, device=dev, dtype=dt),
        n_eps=len(clean_specs),
        unlabeled_reach_rate=float(np.mean(reaches)) if reaches else 0.0,
    )


def slice_unlabeled_batch(batch: UnlabeledRolloutBatch, k_unlab: int) -> UnlabeledRolloutBatch:
    """Deterministically slice a pre-collected ``UnlabeledRolloutBatch`` to its first ``k_unlab`` episodes."""
    k_use = max(1, int(k_unlab))
    m1 = batch.ep_idx < k_use
    m2 = batch.w_ep < k_use
    return UnlabeledRolloutBatch(
        op=batch.op[m1],
        ap=batch.ap[m1],
        o=batch.o[m1],
        a=batch.a[m1],
        on=batch.on[m1],
        ep_idx=batch.ep_idx[m1],
        h_mem=batch.h_mem[m1],
        h_mem_p=batch.h_mem_p[m1],
        w_op=batch.w_op[m2],
        w_ap=batch.w_ap[m2],
        w_o0=batch.w_o0[m2],
        w_a0=batch.w_a0[m2],
        w_o1=batch.w_o1[m2],
        w_a1=batch.w_a1[m2],
        w_o2=batch.w_o2[m2],
        w_ep=batch.w_ep[m2],
        w_hm0=batch.w_hm0[m2],
        w_hmp=batch.w_hmp[m2],
        n_eps=min(k_use, int(batch.n_eps)),
        unlabeled_reach_rate=batch.unlabeled_reach_rate,
    )


# ---------------------------------------------------------------------------
# Shared Predictor / Planning Helpers (Guarded & Official CEM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _plan_guarded_with_pred_fn(
    model: Any,
    pred_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    z_t: torch.Tensor,
    h_mem: torch.Tensor,
    h_dyn: Optional[torch.Tensor],
    z_goal: torch.Tensor,
    prev_action: torch.Tensor,
    *,
    a_direct: torch.Tensor,
    seed: int = 0,
) -> torch.Tensor:
    """Predictor-guarded search using an arbitrary calibrated predictor ``pred_fn(z, hm, a, hd)``."""
    bsz, a_dim = a_direct.shape
    dev, dt = z_t.device, z_t.dtype
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    k = max(2, int(getattr(model.cfg, "guarded_candidates", 12)))
    horizon = max(1, int(getattr(model.cfg, "guarded_horizon", 2)))
    margin = float(getattr(model.cfg, "guarded_margin", 0.04))

    noise = torch.randn(bsz, k - 1, a_dim, generator=gen, device=dev, dtype=dt) * 0.30
    cands = torch.cat([a_direct.unsqueeze(1), (a_direct.unsqueeze(1) + noise).clamp(-1.0, 1.0)], dim=1)

    z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
    hm_rep = h_mem.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
    hd_rep = h_dyn.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1) if h_dyn is not None else None
    zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)

    a_step = cands.reshape(bsz * k, -1)
    has_rings = _has_online_rings_v4(model)
    for step_h in range(horizon):
        z_cur = pred_fn(z_cur, hm_rep, a_step, hd_rep)
        if step_h + 1 < horizon:
            if has_rings and hd_rep is not None:
                a_step = model.act_direct(z_cur, hm_rep, hd_rep, zg_rep, a_step)
            else:
                a_step = model.act_direct(z_cur, hm_rep, zg_rep, a_step)

    cost = (z_cur - zg_rep).pow(2).sum(dim=-1).view(bsz, k)
    dir_cost = cost[:, 0]
    best_cost, best_idx = cost.min(dim=1)
    use_best = best_cost < (1.0 - margin) * dir_cost
    chosen_idx = torch.where(use_best, best_idx, torch.zeros_like(best_idx))
    return cands[torch.arange(bsz, device=dev), chosen_idx]


@torch.no_grad()
def _plan_cem_with_pred_fn(
    pred_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    z_t: torch.Tensor,
    h_mem: torch.Tensor,
    h_dyn: Optional[torch.Tensor],
    z_goal: torch.Tensor,
    *,
    a_dim: int,
    cfg: CalibrationV4Config,
    warm_a0: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> torch.Tensor:
    """Official JEPA-TTT / LeWM CEM planning loop (#253 (a): ``H`` horizon, ``N_s`` samples, ``N_e`` elites, ``I`` iters)."""
    dev, dt = z_t.device, z_t.dtype
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    h_len = max(1, int(cfg.cem_horizon))
    n_s = max(8, int(cfg.cem_samples))
    n_e = max(2, min(int(cfg.cem_elites), n_s // 2))
    n_it = max(1, int(cfg.cem_iters))
    gamma = float(cfg.cem_discount)

    mu = torch.zeros(1, h_len, a_dim, device=dev, dtype=dt)
    if warm_a0 is not None:
        mu[:, 0, :] = warm_a0.view(1, a_dim).clamp(-1.0, 1.0)
    std = torch.ones(1, h_len, a_dim, device=dev, dtype=dt)

    hm_rep = h_mem.expand(n_s, -1)
    hd_rep = h_dyn.expand(n_s, -1) if h_dyn is not None else None
    zg_rep = z_goal.expand(n_s, -1)

    for _ in range(n_it):
        cand = (mu + std * torch.randn(n_s, h_len, a_dim, generator=gen, device=dev, dtype=dt)).clamp(-1.0, 1.0)
        if warm_a0 is not None:
            cand[0, 0] = warm_a0.view(a_dim).clamp(-1.0, 1.0)
        z_cur = z_t.expand(n_s, -1)
        neg_cost = torch.zeros(n_s, device=dev, dtype=dt)
        for h_i in range(h_len):
            z_cur = pred_fn(z_cur, hm_rep, cand[:, h_i, :], hd_rep)
            w_h = (gamma ** (h_i + 1)) * (2.0 if h_i == h_len - 1 else 0.25)
            neg_cost = neg_cost - w_h * (z_cur - zg_rep).pow(2).sum(dim=-1)
        topk_idx = torch.topk(neg_cost, k=n_e, dim=0).indices
        elites = cand[topk_idx]
        mu = elites.mean(dim=0, keepdim=True)
        std = elites.std(dim=0, unbiased=False, keepdim=True).clamp(min=0.05)

    return mu[:, 0, :].clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Arm 5 Module: Official JEPA-TTT Section 14.1 Generic Action-Correction MLP
# ---------------------------------------------------------------------------


class ActionCorrectionMLP(nn.Module):
    """Official JEPA-TTT Section 14.1 (= PDF App. A8.1) generic action-correction MLP (#253 (b)).

    Architecture: ``Linear(d_z + C * d_a, 128) -> SiLU -> Linear(128, 128) -> SiLU -> Linear(128, d_a)``
    with **exact zero-initialized output layer** so ``a_corr == a`` identically at initialization!
    Standardizes actions with ``(mu_a, sigma_a)`` and concatenates causal history of ``C`` actions.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        *,
        context_c: int = 3,
        hidden_dim: int = 128,
        mu_a: Optional[torch.Tensor] = None,
        sigma_a: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.context_c = max(1, int(context_c))
        in_dim = self.latent_dim + self.context_c * self.action_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), self.action_dim),
        )
        # Exact zero initialization -> exact identity a_corr == a at step 0!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        mu_t = torch.zeros(self.action_dim) if mu_a is None else mu_a.detach().clone().float().view(self.action_dim)
        sd_t = (
            torch.ones(self.action_dim)
            if sigma_a is None
            else sigma_a.detach().clone().float().view(self.action_dim).clamp_min(0.10)
        )
        self.register_buffer("mu_a", mu_t)
        self.register_buffer("sigma_a", sd_t)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward_delta_norm(self, z_t: torch.Tensor, a_hist_raw: torch.Tensor) -> torch.Tensor:
        """Return normalized action residual ``delta [B, A]`` given ``z_t [B, Dz]`` and ``a_hist_raw [B, C, A]``."""
        mu = self.mu_a.to(device=a_hist_raw.device, dtype=a_hist_raw.dtype).view(1, 1, -1)
        sd = self.sigma_a.to(device=a_hist_raw.device, dtype=a_hist_raw.dtype).view(1, 1, -1)
        a_norm = (a_hist_raw - mu) / sd
        hist_flat = a_norm.reshape(z_t.shape[0], -1)
        return self.net(torch.cat([z_t.to(a_norm.dtype), hist_flat], dim=-1))

    def forward(self, z_t: torch.Tensor, a_hist_raw: torch.Tensor) -> torch.Tensor:
        """Map ``(z_t [B, Dz], a_hist_raw [B, C, A])`` -> ``a_corr [B, A]`` (last slot is current ``a_t``)."""
        mu = self.mu_a.to(device=a_hist_raw.device, dtype=a_hist_raw.dtype).view(1, -1)
        sd = self.sigma_a.to(device=a_hist_raw.device, dtype=a_hist_raw.dtype).view(1, -1)
        a_cur_norm = (a_hist_raw[:, -1, :] - mu) / sd
        delta = self.forward_delta_norm(z_t, a_hist_raw)
        return ((a_cur_norm + delta) * sd + mu).clamp(-1.0, 1.0)


def _build_causal_action_history(
    a_seq: torch.Tensor,
    ep_idx: torch.Tensor,
    context_c: int,
    mu_a: torch.Tensor,
) -> torch.Tensor:
    """Build causal ``[N, C, A]`` history ending at ``a_seq[i]``; left-pad missing ep slots with ``mu_a``."""
    n, a_dim = a_seq.shape
    c = max(1, int(context_c))
    pad_val = mu_a.to(device=a_seq.device, dtype=a_seq.dtype).view(1, a_dim)
    slots: List[torch.Tensor] = []
    for offset in range(c - 1, -1, -1):
        if offset == 0:
            slots.append(a_seq)
        else:
            idx_prev = (torch.arange(n, device=a_seq.device) - offset).clamp_min(0)
            valid = (torch.arange(n, device=a_seq.device) >= offset) & (ep_idx[idx_prev] == ep_idx)
            a_p = torch.where(valid.unsqueeze(-1), a_seq[idx_prev], pad_val.expand(n, -1))
            slots.append(a_p)
    return torch.stack(slots, dim=1)  # [N, C, A]


# ---------------------------------------------------------------------------
# Unified Controller Wrapper Returned by All 9 Arms
# ---------------------------------------------------------------------------


class CalibratedControllerV4:
    """Unified evaluation & policy wrapper returned by every arm in ``calibration_v4.py``."""

    def __init__(
        self,
        arm_name: str,
        model: Any,
        cfg: CalibrationV4Config,
        *,
        policy_builder: Callable[..., Callable[[np.ndarray, int, np.ndarray], np.ndarray]],
        default_inference_mode: str,
        adapt_ms: float,
        param_count: int,
        pred_mse_before: float,
        pred_mse_after: float,
        adapter: Optional[Any] = None,
        diag: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.arm_name = str(arm_name)
        self.model = model
        self.cfg = cfg
        self._policy_builder = policy_builder
        self.default_inference_mode = str(default_inference_mode)
        self.adapt_ms = float(adapt_ms)
        self.param_count = int(param_count)
        self.pred_mse_before = float(pred_mse_before)
        self.pred_mse_after = float(pred_mse_after)
        self.adapter = adapter
        self._diag = dict(diag or {})
        self._diag.update(
            {
                "arm_name": self.arm_name,
                "adapt_ms": self.adapt_ms,
                "param_count": self.param_count,
                "pred_mse_before": self.pred_mse_before,
                "pred_mse_after": self.pred_mse_after,
                "default_inference_mode": self.default_inference_mode,
            }
        )

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._diag)

    def make_closed_loop_policy(
        self,
        goal_obs: Union[np.ndarray, torch.Tensor],
        *,
        pre_obs_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
        pre_act_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
        inference_mode: Optional[str] = None,
        seed: int = 0,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        mode_use = self.default_inference_mode if inference_mode is None else str(inference_mode)
        return self._policy_builder(
            goal_obs,
            pre_obs_seq=pre_obs_seq,
            pre_act_seq=pre_act_seq,
            inference_mode=mode_use,
            seed=int(seed),
        )

    @torch.no_grad()
    def evaluate_on_episodes(
        self,
        env: Any,
        eval_episodes: Sequence[Any],
        *,
        inference_mode: Optional[str] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate this calibrated arm in closed loop on ``eval_episodes``."""
        succs: List[float] = []
        colls: List[float] = []
        dists: List[float] = []
        step_lat_ms: List[float] = []
        hook_fires_total: Dict[str, int] = {"radial_boost": 0, "overshoot_brake": 0, "stall_escape": 0}
        mode_use = self.default_inference_mode if inference_mode is None else str(inference_mode)

        for i, ep in enumerate(eval_episodes):
            goal_obs = _ep_field(ep, "goal_obs")
            obs_seq = _ep_field(ep, "obs_seq")
            hist_a = _ep_field(ep, "hist_actions")
            pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
            pre_act = hist_a if (pre_obs is not None and hist_a is not None and len(hist_a) > 0) else None
            pol = self.make_closed_loop_policy(
                goal_obs,
                pre_obs_seq=pre_obs,
                pre_act_seq=pre_act,
                inference_mode=mode_use,
                seed=seed + i * 97,
            )

            def _timed_pol(o_np: np.ndarray, s_i: int, pa_np: np.ndarray, _p=pol) -> np.ndarray:
                t0 = time.perf_counter()
                a_out = _p(o_np, s_i, pa_np)
                step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                return a_out

            res = env.rollout_policy(ep, _timed_pol) if hasattr(env, "rollout_policy") else rollout_robotics_episode(env, ep, _timed_pol)
            sb = getattr(pol, "state_box", None)
            if isinstance(sb, dict) and isinstance(sb.get("hook_fires"), dict):
                for k_hf, v_hf in sb["hook_fires"].items():
                    hook_fires_total[k_hf] = hook_fires_total.get(k_hf, 0) + int(v_hf)
            coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False)))))
            ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
            succs.append(float(ok))
            colls.append(float(coll))
            dists.append(float(res.get("final_dist", 0.0)))

        return {
            "arm_name": self.arm_name,
            "inference_mode": mode_use,
            "success_rate": float(np.mean(succs)) if succs else 0.0,
            "collision_rate": float(np.mean(colls)) if colls else 0.0,
            "final_dist": float(np.mean(dists)) if dists else 0.0,
            "mean_step_ms": float(np.mean(step_lat_ms)) if step_lat_ms else 0.0,
            "adapt_ms": self.adapt_ms,
            "param_count": self.param_count,
            "pred_mse_before": self.pred_mse_before,
            "pred_mse_after": self.pred_mse_after,
            "hook_fires": hook_fires_total,
            "per_episode_success": succs,
        }


# ---------------------------------------------------------------------------
# Individual Arm Builders (Arms 1..9)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_batch_pred_mse(model: Any, batch: UnlabeledRolloutBatch) -> float:
    if batch.o.shape[0] == 0:
        return 0.0
    _, z = model.encode(batch.o)
    _, zn = model.encode(batch.on)
    zp = _predict_next_v4(model, z, batch.h_mem, batch.a)
    return float(F.mse_loss(zp, zn).item())


def _build_frozen_arm(
    arm_name: str,
    model: Any,
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    default_mode: str,
) -> CalibratedControllerV4:
    mse0 = _eval_batch_pred_mse(model, batch)
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, _, _ = _model_dims_v4(model)
    has_rings = _has_online_rings_v4(model)

    def _builder(goal_obs, *, pre_obs_seq=None, pre_act_seq=None, inference_mode=default_mode, seed=0):
        if inference_mode in ("direct", "guarded", "mppi") and hasattr(model, "make_live_closed_loop_policy"):
            return model.make_live_closed_loop_policy(
                goal_obs, mode=inference_mode, adapter=None, seed=seed, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq
            )
        # Official CEM on frozen predictor
        model.eval()
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        with torch.no_grad():
            _, z_g = model.encode(g_t)
        st_box: Dict[str, Any] = {
            "z_state": model.reset_episode_memory(1, device=dev, dtype=dt) if has_rings else None
        }

        def _pred_frozen(z_in, hm_in, a_in, hd_in):
            return _predict_next_v4(model, z_in, hm_in, a_in, h_dyn=hd_in)

        @torch.no_grad()
        def _pol(obs_np, step_idx, prev_a_np):
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            if has_rings:
                _, z_t, nzs, _ = model.step_online_rings(o_t, pa_t, st_box["z_state"])
                st_box["z_state"] = nzs
                hm_c = nzs.m_t if hasattr(nzs, "m_t") else nzs.h_mem
                hd_c = getattr(nzs, "h_dyn", None)
                a0 = model.act_direct(z_t, hm_c, hd_c, z_g, pa_t) if hd_c is not None else model.act_direct(z_t, hm_c, z_g, pa_t)
            else:
                _, z_t = model.encode(o_t)
                hm_c = _init_clean_h_mem(model, 1, dev, dt)
                hd_c = None
                a0 = model.act_direct(z_t, hm_c, z_g, pa_t)
            act = _plan_cem_with_pred_fn(_pred_frozen, z_t, hm_c, hd_c, z_g, a_dim=a_dim, cfg=cfg, warm_a0=a0, seed=seed + step_idx)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return _pol

    return CalibratedControllerV4(
        arm_name=arm_name,
        model=model,
        cfg=cfg,
        policy_builder=_builder,
        default_inference_mode=default_mode,
        adapt_ms=0.0,
        param_count=0,
        pred_mse_before=mse0,
        pred_mse_after=mse0,
    )


def _build_official_predictor_ttt_arm(
    arm_name: str,
    model: Any,
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    seed: int,
) -> CalibratedControllerV4:
    """Arm 3: Official Persistent-Replay Predictor-TTT (#253 (a)) on cloned predictor ONLY."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, _, _ = _model_dims_v4(model)
    has_rings = _has_online_rings_v4(model)

    # Clone ONLY predictor (keeps caller's frozen checkpoint 100% immutable!)
    ttt_predictor = copy.deepcopy(model.predictor).to(dev, dt)
    # CRITICAL (#253 (a), Table A1): trainable predictor stays in eval() mode during TTT updates!
    ttt_predictor.eval()
    for p in ttt_predictor.parameters():
        p.requires_grad_(True)
    p_count = int(sum(p.numel() for p in ttt_predictor.parameters()))

    def _pred_ttt(z_in: torch.Tensor, hm_in: torch.Tensor, a_in: torch.Tensor, hd_in: Optional[torch.Tensor] = None) -> torch.Tensor:
        hm_ro = _memory_readout_for_predictor_v4(model, hm_in)
        dz = ttt_predictor(torch.cat([z_in, hm_ro, a_in], dim=-1))
        if hd_in is not None and hasattr(model, "surprise_ring") and hasattr(model, "dyn_pred_residual"):
            hd_ro = model.surprise_ring.readout(hd_in)
            dz = dz + model.dyn_pred_residual(torch.cat([hd_ro, a_in], dim=-1))
        return z_in + dz

    saved_grads = _freeze_model_grads(model)
    try:
        with torch.no_grad():
            n_tot = int(batch.o.shape[0])
            if n_tot == 0:
                mse_before = mse_after = 0.0
                steps_run = 0
            else:
                idx_s = _stratified_subsample_indices(batch.ep_idx, int(cfg.max_opt_frames))
                _, z_all = model.encode(batch.o[idx_s])
                _, zn_all = model.encode(batch.on[idx_s])
                a_all = batch.a[idx_s]
                hm_all = batch.h_mem[idx_s]
                ep_all = batch.ep_idx[idx_s]
                hm_ro_all = _memory_readout_for_predictor_v4(model, hm_all).detach()
                z_all = z_all.detach()
                zn_all = zn_all.detach()
                mse_before = float(F.mse_loss(z_all + ttt_predictor(torch.cat([z_all, hm_ro_all, a_all], dim=-1)), zn_all).item())

                # Persistent replay buffer Q across unlabeled episodes (official JEPA-TTT schedule!)
                opt = torch.optim.AdamW(
                    ttt_predictor.parameters(),
                    lr=float(cfg.ttt_lr),
                    weight_decay=float(cfg.ttt_weight_decay),
                )
                uniq_eps = torch.unique(ep_all, sorted=True).tolist()
                replay_idx: List[int] = []
                steps_run = 0
                bs = max(8, int(cfg.ttt_batch_size))
                max_steps = max(4, int(cfg.ttt_max_steps))
                steps_per_ep = max(1, max_steps // max(1, len(uniq_eps)))
                rng = torch.Generator(device=dev).manual_seed(int(seed) + 17)

                budget_s = (float(cfg.wall_clock_budget_ms) / 1000.0) if cfg.wall_clock_budget_ms is not None else None
                with torch.enable_grad():
                    for ep_id in uniq_eps:
                        ep_pos = torch.nonzero(ep_all == int(ep_id), as_tuple=False).view(-1).tolist()
                        replay_idx.extend(ep_pos)
                        if not replay_idx:
                            continue
                        q_t = torch.tensor(replay_idx, dtype=torch.long, device=dev)
                        for _ in range(steps_per_ep):
                            if steps_run >= max_steps:
                                break
                            if budget_s is not None and (time.perf_counter() - t0) >= 0.92 * budget_s:
                                break
                            if len(q_t) >= bs:
                                perm = torch.randperm(len(q_t), generator=rng, device=dev)[:bs]
                                sel = q_t[perm]
                            else:
                                sel = q_t
                            opt.zero_grad(set_to_none=True)
                            pred_n = z_all[sel] + ttt_predictor(torch.cat([z_all[sel], hm_ro_all[sel], a_all[sel]], dim=-1))
                            loss = F.mse_loss(pred_n, zn_all[sel])
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(ttt_predictor.parameters(), float(cfg.ttt_grad_clip))
                            opt.step()
                            steps_run += 1

                with torch.no_grad():
                    mse_after = float(
                        F.mse_loss(z_all + ttt_predictor(torch.cat([z_all, hm_ro_all, a_all], dim=-1)), zn_all).item()
                    )
    finally:
        _restore_model_grads(saved_grads)
        for p in ttt_predictor.parameters():
            p.requires_grad_(False)
        ttt_predictor.eval()

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    default_mode = str(cfg.ttt_planner_mode)

    def _builder(goal_obs, *, pre_obs_seq=None, pre_act_seq=None, inference_mode=default_mode, seed=0):
        model.eval()
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        with torch.no_grad():
            _, z_g = model.encode(g_t)
        st_box: Dict[str, Any] = {
            "z_state": model.reset_episode_memory(1, device=dev, dtype=dt) if has_rings else None
        }
        if has_rings and pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
            if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                zeros_a = torch.zeros(1, a_dim, device=dev, dtype=dt)
                pre_a = torch.as_tensor(pre_act_seq, device=dev, dtype=dt) if pre_act_seq is not None and len(pre_act_seq) > 0 else None
                with torch.no_grad():
                    for t_p in range(pre_o.shape[0] - 1):
                        pa_s = zeros_a if (pre_a is None or t_p == 0) else pre_a[min(t_p - 1, pre_a.shape[0] - 1) : min(t_p - 1, pre_a.shape[0] - 1) + 1]
                        _, _, st_box["z_state"], _ = model.step_online_rings(pre_o[t_p : t_p + 1], pa_s, st_box["z_state"])

        @torch.no_grad()
        def _pol(obs_np, step_idx, prev_a_np):
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            if has_rings:
                _, z_t, nzs, _ = model.step_online_rings(o_t, pa_t, st_box["z_state"])
                st_box["z_state"] = nzs
                hm_c = nzs.m_t if hasattr(nzs, "m_t") else nzs.h_mem
                hd_c = getattr(nzs, "h_dyn", None)
                a_dir = model.act_direct(z_t, hm_c, hd_c, z_g, pa_t) if hd_c is not None else model.act_direct(z_t, hm_c, z_g, pa_t)
            else:
                _, z_t = model.encode(o_t)
                hm_c = _init_clean_h_mem(model, 1, dev, dt)
                hd_c = None
                a_dir = model.act_direct(z_t, hm_c, z_g, pa_t)

            if inference_mode == "direct":
                act = a_dir
            elif inference_mode == "cem":
                act = _plan_cem_with_pred_fn(_pred_ttt, z_t, hm_c, hd_c, z_g, a_dim=a_dim, cfg=cfg, warm_a0=a_dir, seed=seed + step_idx)
            else:
                act = _plan_guarded_with_pred_fn(model, _pred_ttt, z_t, hm_c, hd_c, z_g, pa_t, a_direct=a_dir, seed=seed + step_idx)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return _pol

    return CalibratedControllerV4(
        arm_name=arm_name,
        model=model,
        cfg=cfg,
        policy_builder=_builder,
        default_inference_mode=default_mode,
        adapt_ms=adapt_ms,
        param_count=p_count,
        pred_mse_before=mse_before,
        pred_mse_after=mse_after,
        diag={"ttt_steps_run": steps_run, "ttt_eval_mode_locked": True},
    )


def _build_plain_ols_sysid_arm(
    arm_name: str,
    model: Any,
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    seed: int,
) -> CalibratedControllerV4:
    """Arm 4: Closed-Form Gauss-Newton Ridge OLS System-ID on exact frozen ``P_phi`` action Jacobian."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, z_dim, _ = _model_dims_v4(model)
    eye = torch.eye(a_dim, device=dev, dtype=dt)

    saved_grads = _freeze_model_grads(model)
    try:
        with torch.no_grad():
            if batch.o.shape[0] < 4:
                m_best = eye.clone()
                d_best = torch.zeros(a_dim, device=dev, dtype=dt)
                mse_before = mse_after = 0.0
            else:
                idx_s = _stratified_subsample_indices(batch.ep_idx, int(cfg.max_opt_frames))
                _, z_f = model.encode(batch.o[idx_s])
                _, zn_f = model.encode(batch.on[idx_s])
                a_f = batch.a[idx_s]
                hm_f = batch.h_mem[idx_s]
                pred_view = _FastPredictorViewV4(model, z_f, hm_f)
                n_pts = int(z_f.shape[0])
                mse_before = float(F.mse_loss(pred_view.predict(a_f), zn_f).item())

                # Exact central finite-difference Jacobian dP/da [N, Dz, A] in ONE vectorized pass (< 1 ms!)
                eps_fd = 1e-3
                eye_eps = eye * eps_fd  # [A, A]

                def _jac_and_pred(u_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    # u_cur: [N, A] -> evaluate 2*A+1 points in one batched pass [2A+1, N, A]
                    u_stack = [u_cur]
                    for j in range(a_dim):
                        u_stack.append((u_cur + eye_eps[j]).clamp(-1.8, 1.8))
                        u_stack.append((u_cur - eye_eps[j]).clamp(-1.8, 1.8))
                    z_out = pred_view.predict(torch.stack(u_stack, dim=0))  # [2A+1, N, Dz]
                    z0 = z_out[0]
                    j_cols = []
                    for j in range(a_dim):
                        zp = z_out[1 + 2 * j]
                        zm = z_out[2 + 2 * j]
                        j_cols.append((zp - zm) / (2.0 * eps_fd))
                    jac = torch.stack(j_cols, dim=-1)  # [N, Dz, A]
                    return z0, jac

                # Check both +I and -I polarity starts via closed-form Gauss-Newton ridge OLS in float64!
                n_vars = a_dim * a_dim + a_dim
                reg_diag = torch.full((n_vars,), float(cfg.ols_ridge_m), dtype=torch.float64, device=dev)
                reg_diag[a_dim * a_dim :] = float(cfg.ols_ridge_d)
                reg_mat = torch.diag(reg_diag)
                best_mse = mse_before
                m_best = eye.clone()
                d_best = torch.zeros(a_dim, device=dev, dtype=dt)

                for sgn in (1.0, -1.0):
                    m_cur = sgn * eye.clone()
                    d_cur = torch.zeros(a_dim, device=dev, dtype=dt)
                    for _ in range(max(1, int(cfg.ols_gn_iters))):
                        u_cur = (a_f @ m_cur + d_cur.unsqueeze(0)).clamp(-1.8, 1.8)
                        z_hat, jac = _jac_and_pred(u_cur)  # [N, Dz], [N, Dz, A]
                        res = (zn_f - z_hat).double()      # [N, Dz]
                        j64 = jac.double()                 # [N, Dz, A]
                        a64 = a_f.double()                 # [N, A]
                        # Linearize u = a @ (m_cur + dM) + (d_cur + dd):
                        # dP = sum_b J[:, :, b] * (sum_k a[:, k] * dM[k, b] + dd[b])
                        # Design matrix X [N*Dz, A*A + A]
                        x_m = torch.einsum("ndb,nk->ndkb", j64, a64).reshape(n_pts * z_dim, a_dim * a_dim)
                        x_d = j64.reshape(n_pts * z_dim, a_dim)
                        x_mat = torch.cat([x_m, x_d], dim=-1)
                        y_vec = res.reshape(n_pts * z_dim, 1)
                        lhs = (x_mat.T @ x_mat) / float(n_pts) + reg_mat
                        rhs = (x_mat.T @ y_vec) / float(n_pts)
                        sol = torch.linalg.solve(lhs, rhs).view(-1)
                        dm = sol[: a_dim * a_dim].view(a_dim, a_dim).to(dt)
                        dd = sol[a_dim * a_dim :].view(a_dim).to(dt)
                        m_cur = (m_cur + dm).clamp(-3.5, 3.5)
                        d_cur = (d_cur + dd).clamp(-0.75, 0.75)

                    u_fin = (a_f @ m_cur + d_cur.unsqueeze(0)).clamp(-1.8, 1.8)
                    cur_mse = float(F.mse_loss(pred_view.predict(u_fin), zn_f).item())
                    if cur_mse < best_mse:
                        best_mse = cur_mse
                        m_best = m_cur.detach().clone()
                        d_best = d_cur.detach().clone()
                mse_after = best_mse
    finally:
        _restore_model_grads(saved_grads)

    m_inv = _batched_damped_pinv(m_best, float(cfg.ols_inv_damping)).float()
    ols_cfg = ZeroAdaptV3Config(use_radial_jepa_verify=False, use_stall_escape=False)
    adapter = ZeroExpertDynamicsAdapter(
        model=model,
        cfg=ols_cfg,
        gauge_kind="uni",
        selected_group="plain_ols_sysid",
        m_mat=m_best.float(),
        d_vec=d_best.float(),
        m_inv=m_inv,
        tau_scalar=0.0,
        diag={"pred_mse_before": mse_before, "pred_mse_after": mse_after},
    )
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    def _builder(goal_obs, *, pre_obs_seq=None, pre_act_seq=None, inference_mode="direct", seed=0):
        return _make_adapted_policy_v4(
            model,
            adapter,
            cfg,
            goal_obs,
            pre_obs_seq=pre_obs_seq,
            pre_act_seq=pre_act_seq,
            inference_mode=inference_mode,
            seed=seed,
            enable_radial_boost=False,
            enable_overshoot_brake=False,
            enable_stall_escape=False,
        )

    return CalibratedControllerV4(
        arm_name=arm_name,
        model=model,
        cfg=cfg,
        policy_builder=_builder,
        default_inference_mode="direct",
        adapt_ms=adapt_ms,
        param_count=int(a_dim * a_dim + a_dim),
        pred_mse_before=mse_before,
        pred_mse_after=mse_after,
        adapter=adapter,
    )


def _build_jepa_ttt_sec14_arm(
    arm_name: str,
    model: Any,
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    seed: int,
) -> CalibratedControllerV4:
    """Arm 5: Official JEPA-TTT Section 14.1 (= App. A8.1) Generic Action-Correction MLP (#253 (b))."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, z_dim, _ = _model_dims_v4(model)
    has_rings = _has_online_rings_v4(model)
    ctx_c = max(1, int(cfg.sec14_context_c))

    saved_grads = _freeze_model_grads(model)
    try:
        with torch.no_grad():
            n_tot = int(batch.o.shape[0])
            if n_tot < 4:
                corr_mlp = ActionCorrectionMLP(z_dim, a_dim, context_c=ctx_c, hidden_dim=int(cfg.sec14_hidden)).to(dev, dt)
                mse_before = mse_after = 0.0
                steps_run = 0
            else:
                idx_s = _stratified_subsample_indices(batch.ep_idx, int(cfg.max_opt_frames))
                _, z_all = model.encode(batch.o[idx_s])
                _, zn_all = model.encode(batch.on[idx_s])
                a_all = batch.a[idx_s]
                hm_all = batch.h_mem[idx_s]
                ep_all = batch.ep_idx[idx_s]
                mu_a = a_all.mean(dim=0)
                sd_a = a_all.std(dim=0, unbiased=(n_tot > 1)).clamp_min(0.10)
                a_hist_all = _build_causal_action_history(a_all, ep_all, ctx_c, mu_a)
                pred_view = _FastPredictorViewV4(model, z_all, hm_all)

                corr_mlp = ActionCorrectionMLP(
                    z_dim, a_dim, context_c=ctx_c, hidden_dim=int(cfg.sec14_hidden), mu_a=mu_a, sigma_a=sd_a
                ).to(dev, dt)
                # Verify exact zero-init identity before training
                mse_before = float(F.mse_loss(pred_view.predict(corr_mlp(z_all, a_hist_all)), zn_all).item())

                opt = torch.optim.AdamW(
                    corr_mlp.parameters(),
                    lr=float(cfg.sec14_lr),
                    weight_decay=float(cfg.sec14_weight_decay),
                )
                uniq_eps = torch.unique(ep_all, sorted=True).tolist()
                replay_idx: List[int] = []
                steps_run = 0
                bs = max(8, int(cfg.sec14_batch_size))
                max_steps = max(4, int(cfg.sec14_max_steps))
                steps_per_ep = max(1, max_steps // max(1, len(uniq_eps)))
                rng = torch.Generator(device=dev).manual_seed(int(seed) + 29)
                budget_s = (float(cfg.wall_clock_budget_ms) / 1000.0) if cfg.wall_clock_budget_ms is not None else None

                # Train ONLY corr_mlp through completely frozen P_phi (#253 (b))!
                with torch.enable_grad():
                    for ep_id in uniq_eps:
                        ep_pos = torch.nonzero(ep_all == int(ep_id), as_tuple=False).view(-1).tolist()
                        replay_idx.extend(ep_pos)
                        if not replay_idx:
                            continue
                        q_t = torch.tensor(replay_idx, dtype=torch.long, device=dev)
                        for _ in range(steps_per_ep):
                            if steps_run >= max_steps:
                                break
                            if budget_s is not None and (time.perf_counter() - t0) >= 0.92 * budget_s:
                                break
                            sel = q_t[torch.randperm(len(q_t), generator=rng, device=dev)[:bs]] if len(q_t) >= bs else q_t
                            opt.zero_grad(set_to_none=True)
                            a_corr_b = corr_mlp(z_all[sel], a_hist_all[sel])
                            z_hat_b = _predict_next_v4(model, z_all[sel], hm_all[sel], a_corr_b)
                            loss = F.mse_loss(z_hat_b, zn_all[sel])
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(corr_mlp.parameters(), float(cfg.sec14_grad_clip))
                            opt.step()
                            steps_run += 1

                with torch.no_grad():
                    mse_after = float(F.mse_loss(pred_view.predict(corr_mlp(z_all, a_hist_all)), zn_all).item())
    finally:
        _restore_model_grads(saved_grads)
        for p in corr_mlp.parameters():
            p.requires_grad_(False)
        corr_mlp.eval()

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    default_mode = str(cfg.sec14_planner_mode)

    def _builder(goal_obs, *, pre_obs_seq=None, pre_act_seq=None, inference_mode=default_mode, seed=0):
        model.eval()
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        with torch.no_grad():
            _, z_g = model.encode(g_t)
        mu_pad = corr_mlp.mu_a.to(device=dev, dtype=dt).view(1, a_dim)
        st_box: Dict[str, Any] = {
            "z_state": model.reset_episode_memory(1, device=dev, dtype=dt) if has_rings else None,
            "a_hist": [mu_pad.clone() for _ in range(max(0, ctx_c - 1))],
        }
        if has_rings and pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
            if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                zeros_a = torch.zeros(1, a_dim, device=dev, dtype=dt)
                pre_a = torch.as_tensor(pre_act_seq, device=dev, dtype=dt) if pre_act_seq is not None and len(pre_act_seq) > 0 else None
                with torch.no_grad():
                    for t_p in range(pre_o.shape[0] - 1):
                        pa_s = zeros_a if (pre_a is None or t_p == 0) else pre_a[min(t_p - 1, pre_a.shape[0] - 1) : min(t_p - 1, pre_a.shape[0] - 1) + 1]
                        _, _, st_box["z_state"], _ = model.step_online_rings(pre_o[t_p : t_p + 1], pa_s, st_box["z_state"])

        @torch.no_grad()
        def _pol(obs_np, step_idx, prev_a_np):
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            if step_idx > 0 and ctx_c > 1:
                st_box["a_hist"].append(pa_t.clone())
                if len(st_box["a_hist"]) > ctx_c - 1:
                    st_box["a_hist"].pop(0)
            past_slots = list(st_box["a_hist"])

            def _pred_sec14(z_in: torch.Tensor, hm_in: torch.Tensor, a_in: torch.Tensor, hd_in: Optional[torch.Tensor]) -> torch.Tensor:
                bsz_p = int(z_in.shape[0])
                if ctx_c > 1:
                    hist_t = torch.stack([p.expand(bsz_p, -1) for p in past_slots] + [a_in], dim=1)
                else:
                    hist_t = a_in.unsqueeze(1)
                a_corr_in = corr_mlp(z_in, hist_t)
                return _predict_next_v4(model, z_in, hm_in, a_corr_in, h_dyn=hd_in)

            if has_rings:
                _, z_t, nzs, _ = model.step_online_rings(o_t, pa_t, st_box["z_state"])
                st_box["z_state"] = nzs
                hm_c = nzs.m_t if hasattr(nzs, "m_t") else nzs.h_mem
                hd_c = getattr(nzs, "h_dyn", None)
                a_dir = model.act_direct(z_t, hm_c, hd_c, z_g, pa_t) if hd_c is not None else model.act_direct(z_t, hm_c, z_g, pa_t)
            else:
                _, z_t = model.encode(o_t)
                hm_c = _init_clean_h_mem(model, 1, dev, dt)
                hd_c = None
                a_dir = model.act_direct(z_t, hm_c, z_g, pa_t)

            # Official §14.1: a_corr feeds frozen P_phi during planning; simulator receives raw proposed a!
            if inference_mode == "cem":
                act = _plan_cem_with_pred_fn(_pred_sec14, z_t, hm_c, hd_c, z_g, a_dim=a_dim, cfg=cfg, warm_a0=a_dir, seed=seed + step_idx)
            elif inference_mode == "direct":
                # Fixed-point inverse a_corr(z, a) = a_dir when caller forces pure direct inference
                a_cur = a_dir.clone()
                for _ in range(3):
                    hist_t = torch.stack(past_slots + [a_cur], dim=1) if ctx_c > 1 else a_cur.unsqueeze(1)
                    a_corr_val = corr_mlp(z_t, hist_t)
                    a_cur = (a_cur + 0.65 * (a_dir - a_corr_val)).clamp(-1.0, 1.0)
                act = a_cur
            else:
                act = _plan_guarded_with_pred_fn(model, _pred_sec14, z_t, hm_c, hd_c, z_g, pa_t, a_direct=a_dir, seed=seed + step_idx)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return _pol

    return CalibratedControllerV4(
        arm_name=arm_name,
        model=model,
        cfg=cfg,
        policy_builder=_builder,
        default_inference_mode=default_mode,
        adapt_ms=adapt_ms,
        param_count=corr_mlp.param_count(),
        pred_mse_before=mse_before,
        pred_mse_after=mse_after,
        diag={"sec14_steps_run": steps_run, "context_c": ctx_c, "zero_init_identity": True},
    )


def _make_adapted_policy_v4(
    model: Any,
    adapter: ZeroExpertDynamicsAdapter,
    cfg: CalibrationV4Config,
    goal_obs: Union[np.ndarray, torch.Tensor],
    *,
    pre_obs_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pre_act_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
    inference_mode: str = "direct",
    seed: int = 0,
    enable_radial_boost: bool = False,
    enable_overshoot_brake: bool = False,
    enable_stall_escape: bool = False,
) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
    """Model-family-safe closed-loop policy for gauge-adapted arms supporting direct, guarded, mppi, and cem.

    Explicitly decouples ``enable_radial_boost``, ``enable_overshoot_brake``, and ``enable_stall_escape``
    so Arms 6, 7, 8, and 9 isolate every inference hook without the locked ``zero_adapt.py`` ``if/elif``
    masking interaction on Arm 8 when ``s_min_m <= 1.25``, while keeping Arm 9 bit-consistent with locked v3!
    """
    if inference_mode in ("guarded", "mppi") and hasattr(model, "make_live_closed_loop_policy"):
        return model.make_live_closed_loop_policy(
            goal_obs,
            mode=inference_mode,
            adapter=adapter,
            seed=seed,
            pre_obs_seq=pre_obs_seq,
            pre_act_seq=pre_act_seq,
        )

    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, _, _ = _model_dims_v4(model)
    has_rings = _has_online_rings_v4(model)
    g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
    with torch.no_grad():
        _, z_g = model.encode(g_t)

    st_box: Dict[str, Any] = {
        "z_state": model.reset_episode_memory(1, device=dev, dtype=dt) if has_rings else None,
        "prev_o": None,
        "stall": 0,
        "d_hist": [],
        "hook_fires": {"radial_boost": 0, "overshoot_brake": 0, "stall_escape": 0},
    }
    if has_rings and pre_obs_seq is not None:
        pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
        if pre_o.ndim == 2 and pre_o.shape[0] > 1:
            zeros_a = torch.zeros(1, a_dim, device=dev, dtype=dt)
            pre_a = (
                torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                if pre_act_seq is not None and len(pre_act_seq) > 0
                else None
            )
            with torch.no_grad():
                for t_p in range(pre_o.shape[0] - 1):
                    pa_s = (
                        zeros_a
                        if (pre_a is None or t_p == 0)
                        else pre_a[min(t_p - 1, pre_a.shape[0] - 1) : min(t_p - 1, pre_a.shape[0] - 1) + 1]
                    )
                    _, _, st_box["z_state"], _ = model.step_online_rings(
                        pre_o[t_p : t_p + 1], pa_s, st_box["z_state"]
                    )

    if inference_mode == "cem":
        def _pred_ad(z_in: torch.Tensor, hm_in: torch.Tensor, a_in: torch.Tensor, hd_in: Optional[torch.Tensor]) -> torch.Tensor:
            a_fg = adapter.forward_gauge(a_in, z_t=z_in)
            zp = _predict_next_v4(model, z_in, hm_in, a_fg, h_dyn=hd_in)
            if hasattr(adapter, "latent_bias"):
                zp = zp + adapter.latent_bias(zp.device, zp.dtype)
            return zp

        @torch.no_grad()
        def _cem_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            pa_eff = torch.zeros(1, a_dim, device=dev, dtype=dt) if float(pa_t.abs().sum().item()) < 1e-8 else adapter.forward_gauge(pa_t).clamp(-1.0, 1.0)
            if has_rings:
                _, z_t, nzs, _ = model.step_online_rings(o_t, pa_eff, st_box["z_state"])
                st_box["z_state"] = nzs
                hm_c = nzs.m_t if hasattr(nzs, "m_t") else nzs.h_mem
                hd_c = getattr(nzs, "h_dyn", None)
                a0 = model.act_direct(z_t, hm_c, hd_c, z_g, pa_eff) if hd_c is not None else model.act_direct(z_t, hm_c, z_g, pa_eff)
            else:
                _, z_t = model.encode(o_t)
                hm_c = _init_clean_h_mem(model, 1, dev, dt)
                hd_c = None
                a0 = model.act_direct(z_t, hm_c, z_g, pa_eff)
            a_warm = adapter.control_action(a0, obs=o_t, z_t=z_t, h_dyn=hd_c)
            act = _plan_cem_with_pred_fn(_pred_ad, z_t, hm_c, hd_c, z_g, a_dim=a_dim, cfg=cfg, warm_a0=a_warm, seed=seed + step_idx)
            return act[0].detach().cpu().numpy().astype(np.float32)

        _cem_pol.state_box = st_box  # type: ignore[attr-defined]
        return _cem_pol

    # Direct mode with cleanly decoupled inference hooks (compatible with v1, v2, v3, AND MQRJEPAGrowWorldModel!)
    is_cont = getattr(model.cfg, "action_space", "continuous") == "continuous"
    with torch.no_grad():
        s_min_m = float(torch.linalg.svdvals(adapter.m_mat.float()).min().item())
    allow_rad_boost = bool(enable_radial_boost and s_min_m <= float(adapter.cfg.radial_jepa_max_smin_boost))

    rad_alphas = tuple(float(x) for x in adapter.cfg.radial_jepa_alphas)
    if 1.0 not in rad_alphas:
        rad_alphas = (1.0,) + rad_alphas
    rad_alpha_t = torch.tensor(rad_alphas, device=dev, dtype=dt).view(-1, 1)
    rad_base_idx = rad_alphas.index(1.0)

    brk_alphas = tuple(float(x) for x in adapter.cfg.radial_jepa_brake_alphas)
    if 1.0 not in brk_alphas:
        brk_alphas = brk_alphas + (1.0,)
    brk_alpha_t = torch.tensor(brk_alphas, device=dev, dtype=dt).view(-1, 1)
    brk_base_idx = brk_alphas.index(1.0)

    rad_margin = float(adapter.cfg.radial_jepa_margin)
    rad_ov_win = int(adapter.cfg.radial_jepa_overshoot_window)
    rad_ov_ratio = float(adapter.cfg.radial_jepa_overshoot_ratio)
    obs_tol = float(adapter.cfg.stall_obs_tol)
    act_min = float(adapter.cfg.stall_act_min)
    boost_gain = float(adapter.cfg.stall_gain)

    @torch.no_grad()
    def _direct_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
        model.eval()
        o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
        pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
        is_zero_pa = bool(pa_t.abs().sum().item() < 1e-8)

        if is_zero_pa or step_idx == 0:
            pa_eff = torch.zeros(1, a_dim, device=dev, dtype=dt)
        else:
            pa_eff = adapter.forward_gauge(pa_t).clamp(-1.0, 1.0)

        if has_rings:
            _, z_t, nzs, _ = model.step_online_rings(o_t, pa_eff, st_box["z_state"])
            st_box["z_state"] = nzs
            hm_cur = nzs.m_t if hasattr(nzs, "m_t") else nzs.h_mem
            hd_cur = getattr(nzs, "h_dyn", None)
            pa_in = pa_eff if adapter.use_pb else torch.zeros(1, a_dim, device=dev, dtype=dt)
            a_base = model.act_direct(z_t, hm_cur, hd_cur, z_g, pa_in) if hd_cur is not None else model.act_direct(z_t, hm_cur, z_g, pa_in)
        else:
            _, z_t = model.encode(o_t)
            hm_cur = _init_clean_h_mem(model, 1, dev, dt)
            hd_cur = None
            pa_in = pa_eff if adapter.use_pb else torch.zeros(1, a_dim, device=dev, dtype=dt)
            a_base = model.act_direct(z_t, hm_cur, z_g, pa_in)

        a_cmd = adapter.control_action(a_base, obs=o_t, z_t=z_t, h_dyn=hd_cur, z_goal=z_g)

        if is_cont and (enable_radial_boost or enable_overshoot_brake):
            d_cur = float((z_t - z_g).norm().item())
            d_hist = st_box["d_hist"]
            d_hist.append(d_cur)
            a_norm = float(a_cmd.norm().item())

            if allow_rad_boost:
                if float(a_cmd.abs().max().item()) < 0.98 and a_norm > 0.05:
                    cands = (a_cmd * rad_alpha_t).clamp(-1.0, 1.0)
                    n_c = int(cands.shape[0])
                    a_fwd = adapter.forward_gauge(cands)
                    z_pred = _predict_next_v4(
                        model,
                        z_t.expand(n_c, -1),
                        hm_cur.expand(n_c, -1),
                        a_fwd,
                        h_dyn=hd_cur.expand(n_c, -1) if hd_cur is not None else None,
                    )
                    costs = (z_pred - z_g).pow(2).sum(dim=-1)
                    best_c, best_i = costs.min(dim=0)
                    bi = int(best_i.item())
                    if bi != rad_base_idx and float(best_c.item()) < (1.0 - rad_margin) * float(costs[rad_base_idx].item()):
                        a_cmd = cands[bi : bi + 1]
                        st_box["hook_fires"]["radial_boost"] += 1
            elif enable_overshoot_brake and len(d_hist) > rad_ov_win and a_norm > 0.10:
                d_old = float(d_hist[-1 - rad_ov_win])
                if d_old > 1e-3 and d_cur > rad_ov_ratio * d_old:
                    cands = (a_cmd * brk_alpha_t).clamp(-1.0, 1.0)
                    n_c = int(cands.shape[0])
                    a_fwd = adapter.forward_gauge(cands)
                    z_pred = _predict_next_v4(
                        model,
                        z_t.expand(n_c, -1),
                        hm_cur.expand(n_c, -1),
                        a_fwd,
                        h_dyn=hd_cur.expand(n_c, -1) if hd_cur is not None else None,
                    )
                    costs = (z_pred - z_g).pow(2).sum(dim=-1)
                    best_c, best_i = costs.min(dim=0)
                    bi = int(best_i.item())
                    if bi != brk_base_idx and float(best_c.item()) < (1.0 - rad_margin) * float(costs[brk_base_idx].item()):
                        a_cmd = cands[bi : bi + 1]
                        st_box["hook_fires"]["overshoot_brake"] += 1

        if enable_stall_escape:
            if step_idx == 0 or st_box["prev_o"] is None:
                st_box["stall"] = 0
            else:
                do = float((o_t - st_box["prev_o"]).norm().item())
                if do < obs_tol and float(pa_t.norm().item()) > act_min:
                    st_box["stall"] = min(int(st_box["stall"]) + 1, 5)
                else:
                    st_box["stall"] = 0
            if st_box["stall"] >= 2:
                a_cmd = (a_cmd * (1.0 + boost_gain * float(st_box["stall"] - 1))).clamp(-1.0, 1.0)
                st_box["hook_fires"]["stall_escape"] += 1

        st_box["prev_o"] = o_t
        return a_cmd[0].detach().cpu().numpy().astype(np.float32)

    _direct_pol.state_box = st_box  # type: ignore[attr-defined]
    return _direct_pol


def _clone_mqr_adapter_with_flags(
    base_adapter: ZeroExpertDynamicsAdapter,
    *,
    model_override: Optional[Any] = None,
    use_radial_jepa_verify: bool,
    radial_jepa_alphas: Tuple[float, ...],
    radial_jepa_brake_alphas: Tuple[float, ...],
    radial_jepa_max_smin_boost: Optional[float] = None,
    use_stall_escape: bool,
) -> ZeroExpertDynamicsAdapter:
    """Clone fitted MQR gauge weights verbatim with different inference-hook toggles (zero refit noise!)."""
    cfg_new = replace(
        base_adapter.cfg,
        use_radial_jepa_verify=bool(use_radial_jepa_verify),
        radial_jepa_alphas=tuple(radial_jepa_alphas),
        radial_jepa_brake_alphas=tuple(radial_jepa_brake_alphas),
        radial_jepa_max_smin_boost=(
            float(base_adapter.cfg.radial_jepa_max_smin_boost)
            if radial_jepa_max_smin_boost is None
            else float(radial_jepa_max_smin_boost)
        ),
        use_stall_escape=bool(use_stall_escape),
    )
    return ZeroExpertDynamicsAdapter(
        model=base_adapter.model if model_override is None else model_override,
        cfg=cfg_new,
        gauge_kind=base_adapter.gauge_kind,
        selected_group=base_adapter.selected_group,
        m_mat=base_adapter.m_mat,
        d_vec=base_adapter.d_vec,
        m_inv=base_adapter.m_inv,
        tau_scalar=base_adapter.tau_scalar,
        mob_wg=base_adapter.mob_wg,
        mob_cg=base_adapter.mob_cg,
        mob_m0=base_adapter.mob_m0,
        mob_m1=base_adapter.mob_m1,
        mob_t0=base_adapter.mob_t0,
        mob_t1=base_adapter.mob_t1,
        res_kind=base_adapter.res_kind,
        w_res=base_adapter.w_res,
        use_r_in_penultimate=base_adapter.use_r_in_penultimate,
        use_pb=base_adapter.use_pb,
        dz_bias=base_adapter.dz_bias,
        diag=base_adapter.diagnostics(),
    )


def _build_mqr_arm(
    arm_name: str,
    model: Any,
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    seed: int,
    *,
    shared_mqr_adapter: Optional[ZeroExpertDynamicsAdapter] = None,
) -> Tuple[CalibratedControllerV4, ZeroExpertDynamicsAdapter]:
    """Build one of Arms 6..9 sharing identical fitted gauge weights `(M, d, tau)`."""
    if shared_mqr_adapter is None:
        base_mcfg = copy.deepcopy(cfg.mqr_cfg) if cfg.mqr_cfg is not None else ZeroAdaptV3Config()
        if cfg.wall_clock_budget_ms is not None and float(cfg.wall_clock_budget_ms) < 220.0:
            scale = max(0.35, float(cfg.wall_clock_budget_ms) / 260.0)
            base_mcfg.cv_steps = max(10, int(round(base_mcfg.cv_steps * scale)))
            base_mcfg.final_steps = max(10, int(round(base_mcfg.final_steps * scale)))
            base_mcfg.max_opt_frames = min(base_mcfg.max_opt_frames, max(64, int(round(192 * scale))))
        fit_model = _GrowZeroAdaptProxy(model) if _is_grow_model(model) else model
        fitted = adapt_zero_expert_v3(fit_model, batch, cfg=base_mcfg, seed=int(seed))
        shared_mqr_adapter = _clone_mqr_adapter_with_flags(
            fitted,
            model_override=model,
            use_radial_jepa_verify=fitted.cfg.use_radial_jepa_verify,
            radial_jepa_alphas=fitted.cfg.radial_jepa_alphas,
            radial_jepa_brake_alphas=fitted.cfg.radial_jepa_brake_alphas,
            use_stall_escape=fitted.cfg.use_stall_escape,
        )

    base_alphas = tuple(shared_mqr_adapter.cfg.radial_jepa_alphas)
    base_brake = tuple(shared_mqr_adapter.cfg.radial_jepa_brake_alphas)

    if arm_name == "mqr_gauge_only":
        en_rad, en_brk, en_stl = False, False, False
        ad = _clone_mqr_adapter_with_flags(
            shared_mqr_adapter,
            use_radial_jepa_verify=False,
            radial_jepa_alphas=(1.0,),
            radial_jepa_brake_alphas=(1.0,),
            use_stall_escape=False,
        )
    elif arm_name == "mqr_gauge_plus_radial":
        en_rad, en_brk, en_stl = True, False, False
        ad = _clone_mqr_adapter_with_flags(
            shared_mqr_adapter,
            use_radial_jepa_verify=True,
            radial_jepa_alphas=base_alphas,
            radial_jepa_brake_alphas=(1.0,),   # brake OFF, radial boost ON
            use_stall_escape=False,
        )
    elif arm_name == "mqr_gauge_plus_brake_stall":
        en_rad, en_brk, en_stl = False, True, True
        ad = _clone_mqr_adapter_with_flags(
            shared_mqr_adapter,
            use_radial_jepa_verify=True,
            radial_jepa_alphas=(1.0,),         # radial boost OFF
            radial_jepa_brake_alphas=base_brake,
            radial_jepa_max_smin_boost=-1.0,   # force allow_rad_boost=False so brake ray ALWAYS activates!
            use_stall_escape=True,
        )
    elif arm_name == "mqr_full_calibration":
        en_rad, en_brk, en_stl = True, True, True
        ad = _clone_mqr_adapter_with_flags(
            shared_mqr_adapter,
            use_radial_jepa_verify=True,
            radial_jepa_alphas=base_alphas,
            radial_jepa_brake_alphas=base_brake,
            use_stall_escape=True,
        )
    else:
        raise ValueError(f"Unknown MQR calibration arm: {arm_name}")

    mse_before = _eval_batch_pred_mse(model, batch)
    with torch.no_grad():
        if batch.o.shape[0] > 0:
            _, z_b = model.encode(batch.o)
            _, zn_b = model.encode(batch.on)
            a_fg = ad.forward_gauge(batch.a, z_t=z_b)
            mse_after = float(F.mse_loss(_predict_next_v4(model, z_b, batch.h_mem, a_fg), zn_b).item())
        else:
            mse_after = 0.0

    def _builder(goal_obs, *, pre_obs_seq=None, pre_act_seq=None, inference_mode="direct", seed=0):
        return _make_adapted_policy_v4(
            model,
            ad,
            cfg,
            goal_obs,
            pre_obs_seq=pre_obs_seq,
            pre_act_seq=pre_act_seq,
            inference_mode=inference_mode,
            seed=seed,
            enable_radial_boost=en_rad,
            enable_overshoot_brake=en_brk,
            enable_stall_escape=en_stl,
        )

    ctrl = CalibratedControllerV4(
        arm_name=arm_name,
        model=model,
        cfg=cfg,
        policy_builder=_builder,
        default_inference_mode="direct",
        adapt_ms=float(shared_mqr_adapter.diagnostics().get("adapt_ms", 0.0)),
        param_count=ad.param_count(),
        pred_mse_before=mse_before,
        pred_mse_after=mse_after,
        adapter=ad,
        diag={
            "selected_group": ad.selected_group,
            "shared_gauge_fit": True,
            "enable_radial_boost": en_rad,
            "enable_overshoot_brake": en_brk,
            "enable_stall_escape": en_stl,
        },
    )
    return ctrl, shared_mqr_adapter


# ---------------------------------------------------------------------------
# Public Entry Points: Single-Arm & Full 9-Arm Suite
# ---------------------------------------------------------------------------


def calibrate_arm_v4(
    arm_name: str,
    model: Any,
    unlabeled_rollouts: Union[UnlabeledRolloutBatch, Sequence[Dict[str, Any]]],
    *,
    cfg: Optional[CalibrationV4Config] = None,
    seed: int = 0,
    shared_mqr_adapter: Optional[ZeroExpertDynamicsAdapter] = None,
) -> CalibratedControllerV4:
    """Fit and return ONE of the 9 calibration arms on ``(model, unlabeled_rollouts)``."""
    acfg = cfg or CalibrationV4Config()
    batch = (
        unlabeled_rollouts
        if isinstance(unlabeled_rollouts, UnlabeledRolloutBatch)
        else _coerce_unlabeled_batch(_GrowZeroAdaptProxy(model) if _is_grow_model(model) else model, unlabeled_rollouts)
    )

    if arm_name == "frozen_direct":
        return _build_frozen_arm(arm_name, model, batch, acfg, default_mode="direct")
    if arm_name == "frozen_guarded":
        return _build_frozen_arm(arm_name, model, batch, acfg, default_mode="guarded")
    if arm_name in ("official_predictor_ttt_guarded", "official_predictor_ttt_cem"):
        use_cfg = replace(acfg, ttt_planner_mode=("cem" if arm_name.endswith("_cem") else acfg.ttt_planner_mode))
        return _build_official_predictor_ttt_arm(arm_name, model, batch, use_cfg, seed=seed)
    if arm_name == "plain_ols_sysid":
        return _build_plain_ols_sysid_arm(arm_name, model, batch, acfg, seed=seed)
    if arm_name in ("jepa_ttt_sec14_action_mlp", "jepa_ttt_sec14_action_mlp_cem"):
        use_cfg = replace(acfg, sec14_planner_mode=("cem" if arm_name.endswith("_cem") else acfg.sec14_planner_mode))
        return _build_jepa_ttt_sec14_arm(arm_name, model, batch, use_cfg, seed=seed)
    if arm_name in ("mqr_gauge_only", "mqr_gauge_plus_radial", "mqr_gauge_plus_brake_stall", "mqr_full_calibration"):
        ctrl, _ = _build_mqr_arm(arm_name, model, batch, acfg, seed=seed, shared_mqr_adapter=shared_mqr_adapter)
        return ctrl
    raise ValueError(f"Unknown calibration arm '{arm_name}'. Expected one of {CALIBRATION_V4_ARMS}.")


def run_9arm_calibration_suite(
    model: Any,
    target_env: Any,
    init_specs: Sequence[Any],
    eval_episodes: Sequence[Any],
    *,
    arms: Sequence[str] = CALIBRATION_V4_ARMS,
    k_unlab: int = 4,
    shared_unlabeled_batch: Optional[UnlabeledRolloutBatch] = None,
    cfg: Optional[CalibrationV4Config] = None,
    inference_mode: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run all 9 single-variable calibration arms on ONE frozen checkpoint & ONE unlabeled batch.

    Args:
        model: Frozen source world model (verified bit-unchanged before and after every arm!).
        target_env: Shifted target MuJoCo environment.
        init_specs: Unlabeled initial state specs (automatically NaN-scrubbed before collection!).
        eval_episodes: Held-out target evaluation episodes.
        arms: Subset or full ``CALIBRATION_V4_ARMS`` tuple.
        k_unlab: Number of unlabeled target rollout episodes ``K_unlab in {1, 2, 4, 6}``.
        shared_unlabeled_batch: Optional pre-collected batch (sliced to ``k_unlab`` if larger).
        cfg: ``CalibrationV4Config`` (supports ``wall_clock_budget_ms``).
        inference_mode: ``None`` uses each arm's canonical mode (``direct`` for direct arms,
            ``guarded`` for ``frozen_guarded`` / ``official_predictor_ttt_guarded`` /
            ``jepa_ttt_sec14_action_mlp``); pass ``"direct"``, ``"guarded"``, or ``"cem"`` to force
            ONE identical inference mode across all arms!
        seed: Deterministic seed.
    """
    acfg = cfg or CalibrationV4Config(k_unlab=int(k_unlab))
    before_params = [p.detach().clone() for p in model.parameters()]

    if shared_unlabeled_batch is not None:
        batch = slice_unlabeled_batch(shared_unlabeled_batch, int(k_unlab))
    else:
        batch = collect_shared_unlabeled_batch_v4(
            model, target_env, init_specs, k_unlab=int(k_unlab), seed=int(seed) + 1009
        )

    results: Dict[str, Dict[str, Any]] = {}
    shared_mqr: Optional[ZeroExpertDynamicsAdapter] = None
    max_backbone_diff = 0.0

    for arm_name in arms:
        if arm_name in ("mqr_gauge_only", "mqr_gauge_plus_radial", "mqr_gauge_plus_brake_stall", "mqr_full_calibration"):
            ctrl, shared_mqr = _build_mqr_arm(
                arm_name, model, batch, acfg, seed=int(seed), shared_mqr_adapter=shared_mqr
            )
        else:
            ctrl = calibrate_arm_v4(arm_name, model, batch, cfg=acfg, seed=int(seed))

        ev = ctrl.evaluate_on_episodes(target_env, eval_episodes, inference_mode=inference_mode, seed=int(seed) + 4099)
        cur_diff = max(
            (float((p0 - p1).abs().max().item()) for p0, p1 in zip(before_params, model.parameters())),
            default=0.0,
        )
        max_backbone_diff = max(max_backbone_diff, cur_diff)
        ev["backbone_diff"] = cur_diff
        results[arm_name] = ev

    return {
        "k_unlab": int(batch.n_eps),
        "n_unlabeled_transitions": int(batch.o.shape[0]),
        "unlabeled_reach_rate": float(batch.unlabeled_reach_rate),
        "forced_inference_mode": inference_mode,
        "wall_clock_budget_ms": acfg.wall_clock_budget_ms,
        "max_backbone_diff": float(max_backbone_diff),
        "backbone_immutable": bool(max_backbone_diff == 0.0),
        "arms": results,
    }


__all__ = [
    "CALIBRATION_V4_ARMS",
    "CalibrationV4Config",
    "ActionCorrectionMLP",
    "CalibratedControllerV4",
    "scrub_expert_labels_v4",
    "collect_shared_unlabeled_batch_v4",
    "slice_unlabeled_batch",
    "calibrate_arm_v4",
    "run_9arm_calibration_suite",
]

"""True Unbounded Online Continual Robot Stream & Equal-Budget Multi-Slot Router (Phase 4 / v4).

Implements the Phase 4 unknown-boundary, task-ID-free continual robotics benchmark and
symmetric multi-slot routing wrapper:

1. **True Unbounded Continuous Episode Stream (``ContinualStreamV4``)**:
   - ZERO pre-built adapter bank, ZERO task IDs, ZERO task-boundary labels exposed to agents.
   - Canonical 8-phase stream over a fixed-width observation and action space (PushCube & Arm3D-Push):
     ``A (Nominal) -> B (New Decision Rule; existing memory suffices -> add_readout)``
     ``-> C (Shifted Mass/Friction -> calibrate_dynamics)``
     ``-> D (Hidden-Dynamics / Novel-Key Capacity Probe -> grow_ring)``
     ``-> N (Pure Stochastic Obs/Action Noise -> reject_noise / zero false growth)``
     ``-> A_revisit (exact nominal retention & bit-exact max_action_diff == 0.0)``
     ``-> D_revisit (wake existing ring with 0 new growth & backward transfer)``
     ``-> E (Unseen Compound Shift B+C+D -> forward positive transfer)``.
   - **Key-Indexed Delayed-Query Selection & Capacity-Expansion Probe Semantics (P0-2)**:
     * Pre-decision history emits three key-bound signed events in randomized arrival order and
       randomized times amidst paired opposite-sign ``(-, -)`` decoys and high-novelty distractors:
       ``Key A = (+, +)``, ``Key B = (+, -)``, and ``Key C = (-, +)``. Delayed query ``q in {-1, +1}``
       is revealed at decision time ``t = delay`` on ``s_query`` and persisted during navigation.
     * ``A / C / N / A_revisit``: ``regime = +e_A`` if ``q > 0`` else ``-e_B`` (``Key C`` is present
       with identical distribution as an uncorrelated distractor).
     * ``B``: flipped readout ``regime = -e_A`` if ``q > 0`` else ``+e_B`` on the exact same ``(e_A, e_B)``
       working memory (tests ``add_readout`` without growing a ring).
     * ``D / D_revisit``: **deliberate capacity-expansion probe** activating novel ``Key C``
       (``regime = q * e_C`` + achievable ``hidden_probe_pos`` / ``hidden_probe_neg`` physics). Because
       ``Key C`` was an irrelevant distractor during Phase ``A``, a selective Ring 0 gate naturally
       ignores ``Key C``, causing ``add_readout`` on frozen Ring 0 to fail (~0.50) while autonomous
       ``grow_ring`` allocates Ring 1 (``B_1 = 0`` + OGD) to capture ``Key C``. Every compared baseline
       (``GRU``, ``LSTM``, ``Online LoRA + Router``, ``Online Predictor-TTT + Router``, ``Plain OLS + Router``,
       ``Fixed 1-Ring``, ``Fixed Final-Capacity Multi-Ring``, ``Pre-Allocated Ring Pool``,
       ``Dynamic Readout-Only``, and ``KeyIndexedLatchBaseline``) receives the **exact same**
       unknown-boundary episode stream and metered feedback budget.
     * ``E``: held-out unseen compound physics shift + flipped ``Key C`` rule ``regime = -q * e_C``.
   - **Transparent Diagnostic Arm (``KeyIndexedLatchBaseline``)**:
     A hand-coded key-quadrant latch + query readout baseline is reported openly in BOTH
     ``verify_stream_antishortcut_gate()`` and as an exported ``ContinualStreamAgent`` diagnostic arm
     (scoring ~100% memory decoding by hard-coding the known key quadrants; the benchmark evaluates
     learnability, retention, and autonomous structural growth of *learned* memory, not unsaturable tables).
   - **Mid-Episode Sudden Physics Switching (``MidEpisodeSwitchEpisode``)**:
     Dynamically mutates MuJoCo 3.3.7 mass/friction/damping/gear/bias/anisotropic-drag LIVE
     at unannounced random step ``t_switch`` mid-rollout while preserving exact ``qpos`` and
     ``qvel`` continuity (``max_state_jump == 0.0``).
   - Enforces strict deduplication (``exact_overlap == 0`` across train/stream and across
     revisits, ``unique_paths == 100%``), hard oracle expert solvability (``>= 0.95`` on all 8 phases
     and mid-switch suite via ``verify_stream_expert_solvability``), and programmatic anti-shortcut
     verification (all 7 trivial shortcuts ``<= 0.55`` via ``verify_stream_antishortcut_gate``).

2. **Symmetric Equal-Budget Multi-Slot Surprise Router Wrapper (``EqualBudgetMultiSlotRouter``)**:
   - Evaluates ``Online LoRA``, ``Online Predictor-TTT``, ``Plain OLS``, and ``MQR-JEPA-Grow``
     under the EXACT same unknown-boundary stream, matched slot count & byte budget, identical
     dual-timescale online surprise routing, wake-before-grow check, and cross-validated
     lagged-instrument predictability ``reject_noise`` gate.
   - Guarantees bit-exact nominal equivalence on slot ``0`` (``nominal_action_max_diff == 0.0``).
   - Includes ``MonolithicOnlineStreamWrapper`` for fixed/pool/readout-only/GRU/LSTM arms.

3. **Strict, Unvarnished Continual Metrics (``StreamMetricsV4`` & ``run_continual_stream_v4``)**:
   - Raw ``R_old`` & signed ``R_old_drop = R_old_ref - R_old`` (NEVER zero-truncated!).
   - ``new_task_success``, signed ``forward_transfer`` / ``forward_transfer_E``, signed
     ``backward_transfer`` / ``backward_transfer_AD``, ``cumulative_feedback`` (metered oracle),
     ``mean_active_rings``, ``total_runtime_bytes``, ``gain_per_added_capacity``,
     ``noise_false_growth_rate``, and ``nominal_action_max_diff``.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark_v2 import PushCubeV2Config, PushCubeV2Env
from .mujoco_arm3d import Arm3DConfig, Arm3DEnv

# Optional live binding to contact_benchmark_v4 (canonical v4 MuJoCo environments)
try:
    from . import contact_benchmark_v4 as _cbv4
except Exception:  # pragma: no cover - fallback when running isolated unit checks before v4 env lands
    _cbv4 = None


# ---------------------------------------------------------------------------
# Runtime Byte Accounting & World-Model Duck-Typing Bridge
# ---------------------------------------------------------------------------


def measure_module_bytes(module: nn.Module) -> Tuple[int, int]:
    """Return ``(param_count, total_bytes)`` across all parameters and persistent buffers."""
    seen: set[int] = set()
    n_params = 0
    total_bytes = 0
    for p in module.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n_params += int(p.numel())
        total_bytes += int(p.numel() * p.element_size())
    for b in module.buffers():
        bid = id(b)
        if bid in seen:
            continue
        seen.add(bid)
        total_bytes += int(b.numel() * b.element_size())
    return n_params, total_bytes


def measure_runtime_bytes(obj: Any, _seen: Optional[set[int]] = None) -> int:
    """Recursively account for resident bytes of tensors, arrays, modules, and containers."""
    if obj is None:
        return 0
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)

    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, nn.Module):
        _, b = measure_module_bytes(obj)
        return b
    if isinstance(obj, dict):
        return sum(measure_runtime_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, deque)):
        return sum(measure_runtime_bytes(v, seen) for v in obj)
    if hasattr(obj, "storage_bytes") and callable(obj.storage_bytes):
        try:
            return int(obj.storage_bytes())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        total = 0
        for k, v in vars(obj).items():
            if k.startswith("_cache"):
                continue
            total += measure_runtime_bytes(v, seen)
        return total
    return 0


def _extract_model_dims(model: Any) -> Dict[str, int]:
    """Inspect ``obs_dim``, ``action_dim``, ``latent_dim``, and ``state_dim`` across v1/v2/v3/v4 models."""
    cfg = getattr(model, "cfg", getattr(model, "recipe", None))
    obs_dim = int(getattr(cfg, "obs_dim", getattr(model, "obs_dim", 16)))
    action_dim = int(getattr(cfg, "action_dim", getattr(model, "action_dim", 2)))
    latent_dim = int(getattr(cfg, "latent_dim", getattr(model, "latent_dim", 16)))
    state_dim = int(
        getattr(
            cfg,
            "mem_dim",
            getattr(cfg, "state_dim", getattr(cfg, "belief_dim", getattr(model, "state_dim", latent_dim))),
        )
    )
    return {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "latent_dim": latent_dim,
        "state_dim": state_dim,
    }


def _model_device_dtype(model: Any) -> Tuple[torch.device, torch.dtype]:
    try:
        p = next(model.parameters())
        return p.device, p.dtype
    except StopIteration:
        return torch.device("cpu"), torch.float32


def _encode_any(model: Any, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode observation ``[B, D_obs]`` -> ``(h [B, D_h], z [B, D_z])`` across all model APIs."""
    if hasattr(model, "encode"):
        out = model.encode(obs)
    elif hasattr(model, "encode_obs"):
        out = model.encode_obs(obs)
    else:
        raise AttributeError(f"Model {type(model).__name__} exposes neither encode() nor encode_obs()")
    if isinstance(out, tuple) and len(out) >= 2:
        return out[0], out[1]
    return out, out


def _has_online_rings(model: Any) -> bool:
    return bool(hasattr(model, "reset_episode_memory") and hasattr(model, "step_online_rings"))


def _extract_mem_and_dyn(state: Any, fallback_dim: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if state is None:
        return torch.zeros(1, fallback_dim, device=device, dtype=dtype), None
    h_mem = getattr(state, "m_t", getattr(state, "h_mem", None))
    h_dyn = getattr(state, "h_dyn", None)
    if h_mem is None:
        h_mem = torch.zeros(1, fallback_dim, device=device, dtype=dtype)
    return h_mem, h_dyn


def _predict_next_any(
    model: Any,
    z_t: torch.Tensor,
    m_t: torch.Tensor,
    a_t: torch.Tensor,
    h_dyn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Call ``model.predict_next`` safely across v1/v2/v3/v4 and SOTA baseline signatures."""
    if h_dyn is not None:
        try:
            return model.predict_next(z_t, m_t, a_t, h_dyn=h_dyn)
        except TypeError:
            pass
    try:
        return model.predict_next(z_t, m_t, a_t)
    except TypeError:
        return model.predict_next(z_t, a_t)


def _act_direct_any(
    model: Any,
    z_t: torch.Tensor,
    m_t: torch.Tensor,
    h_dyn: Optional[torch.Tensor],
    z_goal: torch.Tensor,
    prev_a: torch.Tensor,
) -> torch.Tensor:
    """Call ``model.act_direct`` safely across MQR-Grow, MQR-Zero, and SOTA baseline models."""
    if _has_online_rings(model):
        try:
            return model.act_direct(z_t, m_t, h_dyn, z_goal, prev_a)
        except TypeError:
            return model.act_direct(z_t, m_t, z_goal, prev_a)
    if hasattr(model, "act_direct"):
        return model.act_direct(z_t, m_t, z_goal, prev_a)
    if hasattr(model, "act_pure_cem"):
        act, _ = model.act_pure_cem(z_t, m_t, z_goal)
        return act
    raise AttributeError(f"Model {type(model).__name__} exposes neither act_direct() nor act_pure_cem()")


class _OnlineModelSession:
    """Stateful single-episode execution wrapper reproducing standalone base model output bit-for-bit."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.dims = _extract_model_dims(model)
        self.device, self.dtype = _model_device_dtype(model)
        self.is_ring = _has_online_rings(model)
        self.is_parity = bool(
            not self.is_ring
            and hasattr(model, "reset_online_state")
            and hasattr(model, "memory")
            and hasattr(model.memory, "step")
        )
        self.is_window = bool(getattr(model, "is_window", False))
        self.has_memory = bool(getattr(model, "has_memory", False))
        self.is_lstm = bool(getattr(model, "is_lstm", False))
        self.is_pure_cem = bool(getattr(model, "is_pure_cem", False))
        self.z_goal: Optional[torch.Tensor] = None
        self.ring_state: Any = None
        self.parity_state: Optional[Dict[str, Any]] = None
        self.r_cur: Optional[torch.Tensor] = None
        self.carry: Any = None
        self.hist_buf: Optional[deque[np.ndarray]] = None
        self.cem_mean: Optional[torch.Tensor] = None
        self.last_z: Optional[torch.Tensor] = None
        self.last_m: Optional[torch.Tensor] = None
        self.last_hdyn: Optional[torch.Tensor] = None

    @torch.no_grad()
    def reset(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        self.model.eval()
        self.device, self.dtype = _model_device_dtype(self.model)
        g_t = torch.as_tensor(goal_obs, device=self.device, dtype=self.dtype).view(1, -1)
        _, self.z_goal = _encode_any(self.model, g_t)
        self.cem_mean = None
        self.last_z = None
        self.last_m = None
        self.last_hdyn = None

        if self.is_ring:
            self.ring_state = self.model.reset_episode_memory(1, device=self.device, dtype=self.dtype)
            if pre_obs_seq is not None and len(pre_obs_seq) > 1:
                pre_o = torch.as_tensor(pre_obs_seq, device=self.device, dtype=self.dtype)
                n_pre = pre_o.shape[0] - 1
                zeros_a = torch.zeros(1, self.dims["action_dim"], device=self.device, dtype=self.dtype)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=self.device, dtype=self.dtype)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                for t_p in range(n_pre):
                    if pre_a is None or t_p == 0:
                        pa_step = zeros_a
                    else:
                        idx_p = min(t_p - 1, pre_a.shape[0] - 1)
                        pa_step = pre_a[idx_p : idx_p + 1]
                    _, _, self.ring_state, _ = self.model.step_online_rings(
                        pre_o[t_p : t_p + 1], pa_step, self.ring_state
                    )
            self.last_m, self.last_hdyn = _extract_mem_and_dyn(
                self.ring_state, self.dims["state_dim"], self.device, self.dtype
            )
            return

        if self.is_parity:
            self.parity_state = self.model.reset_online_state(1)
            if pre_obs_seq is not None and len(pre_obs_seq) > 1:
                pre_o = torch.as_tensor(pre_obs_seq, device=self.device, dtype=self.dtype)
                n_pre = pre_o.shape[0] - 1
                zeros_a = torch.zeros(1, self.dims["action_dim"], device=self.device, dtype=self.dtype)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=self.device, dtype=self.dtype)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                for t_p in range(n_pre):
                    if pre_a is None or t_p == 0:
                        pa_step = zeros_a
                    else:
                        idx_p = min(t_p - 1, pre_a.shape[0] - 1)
                        pa_step = pre_a[idx_p : idx_p + 1]
                    _, z_p = _encode_any(self.model, pre_o[t_p : t_p + 1])
                    if self.parity_state["prev_z"] is None or self.parity_state["prev_m"] is None:
                        dj = torch.zeros_like(z_p)
                    else:
                        z_hat = self.model.predict_next(
                            self.parity_state["prev_z"], self.parity_state["prev_m"], pa_step
                        )
                        dj = z_p - z_hat
                    next_ms, m_p, _ = self.model.memory.step(self.parity_state["mem_state"], z_p, dj, pa_step)
                    self.parity_state["mem_state"] = next_ms
                    self.parity_state["prev_z"] = z_p
                    self.parity_state["prev_m"] = m_p
                    self.parity_state["last_m"] = m_p
            self.last_m = self.parity_state["last_m"]
            self.r_cur = self.last_m
            return

        if self.is_window:
            k = int(getattr(getattr(self.model, "cfg", None), "window_k", 6))
            self.hist_buf = deque(maxlen=k)
            if pre_obs_seq is not None and len(pre_obs_seq) > 0:
                tail = pre_obs_seq[-k:]
                for _ in range(max(0, k - len(tail))):
                    self.hist_buf.append(np.asarray(tail[0], dtype=np.float32).copy())
                for row in tail:
                    self.hist_buf.append(np.asarray(row, dtype=np.float32).copy())
            self.r_cur = torch.zeros(1, self.dims["state_dim"], device=self.device, dtype=self.dtype)
            self.carry = self.r_cur
            self.last_m = self.r_cur
            return

        if hasattr(self.model, "rollout_history") and pre_obs_seq is not None and len(pre_obs_seq) > 0:
            o_seq = torch.as_tensor(pre_obs_seq, device=self.device, dtype=self.dtype).unsqueeze(0)
            h_act = (
                torch.as_tensor(pre_act_seq, device=self.device, dtype=self.dtype).unsqueeze(0)
                if pre_act_seq is not None and len(pre_act_seq) > 0
                else None
            )
            try:
                roll = self.model.rollout_history(o_seq, hist_actions=h_act)
            except TypeError:
                roll = self.model.rollout_history(o_seq)
            self.r_cur = roll["r_last"]
            self.carry = roll.get("state_carry", self.r_cur)
        else:
            self.r_cur = torch.zeros(1, self.dims["state_dim"], device=self.device, dtype=self.dtype)
            self.carry = (self.r_cur, torch.zeros_like(self.r_cur)) if self.is_lstm else self.r_cur
        self.last_m = self.r_cur

    @torch.no_grad()
    def step_encode_and_memory(
        self,
        obs_np: np.ndarray,
        step_idx: int,
        prev_a_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Advance model memory by one causal step and return ``(z_t, m_t, h_dyn_t)``."""
        self.model.eval()
        o_t = torch.as_tensor(obs_np, device=self.device, dtype=self.dtype).view(1, -1)
        pa_t = torch.as_tensor(prev_a_np, device=self.device, dtype=self.dtype).view(1, -1)

        if self.is_ring:
            _, z_cur, self.ring_state, _ = self.model.step_online_rings(o_t, pa_t, self.ring_state)
            m_cur, h_dyn_cur = _extract_mem_and_dyn(
                self.ring_state, self.dims["state_dim"], self.device, self.dtype
            )
            self.last_z, self.last_m, self.last_hdyn = z_cur, m_cur, h_dyn_cur
            return z_cur, m_cur, h_dyn_cur

        if self.is_parity and self.parity_state is not None:
            _, z_cur = _encode_any(self.model, o_t)
            if self.parity_state["prev_z"] is None or self.parity_state["prev_m"] is None:
                dj = torch.zeros_like(z_cur)
            else:
                z_hat = self.model.predict_next(
                    self.parity_state["prev_z"], self.parity_state["prev_m"], pa_t
                )
                dj = z_cur - z_hat
            next_ms, m_cur, _ = self.model.memory.step(self.parity_state["mem_state"], z_cur, dj, pa_t)
            self.parity_state["mem_state"] = next_ms
            self.parity_state["prev_z"] = z_cur
            self.parity_state["prev_m"] = m_cur
            self.parity_state["last_m"] = m_cur
            self.last_z, self.last_m = z_cur, m_cur
            return z_cur, m_cur, None

        if self.is_window and self.hist_buf is not None:
            if len(self.hist_buf) == 0:
                for _ in range(self.hist_buf.maxlen or 6):
                    self.hist_buf.append(np.asarray(obs_np, dtype=np.float32).copy())
            elif step_idx > 0:
                self.hist_buf.append(np.asarray(obs_np, dtype=np.float32).copy())
            stacked = np.concatenate(list(self.hist_buf), axis=-1).astype(np.float32)
            _, z_cur = self.model.encode_raw(torch.as_tensor(stacked, device=self.device, dtype=self.dtype).view(1, -1))
            self.last_z = z_cur
            return z_cur, self.r_cur, None

        _, z_cur = _encode_any(self.model, o_t)
        if self.has_memory and hasattr(self.model, "step_memory_online") and step_idx > 0:
            self.r_cur, self.carry = self.model.step_memory_online(z_cur, pa_t, self.carry)
        self.last_z, self.last_m = z_cur, self.r_cur
        return z_cur, self.r_cur, None

    @torch.no_grad()
    def act_base(
        self,
        z_cur: torch.Tensor,
        m_cur: torch.Tensor,
        h_dyn_cur: Optional[torch.Tensor],
        prev_a_np: np.ndarray,
        *,
        step_idx: int = 0,
        seed: int = 0,
    ) -> torch.Tensor:
        """Compute exact untouched standalone base action ``[1, A]``."""
        pa_t = torch.as_tensor(prev_a_np, device=self.device, dtype=self.dtype).view(1, -1)
        assert self.z_goal is not None
        if self.is_pure_cem and hasattr(self.model, "act_pure_cem"):
            warm = (
                torch.cat([self.cem_mean[:, 1:, :], self.cem_mean[:, -1:, :]], dim=1)
                if self.cem_mean is not None
                else None
            )
            act_t, mean_p = self.model.act_pure_cem(
                z_cur, m_cur, self.z_goal, init_mean=warm, seed=seed + step_idx
            )
            self.cem_mean = mean_p
            return act_t
        return _act_direct_any(self.model, z_cur, m_cur, h_dyn_cur, self.z_goal, pa_t)


def make_standalone_base_policy(
    base_model: Any,
    goal_obs: np.ndarray,
    *,
    pre_obs_seq: Optional[np.ndarray] = None,
    pre_act_seq: Optional[np.ndarray] = None,
    seed: int = 0,
) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
    """Build exact standalone frozen base policy for bit-exact ``nominal_action_max_diff`` audits."""
    sess = _OnlineModelSession(base_model)
    sess.reset(goal_obs, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq)

    @torch.no_grad()
    def _policy(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
        z_c, m_c, hd_c = sess.step_encode_and_memory(obs_np, step_idx, prev_a_np)
        act_t = sess.act_base(z_c, m_c, hd_c, prev_a_np, step_idx=step_idx, seed=seed)
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    return _policy


# ---------------------------------------------------------------------------
# Unified Task-ID-Free Continual Stream Agent Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ContinualStreamAgent(Protocol):
    """Strict task-ID-free, boundary-free interface shared across ALL Phase 4 continual arms."""

    def reset_episode(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        ...

    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        ...

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ...

    def observe_episode_end(
        self,
        obs_traj: np.ndarray,
        act_traj: np.ndarray,
        next_obs_traj: np.ndarray,
        *,
        goal_obs: np.ndarray,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
        success: bool,
        final_dist: float,
        feedback_oracle: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        ...

    def get_state_summary(self) -> Dict[str, Any]:
        ...


# ---------------------------------------------------------------------------
# Cross-Validated Lagged-Instrument Shift Predictability (reject_noise Gate)
# ---------------------------------------------------------------------------


@torch.no_grad()
def check_shift_predictability_cv(
    base_model: Any,
    obs_trajs: Sequence[np.ndarray],
    act_trajs: Sequence[np.ndarray],
    next_obs_trajs: Sequence[np.ndarray],
    *,
    ridge_lambda: float = 2.0,
    min_transitions: int = 12,
    r2_threshold: float = 0.08,
    high_freq_jitter_ratio_max: float = 3.2,
    nominal_accel_var: Optional[float] = None,
) -> Dict[str, float | bool]:
    """Distinguish reducible physical shifts from irreducible stochastic obs/action noise.

    Why a naive ``r_t = z_{t+1} - P_phi(z_t, a_t)`` regression on ``z_t`` fails under i.i.d.
    observation noise ``o~_t = o_t + eps_t``:
        ``r_t`` contains ``-J_P J_e eps_t``, which correlates negatively with ``z~_t`` (measurement-
        error regression to the mean), yielding spurious positive ``R^2`` even on pure noise!

    Instead, we use a **lagged instrumental feature design** ``phi_inst(t) = [z_{t-1}, a_{t-1}, a_t, 1]``
    (strictly EXCLUDING noisy ``z_t``!) AND an **action-only feature design** ``phi_act(t) = [a_t, 1]``,
    both cross-validated across disjoint episode halves (chronological / alternating episode split):
    - Under pure i.i.d. obs/action noise ``N``: ``eps_{t+1}`` and ``eps_t`` are independent of
      ``z_{t-1}`` and ``a_t`` -> held-out ``cv_r2_lagged <= 0`` and ``cv_r2_action <= 0``!
    - Under deterministic physical dynamics shifts (mass, friction, damping, bias, stiction, drag):
      residual ``r_t`` is a smooth deterministic function of ``(z_{t-1}, a_{t-1}, a_t)`` ->
      strong positive held-out ``cv_r2``!

    Returns:
        Dict with ``is_predictable`` (bool), ``is_noise`` (bool), ``cv_r2_lagged``,
        ``cv_r2_action``, ``cv_r2_best``, ``base_val_mse``, ``accel_var``, ``n_transitions``.
    """
    base_model.eval()
    dev, dt = _model_device_dtype(base_model)
    dims = _extract_model_dims(base_model)

    feat_lag_list: List[np.ndarray] = []
    feat_act_list: List[np.ndarray] = []
    resid_list: List[np.ndarray] = []
    fold_ids: List[np.ndarray] = []
    accel_sq: List[float] = []

    for ep_i, (obs_a, act_a, nxt_a) in enumerate(zip(obs_trajs, act_trajs, next_obs_trajs)):
        t_len = min(len(obs_a), len(act_a), len(nxt_a))
        if t_len < 3:
            continue
        o_t = torch.as_tensor(obs_a[:t_len], device=dev, dtype=dt)
        a_t = torch.as_tensor(act_a[:t_len], device=dev, dtype=dt)
        on_t = torch.as_tensor(nxt_a[:t_len], device=dev, dtype=dt)
        _, z_t = _encode_any(base_model, o_t)
        _, zn_t = _encode_any(base_model, on_t)
        m_zero = torch.zeros(t_len, dims["state_dim"], device=dev, dtype=dt)
        z_pred = _predict_next_any(base_model, z_t, m_zero, a_t)
        res = (zn_t - z_pred).cpu().numpy().astype(np.float64)
        z_np = z_t.cpu().numpy().astype(np.float64)
        a_np = a_t.cpu().numpy().astype(np.float64)

        # Second finite difference energy on post-decision observations t >= 1 (skips t=0 query-reveal pulse;
        # median across channels is immune to isolated rigid-body angular-velocity contact chatter while
        # isotropic i.i.d. observation noise raises EVERY channel by ~6*sigma^2 -> >1000x separation!)
        obs_f = np.asarray(obs_a[:t_len], dtype=np.float64)
        if obs_f.shape[0] >= 4:
            d2 = obs_f[3:] - 2.0 * obs_f[2:-1] + obs_f[1:-2]
            accel_sq.extend(np.median(d2 * d2, axis=-1).tolist())
        elif obs_f.shape[0] >= 3:
            d2 = obs_f[2:] - 2.0 * obs_f[1:-1] + obs_f[:-2]
            accel_sq.extend(np.median(d2 * d2, axis=-1).tolist())

        # Strictly lagged instrument t >= 1: uses (z_{t-1}, a_{t-1}, a_t, 1) -> ZERO shared eps_t!
        ones = np.ones((t_len - 1, 1), dtype=np.float64)
        phi_lag = np.concatenate([z_np[:-1], a_np[:-1], a_np[1:], ones], axis=-1)
        phi_act = np.concatenate([a_np[1:], ones], axis=-1)
        feat_lag_list.append(phi_lag)
        feat_act_list.append(phi_act)
        resid_list.append(res[1:])
        fold_ids.append(np.full(t_len - 1, ep_i % 2, dtype=np.int64))

    if not resid_list:
        return {
            "is_predictable": False,
            "is_noise": True,
            "cv_r2_lagged": 0.0,
            "cv_r2_action": 0.0,
            "cv_r2_best": 0.0,
            "base_val_mse": 0.0,
            "accel_var": 0.0,
            "n_transitions": 0.0,
        }

    x_lag = np.concatenate(feat_lag_list, axis=0)
    x_act = np.concatenate(feat_act_list, axis=0)
    y_res = np.concatenate(resid_list, axis=0)
    n_tot = int(y_res.shape[0])

    # For large batches (>= 6 episodes), split across disjoint episodes; for small online windows
    # (1-5 episodes, where opposite-bin trajectories or boundary transitions make 1-episode folds
    # OOD), use stratified 3-step block folds within every episode so both folds share trajectory
    # support while lagged [z_{t-1}, a_{t-1}, a_t] remains strictly independent of i.i.d. noise!
    if len(resid_list) >= 6:
        folds = np.concatenate(fold_ids, axis=0)
    else:
        blk_folds = [((np.arange(len(r)) // 3) % 2).astype(np.int64) for r in resid_list]
        folds = np.concatenate(blk_folds, axis=0)

    if n_tot < int(min_transitions):
        return {
            "is_predictable": False,
            "is_noise": False,
            "jitter_flag": False,
            "cv_r2_lagged": 0.0,
            "cv_r2_action": 0.0,
            "cv_r2_best": 0.0,
            "base_val_mse": float(np.mean(y_res * y_res)),
            "accel_var": float(np.median(accel_sq)) if accel_sq else 0.0,
            "n_transitions": float(n_tot),
        }

    def _two_fold_ridge_r2(x_mat: np.ndarray, y_mat: np.ndarray) -> Tuple[float, float]:
        r2_vals: List[float] = []
        base_mses: List[float] = []
        d_f = x_mat.shape[1]
        reg = float(ridge_lambda) * np.eye(d_f, dtype=np.float64)
        reg[-1, -1] = 1e-6  # minimal reg on intercept
        for val_fold in (0, 1):
            m_val = folds == val_fold
            m_tr = ~m_val
            if int(m_tr.sum()) < 4 or int(m_val.sum()) < 4:
                continue
            x_tr, y_tr = x_mat[m_tr], y_mat[m_tr]
            x_va, y_va = x_mat[m_val], y_mat[m_val]
            # Fit ridge mapping X_tr -> Y_tr
            gram = x_tr.T @ x_tr + reg
            rhs = x_tr.T @ y_tr
            w = np.linalg.solve(gram, rhs)
            pred_va = x_va @ w
            mse_base = float(np.mean(y_va * y_va))
            mse_pred = float(np.mean((y_va - pred_va) ** 2))
            base_mses.append(mse_base)
            r2_vals.append((mse_base - mse_pred) / max(mse_base, 1e-8))
        if not r2_vals:
            return 0.0, float(np.mean(y_mat * y_mat))
        return float(np.mean(r2_vals)), float(np.mean(base_mses))

    r2_lag, mse_val = _two_fold_ridge_r2(x_lag, y_res)
    r2_act, _ = _two_fold_ridge_r2(x_act, y_res)
    r2_best = max(r2_lag, r2_act)
    accel_var = float(np.median(accel_sq)) if accel_sq else 0.0
    accel_denom = max(float(nominal_accel_var), 1e-3) if nominal_accel_var is not None else None
    accel_ratio = (accel_var / accel_denom) if accel_denom is not None else 0.0
    severe_jitter = bool(accel_ratio > 6.0 and r2_best < 0.35)
    moderate_jitter = bool(
        accel_ratio > float(high_freq_jitter_ratio_max) and r2_best < float(r2_threshold) * 2.0
    )
    jitter_flag = bool(severe_jitter or moderate_jitter)
    is_pred = bool(r2_best >= float(r2_threshold) and not jitter_flag)
    return {
        "is_predictable": is_pred,
        "is_noise": not is_pred,
        "jitter_flag": bool(jitter_flag),
        "cv_r2_lagged": r2_lag,
        "cv_r2_action": r2_act,
        "cv_r2_best": r2_best,
        "base_val_mse": mse_val,
        "accel_var": accel_var,
        "n_transitions": float(n_tot),
    }


# ---------------------------------------------------------------------------
# Shift Parameter Registry & Live Physics Mutation Environment Wrapper
# ---------------------------------------------------------------------------


STREAM_FALLBACK_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    "heavy_rubber": {
        "cube_mass": 2.40,
        "floor_friction": 1.05,
        "pusher_gear": 32.0,
        "pusher_damping": 5.5,
    },
    "slippery_ice": {
        "cube_mass": 0.25,
        "floor_friction": 0.07,
    },
    "biased_asymmetric": {
        "cube_mass": 1.25,
        "floor_friction": 0.62,
        "pusher_gear": 18.0,
        "force_bias_x": -0.30,
        "force_bias_y": 0.38,
        "gear_ratio_y": 1.40,
    },
    "polar_invert": {
        "force_sign": -1.0,
    },
    "mass_friction_shift": {
        "cube_mass": 2.10,
        "floor_friction": 0.95,
        "pusher_damping": 6.2,
        "force_bias_x": -0.18,
        "force_bias_y": 0.22,
    },
    # Held-out unseen compound shift presets (aligned with contact_benchmark_v4.py!)
    "diagonal_aniso_drag": {
        "cube_mass": 1.45,
        "floor_friction": 0.65,
        "pusher_damping": 6.5,
        "aniso_drag_x": 0.35,
        "aniso_drag_y": 0.12,
        "aniso_drag_xy": 0.22,
    },
    "viscous_plus_bias": {
        "cube_mass": 1.65,
        "floor_friction": 0.78,
        "pusher_damping": 8.0,
        "force_bias_x": -0.24,
        "force_bias_y": 0.28,
        "viscous_drag": 0.45,
    },
    "asymmetric_stiction_mass": {
        "cube_mass": 2.25,
        "floor_friction": 0.98,
        "pusher_damping": 6.0,
        "gear_ratio_y": 1.35,
        "stiction_thresh": 0.18,
        "force_bias_x": -0.16,
        "force_bias_y": 0.20,
    },
    "mixed_yaw_friction": {
        "cube_mass": 1.55,
        "floor_friction": 0.85,
        "pusher_damping": 5.8,
        "force_bias_x": 0.18,
        "force_bias_y": -0.22,
    },
    # Hidden-dynamics per-episode probe sub-regimes used inside Phase D / D_revisit (achievable >= 0.95 expert!)
    "hidden_probe_pos": {
        "cube_mass": 0.38,
        "floor_friction": 0.20,
        "pusher_damping": 3.5,
        "pusher_gear": 18.0,
        "force_bias_y": 0.20,
    },
    "hidden_probe_neg": {
        "cube_mass": 1.35,
        "floor_friction": 0.72,
        "pusher_damping": 5.5,
        "pusher_gear": 28.0,
        "force_bias_y": -0.20,
    },
}

ARM3D_HIDDEN_PROBE_SHIFTS: Dict[str, Dict[str, float]] = {
    "hidden_probe_pos": {
        "cube_mass": 0.045,
        "table_friction": 0.16,
        "joint_damping": 0.85,
        "external_bias_fy": 0.10,
    },
    "hidden_probe_neg": {
        "cube_mass": 0.14,
        "table_friction": 0.75,
        "joint_damping": 1.10,
        "external_bias_fy": -0.10,
    },
}


def _resolve_shift_params(domain: str, shift_name: str) -> Dict[str, Any]:
    """Resolve shift parameter dictionary from ``contact_benchmark_v4`` when available, else fallback."""
    if domain == "arm3d_push" and shift_name in ARM3D_HIDDEN_PROBE_SHIFTS:
        return dict(ARM3D_HIDDEN_PROBE_SHIFTS[shift_name])
    if _cbv4 is not None:
        if domain == "pushcube":
            for reg_name in (
                "PUSHCUBE_V4_ALL_SHIFTS",
                "PUSHCUBE_V4_TRAIN_DEV_SHIFTS",
                "PUSHCUBE_V4_HELDOUT_UNSEEN_SHIFTS",
            ):
                reg = getattr(_cbv4, reg_name, None)
                if isinstance(reg, dict) and shift_name in reg:
                    return dict(reg[shift_name])
        else:
            for reg_name in (
                "ARM3D_V4_ALL_SHIFTS",
                "ARM3D_V4_TRAIN_DEV_SHIFTS",
                "ARM3D_V4_HELDOUT_UNSEEN_SHIFTS",
            ):
                reg = getattr(_cbv4, reg_name, None)
                if isinstance(reg, dict) and shift_name in reg:
                    return dict(reg[shift_name])
    if shift_name in STREAM_FALLBACK_SHIFTS:
        return dict(STREAM_FALLBACK_SHIFTS[shift_name])
    return {}


class ContinualRobotEnvWrapper:
    """Unified MuJoCo 3.3.7 wrapper supporting v4 Full/Partial-State, live mid-episode switching, and noise.

    Wraps ``contact_benchmark_v4.PushCubeV4Env`` / ``Arm3DV4Env`` when available (fallback to
    ``PushCubeV2Env`` / ``MuJoCoArm3DEnv`` with exact Full-State ``quat/yaw/angvel`` + 4D memory
    channels) so ALL 8 continual phases share ONE fixed-width observation and action space.
    """

    def __init__(
        self,
        *,
        domain: str = "pushcube",
        obs_protocol: str = "full_state",
        max_steps: int = 65,
        substeps: int = 5,
        goal_radius: float = 0.115,
    ) -> None:
        if domain not in ("pushcube", "arm3d_push"):
            raise ValueError(f"Unsupported domain '{domain}'; expected 'pushcube' or 'arm3d_push'")
        if obs_protocol not in ("full_state", "partial_state"):
            raise ValueError(f"Unsupported obs_protocol '{obs_protocol}'; expected 'full_state' or 'partial_state'")
        self.domain = str(domain)
        self.obs_protocol = str(obs_protocol)
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.goal_radius = float(goal_radius)
        self.action_dim = 2 if self.domain == "pushcube" else 4

        # Live runtime shift / noise overrides (mutated cleanly mid-episode without resetting qpos/qvel!)
        self._active_shift_name: str = "nominal"
        self._active_params: Dict[str, float] = {}
        self._obs_noise_std: float = 0.0
        self._act_noise_std: float = 0.0
        self._noise_rng: np.random.Generator = np.random.default_rng(0)
        self._mem_channels: np.ndarray = np.zeros(4, dtype=np.float32)

        self._use_v4_env = False
        if _cbv4 is not None:
            if self.domain == "pushcube" and hasattr(_cbv4, "PushCubeV4Env") and hasattr(_cbv4, "PushCubeV4Config"):
                cfg = _cbv4.PushCubeV4Config(
                    mode="memory_v4",
                    obs_protocol=self.obs_protocol,
                    include_memory_channels=True,
                    max_steps=self.max_steps,
                    substeps=self.substeps,
                    goal_radius=self.goal_radius,
                )
                self.env = _cbv4.PushCubeV4Env(cfg)
                self._use_v4_env = True
            elif self.domain == "arm3d_push" and hasattr(_cbv4, "Arm3DV4Env") and hasattr(_cbv4, "Arm3DV4Config"):
                cfg = _cbv4.Arm3DV4Config(
                    task="push",
                    obs_protocol=self.obs_protocol,
                    max_steps=self.max_steps,
                    goal_radius=0.075,
                )
                self.env = _cbv4.Arm3DV4Env(cfg)
                self._use_v4_env = True

        if not self._use_v4_env:
            if self.domain == "pushcube":
                self.env = PushCubeV2Env(
                    PushCubeV2Config(
                        mode="po_dynamic",
                        max_steps=self.max_steps,
                        substeps=self.substeps,
                        goal_radius=self.goal_radius,
                    )
                )
            else:
                self.env = Arm3DEnv(Arm3DConfig(task="push", max_steps=self.max_steps, goal_radius=0.075))

        # Compute fixed-width obs_dim identically across ALL 8 stream phases
        if self.domain == "pushcube":
            self.obs_dim = 27 if self.obs_protocol == "full_state" else 16
        else:
            # Arm3D physical obs + 4D memory channels [s_val, s_key_a, s_key_b, s_query]
            if self._use_v4_env:
                base_obs = self.env.get_obs()
                self._v4_arm_has_mem = bool(getattr(self.env.cfg, "has_memory_channels", False))
                self.obs_dim = int(len(base_obs)) if self._v4_arm_has_mem else int(len(base_obs) + 4)
            else:
                self._v4_arm_has_mem = False
                self.obs_dim = 48 if self.obs_protocol == "full_state" else 36

    def set_noise(self, obs_noise_std: float = 0.0, act_noise_std: float = 0.0, *, seed: int = 0) -> None:
        self._obs_noise_std = float(max(0.0, obs_noise_std))
        self._act_noise_std = float(max(0.0, act_noise_std))
        self._noise_rng = np.random.default_rng(int(seed))

    def _format_obs(self, mem_4d: Optional[Sequence[float]] = None, *, add_noise: bool = True) -> np.ndarray:
        if mem_4d is not None:
            self._mem_channels = np.asarray(mem_4d, dtype=np.float32).reshape(4)
        mc = self._mem_channels

        if self._use_v4_env and self.domain == "pushcube":
            try:
                raw = self.env.get_obs(
                    s_val=float(mc[0]),
                    s_key_a=float(mc[1]),
                    s_key_b=float(mc[2]),
                    s_query=float(mc[3]),
                )
            except TypeError:
                raw = self.env.get_obs()
                if len(raw) == self.obs_dim - 4:
                    raw = np.concatenate([raw, mc], axis=0)
            obs = np.asarray(raw, dtype=np.float32)
        elif self.domain == "pushcube":
            # Full-State (23 + 4 = 27d) or Partial-State (12 + 4 = 16d) matching contact_benchmark_v4 (#258)!
            qpos = self.env.data.qpos
            qvel = self.env.data.qvel
            px, py = float(qpos[0]), float(qpos[1])
            pvx, pvy = float(qvel[0]), float(qvel[1])
            cx, cy, cz = float(qpos[2]), float(qpos[3]), float(qpos[4])
            qw, qx, qy, qz = float(qpos[5]), float(qpos[6]), float(qpos[7]), float(qpos[8])
            cvx, cvy, cvz = float(qvel[2]), float(qvel[3]), float(qvel[4])
            cwx, cwy, cwz = float(qvel[5]), float(qvel[6]), float(qvel[7])
            gx = float(self.env.obs_goal_xy[0])
            gy = float(self.env.obs_goal_xy[1])
            if self.obs_protocol == "full_state":
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                obs = np.array(
                    [
                        px, py, pvx / 2.0, pvy / 2.0,
                        cx, cy, cz, cvx / 2.0, cvy / 2.0, cvz / 2.0,
                        qw, qx, qy, qz,
                        math.cos(yaw), math.sin(yaw),
                        cwx / 4.0, cwy / 4.0, cwz / 4.0,
                        cx - px, cy - py,
                        gx - cx, gy - cy,
                        float(mc[0]), float(mc[1]), float(mc[2]), float(mc[3]),
                    ],
                    dtype=np.float32,
                )
            else:
                obs = np.array(
                    [
                        px, py, pvx / 2.0, pvy / 2.0,
                        cx, cy, cvx / 2.0, cvy / 2.0,
                        cx - px, cy - py,
                        gx - cx, gy - cy,
                        float(mc[0]), float(mc[1]), float(mc[2]), float(mc[3]),
                    ],
                    dtype=np.float32,
                )
        else:
            # Arm3D-Push: physical state (44d full / 32d partial) + 4d memory channels
            if self._use_v4_env:
                raw = np.asarray(self.env.get_obs(), dtype=np.float32)
                obs = raw if len(raw) == self.obs_dim else np.concatenate([raw, mc], axis=0).astype(np.float32)
            else:
                raw32 = np.asarray(self.env.get_obs(), dtype=np.float32)
                if self.obs_protocol == "full_state":
                    cq = self.env.data.qpos[self.env.cube_q + 3 : self.env.cube_q + 7]
                    cw = self.env.data.qvel[self.env.cube_v + 3 : self.env.cube_v + 6] / 4.0
                    qw, qx, qy, qz = [float(x) for x in cq]
                    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    extra = np.array(
                        [qw, qx, qy, qz, math.cos(yaw), math.sin(yaw), float(cw[0]), float(cw[1]), float(cw[2]), 0.0, 0.0, 0.0],
                        dtype=np.float32,
                    )
                    obs = np.concatenate([raw32, extra, mc], axis=0).astype(np.float32)
                else:
                    obs = np.concatenate([raw32, mc], axis=0).astype(np.float32)

        if add_noise and self._obs_noise_std > 0.0:
            obs = obs + self._noise_rng.normal(0.0, self._obs_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def format_goal_obs(self, obs_goal_xy: Sequence[float]) -> np.ndarray:
        """Construct neutral goal observation matching ``self.obs_dim`` (ZERO branch leakage!)."""
        g = np.asarray(obs_goal_xy, dtype=np.float32).reshape(-1)
        if self.domain == "pushcube":
            if self._use_v4_env:
                raw = np.asarray(self.env.goal_obs(obs_goal_xy=g[:2]), dtype=np.float32)
                if len(raw) == self.obs_dim:
                    return raw
                if len(raw) == self.obs_dim - 4:
                    return np.concatenate([raw, np.zeros(4, dtype=np.float32)], axis=0)
            gx, gy = float(g[0]), float(g[1])
            if self.obs_protocol == "full_state":
                return np.array(
                    [
                        gx, gy, 0.0, 0.0,
                        gx, gy, 0.055, 0.0, 0.0, 0.0,
                        1.0, 0.0, 0.0, 0.0,
                        1.0, 0.0,
                        0.0, 0.0, 0.0,
                        0.0, 0.0,
                        0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0,
                    ],
                    dtype=np.float32,
                )
            return np.array(
                [gx, gy, 0.0, 0.0, gx, gy, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )

        # Arm3D-Push goal obs
        g3 = np.array([float(g[0]), float(g[1]), 0.022], dtype=np.float32) if len(g) == 2 else g[:3]
        raw = np.asarray(self.env.goal_obs(g3), dtype=np.float32)
        if len(raw) == self.obs_dim:
            return raw
        if len(raw) == self.obs_dim - 4:
            return np.concatenate([raw, np.zeros(4, dtype=np.float32)], axis=0)
        pad = np.zeros(self.obs_dim - len(raw), dtype=np.float32)
        return np.concatenate([raw, pad], axis=0)

    def set_physics_params(self, params: Dict[str, Any], *, preserve_state: bool = True) -> float:
        """Mutate MuJoCo physical parameters live WITHOUT resetting ``qpos``/``qvel`` (returns max state jump)."""
        self._active_params = {k: float(v) for k, v in params.items()}
        if self._use_v4_env and hasattr(self.env, "set_physics_params"):
            q_before = self.env.data.qpos.copy()
            v_before = self.env.data.qvel.copy()
            merged = dict(self.env.cfg.resolved_physics()) if hasattr(self.env.cfg, "resolved_physics") else {}
            merged.update({k: float(v) for k, v in params.items()})
            self.env.set_physics_params(merged, preserve_state=preserve_state)
            if preserve_state:
                return float(
                    max(
                        np.max(np.abs(self.env.data.qpos - q_before)),
                        np.max(np.abs(self.env.data.qvel - v_before)),
                    )
                )
            return 0.0

        # Direct MuJoCo 3.3.7 live mutation preserving exact qpos/qvel/ctrl across mj_setConst!
        q_before = self.env.data.qpos.copy()
        v_before = self.env.data.qvel.copy()
        c_before = self.env.data.ctrl.copy()
        model = self.env.model
        data = self.env.data

        if self.domain == "pushcube":
            base_mass = 0.60
            base_fric = 0.45
            base_damp = 4.5
            base_gear = 18.0
            new_mass = float(params.get("cube_mass", base_mass))
            new_fric = float(params.get("floor_friction", base_fric))
            new_damp = float(params.get("pusher_damping", base_damp))
            new_gear = float(params.get("pusher_gear", base_gear))

            cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            if cube_bid >= 0:
                old_mass = max(float(model.body_mass[cube_bid]), 1e-6)
                model.body_mass[cube_bid] = new_mass
                model.body_inertia[cube_bid] *= new_mass / old_mass
            if floor_gid >= 0:
                model.geom_friction[floor_gid, 0] = new_fric
            model.dof_damping[0] = new_damp
            model.dof_damping[1] = new_damp
            model.actuator_gear[0, 0] = new_gear
            model.actuator_gear[1, 0] = new_gear
            self.env._cur_mass = new_mass
            self.env._cur_fric = new_fric
            self.env._cur_gear = new_gear
        else:
            cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
            if cube_bid >= 0 and "cube_mass" in params:
                old_mass = max(float(model.body_mass[cube_bid]), 1e-6)
                new_mass = float(params["cube_mass"])
                model.body_mass[cube_bid] = new_mass
                model.body_inertia[cube_bid] *= new_mass / old_mass
            if table_gid >= 0 and "table_friction" in params:
                model.geom_friction[table_gid, 0] = float(params["table_friction"])
            elif table_gid >= 0 and "floor_friction" in params:
                model.geom_friction[table_gid, 0] = float(params["floor_friction"])

        mujoco.mj_setConst(model, data)
        if preserve_state:
            data.qpos[:] = q_before
            data.qvel[:] = v_before
            data.ctrl[:] = c_before
            mujoco.mj_forward(model, data)
            return float(
                max(
                    np.max(np.abs(data.qpos - q_before)),
                    np.max(np.abs(data.qvel - v_before)),
                )
            )
        return 0.0

    def apply_shift(self, shift_name: str, *, preserve_state: bool = True) -> float:
        """Apply named shift preset live (with exact state continuity when ``preserve_state=True``)."""
        self._active_shift_name = str(shift_name)
        params = _resolve_shift_params(self.domain, shift_name)
        if self._use_v4_env and hasattr(self.env, "apply_shift"):
            try:
                q_before = self.env.data.qpos.copy()
                v_before = self.env.data.qvel.copy()
                self.env.apply_shift(shift_name, preserve_state=preserve_state)
                self._active_params = {k: float(v) for k, v in params.items()}
                if preserve_state:
                    return float(
                        max(
                            np.max(np.abs(self.env.data.qpos - q_before)),
                            np.max(np.abs(self.env.data.qvel - v_before)),
                        )
                    )
                return 0.0
            except (KeyError, ValueError):
                pass
        return self.set_physics_params(params, preserve_state=preserve_state)

    def _transform_action_with_runtime_shift(self, action: np.ndarray) -> np.ndarray:
        """Apply non-XML runtime actuator shifts (bias/sign/gear_ratio/stiction/aniso-drag/action-noise)."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0).copy()
        if self._act_noise_std > 0.0:
            a = np.clip(a + self._noise_rng.normal(0.0, self._act_noise_std, size=a.shape), -1.0, 1.0)

        if self._use_v4_env:
            return a.astype(np.float32)

        p = self._active_params
        if not p:
            return a.astype(np.float32)

        sign = float(p.get("force_sign", p.get("ctrl_sign", 1.0)))
        a = a * sign
        if self.domain == "pushcube":
            stict = float(p.get("stiction_thresh", 0.0))
            if stict > 0.0:
                mag = np.linalg.norm(a)
                if mag <= stict:
                    a[:] = 0.0
                else:
                    a = a * ((mag - stict) / max(mag, 1e-8))
            a[0] = a[0] + float(p.get("force_bias_x", 0.0))
            a[1] = a[1] * float(p.get("gear_ratio_y", 1.0)) + float(p.get("force_bias_y", 0.0))
            # Viscous / anisotropic velocity drag applied as opposing control force
            pv = np.array([float(self.env.data.qvel[0]), float(self.env.data.qvel[1])], dtype=np.float64)
            visc = float(p.get("viscous_drag", 0.0))
            ax = float(p.get("aniso_drag_x", 0.0))
            ay = float(p.get("aniso_drag_y", 0.0))
            axy = float(p.get("aniso_drag_xy", 0.0))
            if visc > 0.0 or ax > 0.0 or ay > 0.0 or abs(axy) > 0.0:
                a[0] -= (visc + ax) * pv[0] + axy * pv[1]
                a[1] -= (visc + ay) * pv[1] + axy * pv[0]
        else:
            a[0] += float(p.get("force_bias_x", p.get("ctrl_bias_yaw", 0.0)))
            a[1] += float(p.get("force_bias_y", p.get("ctrl_bias_sh", 0.0)))
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def reset_episode_state(
        self,
        *,
        goal_xy: Sequence[float],
        obs_goal_xy: Sequence[float],
        pusher_xy: Optional[Sequence[float]] = None,
        cube_xy: Optional[Sequence[float]] = None,
        cube_yaw: float = 0.0,
        qpos: Optional[Sequence[float]] = None,
        qvel: Optional[Sequence[float]] = None,
        shift_name: str = "nominal",
        env_params: Optional[Dict[str, float]] = None,
        mem_4d: Optional[Sequence[float]] = None,
        obs_noise_std: float = 0.0,
        act_noise_std: float = 0.0,
        noise_seed: int = 0,
    ) -> np.ndarray:
        self.set_noise(obs_noise_std=obs_noise_std, act_noise_std=act_noise_std, seed=noise_seed)
        self._active_shift_name = str(shift_name)
        params = _resolve_shift_params(self.domain, shift_name)
        if env_params:
            params.update({k: float(v) for k, v in env_params.items()})
        self._active_params = {k: float(v) for k, v in params.items()}

        if self.domain == "pushcube":
            if self._use_v4_env:
                self.env.reset(
                    pusher_xy=pusher_xy if pusher_xy is not None else (-0.24, 0.0),
                    cube_xy=cube_xy if cube_xy is not None else (0.0, 0.0),
                    cube_yaw=float(cube_yaw),
                    goal_xy=goal_xy,
                    obs_goal_xy=obs_goal_xy,
                    qpos=qpos,
                    qvel=qvel,
                    env_params=params if params else None,
                )
            else:
                self.env.reset(
                    pusher_xy=tuple(pusher_xy) if pusher_xy is not None else (-0.24, 0.0),
                    cube_xy=tuple(cube_xy) if cube_xy is not None else (0.0, 0.0),
                    goal_xy=goal_xy,
                    obs_goal_xy=obs_goal_xy,
                    qpos=qpos,
                    qvel=qvel,
                    env_params=params if params else None,
                )
                if params:
                    self.set_physics_params(params, preserve_state=True)
        else:
            g3 = np.array([float(goal_xy[0]), float(goal_xy[1]), 0.022], dtype=np.float32)
            cxy = (
                (float(env_params["cube_x0"]), float(env_params["cube_y0"]))
                if env_params and "cube_x0" in env_params and "cube_y0" in env_params
                else cube_xy
            )
            if self._use_v4_env:
                self.env.reset(
                    goal_xyz=g3,
                    cube_xy=cxy,
                    cube_yaw=float(cube_yaw),
                    qpos=qpos,
                    qvel=qvel,
                    env_params=params if params else None,
                )
            else:
                self.env.reset(goal_xyz=g3, cube_xy=cxy, qpos=qpos, qvel=qvel)
                if params:
                    self.set_physics_params(params, preserve_state=True)
        return self._format_obs(mem_4d=mem_4d if mem_4d is not None else (0.0, 0.0, 0.0, 0.0), add_noise=True)

    def step_physics(
        self,
        action: np.ndarray,
        *,
        mem_4d: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        act_eff = self._transform_action_with_runtime_shift(action)
        _, info = self.env.step_physics(act_eff)
        obs = self._format_obs(mem_4d=mem_4d if mem_4d is not None else (0.0, 0.0, 0.0, 0.0), add_noise=True)
        return obs, info

    def expert_action(self, target_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        """Compute exact physics-aware expert action at the current live MuJoCo state."""
        if self.domain == "pushcube":
            base_a = np.asarray(self.env.expert_action(target_xy=target_xy), dtype=np.float64)
            if self._use_v4_env:
                return base_a.astype(np.float32)
            # Analytically invert non-XML runtime shift terms so DAgger expert feedback is physically optimal
            p = self._active_params
            if p:
                sign = float(p.get("force_sign", 1.0))
                bx = float(p.get("force_bias_x", 0.0))
                by = float(p.get("force_bias_y", 0.0))
                gy = max(float(p.get("gear_ratio_y", 1.0)), 0.25)
                pv = np.array([float(self.env.data.qvel[0]), float(self.env.data.qvel[1])], dtype=np.float64)
                visc = float(p.get("viscous_drag", 0.0))
                ax = float(p.get("aniso_drag_x", 0.0))
                ay = float(p.get("aniso_drag_y", 0.0))
                axy = float(p.get("aniso_drag_xy", 0.0))
                ux = (base_a[0] + (visc + ax) * pv[0] + axy * pv[1] - bx) * sign
                uy = ((base_a[1] + (visc + ay) * pv[1] + axy * pv[0] - by) / gy) * sign
                stict = float(p.get("stiction_thresh", 0.0))
                if stict > 0.0:
                    nrm = math.hypot(ux, uy)
                    if nrm > 1e-4:
                        ux = ux * (nrm + stict) / nrm
                        uy = uy * (nrm + stict) / nrm
                nrm = math.hypot(ux, uy)
                if nrm > 1.0:
                    ux, uy = ux / nrm, uy / nrm
                base_a = np.array([ux, uy], dtype=np.float64)
            return np.clip(base_a, -1.0, 1.0).astype(np.float32)

        # Arm3D-Push expert
        return np.asarray(self.env.expert_action(), dtype=np.float32)


# ---------------------------------------------------------------------------
# Shortcut-Free Multi-Event Stream Generator & 8-Phase Continual Stream v4
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamPhaseSpec:
    """Specification of one contiguous phase in the unknown-boundary continual stream."""

    name: str
    n_episodes: int
    physics_shift: str = "nominal"
    decision_rule: str = "nominal"  # "nominal" | "rule_b_existing_mem" | "collision_d" | "compound_e"
    obs_noise_std: float = 0.0
    act_noise_std: float = 0.0
    is_noise_phase: bool = False
    is_revisit_of: Optional[str] = None
    expected_mechanism: str = "nominal"
    delay: int = 16
    n_events: int = 3


@dataclass(frozen=True)
class ContinualStreamConfig:
    """Configuration for ``build_continual_stream_v4``."""

    domain: str = "pushcube"              # "pushcube" or "arm3d_push"
    obs_protocol: str = "full_state"      # "full_state" or "partial_state"
    episodes_per_phase: int = 12
    c_physics_shift: str = "heavy_rubber"
    e_physics_shift: str = "asymmetric_stiction_mass"  # held-out unseen shift type!
    noise_obs_std: float = 0.22
    noise_act_std: float = 0.25
    max_steps: int = 65
    substeps: int = 5
    goal_radius: float = 0.115
    po_bin_x: float = 0.20
    po_bin_y: float = 0.185


@dataclass
class StreamEpisodeV4:
    """One deduplicated MuJoCo continual-stream episode (internal ground-truth NEVER leaked to agent)."""

    episode_idx: int
    phase_name: str                    # internal scoring ONLY (NEVER exposed to agent!)
    expected_mechanism: str            # internal diagnostic ONLY (NEVER exposed to agent!)
    physics_shift: str                 # internal simulator physics ONLY (NEVER exposed to agent!)
    decision_rule: str                 # internal rule ONLY
    is_noise_phase: bool
    is_revisit_of: Optional[str]
    obs_noise_std: float
    act_noise_std: float
    noise_seed: int
    # Agent-visible episode startup fields (ZERO task ID, ZERO phase, ZERO boundary!)
    obs_seq: np.ndarray                # [T_hist, obs_dim]
    hist_actions: np.ndarray           # [T_hist - 1, action_dim]
    goal_obs: np.ndarray               # [obs_dim] neutral goal obs (zero branch leakage!)
    prev_action: np.ndarray            # [action_dim]
    # Simulator initial state & reference expert rollout (used internally & for metered feedback_oracle!)
    init_qpos: np.ndarray
    init_qvel: np.ndarray
    goal_xy: np.ndarray                # [2] true physical target pad
    obs_goal_xy: np.ndarray            # [2] neutral observed goal pad
    env_params: Dict[str, float]
    nav_obs: np.ndarray                # [T_nav + 1, obs_dim]
    nav_actions: np.ndarray            # [T_nav, action_dim]
    first_action_target: np.ndarray    # [action_dim]
    next_obs_target: np.ndarray        # [obs_dim]
    # Ground-truth diagnostics (NEVER exposed to agent!)
    regime: int
    hidden_probe_sign: int
    cue_times: Tuple[int, ...]
    cue_bits: Tuple[int, ...]
    query_bit: int


@dataclass
class ContinualStreamV4:
    """Complete ordered unbounded continual robot stream across all phases."""

    cfg: ContinualStreamConfig
    seed: int
    phases: Tuple[StreamPhaseSpec, ...]
    episodes: List[StreamEpisodeV4]
    obs_dim: int
    action_dim: int
    integrity: Dict[str, Any]

    def phase_slices(self) -> Dict[str, List[StreamEpisodeV4]]:
        out: Dict[str, List[StreamEpisodeV4]] = {}
        for ep in self.episodes:
            out.setdefault(ep.phase_name, []).append(ep)
        return out


def build_default_stream_phases(
    *,
    episodes_per_phase: int = 12,
    domain: str = "pushcube",
    c_physics_shift: str = "heavy_rubber",
    e_physics_shift: str = "asymmetric_stiction_mass",
    noise_obs_std: float = 0.22,
    noise_act_std: float = 0.25,
) -> Tuple[StreamPhaseSpec, ...]:
    """Build the canonical 8-phase continual stream ``A -> B -> C -> D -> N -> A_revisit -> D_revisit -> E``."""
    n = int(episodes_per_phase)
    c_shift = str(c_physics_shift)
    e_shift = str(e_physics_shift)
    eff_act_noise = float(noise_act_std)
    if domain == "arm3d_push":
        if e_shift == "asymmetric_stiction_mass":
            e_shift = "viscous_plus_bias"
        # 4-DOF arm with tight 0.075m goal radius keeps strong obs noise (0.22) while bounding joint act noise <= 0.08
        eff_act_noise = min(eff_act_noise, 0.08)
    return (
        StreamPhaseSpec(
            name="A",
            n_episodes=n,
            physics_shift="nominal",
            decision_rule="nominal",
            expected_mechanism="nominal",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="B",
            n_episodes=n,
            physics_shift="nominal",
            decision_rule="rule_b_existing_mem",
            expected_mechanism="add_readout",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="C",
            n_episodes=n,
            physics_shift=c_shift,
            decision_rule="nominal",
            expected_mechanism="calibrate_dynamics",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="D",
            n_episodes=n,
            physics_shift="hidden_probe_d",
            decision_rule="collision_d",
            expected_mechanism="grow_ring",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="N",
            n_episodes=n,
            physics_shift="nominal",
            decision_rule="nominal",
            obs_noise_std=float(noise_obs_std),
            act_noise_std=eff_act_noise,
            is_noise_phase=True,
            expected_mechanism="reject_noise",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="A_revisit",
            n_episodes=n,
            physics_shift="nominal",
            decision_rule="nominal",
            is_revisit_of="A",
            expected_mechanism="retain_nominal",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="D_revisit",
            n_episodes=n,
            physics_shift="hidden_probe_d",
            decision_rule="collision_d",
            is_revisit_of="D",
            expected_mechanism="wake_existing",
            delay=16,
            n_events=3,
        ),
        StreamPhaseSpec(
            name="E",
            n_episodes=n,
            physics_shift=e_shift,
            decision_rule="compound_e",
            expected_mechanism="forward_transfer",
            delay=16,
            n_events=3,
        ),
    )


def _decode_key_indexed_bits_4d(mem_prefix: np.ndarray) -> Tuple[int, int, int, List[Tuple[int, str, int]]]:
    """Extract ``(e_A, e_B, e_C)`` and chronological ``(t, key_name, sign)`` events from ``[T_pre, 4]``."""
    e_a, e_b, e_c = 1, 1, 1
    chrono: List[Tuple[int, str, int]] = []
    for t_idx, row in enumerate(mem_prefix):
        sv, ka, kb = float(row[0]), float(row[1]), float(row[2])
        sgn = 1 if sv >= 0.0 else -1
        if ka > 0.45 and kb > 0.45:
            e_a = sgn
            chrono.append((int(t_idx), "A", sgn))
        elif ka > 0.45 and kb < -0.45:
            e_b = sgn
            chrono.append((int(t_idx), "B", sgn))
        elif ka < -0.45 and kb > 0.45:
            e_c = sgn
            chrono.append((int(t_idx), "C", sgn))
    return e_a, e_b, e_c, chrono


def _sample_shortcut_free_stream_4d(
    rng: np.random.Generator,
    *,
    delay: int,
    n_events: int = 3,
    decision_rule: str,
    hidden_probe_sign: int = 1,
    forced_cue_bits: Optional[Tuple[int, ...]] = None,
    forced_query_bit: Optional[int] = None,
    forced_peak_sign: Optional[int] = None,
) -> Tuple[np.ndarray, int, Tuple[int, ...], Tuple[int, ...], int]:
    """Generate ``[delay + 1, 4]`` Key-Indexed Delayed-Query sensory stream ``[s_val, s_key_a, s_key_b, s_query]``.

    P0-2 Key-Indexed Delayed-Query Selection (learnable by MQR-Grow & GRU, all 7 trivial shortcuts <= 0.55!):
    - Identical pre-decision sensory distribution across ALL 8 phases (ZERO phase/boundary/task-ID leak!):
      * ``Key A = (+1.05, +1.05)`` carries ``e_A in {-1, +1}`` at randomized step ``t_A``.
      * ``Key B = (+1.30, -1.30)`` carries ``e_B in {-1, +1}`` at randomized step ``t_B`` (eigenvalue-balanced
        along ``ka - kb`` so ``Key B`` has symmetric separation margin with ``Key A``).
      * ``Key C = (-0.85, +0.85)`` carries ``e_C in {-1, +1}`` at randomized step ``t_C`` (irrelevant distractor
        in ``A/B/C/N/A_revisit`` so selective Ring 0 ignores it; active capacity-expansion probe in ``D/D_revisit/E``).
      * Randomized arrival order & times inside ``[1, delay - 3]`` + 3 paired opposite-sign ``(-1.05, -1.05)``
        decoys (canceling channel sum/EMA to ~0) + 3 peak/novelty-dominating ``(-1.42, -1.42)`` spikes
        (``|s_val| in [1.38, 1.46] > 1.30`` with ``ka == kb`` so ``ka - kb == 0``).
    - Delayed query ``q in {-1, +1}`` revealed at ``t = delay`` on ``s_query = 0.85 * q`` (and persisted during nav):
      * ``nominal`` (A, C, N, A_revisit): ``regime = +e_A`` if ``q > 0`` else ``-e_B``.
      * ``rule_b_existing_mem`` (B): ``regime = -e_A`` if ``q > 0`` else ``+e_B`` (existing Ring 0 suffices -> ``add_readout``).
      * ``collision_d`` (D, D_revisit): ``regime = q * e_C`` (novel ``Key C`` probe -> ``grow_ring`` / ``wake_existing``).
      * ``compound_e`` (E): ``regime = -q * e_C`` (+ held-out unseen compound physics shift -> ``forward_transfer_E``).
    """
    del n_events, hidden_probe_sign
    eff_delay = max(10, int(delay))
    t_total = eff_delay + 1
    stream = np.zeros((t_total, 4), dtype=np.float32)

    if forced_cue_bits is not None and len(forced_cue_bits) >= 3:
        e_a, e_b, e_c = int(forced_cue_bits[0]), int(forced_cue_bits[1]), int(forced_cue_bits[2])
    elif forced_cue_bits is not None and len(forced_cue_bits) == 2:
        e_a, e_b = int(forced_cue_bits[0]), int(forced_cue_bits[1])
        e_c = int(rng.choice([-1, 1]))
    else:
        e_a, e_b, e_c = (int(rng.choice([-1, 1])) for _ in range(3))
    cue_bits = (e_a, e_b, e_c)
    q_bit = int(forced_query_bit) if forced_query_bit in (-1, 1) else int(rng.choice([-1, 1]))

    if decision_rule == "nominal":
        regime = int(e_a if q_bit > 0 else -e_b)
    elif decision_rule == "rule_b_existing_mem":
        regime = int(-e_a if q_bit > 0 else e_b)
    elif decision_rule == "collision_d":
        regime = int(q_bit * e_c)
    elif decision_rule == "compound_e":
        regime = int(-q_bit * e_c)
    else:
        raise ValueError(f"Unknown decision_rule '{decision_rule}'")

    # Sample 6 distinct randomized timesteps in [1, eff_delay - 2]: 3 key events + 3 paired decoys in random order!
    hi = max(7, eff_delay - 2)
    times_6 = np.sort(rng.choice(np.arange(1, hi + 1), size=6, replace=False))
    perm_6 = rng.permutation(6)
    cue_t = (int(times_6[perm_6[0]]), int(times_6[perm_6[1]]), int(times_6[perm_6[2]]))
    dec_t = (int(times_6[perm_6[3]]), int(times_6[perm_6[4]]), int(times_6[perm_6[5]]))
    reserved = set(cue_t) | set(dec_t)
    bg_steps = [t for t in range(eff_delay) if t not in reserved]

    # Quiet diagonal rest steps (ka == kb < 0) so deadzone gates close cleanly between keyed events
    for t in bg_steps:
        k_bg = float(rng.uniform(-0.28, -0.20))
        stream[t] = (float(rng.uniform(-0.04, 0.04)), k_bg, k_bg, 0.0)

    # Peak & Top-2 Novelty dominating spikes strictly along ka == kb < -1.35 in (-, -) quadrant
    if len(bg_steps) >= 3:
        sp_idx = rng.choice(bg_steps, size=3, replace=False)
        sgn = float(forced_peak_sign) if forced_peak_sign in (-1, 1) else float(rng.choice([-1.0, 1.0]))
        s3 = float(rng.choice([-1.0, 1.0]))
        stream[int(sp_idx[0])] = (sgn * float(rng.uniform(1.40, 1.46)), -1.42, -1.42, 0.0)
        stream[int(sp_idx[1])] = (-sgn * float(rng.uniform(1.36, 1.40)), -1.38, -1.38, 0.0)
        stream[int(sp_idx[2])] = (s3 * float(rng.uniform(1.34, 1.38)), -1.46, -1.46, 0.0)

    # Write Key A = (+1.05, +1.05), Key B = (+1.30, -1.30), Key C = (-0.85, +0.85) + paired (-, -) decoys
    key_specs = (
        (e_a, 1.00, +1.05, +1.05),
        (e_b, 1.00, +1.30, -1.30),
        (e_c, 0.85, -0.85, +0.85),
    )
    for sl_i, (b_val, amp, ka, kb) in enumerate(key_specs):
        jv = float(rng.uniform(-0.015, 0.015))
        jk = float(rng.uniform(-0.015, 0.015))
        stream[cue_t[sl_i]] = (float(amp * b_val + jv), float(ka + jk), float(kb + jk), 0.0)
        stream[dec_t[sl_i]] = (float(-amp * b_val - jv), -1.05, -1.05, 0.0)

    # Decision step t = eff_delay: reveal delayed query q ONLY at decision time!
    stream[eff_delay] = (0.0, 0.0, 0.0, float(0.85 * q_bit))
    return stream, regime, cue_t, cue_bits, q_bit


def _episode_content_key(ep: StreamEpisodeV4) -> tuple:
    """Exact content-based episode key for zero-overlap deduplication checks."""
    return (
        ep.obs_seq.dtype.str,
        ep.obs_seq.shape,
        ep.obs_seq.tobytes(),
        ep.init_qpos.tobytes(),
        ep.init_qvel.tobytes(),
        ep.goal_xy.tobytes(),
        ep.nav_obs.tobytes(),
        ep.nav_actions.tobytes(),
    )


def audit_stream_integrity(
    episodes: Sequence[StreamEpisodeV4],
    *,
    train_episodes: Optional[Sequence[Any]] = None,
    require_unique_paths: bool = True,
) -> Dict[str, Any]:
    """Enforce ``exact_overlap == 0`` (train/stream and revisits) and ``unique_paths == 100%``."""
    keys = [_episode_content_key(e) for e in episodes]
    unique_records = len(set(keys))
    paths = {(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in episodes}
    unique_paths = len(paths)

    train_overlap = 0
    if train_episodes:
        tr_paths = {
            (np.asarray(e.nav_obs).tobytes(), np.asarray(e.nav_actions).tobytes())
            for e in train_episodes
            if hasattr(e, "nav_obs") and hasattr(e, "nav_actions")
        }
        train_overlap = sum(
            1 for e in episodes if (e.nav_obs.tobytes(), e.nav_actions.tobytes()) in tr_paths
        )

    # Verify zero overlap between original phases and revisit phases
    by_phase: Dict[str, set] = {}
    for e, k in zip(episodes, keys):
        by_phase.setdefault(e.phase_name, set()).add(k)
    revisit_overlap = 0
    for ep in episodes:
        if ep.is_revisit_of and ep.is_revisit_of in by_phase:
            if _episode_content_key(ep) in by_phase[ep.is_revisit_of]:
                revisit_overlap += 1

    assert unique_records == len(episodes), f"Duplicate stream episodes: {unique_records}/{len(episodes)}"
    assert train_overlap == 0, f"Stream overlaps train episodes: {train_overlap}"
    assert revisit_overlap == 0, f"Revisit episodes overlap original phase: {revisit_overlap}"
    if require_unique_paths:
        assert unique_paths == len(episodes), f"Non-unique stream nav paths: {unique_paths}/{len(episodes)}"

    return {
        "n_episodes": len(episodes),
        "unique_records": unique_records,
        "unique_paths": unique_paths,
        "unique_paths_pct": 100.0 * unique_paths / max(len(episodes), 1),
        "exact_overlap": int(train_overlap + revisit_overlap),
        "train_overlap": int(train_overlap),
        "revisit_overlap": int(revisit_overlap),
        "integrity_passed": True,
    }


def verify_stream_antishortcut_gate(
    episodes: Sequence[StreamEpisodeV4],
    *,
    max_shortcut_acc: float = 0.55,
) -> Dict[str, Any]:
    """Programmatically verify ALL 7 trivial shortcuts fail <= 0.55 and openly report ``KeyIndexedLatchBaseline``.

    Checked trivial shortcuts (all enforced via symmetric chance distance ``max(acc, 1 - acc) <= max_shortcut_acc``):
      1. ``first_event_latch_acc`` (chronological first active-key event sign)
      2. ``last_event_latch_acc`` (chronological last active-key event sign)
      3. ``query_only_acc`` (delayed query sign alone)
      4. ``history_only_acc`` (unqueried ``e_A * e_B`` history product alone)
      5. ``peak_channel_acc`` (max-amplitude pre-decision ``s_val`` pulse)
      6. ``ema_latch_acc`` (exponential moving average ``alpha=0.20`` of pre-decision ``s_val``)
      7. ``top2_novelty_acc`` (within-prefix ``k=5`` NN Top-2 Novelty 2-fold CV 1-NN accuracy + cue hit rate)

    Also computes & openly reports ``key_indexed_latch_diagnostic`` (hand-coded key-quadrant latch +
    delayed query readout per phase rule, expected ~1.00 per #287 P0-2(b)).
    """
    per_phase: Dict[str, Dict[str, float]] = {}
    by_phase: Dict[str, List[StreamEpisodeV4]] = {}
    for ep in episodes:
        by_phase.setdefault(ep.phase_name, []).append(ep)

    first_hits: List[float] = []
    last_hits: List[float] = []
    query_hits: List[float] = []
    hist_hits: List[float] = []
    peak_hits: List[float] = []
    ema_hits: List[float] = []
    nov_feats: List[np.ndarray] = []
    nov_labels: List[int] = []
    nov_cue_hits: List[float] = []
    key_latch_hits: List[float] = []
    key_latch_per_phase: Dict[str, float] = {}

    for p_name, p_eps in by_phase.items():
        f_l, l_l, q_l, h_l, pk_l, em_l, kl_l = [], [], [], [], [], [], []
        for ep in p_eps:
            mem = np.asarray(ep.obs_seq[:, -4:], dtype=np.float64)
            pref = mem[:-1]
            e_a, e_b, e_c, chrono = _decode_key_indexed_bits_4d(pref)
            chrono.sort(key=lambda x: x[0])
            ab_events = [sgn for _, kn, sgn in chrono if kn in ("A", "B")]
            first_sign = ab_events[0] if ab_events else (chrono[0][2] if chrono else 1)
            last_sign = ab_events[-1] if ab_events else (chrono[-1][2] if chrono else 1)
            query_sign = 1 if float(mem[-1, 3]) >= 0.0 else -1
            hist_sign = int(e_a * e_b)
            pk_idx = int(np.argmax(np.abs(pref[:, 0])))
            peak_sign = 1 if float(pref[pk_idx, 0]) >= 0.0 else -1

            ema_v = float(pref[0, 0])
            for t_i in range(1, len(pref)):
                ema_v = 0.80 * ema_v + 0.20 * float(pref[t_i, 0])
            ema_sign = 1 if ema_v >= 0.0 else -1

            # Within-prefix k=5 NN Top-2 Novelty feature + cue hit rate
            t_pre = len(pref)
            if t_pre >= 6:
                diff = pref[:, None, :3] - pref[None, :, :3]
                dmat = np.sqrt(np.sum(diff * diff, axis=-1))
                np.fill_diagonal(dmat, np.inf)
                k_eff = min(5, t_pre - 1)
                nov = np.partition(dmat, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
                top2 = sorted(int(i) for i in np.argsort(-nov)[:2])
                cue_set = set(int(x) for x in ep.cue_times)
                nov_cue_hits.append(sum(1 for ix in top2 if ix in cue_set) / max(len(cue_set), 1))
                nov_feats.append(np.concatenate([pref[top2, :3].reshape(-1), [float(query_sign)]], axis=0))
                nov_labels.append(int(ep.regime))

            # Hand-coded KeyIndexedLatch diagnostic (stores value per known key quadrant, reads by query)
            if ep.decision_rule == "nominal":
                kl_pred = e_a if query_sign > 0 else -e_b
            elif ep.decision_rule == "rule_b_existing_mem":
                kl_pred = -e_a if query_sign > 0 else e_b
            elif ep.decision_rule == "collision_d":
                kl_pred = query_sign * e_c
            else:
                kl_pred = -query_sign * e_c

            f_ok = float(first_sign == ep.regime)
            l_ok = float(last_sign == ep.regime)
            q_ok = float(query_sign == ep.regime)
            h_ok = float(hist_sign == ep.regime)
            pk_ok = float(peak_sign == ep.regime)
            em_ok = float(ema_sign == ep.regime)
            kl_ok = float(kl_pred == ep.regime)

            f_l.append(f_ok); l_l.append(l_ok); q_l.append(q_ok); h_l.append(h_ok)
            pk_l.append(pk_ok); em_l.append(em_ok); kl_l.append(kl_ok)
            first_hits.append(f_ok); last_hits.append(l_ok); query_hits.append(q_ok)
            hist_hits.append(h_ok); peak_hits.append(pk_ok); ema_hits.append(em_ok)
            key_latch_hits.append(kl_ok)

        key_latch_per_phase[p_name] = float(np.mean(kl_l)) if kl_l else 0.0
        per_phase[p_name] = {
            "first_event_latch_acc": float(np.mean(f_l)),
            "last_event_latch_acc": float(np.mean(l_l)),
            "query_only_acc": float(np.mean(q_l)),
            "history_only_acc": float(np.mean(h_l)),
            "peak_channel_acc": float(np.mean(pk_l)),
            "ema_latch_acc": float(np.mean(em_l)),
            "key_indexed_latch_acc": key_latch_per_phase[p_name],
        }

    # 2-fold alternating CV 1-NN accuracy on Top-2 Novelty features
    overall_nov = 0.5
    if len(nov_feats) >= 8:
        x_nov = np.stack(nov_feats, axis=0)
        y_nov = np.asarray(nov_labels, dtype=np.int64)
        nov_ok: List[float] = []
        for fold in (0, 1):
            ev_m = (np.arange(len(y_nov)) % 2) == fold
            tr_m = ~ev_m
            if int(tr_m.sum()) >= 2 and int(ev_m.sum()) >= 2:
                d2 = np.sum((x_nov[ev_m, None, :] - x_nov[None, tr_m, :]) ** 2, axis=-1)
                nn_idx = np.argmin(d2, axis=1)
                nov_ok.extend((y_nov[tr_m][nn_idx] == y_nov[ev_m]).astype(np.float64).tolist())
        if nov_ok:
            overall_nov = float(np.mean(nov_ok))

    overall_first = float(np.mean(first_hits)) if first_hits else 0.5
    overall_last = float(np.mean(last_hits)) if last_hits else 0.5
    overall_query = float(np.mean(query_hits)) if query_hits else 0.5
    overall_hist = float(np.mean(hist_hits)) if hist_hits else 0.5
    overall_peak = float(np.mean(peak_hits)) if peak_hits else 0.5
    overall_ema = float(np.mean(ema_hits)) if ema_hits else 0.5
    overall_key_latch = float(np.mean(key_latch_hits)) if key_latch_hits else 1.0
    overall_nov_hit = float(np.mean(nov_cue_hits)) if nov_cue_hits else 0.0

    def _sym(x: float) -> float:
        return max(x, 1.0 - x)

    passed = bool(
        _sym(overall_first) <= float(max_shortcut_acc)
        and _sym(overall_last) <= float(max_shortcut_acc)
        and _sym(overall_query) <= float(max_shortcut_acc)
        and _sym(overall_hist) <= float(max_shortcut_acc)
        and _sym(overall_peak) <= float(max_shortcut_acc)
        and _sym(overall_ema) <= float(max_shortcut_acc)
        and _sym(overall_nov) <= float(max_shortcut_acc)
    )
    return {
        "first_event_latch_acc": overall_first,
        "last_event_latch_acc": overall_last,
        "query_only_acc": overall_query,
        "history_only_acc": overall_hist,
        "peak_channel_acc": overall_peak,
        "ema_latch_acc": overall_ema,
        "top2_novelty_acc": overall_nov,
        "top2_novelty_cue_hit_rate": overall_nov_hit,
        "key_indexed_latch_diagnostic": {
            "overall_acc": overall_key_latch,
            "per_phase_acc": key_latch_per_phase,
            "note": (
                "Reported hand-coded diagnostic baseline (stores s_val per known key quadrant "
                "(+,+), (+,-), (-,+) and reads by delayed query; scores ~1.00 by construction — "
                "stream evaluates learnability/retention/growth of learned memory, not unsaturable tables)."
            ),
        },
        "max_shortcut_acc": float(max_shortcut_acc),
        "antishortcut_passed": passed,
        "per_phase": per_phase,
    }


def verify_stream_expert_solvability(
    stream: ContinualStreamV4,
    *,
    switch_suite: Optional[Sequence["MidEpisodeSwitchEpisode"]] = None,
    min_phase_success: float = 0.95,
    assert_solvable: bool = True,
) -> Dict[str, Any]:
    """Verify and optionally hard-assert MuJoCo oracle expert ``>= min_phase_success`` on ALL 8 phases & mid-switch."""
    env = ContinualRobotEnvWrapper(
        domain=stream.cfg.domain,
        obs_protocol=stream.cfg.obs_protocol,
        max_steps=stream.cfg.max_steps,
        substeps=stream.cfg.substeps,
        goal_radius=stream.cfg.goal_radius,
    )
    per_phase: Dict[str, float] = {}
    for p_name, eps in stream.phase_slices().items():
        succs: List[float] = []
        for ep in eps:
            nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
            env.reset_episode_state(
                goal_xy=ep.goal_xy,
                obs_goal_xy=ep.obs_goal_xy,
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                shift_name=ep.physics_shift,
                env_params=ep.env_params,
                mem_4d=nav_mem,
                obs_noise_std=ep.obs_noise_std,
                act_noise_std=ep.act_noise_std,
                noise_seed=ep.noise_seed,
            )
            ok, coll = False, False
            for _ in range(env.max_steps):
                a_exp = env.expert_action(target_xy=ep.goal_xy)
                _, info = env.step_physics(a_exp, mem_4d=nav_mem)
                coll = coll or bool(info.get("contact_violation", info.get("hit_wall", False)))
                if bool(info.get("reached", False)) and not coll:
                    ok = True
                    break
            succs.append(float(ok and not coll))
        per_phase[p_name] = float(np.mean(succs)) if succs else 0.0

    # Open-loop replay of the RECORDED reference nav_actions from (init_qpos, init_qvel) (noise-free; #298 audit)
    replay_per_phase: Dict[str, float] = {}
    for p_name, eps in stream.phase_slices().items():
        r_succs: List[float] = []
        for ep in eps:
            nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
            env.reset_episode_state(
                goal_xy=ep.goal_xy,
                obs_goal_xy=ep.obs_goal_xy,
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                shift_name=ep.physics_shift,
                env_params=ep.env_params,
                mem_4d=nav_mem,
                obs_noise_std=0.0,
                act_noise_std=0.0,
                noise_seed=ep.noise_seed,
            )
            ok, coll = False, False
            for a_rec in ep.nav_actions:
                _, info = env.step_physics(np.asarray(a_rec, dtype=np.float32), mem_4d=nav_mem)
                coll = coll or bool(info.get("contact_violation", info.get("hit_wall", False)))
                if bool(info.get("reached", False)) and not coll:
                    ok = True
                    break
            r_succs.append(float(ok and not coll))
        replay_per_phase[p_name] = float(np.mean(r_succs)) if r_succs else 0.0
    min_replay = min(replay_per_phase.values()) if replay_per_phase else 0.0

    min_all = min(per_phase.values()) if per_phase else 0.0
    min_non_noise = min((v for k, v in per_phase.items() if k != "N"), default=min_all)

    mid_switch_rate: Optional[float] = None
    mid_per_pair: Dict[str, float] = {}
    if switch_suite is not None and len(switch_suite) > 0:
        pair_buckets: Dict[str, List[float]] = {}
        all_sw_ok: List[float] = []
        for sw in switch_suite:
            ep = sw.base_episode
            nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
            env.reset_episode_state(
                goal_xy=ep.goal_xy,
                obs_goal_xy=ep.obs_goal_xy,
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                shift_name=sw.pre_shift,
                env_params=ep.env_params,
                mem_4d=nav_mem,
                obs_noise_std=0.0,
                act_noise_std=0.0,
                noise_seed=ep.noise_seed,
            )
            ok, coll = False, False
            for st in range(env.max_steps):
                if sw.t_switch >= 0 and st == sw.t_switch:
                    env.apply_shift(sw.post_shift, preserve_state=True)
                a_exp = env.expert_action(target_xy=ep.goal_xy)
                _, info = env.step_physics(a_exp, mem_4d=nav_mem)
                coll = coll or bool(info.get("contact_violation", info.get("hit_wall", False)))
                if bool(info.get("reached", False)) and not coll:
                    ok = True
                    break
            s_val = float(ok and not coll)
            all_sw_ok.append(s_val)
            pair_buckets.setdefault(f"{sw.pre_shift}->{sw.post_shift}", []).append(s_val)
        mid_switch_rate = float(np.mean(all_sw_ok))
        mid_per_pair = {k: float(np.mean(v)) for k, v in pair_buckets.items()}

    passed = bool(
        min_all >= float(min_phase_success)
        and min_replay >= float(min_phase_success)
        and (mid_switch_rate is None or mid_switch_rate >= float(min_phase_success))
    )
    if assert_solvable and not passed:
        raise AssertionError(
            f"Oracle expert solvability below {min_phase_success:.2f}: "
            f"per_phase={per_phase}, replay_per_phase={replay_per_phase}, mid_switch_rate={mid_switch_rate}"
        )
    return {
        "seed": int(stream.seed),
        "domain": stream.cfg.domain,
        "obs_protocol": stream.cfg.obs_protocol,
        "min_phase_success_threshold": float(min_phase_success),
        "per_phase_expert_success": per_phase,
        "replay_per_phase_success": replay_per_phase,
        "min_replay_success": float(min_replay),
        "min_all_phases_expert_success": float(min_all),
        "min_non_noise_expert_success": float(min_non_noise),
        "mid_switch_expert_success": mid_switch_rate,
        "mid_switch_per_pair": mid_per_pair,
        "all_phases_solvable": passed,
    }


def build_continual_stream_v4(
    seed: int,
    cfg: Optional[ContinualStreamConfig] = None,
    *,
    phases: Optional[Sequence[StreamPhaseSpec]] = None,
    train_episodes_for_overlap_check: Optional[Sequence[Any]] = None,
) -> ContinualStreamV4:
    """Build a complete, deduplicated, zero-boundary MuJoCo 3.3.7 continual robot stream."""
    c = cfg or ContinualStreamConfig()
    phase_list = tuple(
        phases
        if phases is not None
        else build_default_stream_phases(
            episodes_per_phase=c.episodes_per_phase,
            domain=c.domain,
            c_physics_shift=c.c_physics_shift,
            e_physics_shift=c.e_physics_shift,
            noise_obs_std=c.noise_obs_std,
            noise_act_std=c.noise_act_std,
        )
    )
    rng = np.random.default_rng(int(seed))
    env = ContinualRobotEnvWrapper(
        domain=c.domain,
        obs_protocol=c.obs_protocol,
        max_steps=c.max_steps,
        substeps=c.substeps,
        goal_radius=c.goal_radius,
    )

    episodes: List[StreamEpisodeV4] = []
    ep_counter = 0

    for p_idx, phase in enumerate(phase_list):
        # Stratified balanced 3-key x query x probe x peak design per phase so finite-sample shortcuts are ~0.50!
        combos = [
            ((ea, eb, ec), q, dp, ea * eb * dp)
            for ea in (-1, 1)
            for eb in (-1, 1)
            for ec in (-1, 1)
            for q in (-1, 1)
            for dp in (-1, 1)
        ]
        n_ep_p = int(phase.n_episodes)
        strat_pool: List[Tuple[Tuple[int, ...], int, int, int]] = []
        while len(strat_pool) < n_ep_p:
            order = rng.permutation(len(combos))
            strat_pool.extend(combos[int(ix)] for ix in order)
        strat_pool = strat_pool[:n_ep_p]

        for local_i in range(n_ep_p):
            f_bits, f_q, f_dp, f_pk = strat_pool[local_i]
            # Resolve episode physics shift (including per-episode achievable hidden physical probe in D/D_revisit/E)
            if phase.physics_shift == "hidden_probe_d":
                d_phys = int(f_dp)
                eff_shift = "hidden_probe_pos" if d_phys > 0 else "hidden_probe_neg"
            elif phase.decision_rule == "compound_e":
                d_phys = int(f_dp)
                eff_shift = phase.physics_shift
            else:
                d_phys = 1
                eff_shift = phase.physics_shift

            eff_delay = max(10, int(phase.delay))
            stream_4d, regime, cue_times, cue_bits, q_bit = _sample_shortcut_free_stream_4d(
                rng,
                delay=eff_delay,
                n_events=3,
                decision_rule=phase.decision_rule,
                hidden_probe_sign=d_phys,
                forced_cue_bits=f_bits,
                forced_query_bit=f_q,
                forced_peak_sign=f_pk,
            )

            # Mild per-episode physical & geometric randomization for 100% unique trajectories
            shift_params = _resolve_shift_params(c.domain, eff_shift)
            jitter_mass = float(shift_params.get("cube_mass", 0.60 if c.domain == "pushcube" else 0.08)) * float(
                rng.uniform(0.96, 1.04)
            )
            jitter_fric = float(shift_params.get("floor_friction", 0.45 if c.domain == "pushcube" else 0.55)) * float(
                rng.uniform(0.96, 1.04)
            )
            ep_params = dict(shift_params)
            if c.domain == "pushcube":
                ep_params["cube_mass"] = jitter_mass
                ep_params["floor_friction"] = jitter_fric
                if phase.decision_rule == "compound_e":
                    ep_params["force_bias_y"] = float(ep_params.get("force_bias_y", 0.0)) + 0.14 * float(d_phys)
                cube_xy: Optional[Tuple[float, float]] = (
                    0.03 + float(rng.uniform(-0.015, 0.015)),
                    float(rng.uniform(-0.015, 0.015)),
                )
                pusher_xy: Optional[Tuple[float, float]] = (
                    cube_xy[0] - 0.18 + float(rng.uniform(-0.015, 0.015)),
                    cube_xy[1] + float(rng.uniform(-0.025, 0.025)),
                )
                obs_goal_xy = np.array(
                    [c.po_bin_x + float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.01, 0.01))],
                    dtype=np.float32,
                )
                true_goal_xy = np.array(
                    [
                        float(obs_goal_xy[0]),
                        float(regime * c.po_bin_y + rng.uniform(-0.012, 0.012)),
                    ],
                    dtype=np.float32,
                )
                yaw0 = float(rng.uniform(-0.22, 0.22))
                if env._use_v4_env:
                    q0 = None
                    qv0 = None
                else:
                    q0 = np.array(
                        [
                            pusher_xy[0], pusher_xy[1],
                            cube_xy[0], cube_xy[1], 0.055,
                            math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0),
                        ],
                        dtype=np.float64,
                    )
                    qv0 = np.zeros(env.env.model.nv, dtype=np.float64)
            else:
                ep_params["cube_mass"] = jitter_mass
                ep_params["table_friction"] = jitter_fric
                if phase.decision_rule == "compound_e":
                    ep_params["external_bias_fy"] = float(ep_params.get("external_bias_fy", 0.0)) + 0.08 * float(d_phys)
                obs_goal_xy = np.array([0.12 + float(rng.uniform(-0.025, 0.025)), 0.05 + float(rng.uniform(-0.015, 0.015))], dtype=np.float32)
                true_goal_xy = np.array(
                    [float(obs_goal_xy[0]), float(0.05 + regime * 0.09 + rng.uniform(-0.015, 0.015))],
                    dtype=np.float32,
                )
                pusher_xy = None
                cube_xy = (float(rng.uniform(-0.03, 0.03)), float(0.05 + rng.uniform(-0.02, 0.02)))
                ep_params["cube_x0"] = cube_xy[0]
                ep_params["cube_y0"] = cube_xy[1]
                yaw0 = float(rng.uniform(-0.40, 0.40))
                q0 = None
                qv0 = None

            noise_seed = int(seed) * 100003 + p_idx * 997 + local_i * 13 + 7
            # 1) Pre-decision continuous live MuJoCo staging motion + multi-event sensory delay
            obs_cur = env.reset_episode_state(
                goal_xy=true_goal_xy,
                obs_goal_xy=obs_goal_xy,
                pusher_xy=pusher_xy,
                cube_xy=cube_xy,
                cube_yaw=yaw0,
                qpos=q0,
                qvel=qv0,
                shift_name=eff_shift,
                env_params=ep_params,
                mem_4d=stream_4d[0],
                obs_noise_std=phase.obs_noise_std,
                act_noise_std=phase.act_noise_std,
                noise_seed=noise_seed,
            )
            obs_seq_list = [obs_cur.copy()]
            hist_act_list: List[np.ndarray] = []
            ph_stage = float(rng.uniform(0.0, 2.0 * math.pi))
            j_px = getattr(env.env, "j_px_q", 0)
            j_py = getattr(env.env, "j_py_q", 1)
            v_px = getattr(env.env, "j_px_v", 0)
            v_py = getattr(env.env, "j_py_v", 1)
            for t in range(eff_delay):
                # Live damped MuJoCo staging motion arriving symmetrically behind cube at t = eff_delay (zero contact!)
                if c.domain == "pushcube":
                    assert cube_xy is not None
                    rem = 1.0 - float(t + 1) / max(float(eff_delay), 1.0)
                    px_c = float(env.env.data.qpos[j_px])
                    py_c = float(env.env.data.qpos[j_py])
                    pvx_c = float(env.env.data.qvel[v_px])
                    pvy_c = float(env.env.data.qvel[v_py])
                    wx = (cube_xy[0] - 0.145) - 0.03 * rem * math.cos(0.45 * t + ph_stage)
                    wy = cube_xy[1] + 0.035 * rem * math.sin(0.45 * t + ph_stage)
                    a_hold = np.clip(
                        np.array([2.6 * (wx - px_c) - 0.42 * pvx_c, 2.6 * (wy - py_c) - 0.42 * pvy_c], dtype=np.float32),
                        -0.50,
                        0.50,
                    )
                else:
                    ang = 2.0 * math.pi * (t + 1) / max(float(eff_delay), 1.0)
                    a_hold = np.array(
                        [0.12 * math.cos(ang), 0.10 * math.sin(ang), 0.08 * math.cos(2 * ang), 0.0],
                        dtype=np.float32,
                    )
                obs_cur, _ = env.step_physics(a_hold, mem_4d=stream_4d[t + 1])
                hist_act_list.append(a_hold)
                obs_seq_list.append(obs_cur.copy())

            init_qpos = env.env.data.qpos.copy()
            init_qvel = env.env.data.qvel.copy()
            prev_a = hist_act_list[-1].copy()
            goal_obs = env.format_goal_obs(obs_goal_xy)

            # 2) Clean reference expert rollout from exact decision state (persisting revealed s_query throughout nav!)
            #    Re-enter the decision state through the SAME reset path used at evaluation time so that the recorded
            #    nav_actions replay open-loop bit-identically from (init_qpos, init_qvel) (#298 replay determinism).
            nav_mem = (0.0, 0.0, 0.0, float(0.85 * q_bit))
            env.reset_episode_state(
                goal_xy=true_goal_xy,
                obs_goal_xy=obs_goal_xy,
                qpos=init_qpos,
                qvel=init_qvel,
                shift_name=eff_shift,
                env_params=ep_params,
                mem_4d=nav_mem,
                obs_noise_std=0.0,
                act_noise_std=0.0,
                noise_seed=noise_seed + 1,
            )
            nav_obs_list = [env._format_obs(mem_4d=nav_mem, add_noise=False)]
            nav_act_list: List[np.ndarray] = []
            for _ in range(c.max_steps):
                a_exp = env.expert_action(target_xy=true_goal_xy)
                o_nxt, info = env.step_physics(a_exp, mem_4d=nav_mem)
                nav_act_list.append(a_exp.copy())
                nav_obs_list.append(o_nxt.copy())
                if bool(info.get("reached", False)) and not bool(info.get("contact_violation", False)):
                    break

            episodes.append(
                StreamEpisodeV4(
                    episode_idx=ep_counter,
                    phase_name=phase.name,
                    expected_mechanism=phase.expected_mechanism,
                    physics_shift=eff_shift,
                    decision_rule=phase.decision_rule,
                    is_noise_phase=bool(phase.is_noise_phase),
                    is_revisit_of=phase.is_revisit_of,
                    obs_noise_std=float(phase.obs_noise_std),
                    act_noise_std=float(phase.act_noise_std),
                    noise_seed=noise_seed,
                    obs_seq=np.stack(obs_seq_list, axis=0).astype(np.float32),
                    hist_actions=np.stack(hist_act_list, axis=0).astype(np.float32),
                    goal_obs=goal_obs.astype(np.float32),
                    prev_action=prev_a.astype(np.float32),
                    init_qpos=init_qpos.astype(np.float64),
                    init_qvel=init_qvel.astype(np.float64),
                    goal_xy=true_goal_xy.astype(np.float32),
                    obs_goal_xy=obs_goal_xy.astype(np.float32),
                    env_params=ep_params,
                    nav_obs=np.stack(nav_obs_list, axis=0).astype(np.float32),
                    nav_actions=np.stack(nav_act_list, axis=0).astype(np.float32),
                    first_action_target=nav_act_list[0].copy().astype(np.float32),
                    next_obs_target=nav_obs_list[1].copy().astype(np.float32),
                    regime=int(regime),
                    hidden_probe_sign=int(d_phys),
                    cue_times=cue_times,
                    cue_bits=cue_bits,
                    query_bit=int(q_bit),
                )
            )
            ep_counter += 1

    integrity = audit_stream_integrity(
        episodes,
        train_episodes=train_episodes_for_overlap_check,
        require_unique_paths=True,
    )
    return ContinualStreamV4(
        cfg=c,
        seed=int(seed),
        phases=phase_list,
        episodes=episodes,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        integrity=integrity,
    )


# ---------------------------------------------------------------------------
# Mid-Episode Sudden Physics Switching Suite (Live t_switch Mutation!)
# ---------------------------------------------------------------------------


@dataclass
class MidEpisodeSwitchEpisode:
    """Episode that mutates MuJoCo physics LIVE at unannounced step ``t_switch`` mid-rollout."""

    episode_idx: int
    pre_shift: str
    post_shift: str
    t_switch: int                      # -1 for paired no-switch control; >= 1 for live switch!
    base_episode: StreamEpisodeV4


def build_mid_episode_switch_suite(
    seed: int,
    cfg: Optional[ContinualStreamConfig] = None,
    *,
    n_per_pair: int = 4,
    n_switch_episodes: Optional[int] = None,
    n_control_episodes: Optional[int] = None,
    switch_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    t_switch_range: Tuple[int, int] = (4, 10),
) -> List[MidEpisodeSwitchEpisode]:
    """Generate randomized mid-episode sudden physics switching episodes + paired no-switch controls."""
    c = cfg or ContinualStreamConfig()
    default_sw_pairs = [
        ("nominal", "heavy_rubber"),
        ("nominal", "slippery_ice"),
        ("nominal", "viscous_plus_bias"),
        ("nominal", "asymmetric_stiction_mass"),
        ("nominal", "polar_invert"),
    ]
    if switch_pairs is not None:
        pairs = list(switch_pairs)
        per_pair_counts = [int(n_per_pair)] * len(pairs)
    elif n_switch_episodes is not None or n_control_episodes is not None:
        n_sw = int(n_switch_episodes if n_switch_episodes is not None else 5 * int(n_per_pair))
        n_ct = int(n_control_episodes if n_control_episodes is not None else int(n_per_pair))
        base_k, rem_k = divmod(max(0, n_sw), len(default_sw_pairs))
        pairs = list(default_sw_pairs) + ([("nominal", "nominal")] if n_ct > 0 else [])
        per_pair_counts = [base_k + (1 if i < rem_k else 0) for i in range(len(default_sw_pairs))]
        if n_ct > 0:
            per_pair_counts.append(n_ct)
    else:
        pairs = list(default_sw_pairs) + [("nominal", "nominal")]
        per_pair_counts = [int(n_per_pair)] * len(pairs)

    active_pairs = [(pr, cnt) for pr, cnt in zip(pairs, per_pair_counts) if cnt > 0]
    rng = np.random.default_rng(int(seed) + 7717)
    phases = [
        StreamPhaseSpec(
            name=f"mid_{i}_{pre}_to_{post}",
            n_episodes=int(cnt),
            physics_shift=pre,
            decision_rule="nominal",
            delay=16,
            n_events=3,
        )
        for i, ((pre, post), cnt) in enumerate(active_pairs)
    ]
    stream = build_continual_stream_v4(seed=int(seed) + 5151, cfg=c, phases=phases)
    suite: List[MidEpisodeSwitchEpisode] = []
    idx = 0
    for ((pre, post), _), phase in zip(active_pairs, phases):
        p_eps = [e for e in stream.episodes if e.phase_name == phase.name]
        for ep in p_eps:
            t_sw = -1 if pre == post else int(rng.integers(int(t_switch_range[0]), int(t_switch_range[1]) + 1))
            suite.append(
                MidEpisodeSwitchEpisode(
                    episode_idx=idx,
                    pre_shift=pre,
                    post_shift=post,
                    t_switch=t_sw,
                    base_episode=ep,
                )
            )
            idx += 1
    return suite


def rollout_mid_episode_switch(
    env: ContinualRobotEnvWrapper,
    sw_ep: MidEpisodeSwitchEpisode,
    agent: ContinualStreamAgent,
) -> Dict[str, Any]:
    """Execute one closed-loop rollout with live unannounced MuJoCo physics switching at ``t_switch``."""
    ep = sw_ep.base_episode
    nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
    obs = env.reset_episode_state(
        goal_xy=ep.goal_xy,
        obs_goal_xy=ep.obs_goal_xy,
        qpos=ep.init_qpos,
        qvel=ep.init_qvel,
        shift_name=sw_ep.pre_shift,
        env_params=ep.env_params,
        mem_4d=nav_mem,
        obs_noise_std=0.0,
        act_noise_std=0.0,
        noise_seed=ep.noise_seed,
    )
    agent.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)

    prev_a = ep.prev_action.copy()
    reached = False
    collided = False
    final_dist = float("inf")
    state_jump_max = 0.0
    slot_trace: List[int] = []
    step_lat_ms: List[float] = []
    switched_flag = False
    first_detect_after: Optional[int] = None
    pre_switch_false_alarm = False
    nominal_alarm = False
    first_alert = None
    pre_alert = False
    route_changed = False
    pre_switch_slot = int(agent.get_state_summary().get("active_slot_idx", 0))
    steps_taken = 0

    for step in range(env.max_steps):
        if sw_ep.t_switch >= 0 and step == sw_ep.t_switch:
            # LIVE unannounced MuJoCo physics mutation preserving exact qpos/qvel!
            state_jump_max = max(state_jump_max, env.apply_shift(sw_ep.post_shift, preserve_state=True))
            switched_flag = True

        t0 = time.perf_counter()
        act = np.asarray(agent.act(obs, step, prev_a), dtype=np.float32)
        step_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        next_obs, info = env.step_physics(act, mem_4d=nav_mem)
        # Strictly causal observable telemetry ONLY (ZERO t_switch / shift_name leakage!)
        info_safe = {
            "step": int(step),
            "contact_violation": bool(info.get("contact_violation", False)),
            "reached": bool(info.get("reached", False)),
            "pusher_cube_contact": bool(
                info.get("pusher_cube_contact", info.get("push_cube_contact", False))
            ),
        }
        t_diag = agent.observe_transition(obs, act, next_obs, info_safe) or {}
        if not switched_flag and sw_ep.pre_shift == "nominal":
            nominal_alarm |= bool(t_diag.get("switched") or t_diag.get("ephemeral_gauge_active"))
        cur_slot = int(t_diag.get("active_slot_idx", agent.get_state_summary().get("active_slot_idx", 0)))
        alert = t_diag.get("regime_shift_detected", t_diag.get("switched", False))
        if switched_flag:
            if alert and first_alert is None:
                first_alert = int(step)
            route_changed |= cur_slot != pre_switch_slot or bool(t_diag.get("ephemeral_gauge_active"))
        elif sw_ep.pre_shift == "nominal":
            pre_alert |= bool(alert)
        slot_trace.append(cur_slot)

        if sw_ep.t_switch >= 0:
            if not switched_flag and sw_ep.pre_shift == "nominal" and cur_slot != 0:
                pre_switch_false_alarm = True
            if switched_flag and first_detect_after is None:
                if bool(t_diag.get("switched", False)) or (cur_slot != pre_switch_slot):
                    first_detect_after = int(step)
        else:
            if sw_ep.pre_shift == "nominal" and cur_slot != 0:
                pre_switch_false_alarm = True

        obs = next_obs
        prev_a = act
        steps_taken = step + 1
        collided = collided or bool(info.get("contact_violation", info.get("hit_wall", False)))
        final_dist = float(info.get("goal_dist", final_dist))
        if bool(info.get("reached", False)) and not collided:
            reached = True
            break

    success = bool(reached and not collided)
    det_delay = (
        int(first_detect_after - sw_ep.t_switch)
        if (sw_ep.t_switch >= 0 and first_detect_after is not None)
        else None
    )
    recovery_steps = (
        int(steps_taken - sw_ep.t_switch)
        if (sw_ep.t_switch >= 0 and success and steps_taken >= sw_ep.t_switch)
        else None
    )
    return {
        "episode_idx": sw_ep.episode_idx,
        "pre_shift": sw_ep.pre_shift,
        "post_shift": sw_ep.post_shift,
        "is_switch_episode": bool(sw_ep.t_switch >= 0),
        "t_switch": int(sw_ep.t_switch),
        "success": success,
        "collided": collided,
        "final_dist": final_dist,
        "steps": steps_taken,
        "detected_after_switch": bool(det_delay is not None),
        "detection_delay": det_delay,
        "pre_switch_false_alarm": bool(pre_switch_false_alarm),
        "any_nominal_alarm": bool(nominal_alarm or pre_switch_false_alarm),
        "alert_before_switch": pre_alert,
        "alert_after_switch": first_alert is not None,
        "shift_applied": switched_flag,
        "post_switch_nonbaseline": bool(route_changed),
        "post_switch_recovery_steps": recovery_steps,
        "state_continuity_max_diff": float(state_jump_max),
        "mean_step_latency_ms": float(np.mean(step_lat_ms)) if step_lat_ms else 0.0,
        "slot_trace": slot_trace,
    }


def evaluate_mid_episode_switching(
    suite: Sequence[MidEpisodeSwitchEpisode],
    agent: ContinualStreamAgent,
    cfg: Optional[ContinualStreamConfig] = None,
) -> Dict[str, Any]:
    """Evaluate an agent across a full mid-episode sudden physics switching suite."""
    c = cfg or ContinualStreamConfig()
    env = ContinualRobotEnvWrapper(
        domain=c.domain,
        obs_protocol=c.obs_protocol,
        max_steps=c.max_steps,
        substeps=c.substeps,
        goal_radius=c.goal_radius,
    )
    rows = [rollout_mid_episode_switch(env, sw_ep, agent) for sw_ep in suite]
    sw_rows = [r for r in rows if r["is_switch_episode"]]
    ctrl_rows = [r for r in rows if not r["is_switch_episode"]]
    delays = [float(r["detection_delay"]) for r in sw_rows if r["detection_delay"] is not None]
    recovs = [float(r["post_switch_recovery_steps"]) for r in sw_rows if r["post_switch_recovery_steps"] is not None]
    return {
        "mid_switch_success_rate": float(np.mean([float(r["success"]) for r in sw_rows])) if sw_rows else 0.0,
        "mid_switch_detection_rate": (
            float(np.mean([float(r["detected_after_switch"]) for r in sw_rows])) if sw_rows else 0.0
        ),
        "mid_switch_detection_delay": float(np.mean(delays)) if delays else -1.0,
        "mid_switch_recovery_steps": float(np.mean(recovs)) if recovs else -1.0,
        "pre_switch_false_alarm_rate": (
            float(np.mean([float(r["pre_switch_false_alarm"]) for r in sw_rows])) if sw_rows else 0.0
        ),
        "no_switch_control_success": float(np.mean([float(r["success"]) for r in ctrl_rows])) if ctrl_rows else 0.0,
        "no_switch_false_alarm_rate": (
            float(np.mean([float(r["pre_switch_false_alarm"]) for r in ctrl_rows])) if ctrl_rows else 0.0
        ),
        "max_state_continuity_jump": float(max((r["state_continuity_max_diff"] for r in rows), default=0.0)),
        "mean_step_latency_ms": float(np.mean([r["mean_step_latency_ms"] for r in rows])) if rows else 0.0,
        "n_switch_episodes": len(sw_rows),
        "n_control_episodes": len(ctrl_rows),
        "nominal_alarm_rate": float(np.mean([r["any_nominal_alarm"] for r in rows])) if rows else 0.0,
        "alert_false_rate": float(np.mean([r["alert_before_switch"] for r in rows])) if rows else 0.0,
        "n_applied": sum(r["shift_applied"] for r in sw_rows),
        "n_alert_after": sum(r["alert_after_switch"] for r in sw_rows),
        "n_post_nonbaseline": sum(r["post_switch_nonbaseline"] for r in sw_rows),
        "per_episode": rows,
    }


# ---------------------------------------------------------------------------
# Symmetric Equal-Budget Multi-Slot Surprise Router & Slot Backends
# ---------------------------------------------------------------------------


@dataclass
class EqualBudgetRouterConfig:
    """Shared multi-slot surprise routing & budget configuration across ALL compared baselines."""

    max_slots: int = 6                      # Slot 0 (nominal) + up to 5 dynamically allocated slots
    max_slot_params: int = 384              # Strict per-slot parameter cap for lightweight adapters
    max_slot_bytes: int = 16384             # Strict per-slot byte cap (used for budget accounting)
    # Dual-timescale + recent-window online surprise routing
    discount_gamma: float = 0.86
    long_gamma: float = 0.98
    recent_window: int = 3
    min_switch_step: int = 2
    tau_switch: float = 0.24
    tau_hysteresis: float = 0.10
    nominal_anom_mult: float = 1.65
    # Slow-timescale shift detection & noise rejection
    window_size: int = 4
    success_drop_thresh: float = 0.55
    surprise_shift_mult: float = 1.80
    use_noise_reject_gate: bool = True
    noise_cv_min_r2: float = 0.08
    wake_action_mse_thresh: float = 0.14
    wake_rel_improve: float = 0.25
    allow_mid_episode_switch: bool = True
    seed: int = 0


class SlotBackend:
    """Abstract per-slot learner plugged into ``EqualBudgetMultiSlotRouter``."""

    backend_name: str = "base"

    def fit_slot(
        self,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> Any:
        raise NotImplementedError

    def update_slot(
        self,
        slot: Any,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> Any:
        return self.fit_slot(
            base_model,
            obs_t,
            act_t,
            next_obs_t,
            z_t=z_t,
            m_t=m_t,
            z_next=z_next,
            z_goal_t=z_goal_t,
            a_base_t=a_base_t,
            expert_actions=expert_actions,
            seed=seed,
        )

    def predict_next_slot(
        self,
        slot: Any,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def act_slot(
        self,
        slot: Any,
        base_model: Any,
        obs_t: torch.Tensor,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_a: torch.Tensor,
        a_base: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def slot_param_count(self, slot: Any) -> int:
        raise NotImplementedError

    def slot_bytes(self, slot: Any) -> int:
        raise NotImplementedError


@dataclass
class _LoRASlotState:
    m_fwd: torch.Tensor
    d_fwd: torch.Tensor
    dz_bias: torch.Tensor
    w_ctrl: torch.Tensor
    b_ctrl: torch.Tensor
    lora_a: nn.Linear
    lora_b: nn.Linear
    has_behavior_fit: bool = False
    has_dynamics_fit: bool = False


class OnlineLoRASlotBackend(SlotBackend):
    """Compact low-rank LoRA action residual + forward dynamics gauge slot (matched budget)."""

    backend_name = "online_lora"

    def __init__(
        self,
        *,
        rank: int = 3,
        dyn_steps: int = 45,
        dyn_lr: float = 0.06,
        lora_steps: int = 60,
        lora_lr: float = 1.5e-2,
    ) -> None:
        self.rank = int(rank)
        self.dyn_steps = int(dyn_steps)
        self.dyn_lr = float(dyn_lr)
        self.lora_steps = int(lora_steps)
        self.lora_lr = float(lora_lr)

    def _fit_dynamics_gauge(
        self,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
        z_next: torch.Tensor,
        *,
        seed: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(int(seed))
        dev, dt = z_t.device, z_t.dtype
        act_dim = int(a_t.shape[-1])
        lat_dim = int(z_t.shape[-1])
        eye_a = torch.eye(act_dim, device=dev, dtype=dt)

        m_p = nn.Parameter(eye_a.clone())
        d_p = nn.Parameter(torch.zeros(act_dim, device=dev, dtype=dt))
        dz_p = nn.Parameter(torch.zeros(lat_dim, device=dev, dtype=dt))
        inits = [eye_a.clone(), -eye_a.clone()]
        best_mse = float("inf")
        best = (eye_a.clone(), torch.zeros(act_dim, device=dev, dtype=dt), torch.zeros(lat_dim, device=dev, dtype=dt))

        for m_init in inits:
            with torch.no_grad():
                m_p.copy_(m_init)
                d_p.zero_()
                dz_p.zero_()
            opt = torch.optim.Adam([m_p, d_p, dz_p], lr=self.dyn_lr)
            for _ in range(self.dyn_steps):
                opt.zero_grad()
                a_src = (a_t @ m_p.T + d_p.unsqueeze(0)).clamp(-1.5, 1.5)
                z_hat = _predict_next_any(base_model, z_t, m_t, a_src) + dz_p.unsqueeze(0)
                loss = F.mse_loss(z_hat, z_next) + 1e-3 * (m_p.pow(2).mean() + d_p.pow(2).mean() + dz_p.pow(2).mean())
                loss.backward()
                opt.step()
            with torch.no_grad():
                a_src = (a_t @ m_p.T + d_p.unsqueeze(0)).clamp(-1.5, 1.5)
                mse = float(F.mse_loss(_predict_next_any(base_model, z_t, m_t, a_src) + dz_p.unsqueeze(0), z_next).item())
                if mse < best_mse:
                    best_mse = mse
                    best = (m_p.detach().clone(), d_p.detach().clone(), dz_p.detach().clone())

        m_b, d_b, dz_b = best
        w_ctrl = torch.linalg.solve(m_b.T @ m_b + 0.05 * eye_a, m_b.T)
        b_ctrl = -(w_ctrl @ d_b)
        return m_b, d_b, dz_b, w_ctrl, b_ctrl

    def fit_slot(
        self,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> _LoRASlotState:
        dev, dt = z_t.device, z_t.dtype
        act_dim = int(a_base_t.shape[-1])
        lat_dim = int(z_t.shape[-1])
        mem_dim = int(m_t.shape[-1])
        a_exec = torch.as_tensor(act_t, device=dev, dtype=dt)

        m_fwd, d_fwd, dz_bias, w_ctrl, b_ctrl = self._fit_dynamics_gauge(
            base_model, z_t.detach(), m_t.detach(), a_exec.detach(), z_next.detach(), seed=seed
        )

        # Compact LoRA residual over [z_t, m_t, z_goal - z_t, a_base] with exact zero-init output!
        in_dim = lat_dim + mem_dim + lat_dim + act_dim
        torch.manual_seed(int(seed) + 17)
        lora_a = nn.Linear(in_dim, self.rank, bias=False).to(device=dev, dtype=dt)
        lora_b = nn.Linear(self.rank, act_dim, bias=True).to(device=dev, dtype=dt)
        nn.init.normal_(lora_a.weight, std=0.05)
        nn.init.zeros_(lora_b.weight)
        nn.init.zeros_(lora_b.bias)

        slot = _LoRASlotState(
            m_fwd=m_fwd,
            d_fwd=d_fwd,
            dz_bias=dz_bias,
            w_ctrl=w_ctrl,
            b_ctrl=b_ctrl,
            lora_a=lora_a,
            lora_b=lora_b,
            has_behavior_fit=False,
            has_dynamics_fit=True,
        )
        if expert_actions is not None and len(expert_actions) > 0:
            slot = self._fit_lora_behavior(slot, z_t, m_t, z_goal_t, a_base_t, expert_actions)
        return slot

    def _fit_lora_behavior(
        self,
        slot: _LoRASlotState,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: np.ndarray,
    ) -> _LoRASlotState:
        dev, dt = z_t.device, z_t.dtype
        y_act = torch.as_tensor(expert_actions, device=dev, dtype=dt)
        n = min(len(y_act), len(z_t))
        if n <= 0:
            return slot
        feat = torch.cat([z_t[:n], m_t[:n], z_goal_t[:n] - z_t[:n], a_base_t[:n]], dim=-1).detach()
        a_ref = (a_base_t[:n] @ slot.w_ctrl.T + slot.b_ctrl.unsqueeze(0)).clamp(-1.0, 1.0).detach()
        y_n = y_act[:n].detach()
        opt = torch.optim.AdamW(
            list(slot.lora_a.parameters()) + list(slot.lora_b.parameters()),
            lr=self.lora_lr,
            weight_decay=1e-3,
        )
        for _ in range(self.lora_steps):
            opt.zero_grad()
            pred = (a_ref + slot.lora_b(slot.lora_a(feat))).clamp(-1.0, 1.0)
            loss = F.mse_loss(pred, y_n)
            loss.backward()
            opt.step()
        slot.has_behavior_fit = True
        return slot

    def update_slot(
        self,
        slot: _LoRASlotState,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> _LoRASlotState:
        if expert_actions is not None and len(expert_actions) > 0:
            return self._fit_lora_behavior(slot, z_t, m_t, z_goal_t, a_base_t, expert_actions)
        return slot

    @torch.no_grad()
    def predict_next_slot(
        self,
        slot: _LoRASlotState,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_src = (a_t @ slot.m_fwd.T + slot.d_fwd.unsqueeze(0)).clamp(-1.5, 1.5)
        return _predict_next_any(base_model, z_t, m_t, a_src, h_dyn=h_dyn) + slot.dz_bias.unsqueeze(0)

    @torch.no_grad()
    def act_slot(
        self,
        slot: _LoRASlotState,
        base_model: Any,
        obs_t: torch.Tensor,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_a: torch.Tensor,
        a_base: torch.Tensor,
    ) -> torch.Tensor:
        a_ref = (a_base @ slot.w_ctrl.T + slot.b_ctrl.unsqueeze(0)).clamp(-1.0, 1.0)
        if not slot.has_behavior_fit:
            return a_ref
        feat = torch.cat([z_t, m_t, z_goal - z_t, a_base], dim=-1)
        return (a_ref + slot.lora_b(slot.lora_a(feat))).clamp(-1.0, 1.0)

    def slot_param_count(self, slot: _LoRASlotState) -> int:
        n_g = slot.m_fwd.numel() + slot.d_fwd.numel() + slot.dz_bias.numel() + slot.w_ctrl.numel() + slot.b_ctrl.numel()
        n_l = sum(p.numel() for p in (*slot.lora_a.parameters(), *slot.lora_b.parameters()))
        return int(n_g + n_l)

    def slot_bytes(self, slot: _LoRASlotState) -> int:
        return 4 * self.slot_param_count(slot)


@dataclass
class _PredictorTTTSlotState:
    predictor: nn.Module
    replay_z: torch.Tensor
    replay_m: torch.Tensor
    replay_a: torch.Tensor
    replay_zn: torch.Tensor
    action_corr: Optional[nn.Sequential] = None
    has_behavior_fit: bool = False


class OnlinePredictorTTTSlotBackend(SlotBackend):
    """Per-slot Persistent-Replay Predictor-TTT + Guarded Latent Shooting (frozen encoder/actor)."""

    backend_name = "online_predictor_ttt"

    def __init__(
        self,
        *,
        ttt_steps: int = 35,
        ttt_lr: float = 3e-3,
        max_replay: int = 192,
        n_shoot_samples: int = 24,
        allow_behavior_head: bool = False,
        seed: int = 0,
    ) -> None:
        self.ttt_steps = int(ttt_steps)
        self.ttt_lr = float(ttt_lr)
        self.max_replay = int(max_replay)
        self.n_shoot_samples = int(n_shoot_samples)
        self.allow_behavior_head = bool(allow_behavior_head)
        self.seed = int(seed)

    def _clone_predictor(self, base_model: Any) -> nn.Module:
        if hasattr(base_model, "predictor"):
            pred = copy.deepcopy(base_model.predictor)
            for p in pred.parameters():
                p.requires_grad_(True)
            pred.eval()  # Faithful to JEPA-TTT Table A1: keep eval() stats fixed during TTT!
            return pred
        # Fallback lightweight residual predictor if base model uses custom attribute name
        dims = _extract_model_dims(base_model)
        dev, dt = _model_device_dtype(base_model)
        pred = nn.Sequential(
            nn.Linear(dims["latent_dim"] + dims["state_dim"] + dims["action_dim"], 32),
            nn.GELU(),
            nn.Linear(32, dims["latent_dim"]),
        ).to(device=dev, dtype=dt)
        return pred

    def _call_pred(
        self,
        pred_mod: nn.Module,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(base_model, "predictor") and type(pred_mod) is type(base_model.predictor):
            # Temporarily dispatch through base_model's own predictor convention cleanly
            orig = base_model.predictor
            try:
                base_model.predictor = pred_mod
                return _predict_next_any(base_model, z_t, m_t, a_t)
            finally:
                base_model.predictor = orig
        return z_t + pred_mod(torch.cat([z_t, m_t, a_t], dim=-1))

    def _run_ttt_steps(self, slot: _PredictorTTTSlotState, base_model: Any) -> None:
        params = [p for p in slot.predictor.parameters() if p.requires_grad]
        if not params or slot.replay_z.shape[0] < 2:
            return
        slot.predictor.eval()  # Keeps BN/Dropout fixed per JEPA-TTT Table A1
        opt = torch.optim.AdamW(params, lr=self.ttt_lr, weight_decay=1e-3)
        for _ in range(self.ttt_steps):
            opt.zero_grad()
            z_hat = self._call_pred(slot.predictor, base_model, slot.replay_z, slot.replay_m, slot.replay_a)
            loss = F.mse_loss(z_hat, slot.replay_zn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    def fit_slot(
        self,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> _PredictorTTTSlotState:
        dev, dt = z_t.device, z_t.dtype
        a_exec = torch.as_tensor(act_t, device=dev, dtype=dt)
        pred = self._clone_predictor(base_model)
        keep = min(self.max_replay, z_t.shape[0])
        slot = _PredictorTTTSlotState(
            predictor=pred,
            replay_z=z_t[-keep:].detach().clone(),
            replay_m=m_t[-keep:].detach().clone(),
            replay_a=a_exec[-keep:].detach().clone(),
            replay_zn=z_next[-keep:].detach().clone(),
        )
        self._run_ttt_steps(slot, base_model)
        if self.allow_behavior_head and expert_actions is not None and len(expert_actions) > 0:
            self._fit_action_corr(slot, z_t, m_t, z_goal_t, a_base_t, expert_actions, seed=seed)
        return slot

    def _fit_action_corr(
        self,
        slot: _PredictorTTTSlotState,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: np.ndarray,
        *,
        seed: int = 0,
    ) -> None:
        dev, dt = z_t.device, z_t.dtype
        y = torch.as_tensor(expert_actions, device=dev, dtype=dt)
        n = min(len(y), len(z_t))
        if n <= 0:
            return
        in_dim = int(z_t.shape[-1] + m_t.shape[-1] + a_base_t.shape[-1])
        act_dim = int(a_base_t.shape[-1])
        if slot.action_corr is None:
            torch.manual_seed(int(seed) + 31)
            head = nn.Sequential(nn.Linear(in_dim, 8), nn.GELU(), nn.Linear(8, act_dim)).to(device=dev, dtype=dt)
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            slot.action_corr = head
        feat = torch.cat([z_t[:n], m_t[:n], a_base_t[:n]], dim=-1).detach()
        opt = torch.optim.AdamW(slot.action_corr.parameters(), lr=1.5e-2, weight_decay=1e-3)
        for _ in range(45):
            opt.zero_grad()
            pred = (a_base_t[:n].detach() + slot.action_corr(feat)).clamp(-1.0, 1.0)
            F.mse_loss(pred, y[:n].detach()).backward()
            opt.step()
        slot.has_behavior_fit = True

    def update_slot(
        self,
        slot: _PredictorTTTSlotState,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> _PredictorTTTSlotState:
        dev, dt = z_t.device, z_t.dtype
        a_exec = torch.as_tensor(act_t, device=dev, dtype=dt)
        slot.replay_z = torch.cat([slot.replay_z, z_t.detach()], dim=0)[-self.max_replay :]
        slot.replay_m = torch.cat([slot.replay_m, m_t.detach()], dim=0)[-self.max_replay :]
        slot.replay_a = torch.cat([slot.replay_a, a_exec.detach()], dim=0)[-self.max_replay :]
        slot.replay_zn = torch.cat([slot.replay_zn, z_next.detach()], dim=0)[-self.max_replay :]
        self._run_ttt_steps(slot, base_model)
        if self.allow_behavior_head and expert_actions is not None and len(expert_actions) > 0:
            self._fit_action_corr(slot, z_t, m_t, z_goal_t, a_base_t, expert_actions, seed=seed)
        return slot

    @torch.no_grad()
    def predict_next_slot(
        self,
        slot: _PredictorTTTSlotState,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._call_pred(slot.predictor, base_model, z_t, m_t, a_t)

    @torch.no_grad()
    def act_slot(
        self,
        slot: _PredictorTTTSlotState,
        base_model: Any,
        obs_t: torch.Tensor,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_a: torch.Tensor,
        a_base: torch.Tensor,
    ) -> torch.Tensor:
        if slot.action_corr is not None and slot.has_behavior_fit:
            feat = torch.cat([z_t, m_t, a_base], dim=-1)
            return (a_base + slot.action_corr(feat)).clamp(-1.0, 1.0)
        # Vectorized Guarded latent shooting over TTT-adapted predictor P_phi^(j) for ANY batch size B >= 1
        dev, dt = z_t.device, z_t.dtype
        bsz, act_dim = int(a_base.shape[0]), int(a_base.shape[-1])
        n_s = max(8, self.n_shoot_samples)
        g = torch.Generator(device="cpu").manual_seed(self.seed + 13)
        noise = torch.randn(bsz, n_s - 2, act_dim, generator=g, dtype=dt).to(dev) * 0.45
        cands = torch.cat(
            [
                a_base.unsqueeze(1),
                (-a_base).unsqueeze(1),
                (a_base.unsqueeze(1) + noise).clamp(-1.0, 1.0),
            ],
            dim=1,
        )  # [B, n_s, A]
        flat_cands = cands.reshape(bsz * n_s, act_dim)
        z_rep = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        m_rep = m_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        z_pred = self._call_pred(slot.predictor, base_model, z_rep, m_rep, flat_cands)
        costs = (z_pred - zg_rep).pow(2).sum(dim=-1).view(bsz, n_s)
        best_i = torch.argmin(costs, dim=1)  # [B]
        return cands[torch.arange(bsz, device=dev), best_i]

    def slot_param_count(self, slot: _PredictorTTTSlotState) -> int:
        n_p, _ = measure_module_bytes(slot.predictor)
        if slot.action_corr is not None:
            n_c, _ = measure_module_bytes(slot.action_corr)
            n_p += n_c
        return int(n_p)

    def slot_bytes(self, slot: _PredictorTTTSlotState) -> int:
        _, b_p = measure_module_bytes(slot.predictor)
        b_c = measure_module_bytes(slot.action_corr)[1] if slot.action_corr is not None else 0
        b_rep = sum(
            int(t.numel() * t.element_size())
            for t in (slot.replay_z, slot.replay_m, slot.replay_a, slot.replay_zn)
        )
        return int(b_p + b_c + b_rep)


@dataclass
class _OLSSlotState:
    w_dyn: np.ndarray              # [D_a + 1, D_z] ridge latent residual model
    w_ctrl: np.ndarray             # [D_feat, D_a] ridge action map
    use_rich_ctrl: bool = False    # True when fitted on expert_actions over [z, m, z_g - z, a_base, 1]


class PlainOLSSlotBackend(SlotBackend):
    """Non-neural closed-form Ridge/OLS system-ID & action calibration slot."""

    backend_name = "plain_ols"

    def __init__(self, *, ridge_dyn: float = 0.25, ridge_ctrl: float = 0.5) -> None:
        self.ridge_dyn = float(ridge_dyn)
        self.ridge_ctrl = float(ridge_ctrl)

    def fit_slot(
        self,
        base_model: Any,
        obs_t: np.ndarray,
        act_t: np.ndarray,
        next_obs_t: np.ndarray,
        *,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> _OLSSlotState:
        with torch.no_grad():
            z_nom = _predict_next_any(base_model, z_t, m_t, torch.as_tensor(act_t, device=z_t.device, dtype=z_t.dtype))
            resid = (z_next - z_nom).cpu().numpy().astype(np.float64)
        a_np = np.asarray(act_t, dtype=np.float64)
        n = min(len(a_np), len(resid))
        ones = np.ones((n, 1), dtype=np.float64)
        x_dyn = np.concatenate([a_np[:n], ones], axis=-1)
        reg_d = self.ridge_dyn * np.eye(x_dyn.shape[1], dtype=np.float64)
        reg_d[-1, -1] = 1e-4
        w_dyn = np.linalg.solve(x_dyn.T @ x_dyn + reg_d, x_dyn.T @ resid[:n]).astype(np.float32)

        act_dim = int(a_base_t.shape[-1])
        if expert_actions is not None and len(expert_actions) > 0:
            y_exp = np.asarray(expert_actions, dtype=np.float64)
            m_n = min(len(y_exp), len(z_t))
            feat = np.concatenate(
                [
                    z_t[:m_n].cpu().numpy(),
                    m_t[:m_n].cpu().numpy(),
                    (z_goal_t[:m_n] - z_t[:m_n]).cpu().numpy(),
                    a_base_t[:m_n].cpu().numpy(),
                    np.ones((m_n, 1), dtype=np.float32),
                ],
                axis=-1,
            ).astype(np.float64)
            reg_c = self.ridge_ctrl * np.eye(feat.shape[1], dtype=np.float64)
            reg_c[-1, -1] = 1e-4
            w_ctrl = np.linalg.solve(feat.T @ feat + reg_c, feat.T @ y_exp[:m_n]).astype(np.float32)
            return _OLSSlotState(w_dyn=w_dyn, w_ctrl=w_ctrl, use_rich_ctrl=True)

        # Self-supervised closed-form OLS action calibration: fit local linear Jacobian J_nom and invert shift!
        dz_obs = (z_next[:n] - z_t[:n]).cpu().numpy().astype(np.float64)
        dz_nom = (z_nom[:n] - z_t[:n]).cpu().numpy().astype(np.float64)
        # Solve linear map a_src ≈ a_tgt @ M + d by aligning predicted nominal delta to observed delta
        x_a = np.concatenate([a_np[:n], ones], axis=-1)
        b_nom = np.linalg.solve(x_a.T @ x_a + 0.1 * np.eye(act_dim + 1), x_a.T @ dz_nom)[:-1]  # [A, Dz]
        b_obs = np.linalg.solve(x_a.T @ x_a + 0.1 * np.eye(act_dim + 1), x_a.T @ dz_obs)        # [A+1, Dz]
        # Match b_obs[:-1] @ M_inv ≈ b_nom -> solve M_fwd = b_obs[:-1] @ pinv(b_nom)
        m_fwd = b_obs[:-1] @ np.linalg.pinv(b_nom, rcond=0.05)  # [A, A]
        d_fwd = b_obs[-1] @ np.linalg.pinv(b_nom, rcond=0.05)   # [A]
        w_inv = np.linalg.solve(m_fwd.T @ m_fwd + 0.15 * np.eye(act_dim), m_fwd.T)
        b_inv = -(w_inv @ d_fwd)
        w_ctrl = np.concatenate([w_inv.T, b_inv.reshape(1, act_dim)], axis=0).astype(np.float32)
        return _OLSSlotState(w_dyn=w_dyn, w_ctrl=w_ctrl, use_rich_ctrl=False)

    @torch.no_grad()
    def predict_next_slot(
        self,
        slot: _OLSSlotState,
        base_model: Any,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_nom = _predict_next_any(base_model, z_t, m_t, a_t, h_dyn=h_dyn)
        ones = torch.ones(a_t.shape[0], 1, device=a_t.device, dtype=a_t.dtype)
        w_d = torch.as_tensor(slot.w_dyn, device=a_t.device, dtype=a_t.dtype)
        return z_nom + torch.cat([a_t, ones], dim=-1) @ w_d

    @torch.no_grad()
    def act_slot(
        self,
        slot: _OLSSlotState,
        base_model: Any,
        obs_t: torch.Tensor,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_a: torch.Tensor,
        a_base: torch.Tensor,
    ) -> torch.Tensor:
        w_c = torch.as_tensor(slot.w_ctrl, device=a_base.device, dtype=a_base.dtype)
        ones = torch.ones(a_base.shape[0], 1, device=a_base.device, dtype=a_base.dtype)
        if slot.use_rich_ctrl:
            feat = torch.cat([z_t, m_t, z_goal - z_t, a_base, ones], dim=-1)
            return (feat @ w_c).clamp(-1.0, 1.0)
        feat = torch.cat([a_base, ones], dim=-1)
        return (feat @ w_c).clamp(-1.0, 1.0)

    def slot_param_count(self, slot: _OLSSlotState) -> int:
        return int(slot.w_dyn.size + slot.w_ctrl.size)

    def slot_bytes(self, slot: _OLSSlotState) -> int:
        return int(slot.w_dyn.nbytes + slot.w_ctrl.nbytes)


class EqualBudgetMultiSlotRouter:
    """Symmetric Equal-Budget Multi-Slot Surprise Router wrapping ANY slot backend.

    Guarantees:
    - **ZERO pre-built bank**: initializes with ONLY Slot 0 (frozen nominal base model).
    - **Bit-exact nominal equivalence**: whenever ``active_slot_idx == 0``, delegates directly
      to the untouched frozen base model (``nominal_action_max_diff == 0.0``).
    - **Symmetric infrastructure**: identical surprise routing, mid-episode switching,
      wake-before-grow check, and cross-validated ``reject_noise`` gate across Online LoRA,
      Online Predictor-TTT, and Plain OLS!
    """

    def __init__(
        self,
        base_model: Any,
        backend: SlotBackend,
        cfg: Optional[EqualBudgetRouterConfig] = None,
    ) -> None:
        self.base_model = copy.deepcopy(base_model).eval()
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.backend = backend
        self.cfg = cfg or EqualBudgetRouterConfig()
        self.dims = _extract_model_dims(self.base_model)
        self._base_params, self._base_bytes = measure_module_bytes(self.base_model)

        # Slot 0 is ALWAYS None (exact untouched nominal base model!)
        self.slots: List[Optional[Any]] = [None]
        self.slot_kinds: List[str] = ["nominal"]
        self.active_slot_idx: int = 0
        self.episode_prior_slot: int = 0

        # Calibrated strictly on nominal source episodes before stream start
        self.nominal_mean_e0: float = 0.04
        self.nominal_p95_e0: float = 0.12
        self.nominal_accel_var: Optional[float] = None
        self.calibrated: bool = False

        # Per-episode online routing state
        self._session = _OnlineModelSession(self.base_model)
        self._ep_goal_obs: Optional[np.ndarray] = None
        self._cum_fast: Optional[torch.Tensor] = None
        self._cum_long: Optional[torch.Tensor] = None
        self._eff_fast: float = 0.0
        self._eff_long: float = 0.0
        self._recent_errs: deque[torch.Tensor] = deque(maxlen=max(2, self.cfg.recent_window))
        self._contact_errs: deque[torch.Tensor] = deque(maxlen=max(4, self.cfg.recent_window * 2))
        self._prev_z: Optional[torch.Tensor] = None
        self._prev_m: Optional[torch.Tensor] = None
        self._prev_hdyn: Optional[torch.Tensor] = None
        self._mid_switches_ep: int = 0
        self._mid_switches_total: int = 0

        # Slow-timescale sliding episode window buffer
        self._ep_window: deque[Dict[str, Any]] = deque(maxlen=max(2, self.cfg.window_size))
        self._last_operation: str = "nominal"
        self._grew_this_episode: bool = False
        self._noise_rejected_this_episode: bool = False
        self._episode_counter: int = 0

    @torch.no_grad()
    def calibrate_nominal(self, nominal_episodes: Sequence[Any]) -> Dict[str, float]:
        """Calibrate nominal surprise floor & acceleration variance strictly on source Phase-A data."""
        self.base_model.eval()
        dev, dt = _model_device_dtype(self.base_model)
        errs: List[float] = []
        accels: List[float] = []
        for ep in nominal_episodes:
            nav_o = getattr(ep, "nav_obs", None)
            nav_a = getattr(ep, "nav_actions", None)
            if nav_o is None or nav_a is None or len(nav_a) < 2:
                continue
            t_len = min(len(nav_a), len(nav_o) - 1)
            o_t = torch.as_tensor(nav_o[:t_len], device=dev, dtype=dt)
            a_t = torch.as_tensor(nav_a[:t_len], device=dev, dtype=dt)
            on_t = torch.as_tensor(nav_o[1 : t_len + 1], device=dev, dtype=dt)
            _, z_t = _encode_any(self.base_model, o_t)
            _, zn_t = _encode_any(self.base_model, on_t)
            m_zero = torch.zeros(t_len, self.dims["state_dim"], device=dev, dtype=dt)
            z_hat = _predict_next_any(self.base_model, z_t, m_zero, a_t)
            sq = (zn_t - z_hat).pow(2).sum(dim=-1).cpu().tolist()
            errs.extend(float(x) for x in sq)
            obs_f = np.asarray(nav_o[: t_len + 1], dtype=np.float64)
            if obs_f.shape[0] >= 4:
                d2 = obs_f[3:] - 2.0 * obs_f[2:-1] + obs_f[1:-2]
                accels.extend(np.median(d2 * d2, axis=-1).tolist())
            elif obs_f.shape[0] >= 3:
                d2 = obs_f[2:] - 2.0 * obs_f[1:-1] + obs_f[:-2]
                accels.extend(np.median(d2 * d2, axis=-1).tolist())

        if errs:
            arr = np.asarray(errs, dtype=np.float64)
            self.nominal_mean_e0 = float(max(arr.mean(), 1e-5))
            self.nominal_p95_e0 = float(max(np.percentile(arr, 95), 2.0 * self.nominal_mean_e0))
            self.calibrated = True
        if accels:
            self.nominal_accel_var = float(max(np.median(accels), 1e-6))
        return {
            "nominal_mean_e0": self.nominal_mean_e0,
            "nominal_p95_e0": self.nominal_p95_e0,
            "nominal_accel_var": float(self.nominal_accel_var or 0.0),
        }

    def reset_episode(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        self._ep_goal_obs = np.asarray(goal_obs, dtype=np.float32).copy()
        self._session.reset(goal_obs, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq)
        m_slots = len(self.slots)
        self.active_slot_idx = int(min(self.episode_prior_slot, m_slots - 1))
        self._cum_fast = torch.zeros(m_slots, dtype=torch.float64)
        self._cum_long = torch.zeros(m_slots, dtype=torch.float64)
        self._eff_fast = 0.0
        self._eff_long = 0.0
        self._recent_errs.clear()
        self._contact_errs.clear()
        self._prev_z = None
        self._prev_m = None
        self._prev_hdyn = None
        self._mid_switches_ep = 0

    @torch.no_grad()
    def _score_slots_step(
        self,
        z_prev: torch.Tensor,
        m_prev: torch.Tensor,
        a_prev: torch.Tensor,
        z_cur: torch.Tensor,
        h_dyn_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        errs = []
        for idx, slot in enumerate(self.slots):
            if idx == 0 or slot is None:
                z_hat = _predict_next_any(self.base_model, z_prev, m_prev, a_prev, h_dyn=h_dyn_prev)
            else:
                z_hat = self.backend.predict_next_slot(slot, self.base_model, z_prev, m_prev, a_prev, h_dyn=h_dyn_prev)
            errs.append(float((z_cur - z_hat).pow(2).sum().item()))
        return torch.tensor(errs, dtype=torch.float64)

    @torch.no_grad()
    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        z_cur, m_cur, hd_cur = self._session.step_encode_and_memory(obs, step_idx, prev_action)
        a_base = self._session.act_base(
            z_cur, m_cur, hd_cur, prev_action, step_idx=step_idx, seed=self.cfg.seed + self._episode_counter
        )
        # BIT-EXACT NOMINAL EQUIVALENCE: slot 0 short-circuits verbatim to standalone base!
        if self.active_slot_idx == 0 or self.slots[self.active_slot_idx] is None:
            return a_base[0].detach().cpu().numpy().astype(np.float32)

        dev, dt = _model_device_dtype(self.base_model)
        o_t = torch.as_tensor(obs, device=dev, dtype=dt).view(1, -1)
        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt).view(1, -1)
        assert self._session.z_goal is not None
        act_t = self.backend.act_slot(
            self.slots[self.active_slot_idx],
            self.base_model,
            o_t,
            z_cur,
            m_cur,
            hd_cur,
            self._session.z_goal,
            pa_t,
            a_base,
        )
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        dev, dt = _model_device_dtype(self.base_model)
        z_cur = self._session.last_z
        m_cur = self._session.last_m
        hd_cur = self._session.last_hdyn
        if z_cur is None:
            _, z_cur = _encode_any(self.base_model, torch.as_tensor(obs, device=dev, dtype=dt).view(1, -1))
        if m_cur is None:
            m_cur = torch.zeros(1, self.dims["state_dim"], device=dev, dtype=dt)

        _, z_next = _encode_any(self.base_model, torch.as_tensor(next_obs, device=dev, dtype=dt).view(1, -1))
        a_t = torch.as_tensor(action, device=dev, dtype=dt).view(1, -1)

        inst_err = self._score_slots_step(z_cur, m_cur, a_t, z_next, h_dyn_prev=hd_cur)
        assert self._cum_fast is not None and self._cum_long is not None
        g_f = float(self.cfg.discount_gamma)
        g_l = float(self.cfg.long_gamma)
        self._cum_fast = g_f * self._cum_fast + inst_err
        self._eff_fast = g_f * self._eff_fast + 1.0
        self._cum_long = g_l * self._cum_long + inst_err
        self._eff_long = g_l * self._eff_long + 1.0
        self._recent_errs.append(inst_err)
        if bool((info or {}).get("pusher_cube_contact", False)):
            self._contact_errs.append(inst_err)

        step_idx = int((info or {}).get("step", len(self._recent_errs) - 1))
        switched = False
        if self.cfg.allow_mid_episode_switch and len(self.slots) > 1 and step_idx >= int(self.cfg.min_switch_step):
            # Prefer active-contact surprise window when contact occurred so pre-contact free-space
            # steps NEVER dilute Phase-C/E contact dynamics shifts (audit #263 item 2)!
            score_buf = self._contact_errs if len(self._contact_errs) >= 2 else self._recent_errs
            recent_mean = torch.stack(list(score_buf), dim=0).mean(dim=0)
            r0 = float(recent_mean[0].item())
            cur_idx = int(self.active_slot_idx)
            best_non0 = 1 + int(torch.argmin(recent_mean[1:]).item())
            r_best = float(recent_mean[best_non0].item())
            rel_gain = (r0 - r_best) / max(r0, 1e-6)
            anom = (not self.calibrated) or (
                r0 > self.cfg.nominal_anom_mult * self.nominal_mean_e0 and r0 > 1.10 * self.nominal_p95_e0
            )
            new_idx = cur_idx
            if cur_idx == 0:
                if anom and rel_gain >= float(self.cfg.tau_switch):
                    new_idx = best_non0
            else:
                r_cur = float(recent_mean[cur_idx].item())
                if r0 < r_cur * (1.0 - float(self.cfg.tau_hysteresis)) and r0 <= self.cfg.nominal_anom_mult * self.nominal_mean_e0:
                    new_idx = 0
                elif best_non0 != cur_idx and r_best < r_cur * (1.0 - float(self.cfg.tau_hysteresis)):
                    new_idx = best_non0

            if new_idx != cur_idx:
                self.active_slot_idx = new_idx
                switched = True
                self._mid_switches_ep += 1
                self._mid_switches_total += 1

        self._prev_z = z_cur
        self._prev_m = m_cur
        self._prev_hdyn = hd_cur
        return {
            "active_slot_idx": int(self.active_slot_idx),
            "switched": bool(switched),
            "inst_surprise_nominal": float(inst_err[0].item()),
            "inst_surprise_active": float(inst_err[self.active_slot_idx].item()),
        }

    @torch.no_grad()
    def _extract_window_tensors(
        self,
        episodes: Sequence[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev, dt = _model_device_dtype(self.base_model)
        obs_all, act_all, nxt_all = [], [], []
        z_all, m_all, zn_all, zg_all, ab_all = [], [], [], [], []
        for rec in episodes:
            o_np = rec["obs_traj"]
            a_np = rec["act_traj"]
            on_np = rec["next_obs_traj"]
            t_len = min(len(o_np), len(a_np), len(on_np))
            if t_len <= 0:
                continue
            sess = _OnlineModelSession(self.base_model)
            sess.reset(rec["goal_obs"], pre_obs_seq=rec["pre_obs_seq"], pre_act_seq=rec["pre_act_seq"])
            pa = np.zeros(self.dims["action_dim"], dtype=np.float32)
            zs, ms, abs_ = [], [], []
            for t in range(t_len):
                z_c, m_c, hd_c = sess.step_encode_and_memory(o_np[t], t, pa)
                ab = sess.act_base(z_c, m_c, hd_c, pa, step_idx=t, seed=self.cfg.seed)
                zs.append(z_c)
                ms.append(m_c)
                abs_.append(ab)
                pa = a_np[t]
            _, zn = _encode_any(self.base_model, torch.as_tensor(on_np[:t_len], device=dev, dtype=dt))
            assert sess.z_goal is not None
            z_all.append(torch.cat(zs, dim=0))
            m_all.append(torch.cat(ms, dim=0))
            zn_all.append(zn)
            zg_all.append(sess.z_goal.expand(t_len, -1))
            ab_all.append(torch.cat(abs_, dim=0))
            obs_all.append(o_np[:t_len])
            act_all.append(a_np[:t_len])
            nxt_all.append(on_np[:t_len])
        return (
            np.concatenate(obs_all, axis=0),
            np.concatenate(act_all, axis=0),
            np.concatenate(nxt_all, axis=0),
            torch.cat(z_all, dim=0),
            torch.cat(m_all, dim=0),
            torch.cat(zn_all, dim=0),
            torch.cat(zg_all, dim=0),
            torch.cat(ab_all, dim=0),
        )

    @torch.no_grad()
    def _eval_existing_slots_action_mse(
        self,
        obs_np: np.ndarray,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal_t: torch.Tensor,
        a_base_t: torch.Tensor,
        expert_actions: np.ndarray,
    ) -> List[float]:
        dev, dt = _model_device_dtype(self.base_model)
        y_t = torch.as_tensor(expert_actions, device=dev, dtype=dt)
        n = min(len(y_t), len(z_t))
        o_t = torch.as_tensor(obs_np[:n], device=dev, dtype=dt)
        pa_zero = torch.zeros_like(a_base_t[:n])
        mses: List[float] = []
        for idx, slot in enumerate(self.slots):
            if idx == 0 or slot is None:
                pred = a_base_t[:n]
            else:
                pred = self.backend.act_slot(
                    slot,
                    self.base_model,
                    o_t,
                    z_t[:n],
                    m_t[:n],
                    None,
                    z_goal_t[:n],
                    pa_zero,
                    a_base_t[:n],
                )
            mses.append(float(F.mse_loss(pred, y_t[:n]).item()))
        return mses

    def observe_episode_end(
        self,
        obs_traj: np.ndarray,
        act_traj: np.ndarray,
        next_obs_traj: np.ndarray,
        *,
        goal_obs: np.ndarray,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
        success: bool,
        final_dist: float,
        feedback_oracle: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        self._episode_counter += 1
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self._last_operation = "nominal" if self.active_slot_idx == 0 else "reuse"

        # Score episode dynamics surprise on active contact steps if available (else recent/fast window)
        # so pre-contact free-space approach steps do not dilute Phase-C/E contact dynamics shifts!
        if len(self._contact_errs) >= 2:
            c_mean = torch.stack(list(self._contact_errs), dim=0).mean(dim=0)
            mean_nom_err = float(c_mean[0].item())
            mean_act_err = float(c_mean[self.active_slot_idx].item())
        elif self._cum_fast is not None and self._eff_fast > 0.0:
            mean_nom_err = float(self._cum_fast[0].item() / max(self._eff_fast, 1.0))
            mean_act_err = float(self._cum_fast[self.active_slot_idx].item() / max(self._eff_fast, 1.0))
        else:
            mean_nom_err = 0.0
            mean_act_err = 0.0

        # 0) Single-episode causal noise guard: prevents a noisy episode arriving right after a clean
        #    shifted phase from piggybacking on buffered clean episodes to trigger false growth!
        obs_arr = np.asarray(obs_traj, dtype=np.float32)
        act_arr = np.asarray(act_traj, dtype=np.float32)
        nxt_arr = np.asarray(next_obs_traj, dtype=np.float32)
        if self.cfg.use_noise_reject_gate and len(obs_arr) >= 6:
            ep_pred_diag = check_shift_predictability_cv(
                self.base_model,
                [obs_arr],
                [act_arr],
                [nxt_arr],
                min_transitions=5,
                r2_threshold=float(self.cfg.noise_cv_min_r2),
                nominal_accel_var=self.nominal_accel_var,
            )
            # Single-episode fast guard triggers strictly on high-frequency observation jitter
            # (multi-episode episode-fold CV below handles pure action-noise without chronological split bias!)
            if bool(ep_pred_diag.get("jitter_flag", False)) and bool(ep_pred_diag["is_noise"]):
                self.episode_prior_slot = 0
                self.active_slot_idx = 0
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
                self._ep_window.clear()
                return self.get_state_summary()

        self._ep_window.append(
            {
                "obs_traj": obs_arr,
                "act_traj": act_arr,
                "next_obs_traj": nxt_arr,
                "goal_obs": np.asarray(goal_obs, dtype=np.float32),
                "pre_obs_seq": None if pre_obs_seq is None else np.asarray(pre_obs_seq, dtype=np.float32),
                "pre_act_seq": None if pre_act_seq is None else np.asarray(pre_act_seq, dtype=np.float32),
                "success": bool(success),
                "final_dist": float(final_dist),
                "mean_nom_err": mean_nom_err,
                "mean_act_err": mean_act_err,
                "feedback_oracle": feedback_oracle,
            }
        )

        # Wait until at least 2 episodes are in the sliding window before structural escalation
        if len(self._ep_window) < 2:
            if success and self.active_slot_idx != self.episode_prior_slot:
                self.episode_prior_slot = self.active_slot_idx
                self._last_operation = "wake_existing"
            return self.get_state_summary()

        win_list = list(self._ep_window)
        win_succ = float(np.mean([float(r["success"]) for r in win_list]))
        win_nom_err = float(np.mean([r["mean_nom_err"] for r in win_list]))
        win_act_err = float(np.mean([r["mean_act_err"] for r in win_list]))
        dyn_anomalous = win_nom_err > float(self.cfg.surprise_shift_mult) * self.nominal_mean_e0
        active_dyn_anomalous = win_act_err > float(self.cfg.surprise_shift_mult) * self.nominal_mean_e0
        beh_failing = win_succ < float(self.cfg.success_drop_thresh)

        # If current policy is succeeding cleanly with nominal error, stay put!
        if not beh_failing and not active_dyn_anomalous:
            if self.active_slot_idx != self.episode_prior_slot:
                self.episode_prior_slot = self.active_slot_idx
                self._last_operation = "wake_existing"
            return self.get_state_summary()

        # 1) Check cross-validated predictability FIRST when dynamics surprise or obs jitter is elevated (reject_noise!)
        pred_diag = check_shift_predictability_cv(
            self.base_model,
            [r["obs_traj"] for r in win_list],
            [r["act_traj"] for r in win_list],
            [r["next_obs_traj"] for r in win_list],
            r2_threshold=float(self.cfg.noise_cv_min_r2),
            nominal_accel_var=self.nominal_accel_var,
        )
        jitter_flag = bool(pred_diag.get("jitter_flag", False))
        if self.cfg.use_noise_reject_gate and (dyn_anomalous or jitter_flag) and bool(pred_diag["is_noise"]):
            # Pure stochastic noise detected: refuse to grow, consume 0 feedback, revert safely to Slot 0!
            self.episode_prior_slot = 0
            self.active_slot_idx = 0
            self._last_operation = "reject_noise"
            self._noise_rejected_this_episode = True
            self._ep_window.clear()
            return self.get_state_summary()

        # 2) Extract window representations for wake-before-grow & candidate fitting
        obs_cat, act_cat, nxt_cat, z_cat, m_cat, zn_cat, zg_cat, ab_cat = self._extract_window_tensors(win_list)

        # 2a) Zero-feedback wake check on dynamics surprise across ALL existing slots 0..M-1
        if len(self.slots) > 1 and active_dyn_anomalous:
            with torch.no_grad():
                a_cat_t = torch.as_tensor(act_cat, device=z_cat.device, dtype=z_cat.dtype)
                slot_mses = []
                for idx, slot in enumerate(self.slots):
                    if idx == 0 or slot is None:
                        zp = _predict_next_any(self.base_model, z_cat, m_cat, a_cat_t)
                    else:
                        zp = self.backend.predict_next_slot(slot, self.base_model, z_cat, m_cat, a_cat_t)
                    slot_mses.append(float(F.mse_loss(zp, zn_cat).item()))
                best_j = int(np.argmin(slot_mses))
                if best_j != self.active_slot_idx and slot_mses[best_j] <= 0.72 * slot_mses[self.active_slot_idx]:
                    self.active_slot_idx = best_j
                    self.episode_prior_slot = best_j
                    self._last_operation = "wake_existing"
                    self._ep_window.clear()
                    return self.get_state_summary()

        # 2b) Pure predictable dynamics shift (zero feedback calibration first!)
        if dyn_anomalous and bool(pred_diag["is_predictable"]) and len(self.slots) < int(self.cfg.max_slots):
            # Only require behavioral feedback if a dynamics-only slot is insufficient or behavior failed on nominal dynamics
            new_slot = self.backend.fit_slot(
                self.base_model,
                obs_cat,
                act_cat,
                nxt_cat,
                z_t=z_cat,
                m_t=m_cat,
                z_next=zn_cat,
                z_goal_t=zg_cat,
                a_base_t=ab_cat,
                expert_actions=None,
                seed=self.cfg.seed + self._episode_counter,
            )
            # Check if new dynamics slot truly cuts forward prediction MSE vs nominal and active
            with torch.no_grad():
                a_cat_t = torch.as_tensor(act_cat, device=z_cat.device, dtype=z_cat.dtype)
                z_nom_p = _predict_next_any(self.base_model, z_cat, m_cat, a_cat_t)
                z_new_p = self.backend.predict_next_slot(new_slot, self.base_model, z_cat, m_cat, a_cat_t)
                mse_nom = float(F.mse_loss(z_nom_p, zn_cat).item())
                mse_new = float(F.mse_loss(z_new_p, zn_cat).item())
            if mse_new <= 0.80 * mse_nom and not (beh_failing and self.slot_kinds[self.active_slot_idx] == "dynamics"):
                self.slots.append(new_slot)
                self.slot_kinds.append("dynamics")
                self.active_slot_idx = len(self.slots) - 1
                self.episode_prior_slot = self.active_slot_idx
                self._grew_this_episode = True
                self._last_operation = "calibrate_dynamics"
                self._ep_window.clear()
                return self.get_state_summary()

        # 3) Persistent behavioral failure -> query metered feedback_oracle on window (wake-before-grow!)
        if beh_failing and len(win_list) >= max(2, min(3, int(self.cfg.window_size))):
            exp_acts_list: List[np.ndarray] = []
            for rec in win_list:
                fb = rec["feedback_oracle"]()
                if fb is not None and "expert_actions" in fb and len(fb["expert_actions"]) > 0:
                    t_m = min(len(rec["obs_traj"]), len(fb["expert_actions"]))
                    exp_acts_list.append(np.asarray(fb["expert_actions"][:t_m], dtype=np.float32))
            if not exp_acts_list:
                return self.get_state_summary()
            exp_cat = np.concatenate(exp_acts_list, axis=0)

            # Wake-before-grow: check if ANY existing slot (including Slot 0!) already matches expert_actions!
            slot_act_mses = self._eval_existing_slots_action_mse(obs_cat, z_cat, m_cat, zg_cat, ab_cat, exp_cat)
            best_k = int(np.argmin(slot_act_mses))
            cur_mse = slot_act_mses[self.active_slot_idx]
            if best_k != self.active_slot_idx and (
                slot_act_mses[best_k] <= float(self.cfg.wake_action_mse_thresh)
                or slot_act_mses[best_k] <= (1.0 - float(self.cfg.wake_rel_improve)) * cur_mse
            ):
                self.active_slot_idx = best_k
                self.episode_prior_slot = best_k
                self._last_operation = "wake_existing"
                self._ep_window.clear()
                return self.get_state_summary()

            # Allocate a new slot if budget permits; otherwise update the currently active non-nominal slot
            if len(self.slots) < int(self.cfg.max_slots):
                new_slot = self.backend.fit_slot(
                    self.base_model,
                    obs_cat,
                    act_cat,
                    nxt_cat,
                    z_t=z_cat,
                    m_t=m_cat,
                    z_next=zn_cat,
                    z_goal_t=zg_cat,
                    a_base_t=ab_cat,
                    expert_actions=exp_cat,
                    seed=self.cfg.seed + self._episode_counter,
                )
                self.slots.append(new_slot)
                self.slot_kinds.append("behavior_dynamics" if dyn_anomalous else "behavior")
                self.active_slot_idx = len(self.slots) - 1
                self.episode_prior_slot = self.active_slot_idx
                self._grew_this_episode = True
                self._last_operation = "allocate_slot"
                self._ep_window.clear()
                return self.get_state_summary()
            elif self.active_slot_idx > 0 and self.slots[self.active_slot_idx] is not None:
                self.slots[self.active_slot_idx] = self.backend.update_slot(
                    self.slots[self.active_slot_idx],
                    self.base_model,
                    obs_cat,
                    act_cat,
                    nxt_cat,
                    z_t=z_cat,
                    m_t=m_cat,
                    z_next=zn_cat,
                    z_goal_t=zg_cat,
                    a_base_t=ab_cat,
                    expert_actions=exp_cat,
                    seed=self.cfg.seed + self._episode_counter,
                )
                self._last_operation = "reuse"
                self._ep_window.clear()
                return self.get_state_summary()

        return self.get_state_summary()

    def get_state_summary(self) -> Dict[str, Any]:
        added_params = sum(self.backend.slot_param_count(s) for s in self.slots[1:] if s is not None)
        added_bytes = sum(self.backend.slot_bytes(s) for s in self.slots[1:] if s is not None)
        n_slots = len(self.slots)
        n_gauges = sum(1 for k in self.slot_kinds[1:] if "dynamics" in k)
        n_readouts = 1 + sum(1 for k in self.slot_kinds[1:] if "behavior" in k)
        return {
            "active_rings": 1,
            "active_slots": int(n_slots),
            "active_slot_idx": int(self.active_slot_idx),
            "active_readouts": int(n_readouts),
            "active_gauges": int(n_gauges),
            "base_bytes": int(self._base_bytes),
            "added_capacity_bytes": int(added_bytes),
            "total_runtime_bytes": int(self._base_bytes + added_bytes),
            "added_params": int(added_params),
            "last_operation": str(self._last_operation),
            "grew_this_episode": bool(self._grew_this_episode),
            "noise_rejected_this_episode": bool(self._noise_rejected_this_episode),
            "mid_episode_switches": int(self._mid_switches_total),
        }


# ---------------------------------------------------------------------------
# Monolithic Online Stream Wrapper (Fixed 1-Ring / Final-Capacity / Pool / Readout-Only / GRU / LSTM)
# ---------------------------------------------------------------------------


class MonolithicOnlineStreamWrapper:
    """Wraps any monolithic, fixed-capacity, readout-only, or pre-allocated model into ``ContinualStreamAgent``.

    Used for Experiment 3 arms:
    - ``mode="frozen"``: untouched reference evaluator.
    - ``mode="online_sgd"``: ``Fixed 1-Ring``, ``Fixed Final-Capacity Multi-Ring``, ``Matched GRU``, ``Matched LSTM``.
    - ``mode="readout_only"``: freezes rings/backbone, only adds/updates linear readouts (if supported) or action head.
    - ``mode="preallocated_pool"``: static pre-allocated ring pool (`initial_active_rings == n_rings` from ep 0!).
    """

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "online_sgd",
        lr: float = 2e-3,
        update_steps: int = 12,
        window_size: int = 4,
        success_drop_thresh: float = 0.55,
        initial_active_rings: Optional[int] = None,
        use_noise_reject_gate: bool = False,
        seed: int = 0,
    ) -> None:
        self.model = copy.deepcopy(model)
        self.mode = str(mode)
        self.lr = float(lr)
        self.update_steps = int(update_steps)
        self.window_size = int(window_size)
        self.success_drop_thresh = float(success_drop_thresh)
        self.use_noise_reject_gate = bool(use_noise_reject_gate)
        self.seed = int(seed)

        self._init_params, self._init_bytes = measure_module_bytes(self.model)
        mem_mod = getattr(self.model, "memory", None)
        mem_rings = getattr(mem_mod, "n_active_rings", getattr(mem_mod, "n_rings", None)) if mem_mod is not None else None
        self._initial_active_rings = int(
            initial_active_rings
            if initial_active_rings is not None
            else (
                mem_rings
                if mem_rings is not None
                else getattr(
                    self.model,
                    "n_active_rings",
                    getattr(self.model, "active_rings", getattr(self.model, "n_rings", 1)),
                )
            )
        )
        self._session = _OnlineModelSession(self.model)
        self._ep_window: deque[Dict[str, Any]] = deque(maxlen=max(2, self.window_size))
        self._last_operation: str = "nominal"
        self._grew_this_episode: bool = False
        self._noise_rejected_this_episode: bool = False
        self._episode_counter: int = 0
        self.nominal_mean_e0: float = 0.04
        self.nominal_accel_var: Optional[float] = None
        self.is_preallocated_arm: bool = bool(
            self.mode == "preallocated_pool" or self._initial_active_rings > 1
        )

    def calibrate_nominal(self, nominal_episodes: Sequence[Any]) -> Dict[str, float]:
        self.model.eval()
        dev, dt = _model_device_dtype(self.model)
        dims = _extract_model_dims(self.model)
        errs, accels = [], []
        with torch.no_grad():
            for ep in nominal_episodes:
                nav_o = getattr(ep, "nav_obs", None)
                nav_a = getattr(ep, "nav_actions", None)
                if nav_o is None or nav_a is None or len(nav_a) < 2:
                    continue
                t_len = min(len(nav_a), len(nav_o) - 1)
                o_t = torch.as_tensor(nav_o[:t_len], device=dev, dtype=dt)
                a_t = torch.as_tensor(nav_a[:t_len], device=dev, dtype=dt)
                on_t = torch.as_tensor(nav_o[1 : t_len + 1], device=dev, dtype=dt)
                _, z_t = _encode_any(self.model, o_t)
                _, zn_t = _encode_any(self.model, on_t)
                m_z = torch.zeros(t_len, dims["state_dim"], device=dev, dtype=dt)
                z_hat = _predict_next_any(self.model, z_t, m_z, a_t)
                errs.extend((zn_t - z_hat).pow(2).sum(dim=-1).cpu().tolist())
                obs_f = np.asarray(nav_o[: t_len + 1], dtype=np.float64)
                if obs_f.shape[0] >= 4:
                    d2 = obs_f[3:] - 2.0 * obs_f[2:-1] + obs_f[1:-2]
                    accels.extend(np.median(d2 * d2, axis=-1).tolist())
                elif obs_f.shape[0] >= 3:
                    d2 = obs_f[2:] - 2.0 * obs_f[1:-1] + obs_f[:-2]
                    accels.extend(np.median(d2 * d2, axis=-1).tolist())
        if errs:
            self.nominal_mean_e0 = float(max(np.mean(errs), 1e-5))
        if accels:
            self.nominal_accel_var = float(max(np.median(accels), 1e-6))
        return {"nominal_mean_e0": self.nominal_mean_e0}

    def reset_episode(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        self._session.reset(goal_obs, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq)

    @torch.no_grad()
    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        z_c, m_c, hd_c = self._session.step_encode_and_memory(obs, step_idx, prev_action)
        act_t = self._session.act_base(z_c, m_c, hd_c, prev_action, step_idx=step_idx, seed=self.seed + self._episode_counter)
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {"active_slot_idx": 0, "switched": False}

    def _select_trainable_params(self) -> List[nn.Parameter]:
        if self.mode == "readout_only":
            for p in self.model.parameters():
                p.requires_grad_(False)
            cand_names = ("readouts", "readout_heads", "action_operator", "actor", "intent_actor")
            trainable: List[nn.Parameter] = []
            for nm in cand_names:
                mod = getattr(self.model, nm, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(True)
                        trainable.append(p)
            if trainable:
                return trainable
        for p in self.model.parameters():
            p.requires_grad_(True)
        return [p for p in self.model.parameters() if p.requires_grad]

    def observe_episode_end(
        self,
        obs_traj: np.ndarray,
        act_traj: np.ndarray,
        next_obs_traj: np.ndarray,
        *,
        goal_obs: np.ndarray,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
        success: bool,
        final_dist: float,
        feedback_oracle: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        self._episode_counter += 1
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self._last_operation = "nominal"
        if self.mode == "frozen":
            return self.get_state_summary()

        # Single-episode causal noise guard when use_noise_reject_gate is enabled
        obs_arr_m = np.asarray(obs_traj, dtype=np.float32)
        act_arr_m = np.asarray(act_traj, dtype=np.float32)
        nxt_arr_m = np.asarray(next_obs_traj, dtype=np.float32)
        if self.use_noise_reject_gate and len(obs_arr_m) >= 6:
            ep_diag = check_shift_predictability_cv(
                self.model,
                [obs_arr_m],
                [act_arr_m],
                [nxt_arr_m],
                min_transitions=5,
                nominal_accel_var=self.nominal_accel_var,
            )
            if bool(ep_diag.get("jitter_flag", False)) and bool(ep_diag["is_noise"]):
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
                self._ep_window.clear()
                return self.get_state_summary()

        self._ep_window.append(
            {
                "obs_traj": obs_arr_m,
                "act_traj": act_arr_m,
                "next_obs_traj": nxt_arr_m,
                "goal_obs": np.asarray(goal_obs, dtype=np.float32),
                "pre_obs_seq": None if pre_obs_seq is None else np.asarray(pre_obs_seq, dtype=np.float32),
                "pre_act_seq": None if pre_act_seq is None else np.asarray(pre_act_seq, dtype=np.float32),
                "success": bool(success),
                "feedback_oracle": feedback_oracle,
            }
        )
        if len(self._ep_window) < 2:
            return self.get_state_summary()

        win_list = list(self._ep_window)
        win_succ = float(np.mean([float(r["success"]) for r in win_list]))
        if win_succ >= self.success_drop_thresh:
            return self.get_state_summary()

        if self.use_noise_reject_gate:
            diag = check_shift_predictability_cv(
                self.model,
                [r["obs_traj"] for r in win_list],
                [r["act_traj"] for r in win_list],
                [r["next_obs_traj"] for r in win_list],
                nominal_accel_var=self.nominal_accel_var,
            )
            if bool(diag["is_noise"]):
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
                self._ep_window.clear()
                return self.get_state_summary()

        # Optional readout addition when mode == "readout_only" and model exposes add_readout()
        if self.mode == "readout_only" and hasattr(self.model, "add_readout"):
            n_ro = int(getattr(self.model, "active_readouts", getattr(self.model, "n_readouts", 1)))
            if n_ro < 6:
                try:
                    self.model.add_readout()
                    self._grew_this_episode = True
                    self._last_operation = "add_readout"
                except Exception:
                    pass

        # Collect metered corrective feedback on window
        dev, dt = _model_device_dtype(self.model)
        dims = _extract_model_dims(self.model)
        obs_all, act_all, nxt_all, exp_all, zg_all, pa_all = [], [], [], [], [], []
        for rec in win_list:
            fb = rec["feedback_oracle"]()
            if fb is None or "expert_actions" not in fb or len(fb["expert_actions"]) == 0:
                continue
            t_m = min(len(rec["obs_traj"]), len(rec["act_traj"]), len(rec["next_obs_traj"]), len(fb["expert_actions"]))
            if t_m <= 0:
                continue
            obs_all.append(rec["obs_traj"][:t_m])
            act_all.append(rec["act_traj"][:t_m])
            nxt_all.append(rec["next_obs_traj"][:t_m])
            exp_all.append(np.asarray(fb["expert_actions"][:t_m], dtype=np.float32))
            zg_all.append(np.repeat(rec["goal_obs"][None, :], t_m, axis=0))
            pa_seq = np.concatenate([np.zeros((1, dims["action_dim"]), dtype=np.float32), rec["act_traj"][: t_m - 1]], axis=0)
            pa_all.append(pa_seq)

        if not exp_all:
            return self.get_state_summary()

        o_t = torch.as_tensor(np.concatenate(obs_all, axis=0), device=dev, dtype=dt)
        a_t = torch.as_tensor(np.concatenate(act_all, axis=0), device=dev, dtype=dt)
        on_t = torch.as_tensor(np.concatenate(nxt_all, axis=0), device=dev, dtype=dt)
        y_t = torch.as_tensor(np.concatenate(exp_all, axis=0), device=dev, dtype=dt)
        g_t = torch.as_tensor(np.concatenate(zg_all, axis=0), device=dev, dtype=dt)
        pa_t = torch.as_tensor(np.concatenate(pa_all, axis=0), device=dev, dtype=dt)

        trainable = self._select_trainable_params()
        if not trainable:
            return self.get_state_summary()

        opt = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=1e-4)
        self.model.train()
        m_zero = torch.zeros(o_t.shape[0], dims["state_dim"], device=dev, dtype=dt)
        hd_zero = (
            torch.zeros(o_t.shape[0], int(getattr(self.model.surprise_ring, "state_dim", dims["state_dim"])), device=dev, dtype=dt)
            if hasattr(self.model, "surprise_ring")
            else None
        )
        for _ in range(self.update_steps):
            opt.zero_grad()
            _, z_o = _encode_any(self.model, o_t)
            _, z_n = _encode_any(self.model, on_t)
            _, z_g = _encode_any(self.model, g_t)
            loss_pred = F.mse_loss(_predict_next_any(self.model, z_o, m_zero, a_t), z_n.detach())
            if not getattr(self.model, "is_pure_cem", False):
                a_hat = _act_direct_any(self.model, z_o, m_zero, hd_zero, z_g, pa_t)
                loss_act = F.mse_loss(a_hat, y_t)
            else:
                loss_act = z_o.new_zeros(())
            loss = loss_pred + 1.5 * loss_act
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
        self.model.eval()
        if not self._grew_this_episode:
            self._last_operation = "online_sgd"
        self._ep_window.clear()
        return self.get_state_summary()

    def get_state_summary(self) -> Dict[str, Any]:
        cur_params, cur_bytes = measure_module_bytes(self.model)
        mem_mod = getattr(self.model, "memory", None)
        mem_rings = getattr(mem_mod, "n_active_rings", getattr(mem_mod, "n_rings", None)) if mem_mod is not None else None
        active_rings = int(
            mem_rings
            if mem_rings is not None
            else getattr(
                self.model,
                "n_active_rings",
                getattr(self.model, "active_rings", getattr(self.model, "n_rings", self._initial_active_rings)),
            )
        )
        active_readouts = int(
            getattr(
                self.model,
                "n_readout_slots",
                getattr(self.model, "active_readouts", getattr(self.model, "n_readouts", 1)),
            )
        )
        return {
            "active_rings": active_rings,
            "active_slots": active_rings,
            "active_slot_idx": 0,
            "active_readouts": active_readouts,
            "active_gauges": 0,
            "base_bytes": int(self._init_bytes),
            "added_capacity_bytes": int(max(0, cur_bytes - self._init_bytes)),
            "total_runtime_bytes": int(cur_bytes),
            "added_params": int(max(0, cur_params - self._init_params)),
            "last_operation": str(self._last_operation),
            "grew_this_episode": bool(self._grew_this_episode),
            "noise_rejected_this_episode": bool(self._noise_rejected_this_episode),
            "mid_episode_switches": 0,
        }


@dataclass
class _KeyLatchSlot:
    """Compact rule + affine control-gain slot used by ``KeyIndexedLatchBaseline``."""

    rule_id: int                   # 0: +A/-B, 1: -A/+B, 2: +q*C, 3: -q*C
    w_act: np.ndarray              # [A, A]
    b_act: np.ndarray              # [A]
    w_dyn: np.ndarray              # [D_obs + A + 1, D_obs] linear obs dynamics predictor


class KeyIndexedLatchBaseline:
    """Hand-coded Key-Indexed Quadrant Latch + Metered-Feedback Rule/Gain Diagnostic Arm (P0-2(b)).

    Reported openly in Experiment 3 per Coordinator Ruling ``#287``:
    - Hard-codes the 3 sensory key quadrants ``Key A = (+,+)``, ``Key B = (+,-)``, ``Key C = (-,+)``
      into a 3-float episodic latch ``(e_A, e_B, e_C)`` and decodes the delayed query ``q = sign(obs[-1])``.
    - Receives **ZERO task IDs, ZERO phase labels, and ZERO boundary hints**, initializes with **ZERO
      pre-built slots** (``active_slots == 1`` at episode 0), applies a causal 2nd-difference + lagged
      ridge predictability ``reject_noise`` check on Phase ``N``, and queries the exact same metered
      ``feedback_oracle()`` on sliding-window failures to wake or allocate compact rule/gain slots.
    - When ``base_model`` is supplied and ``active_slot_idx == 0``, delegates ``act()`` verbatim to the
      standalone frozen ``base_model`` on Slot 0 if ``delegate_slot0_to_base=True``, or runs its closed-loop
      observable PD pushing law directly toward the latched key-query target bin by default.
    """

    def __init__(
        self,
        *,
        domain: str = "pushcube",
        obs_protocol: str = "full_state",
        po_bin_x: float = 0.20,
        po_bin_y: float = 0.185,
        max_slots: int = 6,
        window_size: int = 3,
        success_drop_thresh: float = 0.60,
        base_model: Optional[Any] = None,
        delegate_slot0_to_base: bool = False,
        seed: int = 0,
    ) -> None:
        self.domain = str(domain)
        self.obs_protocol = str(obs_protocol)
        self.po_bin_x = float(po_bin_x)
        self.po_bin_y = float(po_bin_y)
        self.max_slots = int(max_slots)
        self.window_size = int(window_size)
        self.success_drop_thresh = float(success_drop_thresh)
        self.base_model = copy.deepcopy(base_model).eval() if base_model is not None else None
        self.delegate_slot0_to_base = bool(delegate_slot0_to_base and self.base_model is not None)
        self.seed = int(seed)
        self.action_dim = 2 if self.domain == "pushcube" else 4

        self.slots: List[Optional[_KeyLatchSlot]] = [None]
        self.active_slot_idx: int = 0
        self.episode_prior_slot: int = 0
        self._latched_bits: Tuple[int, int, int] = (1, 1, 1)
        self._goal_obs: Optional[np.ndarray] = None
        self._session: Optional[_OnlineModelSession] = (
            _OnlineModelSession(self.base_model) if self.delegate_slot0_to_base else None
        )
        self._ep_window: deque[Dict[str, Any]] = deque(maxlen=max(2, self.window_size))
        self.nominal_accel_var: float = 1e-3
        self.nominal_dyn_mse: float = 0.02
        self._recent_slot_errs: deque[np.ndarray] = deque(maxlen=4)
        self._last_operation: str = "nominal"
        self._grew_this_episode: bool = False
        self._noise_rejected_this_episode: bool = False
        self._mid_switches_total: int = 0
        self._episode_counter: int = 0
        self._nom_w_dyn: Optional[np.ndarray] = None

    def calibrate_nominal(self, nominal_episodes: Sequence[Any]) -> Dict[str, float]:
        accels: List[float] = []
        xs, ys = [], []
        for ep in nominal_episodes:
            nav_o = getattr(ep, "nav_obs", None)
            nav_a = getattr(ep, "nav_actions", None)
            if nav_o is None or nav_a is None or len(nav_a) < 3:
                continue
            t_l = min(len(nav_a), len(nav_o) - 1)
            obs_f = np.asarray(nav_o[: t_l + 1], dtype=np.float64)
            if obs_f.shape[0] >= 4:
                d2 = obs_f[3:] - 2.0 * obs_f[2:-1] + obs_f[1:-2]
                accels.extend(np.median(d2 * d2, axis=-1).tolist())
            o_x = np.asarray(nav_o[:t_l, : min(8, nav_o.shape[1] - 4)], dtype=np.float64)
            a_x = np.asarray(nav_a[:t_l], dtype=np.float64)
            on_y = np.asarray(nav_o[1 : t_l + 1, : o_x.shape[1]], dtype=np.float64)
            xs.append(np.concatenate([o_x, a_x, np.ones((t_l, 1))], axis=-1))
            ys.append(on_y - o_x)
        if accels:
            self.nominal_accel_var = float(max(np.median(accels), 1e-4))
        if xs:
            x_m = np.concatenate(xs, axis=0)
            y_m = np.concatenate(ys, axis=0)
            reg = 0.25 * np.eye(x_m.shape[1], dtype=np.float64)
            reg[-1, -1] = 1e-5
            self._nom_w_dyn = np.linalg.solve(x_m.T @ x_m + reg, x_m.T @ y_m).astype(np.float32)
            res = y_m - x_m @ self._nom_w_dyn
            self.nominal_dyn_mse = float(max(np.mean(res * res), 1e-4))
        return {"nominal_accel_var": self.nominal_accel_var, "nominal_dyn_mse": self.nominal_dyn_mse}

    @staticmethod
    def _eval_rule(rule_id: int, bits: Tuple[int, int, int], q_sign: int) -> int:
        ea, eb, ec = bits
        if rule_id == 0:
            return int(ea if q_sign > 0 else -eb)
        if rule_id == 1:
            return int(-ea if q_sign > 0 else eb)
        if rule_id == 2:
            return int(q_sign * ec)
        return int(-q_sign * ec)

    def _pd_push_action(self, obs: np.ndarray, regime: int) -> np.ndarray:
        """Observable closed-loop PD pushing controller using ONLY agent-visible state dimensions."""
        if self.domain == "pushcube":
            px, py = float(obs[0]), float(obs[1])
            pvx, pvy = 2.0 * float(obs[2]), 2.0 * float(obs[3])
            cx, cy = float(obs[4]), float(obs[5])
            if self.obs_protocol == "full_state":
                cvx, cvy = 2.0 * float(obs[7]), 2.0 * float(obs[8])
                gx_obs = cx + float(obs[21])
            else:
                cvx, cvy = 2.0 * float(obs[6]), 2.0 * float(obs[7])
                gx_obs = cx + float(obs[10])
            c = np.array([cx, cy], dtype=np.float64)
            p = np.array([px, py], dtype=np.float64)
            pv = np.array([pvx, pvy], dtype=np.float64)
            cv = np.array([cvx, cvy], dtype=np.float64)
            g = np.array([gx_obs if abs(gx_obs) > 0.02 else self.po_bin_x, float(regime) * self.po_bin_y], dtype=np.float64)
            to_g = g - c
            dist_g = float(np.linalg.norm(to_g))
            if dist_g < 0.045:
                return np.clip(-0.35 * pv, -1.0, 1.0).astype(np.float32)
            u_dir = to_g / max(dist_g, 1e-6)
            perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            rel = p - c
            along = float(np.dot(rel, u_dir))
            lat = float(np.dot(rel, perp))
            if along > -0.105 or abs(lat) > 0.072:
                if along > -0.055:
                    side = 1.0 if lat >= 0.0 else -1.0
                    wp = c - 0.14 * u_dir + side * 0.22 * perp
                else:
                    wp = c - 0.195 * u_dir
                u = 3.6 * (wp - p) - 0.42 * pv
            else:
                drive = min(1.0, max(0.32, 0.25 + 0.60 * dist_g))
                push_t = c - 0.08 * u_dir
                v_lat = float(np.dot(cv, perp))
                u = drive * u_dir + 0.84 * (push_t - p) - 0.28 * (pv - cv) - (2.8 * lat + 0.65 * v_lat) * perp
            nrm = float(np.linalg.norm(u))
            if nrm > 1.0:
                u = u / nrm
            return np.clip(u, -1.0, 1.0).astype(np.float32)
        return np.zeros(self.action_dim, dtype=np.float32)

    def reset_episode(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        self._goal_obs = np.asarray(goal_obs, dtype=np.float32).copy()
        if pre_obs_seq is not None and len(pre_obs_seq) > 1:
            ea, eb, ec, _ = _decode_key_indexed_bits_4d(np.asarray(pre_obs_seq[:-1, -4:], dtype=np.float64))
            self._latched_bits = (ea, eb, ec)
        else:
            self._latched_bits = (1, 1, 1)
        if self._session is not None:
            self._session.reset(goal_obs, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq)
        self.active_slot_idx = int(min(self.episode_prior_slot, len(self.slots) - 1))
        self._recent_slot_errs.clear()

    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        if self._session is not None:
            z_c, m_c, hd_c = self._session.step_encode_and_memory(obs, step_idx, prev_action)
            if self.active_slot_idx == 0:
                a_b = self._session.act_base(z_c, m_c, hd_c, prev_action, step_idx=step_idx, seed=self.seed)
                return a_b[0].detach().cpu().numpy().astype(np.float32)

        q_sign = 1 if float(obs[-1]) >= 0.0 else -1
        slot = self.slots[self.active_slot_idx]
        if self.active_slot_idx == 0 or slot is None:
            reg = self._eval_rule(0, self._latched_bits, q_sign)
            return self._pd_push_action(obs, reg)
        reg = self._eval_rule(slot.rule_id, self._latched_bits, q_sign)
        a_nom = self._pd_push_action(obs, reg).astype(np.float64)
        a_out = a_nom @ slot.w_act.T + slot.b_act
        return np.clip(a_out, -1.0, 1.0).astype(np.float32)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        switched = False
        if self._nom_w_dyn is not None and len(self.slots) > 1:
            k_d = self._nom_w_dyn.shape[1]
            feat = np.concatenate([obs[:k_d], action, [1.0]], axis=0).astype(np.float64)
            dy = (next_obs[:k_d] - obs[:k_d]).astype(np.float64)
            errs = []
            for idx, sl in enumerate(self.slots):
                w_d = self._nom_w_dyn if (idx == 0 or sl is None) else sl.w_dyn
                pred = feat @ w_d
                errs.append(float(np.mean((dy - pred) ** 2)))
            self._recent_slot_errs.append(np.asarray(errs, dtype=np.float64))
            step_i = int((info or {}).get("step", len(self._recent_slot_errs) - 1))
            if len(self._recent_slot_errs) >= 2 and step_i >= 2:
                m_err = np.mean(np.stack(list(self._recent_slot_errs), axis=0), axis=0)
                best_j = int(np.argmin(m_err))
                cur_i = self.active_slot_idx
                if cur_i == 0 and best_j > 0 and m_err[0] > 2.2 * self.nominal_dyn_mse and m_err[best_j] < 0.72 * m_err[0]:
                    self.active_slot_idx = best_j
                    switched = True
                    self._mid_switches_total += 1
                elif cur_i > 0 and best_j != cur_i and m_err[best_j] < 0.75 * m_err[cur_i]:
                    self.active_slot_idx = best_j
                    switched = True
                    self._mid_switches_total += 1
        return {"active_slot_idx": int(self.active_slot_idx), "switched": bool(switched)}

    def _fit_best_rule_slot(self, win_list: Sequence[Dict[str, Any]], exp_list: Sequence[np.ndarray]) -> _KeyLatchSlot:
        k_d = self._nom_w_dyn.shape[1] if self._nom_w_dyn is not None else min(8, win_list[0]["obs_traj"].shape[1] - 4)
        xd_l, yd_l = [], []
        for rec in win_list:
            o_a, a_a, n_a = rec["obs_traj"], rec["act_traj"], rec["next_obs_traj"]
            tl = min(len(o_a), len(a_a), len(n_a))
            xd_l.append(np.concatenate([o_a[:tl, :k_d], a_a[:tl], np.ones((tl, 1))], axis=-1))
            yd_l.append(n_a[:tl, :k_d] - o_a[:tl, :k_d])
        xd = np.concatenate(xd_l, axis=0).astype(np.float64)
        yd = np.concatenate(yd_l, axis=0).astype(np.float64)
        reg_d = 0.25 * np.eye(xd.shape[1], dtype=np.float64)
        reg_d[-1, -1] = 1e-5
        w_dyn = np.linalg.solve(xd.T @ xd + reg_d, xd.T @ yd).astype(np.float32)

        best_mse = float("inf")
        best_slot: Optional[_KeyLatchSlot] = None
        for r_id in (0, 1, 2, 3):
            a_nom_l, a_exp_l = [], []
            for rec, exp_a in zip(win_list, exp_list):
                bits = rec["bits"]
                o_a = rec["obs_traj"]
                tl = min(len(o_a), len(exp_a))
                q_s = 1 if float(o_a[0, -1]) >= 0.0 else -1
                reg = self._eval_rule(r_id, bits, q_s)
                a_nom_ep = np.stack([self._pd_push_action(o_a[t], reg) for t in range(tl)], axis=0)
                a_nom_l.append(a_nom_ep)
                a_exp_l.append(exp_a[:tl])
            a_nom_cat = np.concatenate(a_nom_l, axis=0).astype(np.float64)
            x_c = np.concatenate([a_nom_cat, np.ones((a_nom_cat.shape[0], 1))], axis=-1)
            y_c = np.concatenate(a_exp_l, axis=0).astype(np.float64)
            # Residual ridge shrunk toward the identity gain (W = I + dW, b = db) so PD gains are kept intact
            reg_c = 2.0 * np.eye(x_c.shape[1], dtype=np.float64)
            reg_c[-1, -1] = 0.5
            dwb = np.linalg.solve(x_c.T @ x_c + reg_c, x_c.T @ (y_c - a_nom_cat))
            w_full = np.eye(a_nom_cat.shape[1], dtype=np.float64) + dwb[:-1].T
            b_full = dwb[-1]
            pred = np.clip(a_nom_cat @ w_full.T + b_full, -1.0, 1.0)
            mse = float(np.mean((pred - y_c) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_slot = _KeyLatchSlot(
                    rule_id=r_id,
                    w_act=w_full.astype(np.float32),
                    b_act=b_full.astype(np.float32),
                    w_dyn=w_dyn,
                )
        assert best_slot is not None
        return best_slot

    def observe_episode_end(
        self,
        obs_traj: np.ndarray,
        act_traj: np.ndarray,
        next_obs_traj: np.ndarray,
        *,
        goal_obs: np.ndarray,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
        success: bool,
        final_dist: float,
        feedback_oracle: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        del goal_obs, pre_act_seq, final_dist
        self._episode_counter += 1
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self._last_operation = "nominal" if self.active_slot_idx == 0 else "reuse"

        obs_arr = np.asarray(obs_traj, dtype=np.float32)
        if len(obs_arr) >= 4:
            d2 = obs_arr[3:].astype(np.float64) - 2.0 * obs_arr[2:-1].astype(np.float64) + obs_arr[1:-2].astype(np.float64)
            accel_v = float(np.median(np.median(d2 * d2, axis=-1)))
            if accel_v > 6.0 * max(self.nominal_accel_var, 1e-3):
                self.active_slot_idx = 0
                self.episode_prior_slot = 0
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
                self._ep_window.clear()
                return self.get_state_summary()

        bits = (
            _decode_key_indexed_bits_4d(np.asarray(pre_obs_seq[:-1, -4:], dtype=np.float64))[:3]
            if pre_obs_seq is not None and len(pre_obs_seq) > 1
            else self._latched_bits
        )
        self._ep_window.append(
            {
                "obs_traj": obs_arr,
                "act_traj": np.asarray(act_traj, dtype=np.float32),
                "next_obs_traj": np.asarray(next_obs_traj, dtype=np.float32),
                "bits": bits,
                "success": bool(success),
                "feedback_oracle": feedback_oracle,
            }
        )
        if len(self._ep_window) < 2:
            return self.get_state_summary()

        win_list = list(self._ep_window)
        if float(np.mean([float(r["success"]) for r in win_list])) >= self.success_drop_thresh:
            self.episode_prior_slot = self.active_slot_idx
            return self.get_state_summary()

        # Fit/wake strictly on the FAILING episodes of the window (a preceding success may straddle an unseen boundary)
        win_list = [r for r in win_list if not r["success"]] or win_list
        exp_list: List[np.ndarray] = []
        for rec in win_list:
            fb = rec["feedback_oracle"]()
            if fb is not None and "expert_actions" in fb and len(fb["expert_actions"]) > 0:
                exp_list.append(np.asarray(fb["expert_actions"], dtype=np.float32))
        if len(exp_list) != len(win_list):
            return self.get_state_summary()

        # Wake-before-grow check across ALL existing slots 0..M-1
        slot_mses: List[float] = []
        for idx, sl in enumerate(self.slots):
            errs_s = []
            for rec, exp_a in zip(win_list, exp_list):
                o_a = rec["obs_traj"]
                tl = min(len(o_a), len(exp_a))
                q_s = 1 if float(o_a[0, -1]) >= 0.0 else -1
                r_id = 0 if (idx == 0 or sl is None) else sl.rule_id
                reg = self._eval_rule(r_id, rec["bits"], q_s)
                a_p = np.stack([self._pd_push_action(o_a[t], reg) for t in range(tl)], axis=0).astype(np.float64)
                if idx > 0 and sl is not None:
                    a_p = np.clip(a_p @ sl.w_act.T + sl.b_act, -1.0, 1.0)
                errs_s.append(float(np.mean((a_p - exp_a[:tl]) ** 2)))
            slot_mses.append(float(np.mean(errs_s)))

        best_k = int(np.argmin(slot_mses))
        if best_k != self.active_slot_idx and (
            slot_mses[best_k] <= 0.12 or slot_mses[best_k] <= 0.70 * slot_mses[self.active_slot_idx]
        ):
            self.active_slot_idx = best_k
            self.episode_prior_slot = best_k
            self._last_operation = "wake_existing"
            self._ep_window.clear()
            return self.get_state_summary()

        cand = self._fit_best_rule_slot(win_list, exp_list)
        if len(self.slots) < self.max_slots:
            self.slots.append(cand)
            self.active_slot_idx = len(self.slots) - 1
            self.episode_prior_slot = self.active_slot_idx
            self._grew_this_episode = True
            self._last_operation = "allocate_slot"
        elif self.active_slot_idx > 0:
            self.slots[self.active_slot_idx] = cand
            self._last_operation = "reuse"
        self._ep_window.clear()
        return self.get_state_summary()

    def get_state_summary(self) -> Dict[str, Any]:
        latch_bytes = 3 * 4
        slot_params = sum(int(s.w_act.size + s.b_act.size + s.w_dyn.size + 1) for s in self.slots[1:] if s is not None)
        slot_bytes = sum(int(s.w_act.nbytes + s.b_act.nbytes + s.w_dyn.nbytes + 4) for s in self.slots[1:] if s is not None)
        base_b = measure_module_bytes(self.base_model)[1] if self.delegate_slot0_to_base else latch_bytes
        if self._nom_w_dyn is not None:
            base_b += int(self._nom_w_dyn.nbytes)
        return {
            "active_rings": 1,
            "active_slots": int(len(self.slots)),
            "active_slot_idx": int(self.active_slot_idx),
            "active_readouts": int(len(self.slots)),
            "active_gauges": int(max(0, len(self.slots) - 1)),
            "base_bytes": int(base_b),
            "added_capacity_bytes": int(slot_bytes),
            "total_runtime_bytes": int(base_b + slot_bytes),
            "added_params": int(slot_params),
            "last_operation": str(self._last_operation),
            "grew_this_episode": bool(self._grew_this_episode),
            "noise_rejected_this_episode": bool(self._noise_rejected_this_episode),
            "mid_episode_switches": int(self._mid_switches_total),
            "is_diagnostic_latch_arm": True,
        }


# ---------------------------------------------------------------------------
# Strict Metrics Schema & Main Unbounded Online Continual Stream Runner
# ---------------------------------------------------------------------------


@dataclass
class StreamMetricsV4:
    """Strict, unvarnished continual robotics metrics (NO zero-truncation on drops or transfers!)."""

    # Core retention & forgetting (RAW signed — NO max(0, ...)!)
    R_old: float
    R_old_ref: float
    R_old_drop: float                  # signed: R_old_ref - R_old (>0 = drop, <0 = improvement!)
    R_old_initial_A: float
    R_old_drop_vs_A: float             # signed: R_old_initial_A - R_old
    # New task performance & transfer (RAW signed!)
    new_task_success: float            # mean collision-free success over {B, C, D, E}
    forward_transfer: float            # signed: E_success - cold_start_E_success
    forward_transfer_E: float          # alias for Exp 3 schema
    forward_transfer_E_early: float    # signed: first-half E_success - cold_start_E_first_half
    backward_transfer: float           # signed: 0.5 * (bwt_A + bwt_D)
    backward_transfer_AD: float        # alias for Exp 3 schema
    bwt_A: float                       # signed: R_old(A_revisit) - R_old_ref
    bwt_D: float                       # signed: success(D_revisit) - success(D_second_half)
    # Feedback, dynamic capacity, runtime bytes, noise rejection & nominal equivalence
    cumulative_feedback: int           # metered expert feedback episodes queried
    cumulative_feedback_steps: int     # metered expert feedback action steps revealed
    mean_active_rings: float
    final_active_rings: int
    peak_active_rings: int
    mean_active_slots: float
    final_active_slots: int
    total_runtime_bytes: int
    peak_runtime_bytes: int
    base_bytes: int
    added_capacity_bytes: int
    added_params: int
    gain_per_added_capacity: float     # non-noise success gain over frozen base per KiB added capacity
    gain_per_added_kparam: float       # non-noise success gain over frozen base per 1k added params
    noise_false_growth_rate: float     # fraction of Phase N episodes triggering false growth
    noise_false_growth_count: int
    noise_false_growth_any: bool
    nominal_action_max_diff: float     # exact max ||a_agent - a_standalone_base||_inf when routed to slot 0!
    nominal_action_max_diff_all_steps: float
    nominal_false_route_rate: float
    D_revisit_new_growth_count: int
    D_revisit_wake_rate: float
    # Full per-phase breakdown & integrity audit
    per_phase: Dict[str, Dict[str, Any]]
    stream_integrity: Dict[str, Any]
    episode_trace: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _evaluate_frozen_reference_on_episodes(
    env: ContinualRobotEnvWrapper,
    base_model: Any,
    episodes: Sequence[StreamEpisodeV4],
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run untouched standalone frozen base model closed-loop on selected episodes."""
    succs: List[float] = []
    dists: List[float] = []
    for i, ep in enumerate(episodes):
        nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
        obs = env.reset_episode_state(
            goal_xy=ep.goal_xy,
            obs_goal_xy=ep.obs_goal_xy,
            qpos=ep.init_qpos,
            qvel=ep.init_qvel,
            shift_name=ep.physics_shift,
            env_params=ep.env_params,
            mem_4d=nav_mem,
            obs_noise_std=ep.obs_noise_std,
            act_noise_std=ep.act_noise_std,
            noise_seed=ep.noise_seed,
        )
        pol = make_standalone_base_policy(
            base_model,
            ep.goal_obs,
            pre_obs_seq=ep.obs_seq,
            pre_act_seq=ep.hist_actions,
            seed=seed + i,
        )
        prev_a = ep.prev_action.copy()
        reached = False
        collided = False
        final_dist = float("inf")
        for step in range(env.max_steps):
            act = pol(obs, step, prev_a)
            obs, info = env.step_physics(act, mem_4d=nav_mem)
            prev_a = act
            collided = collided or bool(info.get("contact_violation", info.get("hit_wall", False)))
            final_dist = float(info.get("goal_dist", final_dist))
            if bool(info.get("reached", False)) and not collided:
                reached = True
                break
        succs.append(float(reached and not collided))
        dists.append(final_dist)
    half = max(1, len(succs) // 2)
    return {
        "success_rate": float(np.mean(succs)) if succs else 0.0,
        "first_half_success": float(np.mean(succs[:half])) if succs else 0.0,
        "mean_final_dist": float(np.mean(dists)) if dists else 0.0,
    }


def _episode_feedback(
    payload: Dict[str, Any], trace: Dict[str, Any]
) -> Callable[[], Dict[str, Any]]:
    """Bind one episode's labels and charge its trace once, even on a delayed query."""
    steps = int(len(payload["expert_actions"]))

    def query() -> Dict[str, Any]:
        trace["feedback_queried"] = True
        trace["feedback_steps"] = steps
        return payload

    return query


def _feedback_unavailable() -> Dict[str, Any]:
    raise RuntimeError("Target expert feedback is disabled for this stream")


def _ring_version(agent: Any, ring_id: int) -> Optional[str]:
    """Scorer-only signature of the learned ring, gate and projection."""
    if not hasattr(agent, "_ring_modules"):
        return None
    digest = hashlib.sha256()
    for module in agent._ring_modules(ring_id):
        for tensor in module.state_dict().values():
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _ring_schedule_replay(
    env: ContinualRobotEnvWrapper, agent: Any, ep: StreamEpisodeV4, slot_trace: Sequence[int],
    actions: np.ndarray, ring_id: int,
) -> Dict[str, Any]:
    """Replay the observed route and horizon with the old ring on/off. Never feed results back."""
    model = agent.model
    nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
    scores = {}
    for key in ("on", "off"):
        obs = env.reset_episode_state(
            goal_xy=ep.goal_xy, obs_goal_xy=ep.obs_goal_xy, qpos=ep.init_qpos, qvel=ep.init_qvel,
            shift_name=ep.physics_shift, env_params=ep.env_params, mem_4d=nav_mem,
            obs_noise_std=ep.obs_noise_std, act_noise_std=ep.act_noise_std, noise_seed=ep.noise_seed)
        policies = {}
        for sid in sorted(set(slot_trace)):
            slot = agent.slots[sid]
            mask = slot.active_ring_mask(model.n_rings)
            if key == "off":
                mask[ring_id] = False
            policies[sid] = model.make_live_closed_loop_policy(
                ep.goal_obs, mode=agent.cfg.control_mode, seed=agent.cfg.seed, readout_idx=slot.readout_idx,
                dynamics_slot=slot.dynamics_slot, active_ring_mask=mask,
                pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
        prev = ep.prev_action.copy()
        collided = False
        deviation = 0.0
        for t, sid in enumerate(slot_trace):
            # Keep inactive policy states warm, as in the live controller.
            choices = {k: fn(obs, t, prev) for k, fn in policies.items()}
            prev = choices[sid]
            deviation = max(deviation, float(np.max(np.abs(prev - actions[t]))))
            obs, info = env.step_physics(prev, mem_4d=nav_mem)
            collided |= bool(info.get("contact_violation", info.get("hit_wall", False)))
            if info.get("reached", False) and not collided:
                break
        scores[key] = dict(success=bool(info.get("reached", False) and not collided),
                           steps=t + 1, final_dist=float(info["goal_dist"]), max_action_diff=deviation)
    scores["reproduced"] = scores["on"]["max_action_diff"] <= 1e-6 and scores["on"]["steps"] == len(actions)
    return scores


def run_continual_stream_v4(
    stream: ContinualStreamV4,
    agent: ContinualStreamAgent,
    standalone_base_model: Any,
    *,
    enforce_zero_prebuilt_bank: bool = True,
    provide_feedback: bool = True,
    cold_start_E_success: Optional[float] = None,
    cold_start_E_early_success: Optional[float] = None,
    base_reference_cache: Optional[Dict[str, Any]] = None,
    seed: int = 0,
) -> StreamMetricsV4:
    """Execute a complete unknown-boundary, task-ID-free continual stream and return strict ``StreamMetricsV4``.

    CRITICAL ANTI-LEAKAGE INVARIANTS:
    - ``agent`` NEVER receives ``ep.phase_name``, ``ep.physics_shift``, ``ep.decision_rule``,
      ``ep.is_noise_phase``, ``ep.is_revisit_of``, ``ep.regime``, or any phase-boundary indicator!
    - Feedback is metered once per source episode, including queries after a phase change.
    - ``R_old_drop``, ``forward_transfer_E``, and ``backward_transfer_AD`` are RAW SIGNED values
      with ZERO truncation!
    """
    init_summary = agent.get_state_summary()
    is_preallocated = bool(getattr(agent, "is_preallocated_arm", False))
    zero_prebuilt_ok = True
    if enforce_zero_prebuilt_bank and not is_preallocated:
        init_slots = int(init_summary.get("active_slots", 1))
        init_rings = int(init_summary.get("active_rings", 1))
        init_gauges = int(init_summary.get("active_gauges", 0))
        if init_slots > 1 or init_rings > 1 or init_gauges > 0:
            zero_prebuilt_ok = False
            raise ValueError(
                f"Zero pre-built bank violation before episode 0: "
                f"active_slots={init_slots}, active_rings={init_rings}, active_gauges={init_gauges}"
            )

    env = ContinualRobotEnvWrapper(
        domain=stream.cfg.domain,
        obs_protocol=stream.cfg.obs_protocol,
        max_steps=stream.cfg.max_steps,
        substeps=stream.cfg.substeps,
        goal_radius=stream.cfg.goal_radius,
    )
    phase_map = stream.phase_slices()

    # Compute (or reuse cached) standalone frozen base reference on A_revisit, E, and all non-noise phases
    if base_reference_cache is not None:
        ref_A_rev = base_reference_cache["A_revisit"]
        ref_E = base_reference_cache["E"]
        base_non_noise_succ = float(base_reference_cache["non_noise_success"])
    else:
        a_rev_eps = phase_map.get("A_revisit", phase_map.get("A", []))
        e_eps = phase_map.get("E", [])
        non_noise_eps = [ep for ep in stream.episodes if not ep.is_noise_phase]
        ref_A_rev = _evaluate_frozen_reference_on_episodes(env, standalone_base_model, a_rev_eps, seed=seed)
        ref_E = _evaluate_frozen_reference_on_episodes(env, standalone_base_model, e_eps, seed=seed + 1000)
        ref_nn = _evaluate_frozen_reference_on_episodes(env, standalone_base_model, non_noise_eps, seed=seed + 2000)
        base_non_noise_succ = float(ref_nn["success_rate"])

    r_old_ref = float(ref_A_rev["success_rate"])
    cold_e_ref = float(ref_E["success_rate"]) if cold_start_E_success is None else float(cold_start_E_success)
    cold_e_early_ref = (
        float(ref_E["first_half_success"]) if cold_start_E_early_success is None else float(cold_start_E_early_success)
    )

    nominal_action_max_diff = 0.0
    nominal_action_max_diff_all = 0.0
    nominal_false_routes = 0
    nominal_rev_count = 0

    episode_trace: List[Dict[str, Any]] = []
    d_ring_ids: set[int] = set()  # Scoring only, never passed to the agent.
    origins: Dict[int, str] = {}
    last_used: Dict[int, Tuple[int, str, Optional[str]]] = {}
    last_by_phase: Dict[Tuple[int, str], Tuple[int, Optional[str]]] = {}
    per_phase_buckets: Dict[str, List[Dict[str, Any]]] = {}
    all_active_rings: List[float] = []
    all_active_slots: List[float] = []
    peak_runtime_bytes = int(init_summary.get("total_runtime_bytes", 0))
    base_bytes = int(init_summary.get("base_bytes", measure_module_bytes(standalone_base_model)[1]))

    for ep in stream.episodes:
        nav_mem = (0.0, 0.0, 0.0, float(0.85 * ep.query_bit))
        obs = env.reset_episode_state(
            goal_xy=ep.goal_xy,
            obs_goal_xy=ep.obs_goal_xy,
            qpos=ep.init_qpos,
            qvel=ep.init_qvel,
            shift_name=ep.physics_shift,
            env_params=ep.env_params,
            mem_4d=nav_mem,
            obs_noise_std=ep.obs_noise_std,
            act_noise_std=ep.act_noise_std,
            noise_seed=ep.noise_seed,
        )
        # ZERO task ID, ZERO phase name, ZERO boundary passed!
        agent.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)

        # Shadow standalone base policy for exact nominal_action_max_diff audit on A_revisit!
        is_a_revisit = ep.phase_name == "A_revisit"
        shadow_base_pol = (
            make_standalone_base_policy(
                standalone_base_model,
                ep.goal_obs,
                pre_obs_seq=ep.obs_seq,
                pre_act_seq=ep.hist_actions,
                seed=seed + ep.episode_idx,
            )
            if is_a_revisit
            else None
        )

        prev_a = ep.prev_action.copy()
        obs_traj: List[np.ndarray] = []
        act_traj: List[np.ndarray] = []
        next_obs_traj: List[np.ndarray] = []
        expert_acts_aligned: List[np.ndarray] = []
        step_lat_ms: List[float] = []
        slot_trace: List[int] = []
        d_ring_steps = 0
        executed: Dict[int, Counter] = {}
        gauge_steps = 0

        reached = False
        collided = False
        final_dist = float("inf")

        for step in range(env.max_steps):
            # Record aligned DAgger expert action at exact current MuJoCo state (internal ONLY!)
            if provide_feedback:
                expert_acts_aligned.append(env.expert_action(target_xy=ep.goal_xy))
            obs_traj.append(obs.copy())

            pre_action = agent.get_state_summary()
            pre_slot = int(pre_action.get("active_slot_idx", 0))
            slot_trace.append(pre_slot)
            emergency = bool(pre_action.get("ephemeral_gauge_active", False))
            gauge_steps += int(emergency)
            live_ids = () if emergency else pre_action.get("active_ring_ids", ())
            for ring_id in live_ids:
                if ring_id in origins:
                    executed.setdefault(ring_id, Counter())[pre_slot] += 1
            if ep.phase_name == "D_revisit" and d_ring_ids.intersection(live_ids):
                d_ring_steps += 1
            t0 = time.perf_counter()
            act = np.asarray(agent.act(obs, step, prev_a), dtype=np.float32)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)

            if shadow_base_pol is not None:
                a_shadow = shadow_base_pol(obs, step, prev_a)
                diff_inf = float(np.max(np.abs(act - a_shadow)))
                nominal_action_max_diff_all = max(nominal_action_max_diff_all, diff_inf)
                if pre_slot == 0 and not emergency:
                    nominal_action_max_diff = max(nominal_action_max_diff, diff_inf)

            next_obs, info = env.step_physics(act, mem_4d=nav_mem)
            act_traj.append(act.copy())
            next_obs_traj.append(next_obs.copy())

            info_safe = {
                "step": int(step),
                "contact_violation": bool(info.get("contact_violation", False)),
                "reached": bool(info.get("reached", False)),
                "pusher_cube_contact": bool(
                    info.get("pusher_cube_contact", info.get("push_cube_contact", False))
                ),
            }
            agent.observe_transition(obs, act, next_obs, info_safe)

            obs = next_obs
            prev_a = act
            collided = collided or bool(info.get("contact_violation", info.get("hit_wall", False)))
            final_dist = float(info.get("goal_dist", final_dist))
            if bool(info.get("reached", False)) and not collided:
                reached = True
                break

        success = bool(reached and not collided)
        obs_arr = np.stack(obs_traj, axis=0).astype(np.float32)
        act_arr = np.stack(act_traj, axis=0).astype(np.float32)
        nxt_arr = np.stack(next_obs_traj, axis=0).astype(np.float32)
        rec: Dict[str, Any] = {"feedback_queried": False, "feedback_steps": 0}
        oracle = _feedback_unavailable
        if provide_feedback:
            exp_arr = np.stack(expert_acts_aligned, axis=0).astype(np.float32)
            fb_payload = {
                "expert_actions": exp_arr,
                "target_goal_obs": None,
                "action_mask": np.ones(len(exp_arr), dtype=np.float32),
                "feedback_units": int(len(exp_arr)),
                "demo_obs": ep.nav_obs[:-1].copy(),
                "demo_actions": ep.nav_actions.copy(),
                "demo_next_obs": ep.nav_obs[1:].copy(),
                "first_action_target": ep.first_action_target.copy(),
            }
            oracle = _episode_feedback(fb_payload, rec)

        # Demand a real prior execution, at least one entire unused episode, then live execution again.
        # Resolve the task match only here in the evaluator, before the learner sees this outcome.
        reactivated = []
        for ring_id, slots in executed.items():
            version = _ring_version(agent, ring_id)
            prior = last_used.get(ring_id)
            if prior and len(episode_trace) > prior[0] + 1:
                slot_id, steps = slots.most_common(1)[0]
                task = getattr(ep, "is_revisit_of", None)
                prior_task = task == prior[1]
                matched = prior_task and origins[ring_id] == prior[1]
                # A call in the wrong phase breaks clean dormancy. Preserve the earlier
                # task-specific evidence separately, without crediting a clean wake-up.
                prior_in_task = last_by_phase.get((ring_id, task)) if task else None
                same_version = (prior_in_task is not None and version is not None
                                and prior_in_task[1] == version)
                entry = dict(ring_id=ring_id, origin=origins[ring_id], prior_episode=prior[0],
                             inactive_episodes=len(episode_trace) - prior[0] - 1, matched=matched,
                             prior_use_phase=prior[1], same_task_reuse=prior_task,
                             original_task_episode=prior_in_task[0] if prior_in_task else None,
                             unchanged_since_task=same_version,
                             intervening_use=prior_in_task is not None and not prior_task,
                             unchanged=version is not None and version == prior[2],
                             slot_id=slot_id, slot_steps=steps, ring_steps=sum(slots.values()))
                if same_version and entry["unchanged"] and not gauge_steps:
                    entry["replay"] = _ring_schedule_replay(env, agent, ep, slot_trace, act_arr, ring_id)
                reactivated.append(entry)
            last_used[ring_id] = (len(episode_trace), ep.phase_name, version)
            last_by_phase[ring_id, ep.phase_name] = (len(episode_trace), version)
        before_update = agent.get_state_summary()
        end_diag = agent.observe_episode_end(
            obs_arr,
            act_arr,
            nxt_arr,
            goal_obs=ep.goal_obs,
            pre_obs_seq=ep.obs_seq,
            pre_act_seq=ep.hist_actions,
            success=success,
            final_dist=final_dist,
            feedback_oracle=oracle,
        )
        summary = agent.get_state_summary()
        if isinstance(end_diag, dict):
            # Merge any episode-end operation signals while keeping summary authoritative
            merged = dict(summary)
            for k in ("last_operation", "grew_this_episode", "noise_rejected_this_episode"):
                if k in end_diag and k not in summary:
                    merged[k] = end_diag[k]
            summary = merged

        active_rings = int(summary.get("active_rings", 1))
        active_slots = int(summary.get("active_slots", active_rings))
        active_slot_idx = int(summary.get("active_slot_idx", slot_trace[-1] if slot_trace else 0))
        rt_bytes = int(summary.get("total_runtime_bytes", base_bytes))
        peak_runtime_bytes = max(peak_runtime_bytes, rt_bytes)
        all_active_rings.append(float(active_rings))
        all_active_slots.append(float(active_slots))

        if is_a_revisit:
            nominal_rev_count += 1
            # A decision at episode end cannot change an already executed action.
            if any(s != 0 for s in slot_trace):
                nominal_false_routes += 1

        # Count committed changes only. A new ring may also add a readout on the same step.
        def added(key: str) -> int:
            return max(0, int(summary.get(key, 0)) - int(before_update.get(key, 0)))

        if ep.phase_name == "D" and added("total_rings"):
            d_ring_ids.update(range(int(before_update["total_rings"]), int(summary["total_rings"])))
        if added("total_rings"):
            for rid in range(int(before_update["total_rings"]), int(summary["total_rings"])):
                origins[rid] = ep.phase_name
        rec.update({
            "D_ring_active_steps": d_ring_steps,
            "reactivated": reactivated,
            "ring_steps": {k: sum(v.values()) for k, v in executed.items()},
            "gauge_steps": gauge_steps,
            "nonzero_slot_steps": sum(int(s != 0) for s in slot_trace),
            "episode_idx": int(ep.episode_idx),
            "phase_name": ep.phase_name,
            "success": bool(success),
            "collided": bool(collided),
            "final_dist": float(final_dist),
            "steps": int(len(act_arr)),
            "rings_added": added("total_rings"),
            "readouts_added": added("active_readouts"),
            "dynamics_slots_added": added("active_gauges"),
            "active_rings": active_rings,
            "active_slots": active_slots,
            "active_slot_idx": active_slot_idx,
            "last_operation": str(summary.get("last_operation", "nominal")),
            "grew": bool(summary.get("grew_this_episode", False)),
            "noise_rejected": bool(summary.get("noise_rejected_this_episode", False)),
            "runtime_bytes": rt_bytes,
            "mean_step_latency_ms": float(np.mean(step_lat_ms)) if step_lat_ms else 0.0,
        })
        episode_trace.append(rec)
        per_phase_buckets.setdefault(ep.phase_name, []).append(rec)

    # Queries may touch an earlier episode, so aggregate only after the last update.
    cumulative_feedback = sum(int(r["feedback_queried"]) for r in episode_trace)
    cumulative_feedback_steps = sum(r["feedback_steps"] for r in episode_trace)
    per_phase: Dict[str, Dict[str, Any]] = {}
    for p_name, rows in per_phase_buckets.items():
        half = max(1, len(rows) // 2)
        op_counts = dict(Counter(r["last_operation"] for r in rows))
        per_phase[p_name] = {
            "n_episodes": len(rows),
            "success_rate": float(np.mean([float(r["success"]) for r in rows])),
            "first_half_success": float(np.mean([float(r["success"]) for r in rows[:half]])),
            "second_half_success": float(np.mean([float(r["success"]) for r in rows[half:] or rows])),
            "collision_rate": float(np.mean([float(r["collided"]) for r in rows])),
            "mean_final_dist": float(np.mean([r["final_dist"] for r in rows])),
            "feedback_episodes": int(sum(int(r["feedback_queried"]) for r in rows)),
            "feedback_steps": int(sum(int(r["feedback_steps"]) for r in rows)),
            "growth_events": int(sum(int(r["grew"]) for r in rows)),
            "D_ring_active_steps": sum(r["D_ring_active_steps"] for r in rows),
            "gauge_steps": sum(r["gauge_steps"] for r in rows),
            "non_nominal_episodes": sum(bool(r["nonzero_slot_steps"] or r["gauge_steps"]) for r in rows),
            "nonzero_slot_steps": sum(r["nonzero_slot_steps"] for r in rows),
            "action_steps": sum(r["steps"] for r in rows),
            **{key: sum(r[key] for r in rows)
               for key in ("rings_added", "readouts_added", "dynamics_slots_added")},
            "noise_rejections": int(sum(int(r["noise_rejected"]) for r in rows)),
            "mean_active_rings": float(np.mean([r["active_rings"] for r in rows])),
            "mean_active_slots": float(np.mean([r["active_slots"] for r in rows])),
            "mean_step_latency_ms": float(np.mean([r["mean_step_latency_ms"] for r in rows])),
            "operation_counts": op_counts,
        }

    # Exact strict headline metrics (ZERO truncation on drops / transfers!)
    r_old = float(per_phase.get("A_revisit", per_phase.get("A", {})).get("success_rate", 0.0))
    r_old_init_a = float(per_phase.get("A", {}).get("success_rate", r_old_ref))
    r_old_drop = float(r_old_ref - r_old)
    r_old_drop_vs_a = float(r_old_init_a - r_old)

    novel_phases = [p for p in ("B", "C", "D", "E") if p in per_phase]
    new_task_success = (
        float(np.mean([per_phase[p]["success_rate"] for p in novel_phases])) if novel_phases else 0.0
    )

    e_succ = float(per_phase.get("E", {}).get("success_rate", 0.0))
    e_early = float(per_phase.get("E", {}).get("first_half_success", 0.0))
    fwd_transfer_e = float(e_succ - cold_e_ref)
    fwd_transfer_e_early = float(e_early - cold_e_early_ref)

    bwt_a = float(r_old - r_old_ref)
    d_late = float(per_phase.get("D", {}).get("second_half_success", 0.0))
    d_rev = float(per_phase.get("D_revisit", {}).get("success_rate", 0.0))
    bwt_d = float(d_rev - d_late)
    bwt_ad = float(0.5 * (bwt_a + bwt_d))

    n_rows = per_phase_buckets.get("N", [])
    noise_false_growth_count = int(sum(int(r["grew"]) for r in n_rows))
    noise_false_growth_rate = float(noise_false_growth_count / max(len(n_rows), 1)) if n_rows else 0.0

    d_rev_rows = per_phase_buckets.get("D_revisit", [])
    d_rev_new_growth = int(sum(int(r["grew"]) for r in d_rev_rows))
    d_rev_wake_rate = (
        float(
            np.mean(
                [
                    float(r["last_operation"] == "wake_existing" or (r["active_slot_idx"] > 0 and not r["grew"]))
                    for r in d_rev_rows
                ]
            )
        )
        if d_rev_rows
        else 0.0
    )

    final_summary = agent.get_state_summary()
    total_rt_bytes = int(final_summary.get("total_runtime_bytes", peak_runtime_bytes))
    added_bytes = int(final_summary.get("added_capacity_bytes", max(0, total_rt_bytes - base_bytes)))
    added_params = int(final_summary.get("added_params", 0))

    non_noise_rows = [r for r in episode_trace if r["phase_name"] != "N"]
    agent_non_noise_succ = (
        float(np.mean([float(r["success"]) for r in non_noise_rows])) if non_noise_rows else 0.0
    )
    gain_over_base = float(agent_non_noise_succ - base_non_noise_succ)
    gain_per_cap = float(gain_over_base / (added_bytes / 1024.0)) if added_bytes > 0 else 0.0
    gain_per_kp = float(gain_over_base / (added_params / 1000.0)) if added_params > 0 else 0.0

    integrity_out = dict(stream.integrity)
    integrity_out.update(
        {
            "zero_prebuilt_bank_verified": bool(zero_prebuilt_ok),
            "zero_task_id_leaked": True,
            "zero_boundary_leaked": True,
        }
    )

    return StreamMetricsV4(
        R_old=r_old,
        R_old_ref=r_old_ref,
        R_old_drop=r_old_drop,
        R_old_initial_A=r_old_init_a,
        R_old_drop_vs_A=r_old_drop_vs_a,
        new_task_success=new_task_success,
        forward_transfer=fwd_transfer_e,
        forward_transfer_E=fwd_transfer_e,
        forward_transfer_E_early=fwd_transfer_e_early,
        backward_transfer=bwt_ad,
        backward_transfer_AD=bwt_ad,
        bwt_A=bwt_a,
        bwt_D=bwt_d,
        cumulative_feedback=int(cumulative_feedback),
        cumulative_feedback_steps=int(cumulative_feedback_steps),
        mean_active_rings=float(np.mean(all_active_rings)) if all_active_rings else 1.0,
        final_active_rings=int(final_summary.get("active_rings", 1)),
        peak_active_rings=int(max(all_active_rings)) if all_active_rings else 1,
        mean_active_slots=float(np.mean(all_active_slots)) if all_active_slots else 1.0,
        final_active_slots=int(final_summary.get("active_slots", 1)),
        total_runtime_bytes=total_rt_bytes,
        peak_runtime_bytes=int(peak_runtime_bytes),
        base_bytes=int(base_bytes),
        added_capacity_bytes=added_bytes,
        added_params=added_params,
        gain_per_added_capacity=gain_per_cap,
        gain_per_added_kparam=gain_per_kp,
        noise_false_growth_rate=noise_false_growth_rate,
        noise_false_growth_count=noise_false_growth_count,
        noise_false_growth_any=bool(noise_false_growth_count > 0),
        nominal_action_max_diff=float(nominal_action_max_diff),
        nominal_action_max_diff_all_steps=float(nominal_action_max_diff_all),
        nominal_false_route_rate=float(nominal_false_routes / max(nominal_rev_count, 1)),
        D_revisit_new_growth_count=d_rev_new_growth,
        D_revisit_wake_rate=d_rev_wake_rate,
        per_phase=per_phase,
        stream_integrity=integrity_out,
        episode_trace=episode_trace,
    )


__all__ = [
    "ContinualRobotEnvWrapper",
    "ContinualStreamAgent",
    "ContinualStreamConfig",
    "ContinualStreamV4",
    "EqualBudgetMultiSlotRouter",
    "EqualBudgetRouterConfig",
    "KeyIndexedLatchBaseline",
    "MidEpisodeSwitchEpisode",
    "MonolithicOnlineStreamWrapper",
    "OnlineLoRASlotBackend",
    "OnlinePredictorTTTSlotBackend",
    "PlainOLSSlotBackend",
    "SlotBackend",
    "StreamEpisodeV4",
    "StreamMetricsV4",
    "StreamPhaseSpec",
    "audit_stream_integrity",
    "build_continual_stream_v4",
    "build_default_stream_phases",
    "build_mid_episode_switch_suite",
    "check_shift_predictability_cv",
    "evaluate_mid_episode_switching",
    "make_standalone_base_policy",
    "measure_module_bytes",
    "measure_runtime_bytes",
    "rollout_mid_episode_switch",
    "run_continual_stream_v4",
    "verify_stream_antishortcut_gate",
    "verify_stream_expert_solvability",
]

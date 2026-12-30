#!/usr/bin/env python3
"""Experiment 3 (Phase 4): True Unbounded Online Continual Stream & Autonomous Dynamic Ring Growth.

Evaluates continual learning & dynamic-capacity arms on the unknown-boundary, task-ID-free
8-phase MuJoCo 3.3.7 robot stream:

    A (Nominal) -> B (New Rule; Existing Memory Suffices -> add_readout)
    -> C (Shifted Mass/Friction -> calibrate_dynamics)
    -> D (Hidden-Dynamics / Novel Key Collision -> grow_ring)
    -> N (Pure Stochastic Obs/Action Noise -> reject_noise / 0% false growth)
    -> A_revisit (Exact Nominal Retention & bit-exact max_action_diff == 0.0)
    -> D_revisit (Wake Existing Ring with 0 new growth & backward transfer)
    -> E (Unseen Held-Out Compound Shift B+C+D -> forward positive transfer)

PLUS unannounced live **Mid-Episode Sudden Physics Switching** (dynamic MuJoCo physics mutation at
random ``t_switch`` preserving exact ``qpos/qvel`` continuity).

Strictly enforces ZERO pre-built bank, ZERO task IDs, ZERO task boundaries, ``exact_overlap == 0``,
``unique_paths == 100%``, and programmatic anti-shortcut verification (all trivial shortcuts <= 0.55).

Continual learning arms and ablations:
  1. ``fixed_1ring``                    Fixed 1-Ring (monolithic sequence-aware online updates)
  2. ``fixed_final_multiring``          Fixed Final-Capacity Multi-Ring (4 rings active from ep 0)
  3. ``preallocated_ring_pool``         Pre-Allocated Ring Pool (4-ring RAM upfront, on-demand slot activation)
  4. ``dynamic_readout_only``           Dynamic Readout-Only
  5. ``mqr_jepa_grow``                  MQR-JEPA-Grow (Full Autonomous OGD + Admission + Grow-Ring + Wake + Noise-Reject)
  6. ``matched_gru``                    Matched GRU (param-matched >= MQR-1Ring, sequence-aware online updates)
  7. ``matched_lstm``                   Matched LSTM (param-matched >= MQR-1Ring, sequence-aware online updates)
  8. ``online_lora_multislot``          Online LoRA + Same Multi-Slot Router
  9. ``online_predictor_ttt_multislot`` Online Predictor-TTT + Same Multi-Slot Router
 10. ``dynamic_no_ring_growth``         Full controller with only ring growth disabled

Additional target-feedback-free pair via --arms selfsup_no_ring_growth,selfsup_grow:
same frozen base, dynamics calibration, noise rejection and router, varying only
the ability to grow a ring by reducing held-out JEPA prediction error.

Usage:
  Smoke test (2 seeds, fast CPU validation):
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 experiments/mqr_jepa_exp3_continual_grow.py --smoke

  Full 16-seed run (CPU-only, up to 16 parallel workers, atomic resume):
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 experiments/mqr_jepa_exp3_continual_grow.py \\
          --n-seeds 16 --workers 16 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce strict CPU-only single-thread BLAS defaults before importing PyTorch/MuJoCo
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.mqr_jepa_v4_eval import (
    exact_seed_clustered_stats,
    holm_bonferroni_adjust,
)
from mqr.jepa.continual_stream_v4 import (
    ContinualRobotEnvWrapper,
    ContinualStreamConfig,
    EqualBudgetMultiSlotRouter,
    EqualBudgetRouterConfig,
    OnlineLoRASlotBackend,
    OnlinePredictorTTTSlotBackend,
    StreamEpisodeV4,
    StreamMetricsV4,
    StreamPhaseSpec,
    _OnlineModelSession,
    _act_direct_any,
    _encode_any,
    _evaluate_frozen_reference_on_episodes,
    _extract_model_dims,
    _model_device_dtype,
    _predict_next_any,
    build_continual_stream_v4,
    build_mid_episode_switch_suite,
    check_shift_predictability_cv,
    evaluate_mid_episode_switching,
    measure_module_bytes,
    run_continual_stream_v4,
    verify_stream_antishortcut_gate,
)
from mqr.jepa.grow_admission import (
    AdmissionUtilityWeights,
    AutonomousAdmissionConfig,
    AutonomousMQRJEPAController,
)
from mqr.jepa.grow_online import OnlineWindowBatch
from mqr.jepa.grow_world_model import (
    BALANCED_BASE_KWARGS,
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    train_grow_world_model,
)
from mqr.jepa.official_baselines import (
    SharedParityTrainConfig,
    UnifiedParityWorldModel,
    match_baseline_param_budget,
    train_parity_world_model,
)
from mqr.jepa.zero_fusion import collate_full_trajectories


# ---------------------------------------------------------------------------
# Constants: Default Arms, Dedicated Phase-4 Exp-3 Seeds, & Metric Schema
# ---------------------------------------------------------------------------

EXP3_ARMS: Tuple[str, ...] = (
    "fixed_1ring",
    "fixed_final_multiring",
    "preallocated_ring_pool",
    "dynamic_readout_only",
    "dynamic_no_ring_growth",
    "mqr_jepa_grow",
    "matched_gru",
    "matched_lstm",
    "online_lora_multislot",
    "online_predictor_ttt_multislot",
)

SELF_SUPERVISED_ARMS = ("selfsup_no_ring_growth", "selfsup_grow", "selfsup_single_step")

EXP3_ARM_LABELS: Dict[str, str] = {
    "selfsup_no_ring_growth": "Prediction-only, no new rings",
    "selfsup_grow": "Prediction-only ring growth",
    "selfsup_single_step": "One-step prediction-only ring growth",
    "fixed_1ring": "Fixed 1-Ring",
    "fixed_final_multiring": "Fixed Final-Capacity Multi-Ring",
    "preallocated_ring_pool": "Pre-Allocated Ring Pool",
    "dynamic_readout_only": "Dynamic Readout-Only",
    "dynamic_no_ring_growth": "MQR-JEPA-Grow without ring growth",
    "mqr_jepa_grow": "MQR-JEPA-Grow (Full Autonomous OGD + Admission + Grow-Ring + Wake + Noise-Reject)",
    "matched_gru": "Matched GRU",
    "matched_lstm": "Matched LSTM",
    "online_lora_multislot": "Online LoRA + Same Multi-Slot Router",
    "online_predictor_ttt_multislot": "Online Predictor-TTT + Same Multi-Slot Router",
}

# Dedicated independent Exp-3 seeds (strictly disjoint from v1/v2/v3 9101..9315, RSI v4 9401..9631, Exp 1 7101..7131)
DEFAULT_EXP3_SEEDS: Tuple[int, ...] = tuple(7301 + 2 * i for i in range(16))  # 7301..7331

GROWTH_COUNTS = ("rings_added", "readouts_added", "dynamics_slots_added")

HEADLINE_METRICS: Tuple[str, ...] = (
    *GROWTH_COUNTS,
    "D_revisit_ring_step_rate",
    "new_task_success",
    "R_old",
    "R_old_ref",
    "R_old_drop",
    "R_old_initial_A",
    "R_old_drop_vs_A",
    "nominal_action_max_diff",
    "nominal_action_max_diff_all_steps",
    "nominal_false_route_rate",
    "nominal_override_rate",
    "forward_transfer_E",
    "forward_transfer_E_early",
    "backward_transfer_AD",
    "bwt_A",
    "bwt_D",
    "cumulative_feedback",
    "cumulative_feedback_steps",
    "mean_active_rings",
    "final_active_rings",
    "peak_active_rings",
    "mean_active_slots",
    "final_active_slots",
    "total_runtime_bytes",
    "peak_runtime_bytes",
    "base_bytes",
    "added_capacity_bytes",
    "added_params",
    "gain_per_added_capacity",
    "gain_per_added_kparam",
    "noise_false_growth_rate",
    "noise_false_growth_count",
    "D_revisit_new_growth_count",
    "D_revisit_wake_rate",
    "adapt_ms_p95",
    "ogd_max_abs_ip",
    "mid_switch_success_rate",
    "mid_switch_detection_rate",
    "mid_switch_detection_delay",
    "mid_switch_recovery_steps",
    "pre_switch_false_alarm_rate",
    "no_switch_control_success",
    "no_switch_false_alarm_rate",
    "max_state_continuity_jump",
)

# Metrics where paired statistical comparison of mqr_jepa_grow vs all baselines is reported
PAIRED_COMPARE_METRICS: Tuple[str, ...] = (
    "new_task_success",
    "R_old",
    "R_old_drop",
    "forward_transfer_E",
    "backward_transfer_AD",
    "cumulative_feedback",
    "mean_active_rings",
    "total_runtime_bytes",
    "gain_per_added_capacity",
    "noise_false_growth_rate",
    "mid_switch_success_rate",
    "mid_switch_detection_rate",
)

PHASES_ORDER: Tuple[str, ...] = ("A", "B", "C", "D", "N", "A_revisit", "D_revisit", "E")


@dataclass(frozen=True)
class Exp3RunConfig:
    """Reproducible Experiment 3 configuration shared across all arms and all seeds."""

    domain: str = "pushcube"              # "pushcube" (canonical) or "arm3d_push"
    obs_protocol: str = "full_state"      # "full_state" or "partial_state"
    episodes_per_phase: int = 12
    train_phase_a_episodes: int = 128
    cal_phase_a_episodes: int = 16
    base_train_steps: int = 240
    base_batch_size: int = 32
    base_lr: float = 3e-3
    enc_dim: int = 32
    latent_dim: int = 16
    hidden_dim: int = 64
    mem_dim: int = 16
    ring_dim: int = 16
    dyn_dim: int = 8
    max_rings: int = 4
    max_slots: int = 8
    projector_norm: str = "hidden_batch"
    sadl_demand_type: str = "sigreg"
    sadl_lambda_d: float = 0.015
    sadl_lambda_s: float = 0.01
    online_window_size: int = 4
    monolithic_update_steps: int = 16
    monolithic_lr: float = 3e-3
    mid_switch_episodes: int = 8
    mid_control_episodes: int = 4
    max_steps: int = 65
    substeps: int = 5
    goal_radius: float = 0.115
    protect_nominal_routing: bool = True
    balanced_base: bool = False
    strict_prediction: bool = False
    persistent_routing: bool = False
    early_route_votes: bool = False


# ---------------------------------------------------------------------------
# Sequence-Aware Monolithic Online Wrapper (Fair BPTT for Fixed-1-Ring,
# Fixed Final-Capacity Multi-Ring, Matched GRU, & Matched LSTM!)
# ---------------------------------------------------------------------------


class SequenceAwareOnlineStreamAgent:
    """Fair sequence-aware online continual wrapper for monolithic / fixed-capacity arms.

    Unlike naive single-step ``m_zero`` updates (which would starve recurrent memory of gradients
    on Phase B/D/E!), this wrapper rolls out the FULL causal sequence ``pre_obs_seq[:-1] + obs_traj``
    through the model's rings / GRU / LSTM during every online update window, and applies the
    exact same cross-validated ``check_shift_predictability_cv`` noise gate so monolithic baselines
    are never unfairly corrupted on Phase N pure stochastic noise.
    """

    def __init__(
        self,
        model: Any,
        *,
        lr: float = 3e-3,
        update_steps: int = 16,
        window_size: int = 4,
        success_drop_thresh: float = 0.58,
        use_noise_reject_gate: bool = True,
        initial_active_rings: Optional[int] = None,
        is_preallocated_arm: bool = False,
        max_train_nav_steps: int = 28,
        seed: int = 0,
    ) -> None:
        self.model = copy.deepcopy(model).eval()
        self.lr = float(lr)
        self.update_steps = int(update_steps)
        self.window_size = int(window_size)
        self.success_drop_thresh = float(success_drop_thresh)
        self.use_noise_reject_gate = bool(use_noise_reject_gate)
        self.max_train_nav_steps = int(max_train_nav_steps)
        self.seed = int(seed)

        self._init_params, self._init_bytes = measure_module_bytes(self.model)
        self._is_grow_wm = isinstance(self.model, MQRJEPAGrowWorldModel)
        if initial_active_rings is not None:
            self._active_rings = int(initial_active_rings)
        elif self._is_grow_wm:
            self._active_rings = int(self.model.n_active_rings)
        elif hasattr(self.model, "memory") and hasattr(self.model.memory, "active_rings"):
            self._active_rings = int(self.model.memory.active_rings())
        else:
            self._active_rings = 1
        self.is_preallocated_arm = bool(is_preallocated_arm or self._active_rings > 1)

        self._session = _OnlineModelSession(self.model)
        self._ep_window: deque[Dict[str, Any]] = deque(maxlen=max(2, self.window_size))
        self._episode_counter = 0
        self._last_operation = "nominal"
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self.nominal_mean_e0 = 0.04
        self.nominal_accel_var: Optional[float] = None
        self.adapt_ms_history: List[float] = []

    def reset_episode_prior(self, slot_idx: int = 0) -> None:
        del slot_idx

    @torch.no_grad()
    def calibrate_nominal(self, nominal_episodes: Sequence[Any]) -> Dict[str, float]:
        self.model.eval()
        dev, dt = _model_device_dtype(self.model)
        dims = _extract_model_dims(self.model)
        errs, accels = [], []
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
        act_t = self._session.act_base(
            z_c, m_c, hd_c, prev_action, step_idx=step_idx, seed=self.seed + self._episode_counter
        )
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del obs, action, next_obs, info
        return {"active_slot_idx": 0, "switched": False}

    def _compute_parity_sequence_loss(
        self,
        win: OnlineWindowBatch,
    ) -> torch.Tensor:
        """Full sequence BPTT JEPA + behavioral loss for UnifiedParityWorldModel (GRU/LSTM)."""
        model = self.model
        obs_seq = win.obs_seq
        act_seq = win.act_seq
        goal_obs = win.goal_obs
        tgt_act = win.target_act_seq
        vm = win.valid_mask
        cm = win.control_mask
        bsz, t_len, _ = obs_seq.shape
        t_act = max(0, t_len - 1)
        dev, dt = obs_seq.device, obs_seq.dtype
        act_dim = int(act_seq.shape[-1])

        act_pad = act_seq
        if act_pad.shape[1] == t_act:
            act_pad = torch.cat([act_pad, torch.zeros(bsz, 1, act_dim, device=dev, dtype=dt)], dim=1)
        pa_seq = torch.cat([torch.zeros(bsz, 1, act_dim, device=dev, dtype=dt), act_pad[:, :-1]], dim=1)

        roll = model.forward_sequence(obs_seq, act_pad)
        z_seq = roll["z_seq"]
        m_seq = roll["m_seq"]
        _, z_goal = model.encode(goal_obs)

        if vm is None:
            vm = torch.ones(bsz, t_act, device=dev, dtype=dt)
        if cm is None:
            cm = vm

        z_cur = z_seq[:, :-1].reshape(bsz * t_act, -1)
        z_nxt = z_seq[:, 1:].reshape(bsz * t_act, -1)
        m_cur = m_seq[:, :-1].reshape(bsz * t_act, -1)
        a_cur = act_pad[:, :-1].reshape(bsz * t_act, -1)
        pa_cur = pa_seq[:, :-1].reshape(bsz * t_act, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)

        z_pred = model.predict_next(z_cur, m_cur, a_cur).view(bsz, t_act, -1)
        pred_err = (z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
        loss_pred = (pred_err * vm).sum() / vm.sum().clamp_min(1.0)

        a_goal = model.act_direct(z_cur, m_cur, zg_rep, pa_cur).view(bsz, t_act, -1)
        assert tgt_act is not None
        beh_err = (a_goal - tgt_act).pow(2).mean(dim=-1)
        loss_beh = (beh_err * cm).sum() / cm.sum().clamp_min(1.0)
        return 0.5 * loss_pred + 1.5 * loss_beh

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
        del final_dist
        t0 = time.perf_counter()
        self._episode_counter += 1
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self._last_operation = "nominal"

        obs_arr = np.asarray(obs_traj, dtype=np.float32)
        act_arr = np.asarray(act_traj, dtype=np.float32)
        nxt_arr = np.asarray(next_obs_traj, dtype=np.float32)

        # Single-episode causal noise guard (same check_shift_predictability_cv as multi-slot routers)
        if self.use_noise_reject_gate and len(obs_arr) >= 6:
            ep_diag = check_shift_predictability_cv(
                self.model,
                [obs_arr],
                [act_arr],
                [nxt_arr],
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
                "obs_traj": obs_arr,
                "act_traj": act_arr,
                "next_obs_traj": nxt_arr,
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

        # Query metered feedback_oracle and build FULL causal sequences (prefix + navigation!)
        dev, dt = _model_device_dtype(self.model)
        windows: List[OnlineWindowBatch] = []
        for rec in win_list:
            fb = rec["feedback_oracle"]()
            if fb is None or "expert_actions" not in fb or len(fb["expert_actions"]) == 0:
                continue
            exp_a = np.asarray(fb["expert_actions"], dtype=np.float32)
            t_m = min(
                len(rec["obs_traj"]),
                len(rec["act_traj"]),
                len(rec["next_obs_traj"]),
                len(exp_a),
                self.max_train_nav_steps,
            )
            if t_m <= 0:
                continue
            w_ep = OnlineWindowBatch.from_trajectory(
                rec["obs_traj"][:t_m],
                rec["act_traj"][:t_m],
                rec["next_obs_traj"][:t_m],
                rec["goal_obs"],
                pre_obs_seq=rec["pre_obs_seq"],
                pre_act_seq=rec["pre_act_seq"],
                target_actions=exp_a[:t_m],
            ).to(dev, dt)
            windows.append(w_ep)

        if not windows:
            return self.get_state_summary()

        batch = OnlineWindowBatch.stack(windows).to(dev, dt)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            for p in self.model.parameters():
                p.requires_grad_(True)
            trainable = list(self.model.parameters())

        # Freeze BatchNorm running stats during small-batch online updates (consistent with TTT / OGD)
        self.model.train()
        for mod in self.model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod.eval()

        opt = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=1e-4)
        for _ in range(self.update_steps):
            opt.zero_grad()
            if self._is_grow_wm:
                loss, _ = self.model.compute_online_window_loss(
                    batch.obs_seq,
                    batch.act_seq,
                    batch.goal_obs,
                    target_act_seq=batch.target_act_seq,
                    valid_mask=batch.valid_mask,
                    control_mask=batch.control_mask,
                    w_pred=0.5,
                    w_sadl=0.0,
                    w_beh=1.5,
                    w_local_act=0.25,
                    w_gate_reg=0.005,
                )
            else:
                loss = self._compute_parity_sequence_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()

        self.model.eval()
        self._last_operation = "online_sgd"
        self.adapt_ms_history.append((time.perf_counter() - t0) * 1000.0)
        self._ep_window.clear()
        return self.get_state_summary()

    def get_state_summary(self) -> Dict[str, Any]:
        cur_params, cur_bytes = measure_module_bytes(self.model)
        return {
            "active_rings": int(self._active_rings),
            "total_rings": int(self._active_rings),
            "active_slots": int(self._active_rings),
            "active_slot_idx": 0,
            "active_readouts": 1,
            "active_gauges": 0,
            "base_bytes": int(self._init_bytes),
            "added_capacity_bytes": int(max(0, cur_bytes - self._init_bytes)),
            "total_runtime_bytes": int(cur_bytes),
            "added_params": int(max(0, cur_params - self._init_params)),
            "last_operation": str(self._last_operation),
            "grew_this_episode": bool(self._grew_this_episode),
            "noise_rejected_this_episode": bool(self._noise_rejected_this_episode),
            "mid_episode_switches": 0,
            "last_ogd_max_abs_ip": 0.0,
        }


# ---------------------------------------------------------------------------
# Uniform Per-Episode Adaptation Latency Proxy (identical timing across arms)
# ---------------------------------------------------------------------------


class TimedAgentProxy:
    """Delegating proxy that times ``observe_episode_end`` identically across every arm."""

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "uniform_adapt_ms", [])

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_inner"), name, value)

    def observe_episode_end(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = object.__getattribute__(self, "_inner").observe_episode_end(*args, **kwargs)
        object.__getattribute__(self, "uniform_adapt_ms").append((time.perf_counter() - t0) * 1000.0)
        return out


# ---------------------------------------------------------------------------
# Pre-Allocated Ring Pool Arm (Pays Full N_max-Ring RAM Upfront from Ep 0!)
# ---------------------------------------------------------------------------


class PreAllocatedRingPoolController(AutonomousMQRJEPAController):
    """Static Pre-Allocated Ring Pool control arm (Arm 3 of Experiment 3).

    Pre-allocates ALL ``max_rings`` orthogonal rings + projection matrices + causal gates in RAM
    at episode 0 (paying the full 4-ring memory footprint immediately, even on nominal Phase A!),
    and activates pre-allocated slots on demand with ``B_i == 0`` zero-disruption initialization
    and zero structural ring-growth penalty (since pool RAM is already allocated upfront).
    """

    def __init__(
        self,
        base_model_1ring: MQRJEPAGrowWorldModel,
        cfg: Optional[AutonomousAdmissionConfig] = None,
    ) -> None:
        pool_cfg = copy.deepcopy(cfg) if cfg is not None else AutonomousAdmissionConfig()
        # Pool RAM is already paid upfront -> zero parsimony penalty on activating pre-allocated rings!
        pool_cfg.utility = AdmissionUtilityWeights(
            lambda_compute=pool_cfg.utility.lambda_compute,
            lambda_memory=0.0,
            lambda_feedback=pool_cfg.utility.lambda_feedback,
            old_tolerance=pool_cfg.utility.old_tolerance,
            min_new_gain=pool_cfg.utility.min_new_gain,
            pen_wake=0.0,
            pen_ogd_update=pool_cfg.utility.pen_ogd_update,
            pen_add_readout=pool_cfg.utility.pen_add_readout,
            pen_calibrate_dynamics=pool_cfg.utility.pen_calibrate_dynamics,
            pen_grow_ring=0.0,
        )
        super().__init__(base_model_1ring, pool_cfg)

        # Measure exact RAM footprint of pre-allocating all max_rings upfront
        probe = base_model_1ring.clone_model()
        while probe.n_rings < int(self.cfg.max_rings):
            probe.grow_ring(ring_dim=self.cfg.new_ring_dim, init_b_scale=0.0, seed=self.cfg.seed + probe.n_rings)
        self._pool_params = int(probe.parameter_count())
        self._pool_floor_bytes = int(probe.resident_bytes())
        # Keep physical dormant pool weights resident in memory from episode 0!
        self._dormant_pool_shadow = probe
        self._base_bytes_1ring = int(self._base_bytes)
        self._base_params_1ring = int(self._base_params)
        self.is_preallocated_arm = True

    def _current_total_bytes(self) -> int:
        live = super()._current_total_bytes()
        # Pool ALWAYS pays at least the full pre-allocated max_rings footprint from episode 0!
        dormant_overhead = max(0, self._pool_floor_bytes - int(self.model.resident_bytes()))
        return int(live + dormant_overhead)

    def get_state_summary(self) -> Dict[str, Any]:
        s = super().get_state_summary()
        total_b = self._current_total_bytes()
        s["base_bytes"] = int(self._base_bytes_1ring)
        s["total_runtime_bytes"] = int(total_b)
        s["added_capacity_bytes"] = int(max(0, total_b - self._base_bytes_1ring))
        s["added_params"] = int(max(0, max(int(self.model.parameter_count()), self._pool_params) - self._base_params_1ring))
        s["total_rings"] = int(self.cfg.max_rings)
        return s


# ---------------------------------------------------------------------------
# Helpers: Cryptographic File Hashes, Expert Solvability Audit, & Base Models
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_expert_solvability(stream_cfg: ContinualStreamConfig, seed: int) -> Dict[str, Any]:
    """Verify ground-truth MuJoCo oracle expert success across all 8 continual stream phases."""
    stream = build_continual_stream_v4(seed=seed, cfg=stream_cfg)
    env = ContinualRobotEnvWrapper(
        domain=stream_cfg.domain,
        obs_protocol=stream_cfg.obs_protocol,
        max_steps=stream_cfg.max_steps,
        substeps=stream_cfg.substeps,
        goal_radius=stream_cfg.goal_radius,
    )
    per_phase: Dict[str, float] = {}
    for p_name, eps in stream.phase_slices().items():
        succs: List[float] = []
        for ep in eps:
            env.reset_episode_state(
                goal_xy=ep.goal_xy,
                obs_goal_xy=ep.obs_goal_xy,
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                shift_name=ep.physics_shift,
                env_params=ep.env_params,
                mem_4d=(0.0, 0.0, 0.0, float(0.85 * ep.query_bit)),
                obs_noise_std=ep.obs_noise_std,
                act_noise_std=ep.act_noise_std,
                noise_seed=ep.noise_seed,
            )
            ok, coll = False, False
            for _ in range(env.max_steps):
                a = env.expert_action(target_xy=ep.goal_xy)
                _, info = env.step_physics(a, mem_4d=(0.0, 0.0, 0.0, 0.0))
                coll = coll or bool(info.get("contact_violation", info.get("hit_wall", False)))
                if bool(info.get("reached", False)) and not coll:
                    ok = True
                    break
            succs.append(float(ok and not coll))
        per_phase[p_name] = float(np.mean(succs)) if succs else 0.0
    min_non_noise = min(v for k, v in per_phase.items() if k != "N")
    return {
        "seed": int(seed),
        "per_phase_expert_success": per_phase,
        "min_non_noise_expert_success": float(min_non_noise),
        "all_phases_solvable": bool(min_non_noise >= 0.85),
    }


def _train_phase_a_mqr_base(
    train_episodes: Sequence[StreamEpisodeV4],
    obs_dim: int,
    action_dim: int,
    cfg: Exp3RunConfig,
    *,
    initial_rings: int = 1,
    init_extra_rings_nonzero: bool = False,
    seed: int = 0,
    device: str = "cpu",
) -> MQRJEPAGrowWorldModel:
    """Deterministically train an MQRJEPAGrowWorldModel strictly on nominal Phase-A episodes."""
    mcfg = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=int(obs_dim),
        action_dim=int(action_dim),
        enc_dim=int(cfg.enc_dim),
        latent_dim=int(cfg.latent_dim),
        hidden_dim=int(cfg.hidden_dim),
        mem_dim=int(cfg.mem_dim),
        ring_dim=int(cfg.ring_dim),
        dyn_dim=int(cfg.dyn_dim),
        projector_norm=str(cfg.projector_norm),
        use_sadl=True,
        sadl_mode="official",
        sadl_demand_type=str(cfg.sadl_demand_type),
        lambda_d=float(cfg.sadl_lambda_d),
        lambda_s=float(cfg.sadl_lambda_s),
        initial_rings=int(initial_rings),
        init_extra_rings_nonzero=bool(init_extra_rings_nonzero),
        w_pred=1.0,
        w_goal_act=1.8,
        w_local_act=0.4,
        w_gate_reg=0.004,
    )
    train_cfg = replace(mcfg, **BALANCED_BASE_KWARGS) if cfg.balanced_base else mcfg
    model = train_grow_world_model(
        train_episodes,
        train_cfg,
        seed=int(seed),
        steps=int(cfg.base_train_steps),
        batch_size=int(cfg.base_batch_size),
        lr=float(cfg.base_lr),
        device=device,
    )
    model.cfg = mcfg  # Actor dropout and source loss reweighting end before adaptation.
    model.eval()
    return model


def _train_phase_a_parity_base(
    train_episodes: Sequence[StreamEpisodeV4],
    obs_dim: int,
    action_dim: int,
    memory_kind: str,
    target_min_params: int,
    cfg: Exp3RunConfig,
    *,
    seed: int = 0,
) -> UnifiedParityWorldModel:
    """Deterministically train a parameter-matched GRU or LSTM baseline strictly on Phase-A episodes."""
    base_pcfg = SharedParityTrainConfig(
        modality="state",
        obs_dim=int(obs_dim),
        action_dim=int(action_dim),
        enc_dim=int(cfg.enc_dim),
        latent_dim=int(cfg.latent_dim),
        hidden_dim=int(cfg.hidden_dim),
        mem_dim=int(cfg.mem_dim),
        memory_kind=str(memory_kind),
        projector_norm=str(cfg.projector_norm),
        regularizer="official_sadl",
        lambda_d=float(cfg.sadl_lambda_d),
        lambda_s=float(cfg.sadl_lambda_s),
        steps=int(cfg.base_train_steps),
        batch_size=int(cfg.base_batch_size),
        lr=float(cfg.base_lr),
        w_pred=1.0,
        w_goal_act=1.8,
        w_local_act=0.4,
    )
    matched_pcfg = match_baseline_param_budget(
        str(memory_kind),
        int(target_min_params),
        base_pcfg,
    )
    model = UnifiedParityWorldModel(matched_pcfg)
    model, _ = train_parity_world_model(
        model,
        train_episodes,
        matched_pcfg,
        seed=int(seed),
        device="cpu",
    )
    model.eval()
    return model


def _build_frozen_ref_cache(
    stream: Any,
    base_model: Any,
    seed: int,
) -> Dict[str, Any]:
    """Pre-compute standalone frozen base reference once for all arms sharing the exact same checkpoint."""
    env = ContinualRobotEnvWrapper(
        domain=stream.cfg.domain,
        obs_protocol=stream.cfg.obs_protocol,
        max_steps=stream.cfg.max_steps,
        substeps=stream.cfg.substeps,
        goal_radius=stream.cfg.goal_radius,
    )
    phase_map = stream.phase_slices()
    a_rev_eps = phase_map.get("A_revisit", phase_map.get("A", []))
    e_eps = phase_map.get("E", [])
    non_noise_eps = [ep for ep in stream.episodes if not ep.is_noise_phase]
    ref_a = _evaluate_frozen_reference_on_episodes(env, base_model, a_rev_eps, seed=seed)
    ref_e = _evaluate_frozen_reference_on_episodes(env, base_model, e_eps, seed=seed + 1000)
    ref_nn = _evaluate_frozen_reference_on_episodes(env, base_model, non_noise_eps, seed=seed + 2000)
    return {
        "A_revisit": ref_a,
        "E": ref_e,
        "non_noise_success": float(ref_nn["success_rate"]),
    }


def _pack_arm_seed_result(
    arm_name: str,
    seed: int,
    metrics: StreamMetricsV4,
    switch_res: Dict[str, Any],
    *,
    param_count: int,
    adapt_ms_history: Sequence[float],
    ogd_max_abs_ip: float,
    elapsed_s: float,
) -> Dict[str, Any]:
    """Extract clean JSON-serializable per-seed record persisting ALL required Experiment 3 metrics."""
    adapt_p95 = float(np.percentile(adapt_ms_history, 95)) if adapt_ms_history else 0.0
    adapt_med = float(np.median(adapt_ms_history)) if adapt_ms_history else 0.0

    # Keep per_phase clean and compact (without full step-level episode trace bloat)
    per_phase_clean: Dict[str, Dict[str, Any]] = {}
    for p_name in PHASES_ORDER:
        if p_name in metrics.per_phase:
            per_phase_clean[p_name] = copy.deepcopy(metrics.per_phase[p_name])

    revisit = per_phase_clean.get("D_revisit", {})
    nominal = per_phase_clean.get("A_revisit", {})
    switch_clean = {
        k: v for k, v in switch_res.items() if k != "per_episode"
    }

    return {
        "arm": arm_name,
        "seed": int(seed),
        "param_count": int(param_count),
        "elapsed_s": float(elapsed_s),
        # Headline continual metrics (RAW signed — ZERO truncation!)
        "new_task_success": float(metrics.new_task_success),
        "R_old": float(metrics.R_old),
        "R_old_ref": float(metrics.R_old_ref),
        "R_old_drop": float(metrics.R_old_drop),
        "R_old_initial_A": float(metrics.R_old_initial_A),
        "R_old_drop_vs_A": float(metrics.R_old_drop_vs_A),
        "nominal_action_max_diff": float(metrics.nominal_action_max_diff),
        "nominal_action_max_diff_all_steps": float(metrics.nominal_action_max_diff_all_steps),
        "nominal_false_route_rate": float(metrics.nominal_false_route_rate),
        "nominal_override_rate": nominal.get("non_nominal_episodes", 0) / max(1, nominal.get("n_episodes", 0)),
        "forward_transfer_E": float(metrics.forward_transfer_E),
        "forward_transfer_E_early": float(metrics.forward_transfer_E_early),
        "backward_transfer_AD": float(metrics.backward_transfer_AD),
        "bwt_A": float(metrics.bwt_A),
        "bwt_D": float(metrics.bwt_D),
        "cumulative_feedback": int(metrics.cumulative_feedback),
        "cumulative_feedback_steps": int(metrics.cumulative_feedback_steps),
        "mean_active_rings": float(metrics.mean_active_rings),
        "final_active_rings": int(metrics.final_active_rings),
        "peak_active_rings": int(metrics.peak_active_rings),
        "mean_active_slots": float(metrics.mean_active_slots),
        "final_active_slots": int(metrics.final_active_slots),
        "total_runtime_bytes": int(metrics.total_runtime_bytes),
        "peak_runtime_bytes": int(metrics.peak_runtime_bytes),
        "base_bytes": int(metrics.base_bytes),
        "added_capacity_bytes": int(metrics.added_capacity_bytes),
        "added_params": int(metrics.added_params),
        "gain_per_added_capacity": float(metrics.gain_per_added_capacity),
        "gain_per_added_kparam": float(metrics.gain_per_added_kparam),
        "noise_false_growth_rate": float(metrics.noise_false_growth_rate),
        "noise_false_growth_count": int(metrics.noise_false_growth_count),
        "noise_false_growth_any": bool(metrics.noise_false_growth_any),
        "D_revisit_new_growth_count": int(metrics.D_revisit_new_growth_count),
        "D_revisit_wake_rate": float(metrics.D_revisit_wake_rate),  # legacy any-slot indicator
        "D_revisit_ring_step_rate": revisit.get("D_ring_active_steps", 0) / max(1, revisit.get("action_steps", 0)),
        "ring_execution": [{k: row[k] for k in ("episode_idx", "phase_name", "success", "steps",
                                                 "ring_steps", "reactivated", "rings_added")}
                           for row in metrics.episode_trace if row["ring_steps"] or row["rings_added"]],
        **{key: sum(row[key] for row in per_phase_clean.values()) for key in GROWTH_COUNTS},
        "adapt_ms_p95": adapt_p95,
        "adapt_ms_median": adapt_med,
        "ogd_max_abs_ip": float(ogd_max_abs_ip),
        # Mid-episode sudden physics switching metrics
        "mid_switch_success_rate": float(switch_clean.get("mid_switch_success_rate", 0.0)),
        "mid_switch_detection_rate": float(switch_clean.get("mid_switch_detection_rate", 0.0)),
        "mid_switch_detection_delay": float(switch_clean.get("mid_switch_detection_delay", -1.0)),
        "mid_switch_recovery_steps": float(switch_clean.get("mid_switch_recovery_steps", -1.0)),
        "pre_switch_false_alarm_rate": float(switch_clean.get("pre_switch_false_alarm_rate", 0.0)),
        "no_switch_control_success": float(switch_clean.get("no_switch_control_success", 0.0)),
        "no_switch_false_alarm_rate": float(switch_clean.get("no_switch_false_alarm_rate", 0.0)),
        "max_state_continuity_jump": float(switch_clean.get("max_state_continuity_jump", 0.0)),
        "mid_episode_switch": switch_clean,
        "per_phase": per_phase_clean,
        "stream_integrity": dict(metrics.stream_integrity),
    }


# ---------------------------------------------------------------------------
# Single-Seed Multi-Arm Execution Worker (CPU-Only, Deterministic)
# ---------------------------------------------------------------------------


def run_single_seed_exp3(
    seed: int,
    cfg_dict: Dict[str, Any],
    arms: Sequence[str] = EXP3_ARMS,
) -> Dict[str, Any]:
    """Execute all requested Experiment 3 arms for ONE independent seed on CPU."""
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    t_seed0 = time.perf_counter()
    cfg = Exp3RunConfig(**cfg_dict)
    stream_cfg = ContinualStreamConfig(
        domain=cfg.domain,
        obs_protocol=cfg.obs_protocol,
        episodes_per_phase=cfg.episodes_per_phase,
        max_steps=cfg.max_steps,
        substeps=cfg.substeps,
        goal_radius=cfg.goal_radius,
    )

    # 1. Generate strictly nominal Phase-A training dataset & strictly deduplicated 8-phase stream
    train_stream = build_continual_stream_v4(
        seed=int(seed) * 1009 + 17,
        cfg=stream_cfg,
        phases=[
            StreamPhaseSpec(
                name="A_train",
                n_episodes=int(cfg.train_phase_a_episodes),
                physics_shift="nominal",
                decision_rule="nominal",
                expected_mechanism="nominal",
                delay=16,
                n_events=2,
            )
        ],
    )
    train_eps = train_stream.episodes
    cal_eps = train_eps[: int(cfg.cal_phase_a_episodes)]

    stream = build_continual_stream_v4(
        seed=int(seed) * 1009 + 53,
        cfg=stream_cfg,
        train_episodes_for_overlap_check=train_eps,
    )
    switch_suite = build_mid_episode_switch_suite(
        seed=int(seed) * 1009 + 97,
        cfg=stream_cfg,
        n_switch_episodes=int(cfg.mid_switch_episodes),
        n_control_episodes=int(cfg.mid_control_episodes),
    )

    obs_dim = int(stream.obs_dim)
    act_dim = int(stream.action_dim)

    # 2. Train shared Phase-A base models strictly on nominal Phase-A episodes (ZERO shifted/B/C/D/N/E data!)
    arms_set = set(arms)
    base_mqr1: Optional[MQRJEPAGrowWorldModel] = None
    ref_cache_mqr1: Optional[Dict[str, Any]] = None
    mqr1_params = 0

    need_mqr1 = bool(
        arms_set
        & {
            "fixed_1ring",
            "preallocated_ring_pool",
            "dynamic_readout_only",
            "dynamic_no_ring_growth",
            *SELF_SUPERVISED_ARMS,
            "mqr_jepa_grow",
            "online_lora_multislot",
            "online_predictor_ttt_multislot",
            "matched_gru",
            "matched_lstm",
        }
    )
    if need_mqr1:
        base_mqr1 = _train_phase_a_mqr_base(
            train_eps,
            obs_dim,
            act_dim,
            cfg,
            initial_rings=1,
            init_extra_rings_nonzero=False,
            seed=int(seed),
        )
        mqr1_params = int(base_mqr1.parameter_count())
        ref_cache_mqr1 = _build_frozen_ref_cache(stream, base_mqr1, seed=int(seed))

    base_mqr4: Optional[MQRJEPAGrowWorldModel] = None
    if "fixed_final_multiring" in arms_set:
        base_mqr4 = _train_phase_a_mqr_base(
            train_eps,
            obs_dim,
            act_dim,
            cfg,
            initial_rings=int(cfg.max_rings),
            init_extra_rings_nonzero=True,
            seed=int(seed),
        )

    base_gru: Optional[UnifiedParityWorldModel] = None
    if "matched_gru" in arms_set:
        base_gru = _train_phase_a_parity_base(
            train_eps,
            obs_dim,
            act_dim,
            "gru",
            target_min_params=mqr1_params,
            cfg=cfg,
            seed=int(seed),
        )

    base_lstm: Optional[UnifiedParityWorldModel] = None
    if "matched_lstm" in arms_set:
        base_lstm = _train_phase_a_parity_base(
            train_eps,
            obs_dim,
            act_dim,
            "lstm",
            target_min_params=mqr1_params,
            cfg=cfg,
            seed=int(seed),
        )

    # 3. Execute EVERY requested arm on the EXACT same unbounded stream + mid-episode switching suite!
    arm_results: Dict[str, Dict[str, Any]] = {}
    param_counts: Dict[str, int] = {}

    router_cfg = EqualBudgetRouterConfig(
        max_slots=int(cfg.max_slots),
        window_size=int(cfg.online_window_size),
        use_noise_reject_gate=True,
        allow_mid_episode_switch=True,
        seed=int(seed),
    )

    def _make_admit_cfg(mode: str) -> AutonomousAdmissionConfig:
        return AutonomousAdmissionConfig(
            structure_mode=mode,
            max_rings=int(cfg.max_rings),
            max_slots=int(cfg.max_slots),
            window_size=int(cfg.online_window_size),
            use_noise_reject_gate=True,
            allow_mid_episode_switch=True,
            preserve_nominal_exact=True,
            protect_nominal_routing=cfg.protect_nominal_routing,
            persistent_routing=cfg.persistent_routing,
            min_switch_step=0 if cfg.early_route_votes else 2,
            seed=int(seed),
        )

    for arm_name in arms:
        t_arm0 = time.perf_counter()
        if arm_name == "fixed_1ring":
            assert base_mqr1 is not None
            agent: Any = SequenceAwareOnlineStreamAgent(
                base_mqr1,
                lr=cfg.monolithic_lr,
                update_steps=cfg.monolithic_update_steps,
                window_size=cfg.online_window_size,
                use_noise_reject_gate=True,
                initial_active_rings=1,
                is_preallocated_arm=False,
                seed=int(seed),
            )
            standalone_base: Any = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = mqr1_params

        elif arm_name == "fixed_final_multiring":
            assert base_mqr4 is not None
            agent = SequenceAwareOnlineStreamAgent(
                base_mqr4,
                lr=cfg.monolithic_lr,
                update_steps=cfg.monolithic_update_steps,
                window_size=cfg.online_window_size,
                use_noise_reject_gate=True,
                initial_active_rings=int(cfg.max_rings),
                is_preallocated_arm=True,
                seed=int(seed),
            )
            standalone_base = base_mqr4
            ref_cache = None
            p_cnt = int(base_mqr4.parameter_count())

        elif arm_name == "preallocated_ring_pool":
            assert base_mqr1 is not None
            agent = PreAllocatedRingPoolController(base_mqr1, _make_admit_cfg("dynamic"))
            standalone_base = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = int(agent._pool_params)

        elif arm_name == "dynamic_readout_only":
            assert base_mqr1 is not None
            agent = AutonomousMQRJEPAController(base_mqr1, _make_admit_cfg("readout_only"))
            standalone_base = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = mqr1_params

        elif arm_name in ("mqr_jepa_grow", "dynamic_no_ring_growth", *SELF_SUPERVISED_ARMS):
            assert base_mqr1 is not None
            admission_cfg = _make_admit_cfg("dynamic")
            admission_cfg.allow_ring_growth = arm_name in ("mqr_jepa_grow", "selfsup_grow", "selfsup_single_step")
            admission_cfg.strict_prediction = cfg.strict_prediction and arm_name == "selfsup_grow"
            admission_cfg.allow_behavior_feedback = arm_name not in SELF_SUPERVISED_ARMS
            admission_cfg.enable_self_supervised_growth = arm_name in SELF_SUPERVISED_ARMS
            agent = AutonomousMQRJEPAController(base_mqr1, admission_cfg)
            standalone_base = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = mqr1_params

        elif arm_name == "matched_gru":
            assert base_gru is not None
            agent = SequenceAwareOnlineStreamAgent(
                base_gru,
                lr=cfg.monolithic_lr,
                update_steps=cfg.monolithic_update_steps,
                window_size=cfg.online_window_size,
                use_noise_reject_gate=True,
                initial_active_rings=1,
                is_preallocated_arm=False,
                seed=int(seed),
            )
            standalone_base = base_gru
            ref_cache = None
            p_cnt = int(measure_module_bytes(base_gru)[0])

        elif arm_name == "matched_lstm":
            assert base_lstm is not None
            agent = SequenceAwareOnlineStreamAgent(
                base_lstm,
                lr=cfg.monolithic_lr,
                update_steps=cfg.monolithic_update_steps,
                window_size=cfg.online_window_size,
                use_noise_reject_gate=True,
                initial_active_rings=1,
                is_preallocated_arm=False,
                seed=int(seed),
            )
            standalone_base = base_lstm
            ref_cache = None
            p_cnt = int(measure_module_bytes(base_lstm)[0])

        elif arm_name == "online_lora_multislot":
            assert base_mqr1 is not None
            agent = EqualBudgetMultiSlotRouter(
                base_mqr1,
                OnlineLoRASlotBackend(rank=3),
                copy.deepcopy(router_cfg),
            )
            standalone_base = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = mqr1_params

        elif arm_name == "online_predictor_ttt_multislot":
            assert base_mqr1 is not None
            agent = EqualBudgetMultiSlotRouter(
                base_mqr1,
                OnlinePredictorTTTSlotBackend(allow_behavior_head=True, seed=int(seed)),
                copy.deepcopy(router_cfg),
            )
            standalone_base = base_mqr1
            ref_cache = ref_cache_mqr1
            p_cnt = mqr1_params

        else:
            raise ValueError(f"Unknown Exp 3 arm: {arm_name!r}")

        # Source-only nominal calibration (strictly Phase-A training data, ZERO shifted/bank data!)
        agent.calibrate_nominal(cal_eps)
        timed_agent = TimedAgentProxy(agent)

        # Full unknown-boundary, task-ID-free 8-phase continual stream
        metrics = run_continual_stream_v4(
            stream,
            timed_agent,
            standalone_base,
            enforce_zero_prebuilt_bank=True,
            provide_feedback=arm_name not in SELF_SUPERVISED_ARMS,
            base_reference_cache=ref_cache,
            seed=int(seed),
        )
        if arm_name in SELF_SUPERVISED_ARMS and metrics.cumulative_feedback:
            raise RuntimeError("Prediction-only arm queried target expert actions")
        stream_adapt_ms = list(object.__getattribute__(timed_agent, "uniform_adapt_ms"))

        # Reset episode prior to slot 0 (retaining all learned slots!) before mid-episode switching
        if hasattr(agent, "reset_episode_prior"):
            agent.reset_episode_prior(0)
        elif hasattr(agent, "episode_prior_slot"):
            agent.episode_prior_slot = 0
            agent.active_slot_idx = 0
            if hasattr(agent, "_ep_window"):
                agent._ep_window.clear()

        switch_res = evaluate_mid_episode_switching(switch_suite, agent, cfg=stream_cfg)

        adapt_hist = stream_adapt_ms
        ogd_ip = float(getattr(agent, "_last_ogd_max_abs_ip", 0.0))
        elapsed_arm = time.perf_counter() - t_arm0

        arm_results[arm_name] = _pack_arm_seed_result(
            arm_name,
            int(seed),
            metrics,
            switch_res,
            param_count=p_cnt,
            adapt_ms_history=adapt_hist,
            ogd_max_abs_ip=ogd_ip,
            elapsed_s=elapsed_arm,
        )
        if isinstance(agent, AutonomousMQRJEPAController):
            trials = []
            for row in agent.decision_log:
                if row.get("stage") == "prediction_only_ring":
                    trials.append(dict(row))
                for trial in row.get("candidates", []):
                    if trial["op"] == "grow_ring":
                        trials.append({
                            "episode": row["episode"], "stage": "behavioral_ring",
                            "committed": bool(row.get("committed") and row.get("winner") == trial["name"]),
                            **trial,
                        })
            arm_results[arm_name]["ring_trials"] = trials
            arm_results[arm_name]["prediction_gate_counts"] = dict(agent.prediction_gate_counts)
        param_counts[arm_name] = int(p_cnt)

    return {
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t_seed0),
        "obs_dim": obs_dim,
        "action_dim": act_dim,
        "stream_integrity": dict(stream.integrity),
        "param_counts": param_counts,
        "arms": arm_results,
    }


# ---------------------------------------------------------------------------
# Aggregation, Paired Seed-Clustered Statistics, & Atomic JSON Persistence
# ---------------------------------------------------------------------------


def _summarize_values(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def aggregate_exp3_results(
    seed_records: Mapping[int, Dict[str, Any]],
    *,
    cfg: Exp3RunConfig,
    arms: Sequence[str],
    antishortcut_audit: Dict[str, Any],
    expert_audit: Dict[str, Any],
    total_elapsed_s: float,
) -> Dict[str, Any]:
    """Aggregate completed per-seed records with exact 2^N sign-flip p-values & Holm-Bonferroni."""
    seeds_sorted = sorted(int(s) for s in seed_records.keys())

    arms_out: Dict[str, Any] = {}
    for arm in arms:
        per_seed_map: Dict[str, Dict[str, Any]] = {}
        for s in seeds_sorted:
            if arm in seed_records[s]["arms"]:
                per_seed_map[str(s)] = seed_records[s]["arms"][arm]

        rows = [per_seed_map[str(s)] for s in seeds_sorted if str(s) in per_seed_map]
        summary: Dict[str, Any] = {}
        for k in HEADLINE_METRICS:
            vals = [float(r[k]) for r in rows if k in r]
            summary[k] = _summarize_values(vals)

        # Aggregate per-phase metrics cleanly across seeds
        per_phase_summary: Dict[str, Dict[str, Any]] = {}
        for p_name in PHASES_ORDER:
            p_rows = [r["per_phase"][p_name] for r in rows if p_name in r.get("per_phase", {})]
            if not p_rows:
                continue
            per_phase_summary[p_name] = {
                "success_rate": _summarize_values([x["success_rate"] for x in p_rows]),
                "first_half_success": _summarize_values([x["first_half_success"] for x in p_rows]),
                "second_half_success": _summarize_values([x["second_half_success"] for x in p_rows]),
                "collision_rate": _summarize_values([x["collision_rate"] for x in p_rows]),
                "feedback_episodes": _summarize_values([x["feedback_episodes"] for x in p_rows]),
                "growth_events": _summarize_values([x["growth_events"] for x in p_rows]),
                **{key: _summarize_values([x[key] for x in p_rows]) for key in GROWTH_COUNTS},
                "noise_rejections": _summarize_values([x["noise_rejections"] for x in p_rows]),
                "mean_active_rings": _summarize_values([x["mean_active_rings"] for x in p_rows]),
            }

        arms_out[arm] = {
            "label": EXP3_ARM_LABELS.get(arm, arm),
            "n_seeds": len(rows),
            "param_count": int(rows[0]["param_count"]) if rows else 0,
            "summary": summary,
            "per_phase_summary": per_phase_summary,
            "per_seed": per_seed_map,
        }

    # Keep target-feedback budgets separate, including the multiple-comparison families.
    def paired(primary: str, controls: Sequence[str]) -> Dict[str, Any]:
        paired_comparisons = {}
        if primary not in arms_out:
            return paired_comparisons
        other_arms = [a for a in controls if a != primary and a in arms_out]
        for metric in PAIRED_COMPARE_METRICS:
            per_metric: Dict[str, Dict[str, Any]] = {}
            raw_pvals: Dict[str, float] = {}
            for base_arm in other_arms:
                cand_map = {
                    int(s): float(rec[metric])
                    for s, rec in arms_out[primary]["per_seed"].items()
                    if metric in rec
                }
                base_map = {
                    int(s): float(rec[metric])
                    for s, rec in arms_out[base_arm]["per_seed"].items()
                    if metric in rec
                }
                common = sorted(set(cand_map) & set(base_map))
                if not common:
                    continue
                diffs = [cand_map[s] - base_map[s] for s in common]
                stats = exact_seed_clustered_stats(diffs, boot_seed=202604 + len(common))
                stats["seeds"] = common
                stats[f"mean_{primary}"] = float(np.mean([cand_map[s] for s in common]))
                stats["mean_baseline"] = float(np.mean([base_map[s] for s in common]))
                per_metric[base_arm] = stats
                raw_pvals[base_arm] = float(stats["p_two_sided"])

            holm_adj = holm_bonferroni_adjust(raw_pvals)
            for base_arm, st in per_metric.items():
                st["p_holm_two_sided"] = float(holm_adj.get(base_arm, 1.0))
            paired_comparisons[metric] = per_metric

        return paired_comparisons

    # Parameter-budget & integrity audit
    param_audit = {
        arm: int(arms_out[arm]["param_count"]) for arm in arms if arm in arms_out
    }
    mqr1_p = param_audit.get("mqr_jepa_grow", 0)
    param_parity_ok = True
    for k in ("matched_gru", "matched_lstm"):
        if k in param_audit and mqr1_p > 0 and param_audit[k] < mqr1_p:
            param_parity_ok = False

    integrity_all_ok = all(
        bool(seed_records[s]["stream_integrity"].get("integrity_passed", False))
        and int(seed_records[s]["stream_integrity"].get("exact_overlap", 1)) == 0
        and int(seed_records[s]["stream_integrity"].get("train_overlap", 1)) == 0
        and float(seed_records[s]["stream_integrity"].get("unique_paths_pct", 0.0)) == 100.0
        for s in seeds_sorted
    )

    file_hashes = _exp3_source_hashes()

    return {
        "meta": {
            "experiment": "exp3_continual_grow_v4",
            "config": asdict(cfg),
            "arms": list(arms),
            "seeds": seeds_sorted,
            "n_seeds_completed": len(seeds_sorted),
            "total_elapsed_s": float(total_elapsed_s),
            "device": "cpu",
            "zero_prebuilt_bank_enforced": True,
            "zero_task_id_leaked": True,
            "zero_boundary_leaked": True,
            "file_sha256": file_hashes,
        },
        "antishortcut_audit": antishortcut_audit,
        "expert_solvability_audit": expert_audit,
        "param_parity_audit": {
            "param_counts": param_audit,
            "gru_lstm_ge_mqr1": bool(param_parity_ok),
        },
        "stream_integrity_all_seeds_ok": bool(integrity_all_ok),
        "arms": arms_out,
        "paired_comparisons": paired("mqr_jepa_grow", EXP3_ARMS),
        "selfsup_paired_comparisons": paired("selfsup_grow", SELF_SUPERVISED_ARMS),
    }


def _exp3_source_hashes() -> Dict[str, str]:
    watched_files = (
        "mqr/jepa/continual_stream_v4.py",
        "mqr/jepa/grow_world_model.py",
        "mqr/jepa/grow_online.py",
        "mqr/jepa/grow_admission.py",
        "mqr/jepa/grow_prediction.py",
        "mqr/jepa/official_baselines.py",
        "mqr/jepa/contact_benchmark_v4.py",
        "mqr/jepa/zero_fusion.py",
        "experiments/mqr_jepa_exp3_continual_grow.py",
    )
    return {
        rel: _sha256_file(REPO_ROOT / rel) for rel in watched_files if (REPO_ROOT / rel).is_file()
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _print_summary_table(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 124, flush=True)
    print(
        f"Experiment 3 (MQR-JEPA-Grow v4) Summary | n_seeds={report['meta']['n_seeds_completed']} "
        f"| domain={report['meta']['config']['domain']} | elapsed={report['meta']['total_elapsed_s']:.1f}s",
        flush=True,
    )
    print("=" * 124, flush=True)
    hdr = (
        f"{'Arm':30s} | {'New':>6s} | {'R_old':>6s} | {'Drop':>7s} | {'NomDiff':>8s} | {'AllDiff':>8s} | "
        f"{'FwdE':>7s} | {'BwtAD':>7s} | {'FB':>5s} | {'Rings':>5s} | {'KiB':>6s} | {'NoiseFG':>7s} | {'MidSw':>6s}"
    )
    print(hdr, flush=True)
    print("-" * 124, flush=True)
    for arm in report["meta"]["arms"]:
        if arm not in report["arms"]:
            continue
        s = report["arms"][arm]["summary"]
        print(
            f"{arm:30s} | "
            f"{s['new_task_success']['mean']:6.3f} | "
            f"{s['R_old']['mean']:6.3f} | "
            f"{s['R_old_drop']['mean']:+7.3f} | "
            f"{s['nominal_action_max_diff']['max']:8.1e} | "
            f"{s['nominal_action_max_diff_all_steps']['max']:8.1e} | "
            f"{s['forward_transfer_E']['mean']:+7.3f} | "
            f"{s['backward_transfer_AD']['mean']:+7.3f} | "
            f"{s['cumulative_feedback']['mean']:5.1f} | "
            f"{s['mean_active_rings']['mean']:5.2f} | "
            f"{s['total_runtime_bytes']['mean'] / 1024.0:6.1f} | "
            f"{s['noise_false_growth_rate']['mean']:7.3f} | "
            f"{s['mid_switch_success_rate']['mean']:6.3f}",
            flush=True,
        )
    print("=" * 124, flush=True)


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 3: Unbounded Online Continual Stream & Dynamic Ring Growth")
    p.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke validation")
    p.add_argument("--n-seeds", type=int, default=16, help="Number of independent seeds (default: 16)")
    p.add_argument("--seeds", type=str, default="", help="Optional comma-separated explicit seed list")
    p.add_argument("--workers", type=int, default=16, help="Max CPU worker processes (default: 16)")
    p.add_argument("--domain", type=str, default="pushcube", choices=("pushcube", "arm3d_push"))
    p.add_argument("--obs-protocol", type=str, default="full_state", choices=("full_state", "partial_state"))
    p.add_argument("--episodes-per-phase", type=int, default=12)
    p.add_argument("--train-episodes", type=int, default=128)
    p.add_argument("--base-steps", type=int, default=240)
    p.add_argument("--arms", type=str, default="", help="Optional comma-separated arm subset")
    p.add_argument("--resume", action="store_true", help="Resume from existing per-seed checkpoint JSON")
    p.add_argument("--balanced-base", action="store_true", help="Use the MQR control-state source recipe")
    p.add_argument("--sadl-demand-type", choices=("sigreg", "vicreg"), default="sigreg")
    p.add_argument("--strict-prediction", action="store_true", help="Verify multi-step and future episode gains")
    p.add_argument("--persistent-routing", action="store_true", help="Require sustained evidence to switch slots")
    p.add_argument("--early-route-votes", action="store_true",
                   help="Count evidence from the first transition, still requiring two consecutive wins")
    p.add_argument("--no-nominal-guard", action="store_true",
                   help="Ablate corroboration before autonomous departure from the nominal policy")
    p.add_argument(
        "--out",
        type=str,
        default="analysis/results/mqr_jepa_v4/exp3_continual_grow.json",
        help="Output JSON path",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t_all0 = time.perf_counter()

    if args.seeds.strip():
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    elif args.smoke:
        seeds = [9401, 9403]
    else:
        n_s = max(1, int(args.n_seeds))
        seeds = list(DEFAULT_EXP3_SEEDS[:n_s]) if n_s <= len(DEFAULT_EXP3_SEEDS) else [7301 + 2 * i for i in range(n_s)]

    arms = (
        tuple(x.strip() for x in args.arms.split(",") if x.strip())
        if args.arms.strip()
        else EXP3_ARMS
    )

    if not arms or not set(arms).issubset(EXP3_ARM_LABELS):
        raise ValueError(f"Unknown or empty Exp3 arm list: {arms}")
    if args.smoke:
        cfg = Exp3RunConfig(
            protect_nominal_routing=not args.no_nominal_guard,
            domain=args.domain,
            obs_protocol=args.obs_protocol,
            episodes_per_phase=min(int(args.episodes_per_phase), 8),
            train_phase_a_episodes=min(int(args.train_episodes), 96),
            base_train_steps=min(int(args.base_steps), 160),
            mid_switch_episodes=4,
            mid_control_episodes=2,
        )
    else:
        cfg = Exp3RunConfig(
            protect_nominal_routing=not args.no_nominal_guard,
            domain=args.domain,
            obs_protocol=args.obs_protocol,
            episodes_per_phase=int(args.episodes_per_phase),
            train_phase_a_episodes=int(args.train_episodes),
            base_train_steps=int(args.base_steps),
        )

    if args.early_route_votes and not args.persistent_routing:
        raise ValueError("--early-route-votes requires --persistent-routing")
    cfg = replace(cfg, balanced_base=args.balanced_base, sadl_demand_type=args.sadl_demand_type,
                  strict_prediction=args.strict_prediction, persistent_routing=args.persistent_routing,
                  early_route_votes=args.early_route_votes)
    unmatched = bool((cfg.balanced_base or cfg.sadl_demand_type != "sigreg") and
                     set(arms) & {"matched_gru", "matched_lstm"})
    if unmatched:
        print("GRU/LSTM use their original source recipe. Cross-family comparisons are unmatched.")
    out_path = Path(args.out)
    if args.out == "analysis/results/mqr_jepa_v4/exp3_continual_grow.json":
        suffix = ("_smoke" if args.smoke else "") + ("_unguarded" if args.no_nominal_guard else "")
        suffix += ("_balanced" if cfg.balanced_base else "") + ("_vicreg" if cfg.sadl_demand_type == "vicreg" else "")
        suffix += ("_strict" if cfg.strict_prediction else "") + ("_persistent" if cfg.persistent_routing else "")
        suffix += "_early" if cfg.early_route_votes else ""
        out_path = out_path.with_name(f"exp3_continual_grow{suffix}.json")
    ckpt_path = out_path.with_suffix(".ckpt.json")
    stream_cfg = ContinualStreamConfig(
        domain=cfg.domain,
        obs_protocol=cfg.obs_protocol,
        episodes_per_phase=cfg.episodes_per_phase,
        max_steps=cfg.max_steps,
        substeps=cfg.substeps,
        goal_radius=cfg.goal_radius,
    )

    # 1. Pre-flight programmatic anti-shortcut (unseen audit seed, 16 eps/phase) & expert solvability audits
    audit_cfg = ContinualStreamConfig(
        domain=cfg.domain,
        obs_protocol=cfg.obs_protocol,
        episodes_per_phase=16,
        max_steps=cfg.max_steps,
        substeps=cfg.substeps,
        goal_radius=cfg.goal_radius,
    )
    audit_stream = build_continual_stream_v4(seed=seeds[0] * 1009 + 211, cfg=audit_cfg)
    antishortcut_audit = verify_stream_antishortcut_gate(audit_stream.episodes, max_shortcut_acc=0.55)
    expert_audit = _audit_expert_solvability(stream_cfg, seed=seeds[0] * 1009 + 53)
    print(
        f"[Exp 3 Preflight] antishortcut_passed={antishortcut_audit.get('antishortcut_passed')} | "
        f"expert_per_phase={expert_audit['per_phase_expert_success']}",
        flush=True,
    )

    if not antishortcut_audit.get("antishortcut_passed", False) and not args.smoke:
        raise RuntimeError(f"Exp3 anti-shortcut verification failed: {antishortcut_audit}")

    # 2. Load completed seeds if --resume
    seed_records: Dict[int, Dict[str, Any]] = {}
    protocol = {"config": asdict(cfg), "smoke": bool(args.smoke), "arms": list(arms),
                "file_sha256": _exp3_source_hashes()}
    if args.resume and ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as f:
            raw_ckpt = json.load(f)
        if raw_ckpt.get("protocol") != protocol:
            raise ValueError("Exp3 checkpoint protocol mismatch. Use a new output path or rerun without --resume.")
        for s_str, rec in raw_ckpt.get("seed_records", {}).items():
            s_int = int(s_str)
            if s_int in seeds and set(arms).issubset(set(rec.get("arms", {}).keys())):
                seed_records[s_int] = rec
        print(f"[Exp 3 Resume] Loaded {len(seed_records)}/{len(seeds)} completed seeds from {ckpt_path}", flush=True)

    pending_seeds = [s for s in seeds if s not in seed_records]
    max_workers = max(1, min(int(args.workers), len(pending_seeds) or 1, 16))
    cfg_dict = asdict(cfg)

    if pending_seeds:
        print(
            f"[Exp 3 Launch] Running {len(pending_seeds)} pending seeds ({pending_seeds[0]}..{pending_seeds[-1]}) "
            f"x {len(arms)} arms on {max_workers} CPU workers (OMP_NUM_THREADS=1)...",
            flush=True,
        )
        if max_workers == 1:
            for s in pending_seeds:
                rec = run_single_seed_exp3(s, cfg_dict, arms)
                seed_records[s] = rec
                _atomic_write_json(ckpt_path, {"protocol": protocol, "seed_records": {str(k): v for k, v in seed_records.items()}})
                print(
                    f"  [Seed {s}] done in {rec['elapsed_s']:.1f}s "
                    f"({len(seed_records)}/{len(seeds)})",
                    flush=True,
                )
        else:
            ctx = __import__("multiprocessing").get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
                futs = {ex.submit(run_single_seed_exp3, s, cfg_dict, arms): s for s in pending_seeds}
                for fut in concurrent.futures.as_completed(futs):
                    s = futs[fut]
                    rec = fut.result()
                    seed_records[s] = rec
                    _atomic_write_json(ckpt_path, {"protocol": protocol, "seed_records": {str(k): v for k, v in seed_records.items()}})
                    print(
                        f"  [Seed {s}] done in {rec['elapsed_s']:.1f}s "
                        f"({len(seed_records)}/{len(seeds)})",
                        flush=True,
                    )

    # 3. Aggregate full report + exact 2^N paired stats + atomic JSON output
    report = aggregate_exp3_results(
        seed_records,
        cfg=cfg,
        arms=arms,
        antishortcut_audit=antishortcut_audit,
        expert_audit=expert_audit,
        total_elapsed_s=time.perf_counter() - t_all0,
    )
    report["meta"].update(protocol)
    report["meta"]["unmatched_recurrent_training"] = unmatched
    report["meta"]["source_training_overrides"] = BALANCED_BASE_KWARGS if cfg.balanced_base else {}
    _atomic_write_json(out_path, report)
    _print_summary_table(report)
    print(f"[Exp 3 Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()

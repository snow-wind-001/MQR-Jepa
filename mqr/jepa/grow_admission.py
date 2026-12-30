"""Slow-Timescale Autonomous Diagnostic Escalation & Dynamic Ring Admission for MQR-JEPA-Grow (Phase 4).

Implements ``AutonomousMQRJEPAController`` — TRUE unbounded online continual learning with:
**ZERO pre-built bank, ZERO task IDs, and ZERO task-boundary labels.**

Architecture (3-Timescale Continual Control):
1. **Fast Timescale (Per-Step Live Surprise & Mid-Episode Switch Monitor)**:
   - Scores every dynamically registered slot ``s in {0, ..., S-1}`` in parallel via causal
     JEPA latent prediction surprise ``e_t^(s) = ||z_{t+1} - P_phi(z_t, m_t^(s), a_t; d_s)||_2^2``
     tracked with fast/slow EMAs, short sliding windows, and age-bounded contact-active windows
     (preventing pre-contact free-space dilution on contact shifts).
   - Detects unannounced mid-episode sudden physics switches (``t_switch``) via an online
     change-point / CUSUM check, waking known dynamics slots in 1–3 steps OR fitting an
     ephemeral ``< 10 ms`` emergency Gauss-Newton action-Jacobian gauge for unseen shifts
     (cleared at episode end; never causes false permanent growth).

2. **Two-Tier Noise vs Reducible-Error Gate (``reject_noise``)**:
   - **Tier 1 (Zero-Feedback Lagged-Instrument Dynamics Predictability CV)**:
     Uses strictly lagged instrumental features ``phi_lag(t) = [z_{t-1}, a_{t-1}, a_t, 1]``
     (excluding noisy ``z_t`` to avoid measurement-error regression-to-the-mean leakage!) and
     ``phi_act(t) = [a_t, 1]`` with BOTH cross-episode CV (detecting shared shifts like Phase C)
     AND within-episode chronological CV (detecting per-episode hidden dynamics like Phase D
     while rejecting pure i.i.d. obs/action noise Phase N), plus 2nd-difference jitter check.
   - **Tier 2 (Cross-Validated Behavioral Utility Gate)**:
     Every structural candidate is scored out-of-sample across episodes in the anomaly window;
     pure stochastic noise yields ``dR_new_cv <= 0`` -> ``U(c) <= 0`` -> refuses to grow!

3. **Principled Diagnostic Escalation & Section 07 Candidate Competition**:
   ``wake_existing`` -> ``add_readout`` -> ``calibrate_dynamics`` -> ``ogd_update`` -> ``grow_ring``
   - ``wake_existing``: wakes & reuses an existing slot (including Slot 0 nominal or zero-param
     slot compositions) with **0 new growth** and **0 added bytes**.
   - ``add_readout``: when CV linear probe on existing frozen ring states ``h_{1..N}`` already
     decodes target behavior -> cheap zero-init ``GrowReadoutSlot`` trained via protected OGD.
   - ``calibrate_dynamics``: when low-DoF structured gauge recovers frozen ``P_phi`` -> zero-feedback
     self-supervised multi-start Lie-group calibration into ``GrowDynamicsSlot``.
   - ``ogd_update``: in-place protected OGD refinement via ``OnlineJEPAWindowLearner``
     (``OrthogonalGradientMemory`` + nullspace ``project_halfspaces`` + trust-region rollback).
   - ``grow_ring``: ONLY when distinct histories collide in existing rings AND candidate ring
     ``R_{N+1}`` with ``B_{N+1} == 0`` + protected OGD achieves strictly positive net utility
     ``U(c) = dR_new - l1 * C_comp - l2 * C_mem - l3 * C_fb - P_struct(c) > 0`` AND passes
     ``R_old >= R_old_ref - eps``!

4. **Bit-Exact Nominal Equivalence Guarantee (``max_action_diff == 0.0``)**:
   - Maintains a dedicated nominal ring state ``_nom_state`` stepped strictly on
     ``(ring_ids=(0,), dynamics_slot=0)`` while keeping nominal base weights immutable by
     default (``preserve_nominal_exact=True``). Whenever ``active_slot_idx == 0``, ``act()``
     short-circuits verbatim to the standalone nominal base forward path -> exact ``0.0`` diff!
"""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grow_online import OnlineJEPAWindowLearner, OnlineLearnerConfig, OnlineWindowBatch
from .grow_prediction import audit_prediction_ring, episode_key, open_loop_errors
from .grow_world_model import GrowOnlineState, MQRJEPAGrowConfig, MQRJEPAGrowWorldModel


# ---------------------------------------------------------------------------
# Configuration & Slot / Candidate Schemas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionUtilityWeights:
    """Section 07 net utility weights: ``U(c) = dR_new - l1*C_comp - l2*C_mem - l3*C_fb - P_struct(c)``."""

    lambda_compute: float = 0.002       # l1: per-second wall-compute cost weight
    lambda_memory: float = 0.0005       # l2: per-KiB added runtime storage cost weight (scales cleanly to 16-32D rings!)
    lambda_feedback: float = 0.001      # l3: per-feedback-unit cost weight
    old_tolerance: float = 0.02         # eps in R_old(c) >= R_old_ref - eps
    min_new_gain: float = 0.03          # minimum held-out CV dR_new to admit structural expansion
    # Strict parsimony escalation ordering: wake < ogd_update < add_readout < calibrate_dynamics < grow_ring
    pen_wake: float = 0.0
    pen_ogd_update: float = 0.004
    pen_add_readout: float = 0.010
    pen_calibrate_dynamics: float = 0.014
    pen_grow_ring: float = 0.030


@dataclass
class AutonomousAdmissionConfig:
    """Configuration for ``AutonomousMQRJEPAController`` slow-timescale diagnostic escalation."""

    # Structure mode & dynamic capacity limits
    structure_mode: str = "dynamic"     # "dynamic" | "readout_only" | "fixed_single" | "no_noise_gate"
    max_rings: int = 4
    max_readouts: int = 6
    max_dynamics_slots: int = 6
    max_slots: int = 10
    new_ring_dim: Optional[int] = None  # Defaults to model.cfg.ring_dim
    readout_hidden_dim: int = 32
    dynamics_use_residual_mlp: bool = False  # Low-DoF structured gauge by default!
    preserve_nominal_exact: bool = True      # Bit-exact max_action_diff == 0.0 on nominal slot 0
    allow_base_ogd: bool = False             # True only for fixed_single ablation mutating base ring 0

    # Fast-timescale live surprise & mid-episode sudden switch monitor
    discount_gamma: float = 0.85
    long_gamma: float = 0.98
    recent_window: int = 3
    contact_window_max_age: int = 6
    min_switch_step: int = 2
    tau_switch: float = 0.30
    tau_hysteresis: float = 0.10
    nominal_anom_mult: float = 1.75
    nominal_p95_mult: float = 1.45
    allow_mid_episode_switch: bool = True
    mid_switch_cusum_mult: float = 1.75
    mid_switch_p99_mult: float = 1.25
    mid_switch_jump_ratio: float = 2.60
    mid_switch_consec_steps: int = 2
    enable_ephemeral_mid_gauge: bool = True

    # Slow-timescale sliding-window & two-tier reject_noise predictability gate
    window_size: int = 4
    min_window_for_escalation: int = 2
    min_behavioral_growth_window: int = 3
    success_drop_thresh: float = 0.58
    surprise_shift_mult: float = 1.75
    use_noise_reject_gate: bool = True
    noise_cv_min_r2: float = 0.08
    noise_jitter_ratio_max: float = 3.2
    noise_severe_jitter_ratio: float = 6.0
    cross_ep_dyn_min_r2: float = 0.10
    beh_noise_min_cv_gain: float = 0.02

    # Diagnostic escalation & candidate training parameters
    wake_max_action_mse: float = 0.11
    wake_min_rel_improve: float = 0.45
    probe_ridge_lambda: float = 0.25
    readout_probe_r2_thresh: float = 0.30
    readout_sufficient_r_new: float = 0.84
    readout_sufficient_act_mse: float = 0.18
    collision_neighbor_cos_thresh: float = 0.15
    dyn_calib_steps: int = 26
    dyn_calib_lr: float = 0.09
    dyn_calib_max_transitions: int = 128
    dyn_min_cv_mse_reduction: float = 0.18
    readout_train_steps: int = 28
    readout_train_lr: float = 0.045
    ogd_update_steps: int = 12
    grow_ring_train_steps: int = 11
    grow_ring_commit_steps: int = 4  # Legacy only. Commit the evaluated snapshot without refitting.
    grow_ring_train_lr: float = 0.04
    grow_ring_attach_readout: bool = True
    candidate_lr_scale: float = 2.5
    max_train_nav_steps: int = 12
    consolidate_after_successes: int = 2
    max_total_anchors: int = 3
    control_mode: str = "direct"        # "direct" or "guarded"
    utility: AdmissionUtilityWeights = field(default_factory=AdmissionUtilityWeights)
    seed: int = 0
    allow_ring_growth: bool = True  # Disable only ring growth in paired comparisons.
    allow_behavior_feedback: bool = True
    enable_self_supervised_growth: bool = False
    history_separation_weight: float = 0.1  # Supervised training fold only.
    protect_nominal_routing: bool = True  # Require corroboration before leaving the source policy.
    strict_prediction: bool = False  # Multi-step fit, history intervention and prospective confirmation.
    persistent_routing: bool = False


@dataclass
class _PendingPrediction:
    """Only the candidate parameters persist during the next two shadow episodes."""

    idx: int
    parent: int
    weights: List[Dict[str, torch.Tensor]]
    used: set[bytes]
    record: Dict[str, Any]

    @property
    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for state in self.weights for t in state.values())


@dataclass
class RegimeSlot:
    """One dynamically discovered regime slot (Slot 0 is always the immutable nominal base)."""

    slot_id: int
    name: str
    kind: str                           # "nominal" | "readout" | "dynamics" | "ring" | "composed"
    ring_ids: Tuple[int, ...] = (0,)
    readout_idx: int = 0
    dynamics_slot: int = 0
    created_episode: int = 0
    anchored: bool = False
    stable_success_streak: int = 0
    usage_count: int = 0
    extra_diag: Dict[str, Any] = field(default_factory=dict)

    def active_ring_mask(self, n_rings: int) -> List[bool]:
        return [i in self.ring_ids for i in range(int(n_rings))]


@dataclass
class CandidateReport:
    """Auditable utility & constraint report for one structural/online candidate."""

    name: str
    operation: str
    feasible: bool
    r_new_cv: float
    d_r_new: float
    r_old: float
    r_old_ref: float
    r_old_drop: float
    c_compute: float
    c_memory: float
    c_feedback: float
    struct_penalty: float
    utility: float
    added_bytes: int
    added_params: int
    ogd_max_abs_ip: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


# One row per executed action, before applying that action.
_PredictorContext = Tuple[torch.Tensor, torch.Tensor]  # [T, mem_dim], [T, dyn_dim]


@torch.no_grad()
def _predictor_context(
    model: MQRJEPAGrowWorldModel,
    obs: torch.Tensor,
    actions: torch.Tensor,
    cached: Optional[_PredictorContext],
    ring_ids: Sequence[int] = (0,),
) -> _PredictorContext:
    """Use actual pre-action states when supplied, otherwise unroll the requested rings."""
    if cached is not None:
        if any(x.shape[0] != len(obs) for x in cached):
            raise ValueError("Predictor context and trajectory lengths differ")
        return cached
    roll = model.forward_sequence(
        obs.unsqueeze(0), actions.unsqueeze(0),
        active_ring_mask=[i in ring_ids for i in range(model.n_rings)],
    )
    return roll["m_seq"][0], roll["h_dyn_seq"][0]


@dataclass
class _EpisodeRecord:
    """Sliding-window episode buffer record (strictly free of phase/task_id/boundary fields)."""

    obs_traj: np.ndarray
    act_traj: np.ndarray
    next_obs_traj: np.ndarray
    goal_obs: np.ndarray
    pre_obs_seq: Optional[np.ndarray]
    pre_act_seq: Optional[np.ndarray]
    success: bool
    final_dist: float
    mean_nom_err: float
    mean_act_err: float
    active_slot_idx: int
    feedback_oracle: Callable[[], Dict[str, Any]]
    feedback_payload: Optional[Dict[str, Any]] = None
    nominal_context: Optional[_PredictorContext] = None


@dataclass
class _EphemeralMidGauge:
    """Temporary mid-episode emergency gauge for unseen sudden physics switches (cleared at episode end)."""

    w_ctrl: torch.Tensor                # [A, A]
    b_ctrl: torch.Tensor                # [A]
    m_fwd: torch.Tensor                 # [A, A]
    d_fwd: torch.Tensor                 # [A]
    rel_mse_reduction: float


# ---------------------------------------------------------------------------
# Internal Helpers: Safe Model Device/Dtype & Utility Calculation
# ---------------------------------------------------------------------------


def _model_dev_dt(model: MQRJEPAGrowWorldModel) -> Tuple[torch.device, torch.dtype]:
    p = model.rings[0].h0
    return p.device, p.dtype


def _ep_field(ep: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(ep, dict) and name in ep and ep[name] is not None:
            return ep[name]
        val = getattr(ep, name, None)
        if val is not None:
            return val
    return default


def compute_candidate_utility(
    *,
    operation: str,
    d_r_new: float,
    r_old: float,
    r_old_ref: float,
    feasible: bool,
    c_compute: float,
    c_memory: float,
    c_feedback: float,
    weights: AdmissionUtilityWeights,
) -> Tuple[float, bool]:
    """Compute exact Section 07 net utility ``U(c) = dR_new - l1*C_comp - l2*C_mem - l3*C_fb - P_struct(c)``.

    Enforces hard retention gate ``R_old(c) >= R_old_ref - eps`` and ``feasible == True``.
    """
    old_ok = bool(feasible) and (float(r_old) >= float(r_old_ref) - float(weights.old_tolerance))
    if not old_ok:
        return -1e9, False

    pen_map = {
        "reuse": 0.0,
        "wake_existing": float(weights.pen_wake),
        "ogd_update": float(weights.pen_ogd_update),
        "add_readout": float(weights.pen_add_readout),
        "calibrate_dynamics": float(weights.pen_calibrate_dynamics),
        "grow_ring": float(weights.pen_grow_ring),
    }
    struct_pen = pen_map.get(str(operation), float(weights.pen_grow_ring))
    u_val = (
        float(d_r_new)
        - float(weights.lambda_compute) * max(0.0, float(c_compute))
        - float(weights.lambda_memory) * max(0.0, float(c_memory))
        - float(weights.lambda_feedback) * max(0.0, float(c_feedback))
        - struct_pen
    )
    return float(u_val), True


def _compute_step_accels(obs_arr: np.ndarray) -> List[float]:
    """Channel-median 2nd finite difference skipping step-0 sensory query pulses (matches #280)."""
    obs_f = np.asarray(obs_arr, dtype=np.float64)
    if obs_f.shape[0] >= 4:
        d2 = obs_f[3:] - 2.0 * obs_f[2:-1] + obs_f[1:-2]
        return np.median(d2 * d2, axis=-1).tolist()
    if obs_f.shape[0] >= 3:
        d2 = obs_f[2:] - 2.0 * obs_f[1:-1] + obs_f[:-2]
        return np.median(d2 * d2, axis=-1).tolist()
    return []


def _two_fold_ridge_r2(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    folds: np.ndarray,
    *,
    ridge_lambda: float = 0.5,
) -> Tuple[float, float]:
    """Closed-form 2-fold cross-validated R^2 on float64 regression ``X -> Y`` (last col = intercept)."""
    if len(y_mat) < 6 or x_mat.shape[0] != y_mat.shape[0]:
        return 0.0, float(np.mean(y_mat * y_mat)) if len(y_mat) > 0 else 0.0
    d_f = int(x_mat.shape[1])
    reg = float(ridge_lambda) * np.eye(d_f, dtype=np.float64)
    reg[-1, -1] = 1e-6

    r2_vals: List[float] = []
    base_mses: List[float] = []
    for vf in (0, 1):
        m_val = folds == vf
        m_tr = ~m_val
        if int(m_tr.sum()) < 3 or int(m_val.sum()) < 3:
            continue
        x_tr, y_tr = x_mat[m_tr], y_mat[m_tr]
        x_va, y_va = x_mat[m_val], y_mat[m_val]
        gram = x_tr.T @ x_tr + reg
        rhs = x_tr.T @ y_tr
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        pred = x_va @ w
        mse_base = float(np.mean(y_va * y_va))
        mse_pred = float(np.mean((y_va - pred) ** 2))
        base_mses.append(mse_base)
        r2_vals.append((mse_base - mse_pred) / max(mse_base, 1e-8))
    if not r2_vals:
        return 0.0, float(np.mean(y_mat * y_mat))
    return float(np.mean(r2_vals)), float(np.mean(base_mses))


# ---------------------------------------------------------------------------
# Diagnostic 1: Reducible Shift vs Irreducible Stochastic Noise (reject_noise)
# ---------------------------------------------------------------------------


@torch.no_grad()
def diagnose_predictability_vs_noise(
    model: MQRJEPAGrowWorldModel,
    obs_trajs: Sequence[np.ndarray],
    act_trajs: Sequence[np.ndarray],
    next_obs_trajs: Sequence[np.ndarray],
    *,
    contexts: Optional[Sequence[Optional[_PredictorContext]]] = None,
    ridge_lambda: float = 0.5,
    min_transitions: int = 8,
    r2_threshold: float = 0.08,
    cross_ep_min_r2: float = 0.10,
    jitter_ratio_max: float = 3.2,
    severe_jitter_ratio: float = 6.0,
    nominal_accel_var: Optional[float] = None,
) -> Dict[str, Any]:
    """Distinguish reducible deterministic shifts from irreducible stochastic obs/action noise.

    Uses strictly lagged instrumental features ``phi_lag(t) = [z_{t-1}, a_{t-1}, a_t, 1]``
    (strictly excluding noisy ``z_t`` to avoid measurement-error regression-to-the-mean!) AND
    ``phi_act(t) = [a_t, 1]`` evaluated under BOTH:
    - **Cross-episode 2-fold CV** (``cv_r2_cross_ep``): detects shared physical dynamics shifts
      (e.g. Phase C mass/friction/bias).
    - **Within-episode chronological 2-fold CV** (``cv_r2_within_ep``): detects smooth per-episode
      hidden dynamics (e.g. Phase D where hidden physics flips sign across episodes!) while
      staying ``<= 0`` under pure i.i.d. stochastic obs/action noise (Phase N)!
    """
    was_train = model.training
    model.eval()
    dev, dt = _model_dev_dt(model)

    feat_lag_all: List[np.ndarray] = []
    feat_act_all: List[np.ndarray] = []
    resid_all: List[np.ndarray] = []
    ep_fold_all: List[np.ndarray] = []
    within_r2s: List[float] = []
    accel_sq: List[float] = []

    try:
        for ep_i, (obs_a, act_a, nxt_a) in enumerate(zip(obs_trajs, act_trajs, next_obs_trajs)):
            t_len = min(len(obs_a), len(act_a), len(nxt_a))
            if t_len < 3:
                continue
            o_t = torch.as_tensor(obs_a[:t_len], device=dev, dtype=dt)
            a_t = torch.as_tensor(act_a[:t_len], device=dev, dtype=dt)
            on_t = torch.as_tensor(nxt_a[:t_len], device=dev, dtype=dt)
            _, z_t = model.encode(o_t, update_bn=False)
            _, zn_t = model.encode(on_t, update_bn=False)
            m_t, hd_t = _predictor_context(model, o_t, a_t, contexts[ep_i] if contexts else None)
            z_pred = model.predict_next(z_t, m_t, a_t, h_dyn=hd_t, dynamics_slot=0)

            res = (zn_t - z_pred).cpu().numpy().astype(np.float64)
            z_np = z_t.cpu().numpy().astype(np.float64)
            a_np = a_t.cpu().numpy().astype(np.float64)

            # Second finite difference acceleration energy skipping step-0 query pulse (amplified 6x by i.i.d. noise)
            accel_sq.extend(_compute_step_accels(obs_a[:t_len]))

            ones = np.ones((t_len - 1, 1), dtype=np.float64)
            phi_lag = np.concatenate([z_np[:-1], a_np[:-1], a_np[1:], ones], axis=-1)
            phi_act = np.concatenate([a_np[1:], ones], axis=-1)
            y_ep = res[1:]

            feat_lag_all.append(phi_lag)
            feat_act_all.append(phi_act)
            resid_all.append(y_ep)
            ep_fold_all.append(np.full(t_len - 1, ep_i % 2, dtype=np.int64))

            # Within-episode chronological 2-fold CV (catches smooth per-episode hidden physics!)
            if len(y_ep) >= 6:
                f_in = np.zeros(len(y_ep), dtype=np.int64)
                f_in[len(y_ep) // 2 :] = 1
                eff_r_in = max(float(ridge_lambda), 0.15 * float(phi_lag.shape[1]))
                r2_in_lag, _ = _two_fold_ridge_r2(phi_lag, y_ep, f_in, ridge_lambda=eff_r_in)
                r2_in_act, _ = _two_fold_ridge_r2(phi_act, y_ep, f_in, ridge_lambda=ridge_lambda)
                within_r2s.append(max(r2_in_lag, r2_in_act))
    finally:
        model.train(was_train)

    if not resid_all:
        return {
            "is_predictable": False,
            "is_noise": True,
            "is_shared_dynamics_shift": False,
            "is_hidden_per_ep_shift": False,
            "jitter_flag": False,
            "cv_r2_cross_ep": 0.0,
            "cv_r2_within_ep": 0.0,
            "cv_r2_action": 0.0,
            "cv_r2_best": 0.0,
            "base_val_mse": 0.0,
            "accel_var": 0.0,
            "accel_ratio": 0.0,
            "n_transitions": 0,
        }

    x_lag = np.concatenate(feat_lag_all, axis=0)
    x_act = np.concatenate(feat_act_all, axis=0)
    y_res = np.concatenate(resid_all, axis=0)
    folds = np.concatenate(ep_fold_all, axis=0)
    n_tot = int(y_res.shape[0])

    if len(np.unique(folds)) < 2:
        folds = np.zeros(n_tot, dtype=np.int64)
        folds[n_tot // 2 :] = 1

    accel_var = float(np.median(accel_sq)) if accel_sq else 0.0
    accel_denom = max(float(nominal_accel_var), 1e-3) if nominal_accel_var is not None else None
    accel_ratio = (accel_var / accel_denom) if accel_denom is not None else 0.0

    if n_tot < int(min_transitions):
        return {
            "is_predictable": False,
            "is_noise": False,
            "is_shared_dynamics_shift": False,
            "is_hidden_per_ep_shift": False,
            "jitter_flag": bool(accel_ratio > float(severe_jitter_ratio)),
            "cv_r2_cross_ep": 0.0,
            "cv_r2_within_ep": 0.0,
            "cv_r2_action": 0.0,
            "cv_r2_best": 0.0,
            "base_val_mse": float(np.mean(y_res * y_res)),
            "accel_var": accel_var,
            "accel_ratio": accel_ratio,
            "n_transitions": n_tot,
        }

    eff_ridge_lag = max(float(ridge_lambda), 0.15 * float(x_lag.shape[1]))
    r2_lag_cross, mse_val = _two_fold_ridge_r2(x_lag, y_res, folds, ridge_lambda=eff_ridge_lag)
    r2_act_cross, _ = _two_fold_ridge_r2(x_act, y_res, folds, ridge_lambda=ridge_lambda)
    r2_cross = max(r2_lag_cross, r2_act_cross)
    r2_within = float(np.mean(within_r2s)) if within_r2s else r2_cross
    r2_best = max(r2_cross, r2_within)

    extreme_jitter = bool(accel_ratio > 20.0)
    severe_jitter = bool(accel_ratio > float(severe_jitter_ratio) and r2_best < 0.35)
    moderate_jitter = bool(
        accel_ratio > float(jitter_ratio_max) and r2_best < float(r2_threshold) * 2.0
    )
    jitter_flag = bool(extreme_jitter or severe_jitter or moderate_jitter)

    is_pred = bool(r2_best >= float(r2_threshold) and not jitter_flag)
    is_shared = bool(r2_cross >= float(cross_ep_min_r2) and not jitter_flag)
    is_hidden_ep = bool(is_pred and not is_shared and r2_within >= float(r2_threshold))

    return {
        "is_predictable": is_pred,
        "is_noise": not is_pred,
        "is_shared_dynamics_shift": is_shared,
        "is_hidden_per_ep_shift": is_hidden_ep,
        "jitter_flag": jitter_flag,
        "cv_r2_cross_ep": float(r2_cross),
        "cv_r2_within_ep": float(r2_within),
        "cv_r2_action": float(r2_act_cross),
        "cv_r2_best": float(r2_best),
        "base_val_mse": float(mse_val),
        "accel_var": accel_var,
        "accel_ratio": accel_ratio,
        "n_transitions": n_tot,
    }


# ---------------------------------------------------------------------------
# Diagnostic 2: Existing-Ring Linear Decodability & History Collision Probe
# ---------------------------------------------------------------------------


@torch.no_grad()
def diagnose_ring_decodability_and_collision(
    model: MQRJEPAGrowWorldModel,
    windows: Sequence[OnlineWindowBatch],
    *,
    ring_ids: Sequence[int] = (0,),
    dynamics_slot: int = 0,
    ridge_lambda: float = 0.25,
    probe_r2_thresh: float = 0.30,
    collision_cos_thresh: float = 0.15,
    frozen_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Test whether existing ring states ``h_{ring_ids}`` linearly decode target behavior or collide.

    1. **Cross-validated linear probe**: fits ridge regression from frozen
       ``[z_t, h_readouts(ring_ids), intent, z_t * intent, prev_a, 1]`` -> ``target_act_seq``
       split across disjoint episodes in ``windows``. High ``probe_cv_r2`` means existing rings
       already separate the histories -> ``add_readout`` suffices!
    2. **History collision check**: inspects decision-step existing ring states ``h_dec`` across
       episodes and measures whether near-identical ring states require opposite target actions
       (``cos(a_i, a_j) < collision_cos_thresh``) while linear probe residual stays large!
    """
    was_train = model.training
    model.eval()
    dev, dt = _model_dev_dt(model)
    r_ids = tuple(int(i) for i in ring_ids)
    ring_mask = [i in r_ids for i in range(model.n_rings)]

    feat_list: List[np.ndarray] = []
    tgt_list: List[np.ndarray] = []
    fold_list: List[np.ndarray] = []
    dec_states: List[np.ndarray] = []
    dec_targets: List[np.ndarray] = []

    try:
        if frozen_cache is not None and frozen_cache["w"].target_act_seq is not None and frozen_cache["w"].n_transitions > 0:
            w = frozen_cache["w"]
            t_act = w.n_transitions
            bsz = w.batch_size
            z_cur = frozen_cache["z_seq"][:, :-1]
            zg_rep = frozen_cache["z_goal"].unsqueeze(1).expand(-1, t_act, -1)
            intent = zg_rep - z_cur
            ro_cat = torch.cat([frozen_cache["ro_seqs"][i][:, :-1] for i in r_ids], dim=-1)
            parts = [z_cur, ro_cat, intent]
            if model.cfg.use_intact_bilinear:
                parts.append(z_cur * intent)
            parts.append(frozen_cache["pa_seq"][:, :-1])
            feat_t = torch.cat(parts, dim=-1)
            tgt_t = w.target_act_seq[:, :t_act]
            cm = w.control_mask if w.control_mask is not None else z_cur.new_ones(bsz, t_act)
            for b_i in range(bsz):
                mask_b = cm[b_i] > 0.5
                if not bool(mask_b.any()):
                    continue
                idx_ctrl = mask_b.nonzero(as_tuple=False).squeeze(-1)
                f_b = feat_t[b_i, idx_ctrl].cpu().numpy().astype(np.float64)
                y_b = tgt_t[b_i, idx_ctrl].cpu().numpy().astype(np.float64)
                ones_b = np.ones((f_b.shape[0], 1), dtype=np.float64)
                feat_list.append(np.concatenate([f_b, ones_b], axis=-1))
                tgt_list.append(y_b)
                fold_list.append(np.full(f_b.shape[0], b_i % 2, dtype=np.int64))
                t0 = int(idx_ctrl[0].item())
                dec_states.append(ro_cat[b_i, t0].cpu().numpy().astype(np.float64))
                dec_targets.append(tgt_t[b_i, t0].cpu().numpy().astype(np.float64))
        else:
            for ep_i, raw_w in enumerate(windows):
                if raw_w.target_act_seq is None or raw_w.n_transitions <= 0:
                    continue
                w = raw_w.to(dev, dt, obs_mode=model.cfg.obs_mode)
                t_act = w.n_transitions
                bsz = w.batch_size
                act_pad = w.act_seq[:, :t_act]
                act_pad = torch.cat([act_pad, act_pad.new_zeros(bsz, 1, model.cfg.action_dim)], dim=1)
                pa_seq = torch.cat([act_pad.new_zeros(bsz, 1, model.cfg.action_dim), act_pad[:, :-1]], dim=1)

                roll = model.forward_sequence(
                    w.obs_seq,
                    act_pad,
                    proprio_seq=w.proprio_seq,
                    active_ring_mask=ring_mask,
                    dynamics_slot=int(dynamics_slot),
                )
                _, z_goal = model.encode(w.goal_obs, w.goal_proprio, update_bn=False)
                z_cur = roll["z_seq"][:, :-1]  # [B, T_act, Dz]
                zg_rep = z_goal.unsqueeze(1).expand(-1, t_act, -1)
                intent = zg_rep - z_cur
                ro_cat = torch.cat([roll["ring_readouts_seq"][i][:, :-1] for i in r_ids], dim=-1)
                parts = [z_cur, ro_cat, intent]
                if model.cfg.use_intact_bilinear:
                    parts.append(z_cur * intent)
                parts.append(pa_seq[:, :-1])
                feat_t = torch.cat(parts, dim=-1)  # [B, T_act, D_feat]
                tgt_t = w.target_act_seq[:, :t_act]
                cm = w.control_mask if w.control_mask is not None else z_cur.new_ones(bsz, t_act)

                for b_i in range(bsz):
                    mask_b = cm[b_i] > 0.5
                    if not bool(mask_b.any()):
                        continue
                    idx_ctrl = mask_b.nonzero(as_tuple=False).squeeze(-1)
                    f_b = feat_t[b_i, idx_ctrl].cpu().numpy().astype(np.float64)
                    y_b = tgt_t[b_i, idx_ctrl].cpu().numpy().astype(np.float64)
                    ones_b = np.ones((f_b.shape[0], 1), dtype=np.float64)
                    feat_list.append(np.concatenate([f_b, ones_b], axis=-1))
                    tgt_list.append(y_b)
                    fold_list.append(np.full(f_b.shape[0], (ep_i + b_i) % 2, dtype=np.int64))

                    # Decision-step ring state + target action for explicit history collision check
                    t0 = int(idx_ctrl[0].item())
                    h_dec = ro_cat[b_i, t0].cpu().numpy().astype(np.float64)
                    a_dec = tgt_t[b_i, t0].cpu().numpy().astype(np.float64)
                    dec_states.append(h_dec)
                    dec_targets.append(a_dec)
    finally:
        model.train(was_train)

    if not feat_list:
        return {
            "probe_cv_r2": 0.0,
            "probe_cv_mse": 1.0,
            "linear_probe_decodes": False,
            "collision_rate": 0.0,
            "min_opposite_state_dist": float("inf"),
            "collision_detected": False,
            "n_samples": 0,
        }

    x_all = np.concatenate(feat_list, axis=0)
    y_all = np.concatenate(tgt_list, axis=0)
    folds = np.concatenate(fold_list, axis=0)
    if len(np.unique(folds)) < 2:
        folds = np.zeros(len(y_all), dtype=np.int64)
        folds[len(y_all) // 2 :] = 1

    # Compute held-out CV R^2 and MSE of linear readout probe on existing ring states
    d_f = x_all.shape[1]
    reg = float(ridge_lambda) * np.eye(d_f, dtype=np.float64)
    reg[-1, -1] = 1e-6
    cv_mses, cv_r2s = [], []
    for vf in (0, 1):
        mv = folds == vf
        mt = ~mv
        if int(mt.sum()) < 3 or int(mv.sum()) < 3:
            continue
        gram = x_all[mt].T @ x_all[mt] + reg
        try:
            w_lin = np.linalg.solve(gram, x_all[mt].T @ y_all[mt])
        except np.linalg.LinAlgError:
            w_lin = np.linalg.lstsq(gram, x_all[mt].T @ y_all[mt], rcond=None)[0]
        pred = np.clip(x_all[mv] @ w_lin, -1.0, 1.0)
        mse_p = float(np.mean((y_all[mv] - pred) ** 2))
        var_y = float(np.mean((y_all[mv] - y_all[mv].mean(axis=0, keepdims=True)) ** 2))
        cv_mses.append(mse_p)
        cv_r2s.append(1.0 - mse_p / max(var_y, 1e-6))

    probe_cv_mse = float(np.mean(cv_mses)) if cv_mses else 1.0
    probe_cv_r2 = float(np.mean(cv_r2s)) if cv_r2s else 0.0

    # History collision analysis on decision-step ring states across distinct episodes
    collision_pairs = 0
    total_opp_pairs = 0
    min_opp_dist = float("inf")
    mean_pair_dist = 1.0
    if len(dec_states) >= 2:
        h_mat = np.stack(dec_states, axis=0)
        a_mat = np.stack(dec_targets, axis=0)
        n_ep = h_mat.shape[0]
        all_dists = []
        for i in range(n_ep):
            for j in range(i + 1, n_ep):
                all_dists.append(float(np.linalg.norm(h_mat[i] - h_mat[j])))
        mean_pair_dist = max(float(np.mean(all_dists)) if all_dists else 1.0, 1e-6)
        for i in range(n_ep):
            ni = float(np.linalg.norm(a_mat[i]))
            for j in range(i + 1, n_ep):
                nj = float(np.linalg.norm(a_mat[j]))
                cos_a = float(np.dot(a_mat[i], a_mat[j]) / max(ni * nj, 1e-6))
                if cos_a < float(collision_cos_thresh):
                    total_opp_pairs += 1
                    d_ij = float(np.linalg.norm(h_mat[i] - h_mat[j])) / mean_pair_dist
                    min_opp_dist = min(min_opp_dist, d_ij)
                    if d_ij < 0.85:
                        collision_pairs += 1

    collision_rate = float(collision_pairs / max(total_opp_pairs, 1)) if total_opp_pairs > 0 else 0.0
    linear_decodes = bool(
        (probe_cv_r2 >= float(probe_r2_thresh) and probe_cv_mse <= 0.20)
        or (probe_cv_mse <= 0.10 and collision_rate == 0.0)
    )
    collision_detected = bool(
        (not linear_decodes) and (collision_rate > 0.0 or probe_cv_mse > 0.18)
    )

    return {
        "probe_cv_r2": probe_cv_r2,
        "probe_cv_mse": probe_cv_mse,
        "linear_probe_decodes": linear_decodes,
        "collision_rate": collision_rate,
        "min_opposite_state_dist": float(min_opp_dist if math.isfinite(min_opp_dist) else -1.0),
        "collision_detected": collision_detected,
        "n_samples": int(len(y_all)),
    }


# ---------------------------------------------------------------------------
# Diagnostic 3: Self-Supervised Low-DoF Dynamics Calibration (Zero Feedback!)
# ---------------------------------------------------------------------------


def _fit_nominal_delta_probe(episodes: Sequence[Any]) -> Optional[np.ndarray]:
    """Fit [obs, executed action, 1] -> obs delta on source data only.

    Use the probe as a veto only when it beats persistence on held-out episodes.
    This distinguishes physical shifts from previously unseen policy actions.
    """
    rows = []
    for ep in episodes:
        obs = _ep_field(ep, "nav_obs", "full_obs", "obs")
        act = _ep_field(ep, "nav_actions", "full_actions", "actions")
        if obs is None or act is None or np.ndim(obs) != 2:
            continue
        n = min(len(obs) - 1, len(act))
        if n < 2:
            continue
        x = np.column_stack((obs[:n], act[:n], np.ones(n)))
        y = np.diff(np.asarray(obs[:n + 1], dtype=np.float64), axis=0)
        if np.isfinite(x).all() and np.isfinite(y).all():
            rows.append((x, y))
    if len(rows) < 3:
        return None

    def fit(data: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        x, y = (np.concatenate(parts) for parts in zip(*data))
        return np.linalg.solve(x.T @ x + 1e-4 * np.eye(x.shape[1]), x.T @ y)

    cut = max(2, 3 * len(rows) // 4)
    weights = fit(rows[:cut])
    err = sum(np.square(x @ weights - y).sum() for x, y in rows[cut:])
    persistence = sum(np.square(y).sum() for _, y in rows[cut:])
    return fit(rows) if err < persistence else None


def _source_motion_threshold(episodes: Sequence[Any]) -> Optional[Tuple[np.ndarray, float]]:
    """Calibrate a corroborating motion alarm with episode-wise out-of-fold residuals."""
    if len(episodes) < 6:
        return None
    errors = []
    for fold in (0, 1):
        probe = _fit_nominal_delta_probe(episodes[fold::2])
        if probe is None:
            return None
        for ep in episodes[1-fold::2]:
            o = _ep_field(ep, "nav_obs", "full_obs", "obs")
            a = _ep_field(ep, "nav_actions", "full_actions", "actions")
            if o is None or a is None or np.ndim(o) != 2:
                continue
            n = min(len(o) - 1, len(a))
            if n >= 3:
                x = np.column_stack((o[:n], a[:n], np.ones(n)))
                errors.append(np.diff(o[:n+1], axis=0) - x @ probe)
    if not errors:
        return None
    scale = np.concatenate(errors).std(0).clip(min=0.01)
    # Two out of three consecutive transitions must support an alarm.
    peaks = [np.median(np.lib.stride_tricks.sliding_window_view(
        np.square(err / scale).mean(1), 3), axis=-1).max() for err in errors]
    return scale, max(1e-6, float(np.quantile(peaks, 0.95)))


def fit_dynamics_slot_self_supervised(
    model: MQRJEPAGrowWorldModel,
    slot_idx: int,
    obs_trajs: Sequence[np.ndarray],
    act_trajs: Sequence[np.ndarray],
    next_obs_trajs: Sequence[np.ndarray],
    *,
    ring_ids: Sequence[int] = (0,),
    contexts: Optional[Sequence[Optional[_PredictorContext]]] = None,
    nominal_delta_probe: Optional[np.ndarray] = None,
    steps: int = 26,
    lr: float = 0.09,
    reg_weight: float = 1e-3,
    max_transitions: int = 128,
    seed: int = 0,
) -> Dict[str, float]:
    """Zero-feedback self-supervised Lie-group dynamics gauge fit directly into ``GrowDynamicsSlot``.

    Fits low-DoF ``(delta_A, b_fwd, z_bias)`` via frozen ``P_phi`` ONLY (mutating ZERO backbone,
    ring, predictor, or nominal slot parameters!), simultaneously evaluating 2-fold held-out CV
    and full-data fit in a single fused batched ``[3*S, N, A]`` Adam loop (``< 60 ms`` on CPU),
    and writes the exact damped conjugate control inverse ``(delta_G, c_ctrl)`` into the slot.
    """
    if int(slot_idx) <= 0 or int(slot_idx) > len(model.dynamics_slots):
        raise IndexError(f"Invalid dynamics slot_idx={slot_idx}")

    if max_transitions < 1:
        raise ValueError("max_transitions must be positive")
    if not (len(obs_trajs) == len(act_trajs) == len(next_obs_trajs)):
        raise ValueError("Expected matching observation, action and next observation trajectories")
    if contexts is not None and len(contexts) != len(obs_trajs):
        raise ValueError("Expected one predictor context per trajectory")
    was_train = model.training
    model.eval()
    dev, dt = _model_dev_dt(model)
    act_dim = int(model.cfg.action_dim)
    lat_dim = int(model.cfg.latent_dim)
    obs_parts, next_parts = [], []
    hd_parts: List[torch.Tensor] = []
    ep_parts: List[torch.Tensor] = []

    z_parts, m_parts, a_parts, zn_parts, fold_parts = [], [], [], [], []
    try:
        with torch.no_grad():
            for ep_i, (obs_a, act_a, nxt_a) in enumerate(zip(obs_trajs, act_trajs, next_obs_trajs)):
                t_len = min(len(obs_a), len(act_a), len(nxt_a))
                if t_len <= 0:
                    continue
                o_t = torch.as_tensor(obs_a[:t_len], device=dev, dtype=dt)
                a_t = torch.as_tensor(act_a[:t_len], device=dev, dtype=dt)
                on_t = torch.as_tensor(nxt_a[:t_len], device=dev, dtype=dt)
                _, z_t = model.encode(o_t, update_bn=False)
                _, zn_t = model.encode(on_t, update_bn=False)
                m_t, hd_t = _predictor_context(model, o_t, a_t, contexts[ep_i] if contexts else None, ring_ids)
                obs_parts.append(o_t)
                next_parts.append(on_t)
                hd_parts.append(hd_t)
                ep_parts.append(torch.full((t_len,), ep_i, device=dev, dtype=torch.long))
                z_parts.append(z_t)
                m_parts.append(m_t)
                a_parts.append(a_t)
                zn_parts.append(zn_t)
                fold_parts.append(torch.full((t_len,), len(fold_parts) % 2, device=dev, dtype=torch.long))

    finally:
        model.train(was_train)

    if not z_parts:
        return {"nominal_cv_mse": 0.0, "adapted_cv_mse": 0.0, "rel_cv_mse_reduction": 0.0, "n_transitions": 0.0}

    z_all = torch.cat(z_parts, dim=0).detach()
    m_all = torch.cat(m_parts, dim=0).detach()
    a_all = torch.cat(a_parts, dim=0).detach()
    zn_all = torch.cat(zn_parts, dim=0).detach()
    hd_all = torch.cat(hd_parts).detach()
    ep_ids = torch.cat(ep_parts)
    folds = torch.cat(fold_parts, dim=0)
    n_tot = int(z_all.shape[0])
    idx_sub = slice(None)
    if n_tot > int(max_transitions):
        idx_sub = torch.linspace(0, n_tot - 1, int(max_transitions), device=dev).long()
        z_all = z_all[idx_sub]
        m_all = m_all[idx_sub]
        a_all = a_all[idx_sub]
        zn_all = zn_all[idx_sub]
        hd_all = hd_all[idx_sub]
        ep_ids = ep_ids[idx_sub]
        folds = folds[idx_sub]
        n_tot = int(z_all.shape[0])

    # Equal total weight per episode, irrespective of episode length or fold size.
    sample_w = torch.bincount(ep_ids)[ep_ids].to(dt).reciprocal()

    # Freeze requires_grad on model parameters during gauge fit so zero stray grads accumulate
    model.eval()
    saved_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    eye_a = torch.eye(act_dim, device=dev, dtype=dt)
    inits: List[torch.Tensor] = [torch.zeros_like(eye_a), -2.0 * eye_a]
    if act_dim == 2:
        inits.append(torch.tensor([[0.6, 0.8], [-0.8, 0.6]], device=dev, dtype=dt) - eye_a)
        inits.append(torch.tensor([[0.6, -0.8], [0.8, 0.6]], device=dev, dtype=dt) - eye_a)
    init_stack = torch.stack(inits, dim=0)  # [S, A, A]
    n_starts = int(init_stack.shape[0])

    # Exact algebraic first-layer split of frozen model.predictor for fused [3*S, N, A] optimization
    pred_mod = getattr(model, "predictor", None)
    use_fast_split = (
        isinstance(pred_mod, nn.Sequential)
        and len(pred_mod) >= 2
        and isinstance(pred_mod[0], nn.Linear)
    )
    if use_fast_split:
        lin0: nn.Linear = pred_mod[0]  # type: ignore[assignment]
        zm_dim = lin0.in_features - act_dim
        w0_zm = lin0.weight[:, :zm_dim].detach()
        w0_a = lin0.weight[:, zm_dim:].detach()
        b0 = lin0.bias.detach() if lin0.bias is not None else None
        tail_layers = list(pred_mod[1:])

    def _pred_batched(z_in: torch.Tensor, base_h0: Optional[torch.Tensor], m_in: torch.Tensor, a_batched: torch.Tensor) -> torch.Tensor:
        if use_fast_split and base_h0 is not None:
            h = base_h0.unsqueeze(0) + F.linear(a_batched, w0_a)
            for layer in tail_layers:
                h = layer(h)
            if model._surprise_active():
                hd_ro = model.surprise_ring.readout(hd_all).expand(a_batched.shape[0], -1, -1)
                h = h + model.dyn_pred_residual(torch.cat([hd_ro, a_batched], dim=-1))
            return z_in.unsqueeze(0) + h
        s_b, n_b, _ = a_batched.shape
        z_rep = z_in.unsqueeze(0).expand(s_b, -1, -1).reshape(s_b * n_b, -1)
        m_rep = m_in.unsqueeze(0).expand(s_b, -1, -1).reshape(s_b * n_b, -1)
        hd_rep = hd_all.expand(s_b, -1, -1).reshape(s_b * n_b, -1)
        out = model.predict_next(z_rep, m_rep, a_batched.reshape(s_b * n_b, -1), h_dyn=hd_rep, dynamics_slot=0)
        return out.view(s_b, n_b, -1)

    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            with torch.no_grad():
                base_h0 = F.linear(torch.cat([z_all, m_all], dim=-1), w0_zm, b0) if use_fast_split else None
                z_nom_all = model.predict_next(z_all, m_all, a_all, h_dyn=hd_all, dynamics_slot=0)

            # 3 training regimes in parallel: [0]=train(folds!=0), [1]=train(folds!=1), [2]=full
            m_tr_0 = (folds != 0).to(dtype=dt)
            m_tr_1 = (folds != 1).to(dtype=dt)
            m_tr_2 = torch.ones(n_tot, device=dev, dtype=dt)
            tr_masks_3 = torch.stack([m_tr_0, m_tr_1, m_tr_2], dim=0)  # [3, N]
            # Repeat each regime across all S starts -> [3*S, N]
            tr_masks = tr_masks_3.repeat_interleave(n_starts, dim=0) * sample_w   # [3*S, N]
            tr_denom = tr_masks.sum(dim=1).clamp_min(1e-8)              # [3*S]
            n_batch = 3 * n_starts

            d_a = nn.Parameter(init_stack.repeat(3, 1, 1).clone())                     # [3*S, A, A]
            b_f = nn.Parameter(torch.zeros(n_batch, act_dim, device=dev, dtype=dt))    # [3*S, A]
            z_b = nn.Parameter(torch.zeros(n_batch, lat_dim, device=dev, dtype=dt))    # [3*S, Dz]
            opt = torch.optim.Adam([d_a, b_f, z_b], lr=float(lr))
            a_exp = a_all.unsqueeze(0)    # [1, N, A]
            zn_exp = zn_all.unsqueeze(0)  # [1, N, Dz]

            for _ in range(max(8, int(steps))):
                opt.zero_grad()
                a_fwd = (a_exp + torch.einsum("na,soa->sno", a_all, d_a) + b_f.unsqueeze(1)).clamp(-1.5, 1.5)
                z_hat = _pred_batched(z_all, base_h0, m_all, a_fwd) + z_b.unsqueeze(1)
                per_step_mse = (z_hat - zn_exp).pow(2).mean(dim=-1)  # [3*S, N]
                per_start_dyn = (per_step_mse * tr_masks).sum(dim=1) / tr_denom
                per_start_reg = float(reg_weight) * (
                    d_a.pow(2).mean(dim=(1, 2)) + b_f.pow(2).mean(dim=1) + 2.0 * z_b.pow(2).mean(dim=1)
                )
                (per_start_dyn + per_start_reg).sum().backward()
                opt.step()

            with torch.no_grad():
                a_fwd = (a_exp + torch.einsum("na,soa->sno", a_all, d_a) + b_f.unsqueeze(1)).clamp(-1.5, 1.5)
                z_hat = _pred_batched(z_all, base_h0, m_all, a_fwd) + z_b.unsqueeze(1)
                per_step_mse = (z_hat - zn_exp).pow(2).mean(dim=-1)  # [3*S, N]
                tr_scores = (per_step_mse * tr_masks).sum(dim=1) / tr_denom

                nom_errors = (z_nom_all - zn_all).square().mean(dim=-1)
                heldout_errors = torch.empty_like(nom_errors)
                heldout_actions = torch.empty_like(a_all)
                valid_folds = 0
                for vf in (0, 1):
                    mv = folds == vf
                    if int(mv.sum()) < 3 or int((~mv).sum()) < 3:
                        continue
                    s0, s1 = vf * n_starts, (vf + 1) * n_starts
                    best_f = s0 + int(torch.argmin(tr_scores[s0:s1]).item())
                    heldout_errors[mv] = per_step_mse[best_f, mv]
                    heldout_actions[mv] = a_fwd[best_f, mv]
                    valid_folds += 1

                nom_cv = float((nom_errors * sample_w).sum() / sample_w.sum())
                ad_cv = float((heldout_errors * sample_w).sum() / sample_w.sum()) if valid_folds == 2 else nom_cv
                rel_cv_red = (nom_cv - ad_cv) / max(nom_cv, 1e-8)
                # The identity action is a competing hypothesis. A lower latent
                # MSE alone can also reflect a change in the policy's input distribution.
                probe_gain = None
                if nominal_delta_probe is not None and valid_folds == 2:
                    obs, nxt = torch.cat(obs_parts)[idx_sub], torch.cat(next_parts)[idx_sub]
                    probe = torch.as_tensor(nominal_delta_probe, device=dev, dtype=dt)
                    residual = nxt - obs - obs @ probe[:obs.shape[-1]] - probe[-1]
                    def delta_mse(actions: torch.Tensor) -> float:
                        err = residual - actions.clamp(-1, 1) @ probe[obs.shape[-1]:-1]
                        return float((err.square().mean(-1) * sample_w).sum() / sample_w.sum())
                    identity_mse = delta_mse(a_all)
                    probe_gain = (identity_mse - delta_mse(heldout_actions)) / max(identity_mse, 1e-12)

                # Best start on full data (regime 2)
                s_full = 2 * n_starts
                best_full = s_full + int(torch.argmin(tr_scores[s_full : s_full + n_starts]).item())
                da_fin = d_a[best_full].detach().clone()
                bf_fin = b_f[best_full].detach().clone()
                zb_fin = z_b[best_full].detach().clone()

                m_fwd = eye_a + da_fin
                w_ctrl = torch.linalg.solve(m_fwd.T @ m_fwd + 0.05 * eye_a, m_fwd.T)
                sv_max = float(torch.linalg.svdvals(w_ctrl.float()).max().item())
                if sv_max > 2.5:
                    w_ctrl = w_ctrl * (2.5 / sv_max)
                b_ctrl = -(w_ctrl @ bf_fin)
                slot = model.dynamics_slots[int(slot_idx) - 1]
                slot.delta_A.copy_(da_fin)
                slot.b_fwd.copy_(bf_fin)
                slot.delta_G.copy_(w_ctrl - eye_a)
                slot.c_ctrl.copy_(b_ctrl.clamp(-1.0, 1.0))
                slot.z_bias.copy_(zb_fin)
    finally:
        for p, rg in zip(model.parameters(), saved_req):
            p.requires_grad_(rg)
        model.train(was_train)

    return {
        "nominal_cv_mse": float(nom_cv),
        "valid_cv_folds": float(valid_folds),
        "delta_probe_available": float(probe_gain is not None),
        "delta_probe_gain": float(probe_gain or 0.0),
        "adapted_cv_mse": float(ad_cv),
        "rel_cv_mse_reduction": float(rel_cv_red),
        "n_transitions": float(n_tot),
    }


def _fit_ephemeral_mid_gauge(
    model: MQRJEPAGrowWorldModel,
    transitions: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    h_dyn: Optional[torch.Tensor] = None,
) -> Optional[_EphemeralMidGauge]:
    """Fast (< 8 ms) closed-form Gauss-Newton action-Jacobian gauge for unseen mid-episode physics switch."""
    if len(transitions) < 3:
        return None
    dev, dt = _model_dev_dt(model)
    act_dim = int(model.cfg.action_dim)
    z_t = torch.cat([x[0] for x in transitions], dim=0).detach()
    m_t = torch.cat([x[1] for x in transitions], dim=0).detach()
    a_t = torch.cat([x[2] for x in transitions], dim=0).detach()
    zn_t = torch.cat([x[3] for x in transitions], dim=0).detach()
    n = int(z_t.shape[0])

    # Estimate the local action response of the full predictor from the observed transitions.
    with torch.no_grad():
        z_nom = model.predict_next(z_t, m_t, a_t, h_dyn=h_dyn, dynamics_slot=0)
        nom_mse = float(F.mse_loss(z_nom, zn_t).item())
        if nom_mse < 1e-6:
            return None
        dz_obs = (zn_t - z_t).double()
        dz_nom = (z_nom - z_t).double()
        a64 = a_t.double()
        ones = torch.ones(n, 1, device=dev, dtype=torch.float64)
        x_a = torch.cat([a64, ones], dim=-1)  # [N, A+1]
        reg = 0.12 * torch.eye(act_dim + 1, device=dev, dtype=torch.float64)
        reg[-1, -1] = 1e-3
        gram = x_a.T @ x_a + reg
        b_nom = torch.linalg.solve(gram, x_a.T @ dz_nom)[:-1]  # [A, Dz]
        b_obs = torch.linalg.solve(gram, x_a.T @ dz_obs)       # [A+1, Dz]
        pinv_nom = torch.linalg.pinv(b_nom, rcond=0.08)        # [Dz, A]
        m_fwd = (b_obs[:-1] @ pinv_nom).T                      # [A, A]
        d_fwd = (b_obs[-1] @ pinv_nom).reshape(act_dim)        # [A]

        # Test OLS estimate, polarity flip -I, and heavy/light gain scaling on live post-switch buffer
        eye64 = torch.eye(act_dim, device=dev, dtype=torch.float64)
        zero64 = torch.zeros(act_dim, device=dev, dtype=torch.float64)
        cands = [
            (m_fwd, d_fwd),
            (-eye64, zero64),
            (0.55 * eye64, d_fwd),
            (1.45 * eye64, d_fwd),
        ]
        best_mse = nom_mse
        best_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        for mc, dc in cands:
            mc_dt = mc.to(dtype=dt)
            dc_dt = dc.to(dtype=dt)
            a_src = (a_t @ mc_dt.T + dc_dt.unsqueeze(0)).clamp(-1.5, 1.5)
            z_hat = model.predict_next(z_t, m_t, a_src, h_dyn=h_dyn, dynamics_slot=0)
            mse_c = float(F.mse_loss(z_hat, zn_t).item())
            if mse_c < best_mse:
                best_mse = mse_c
                best_pair = (mc, dc)

        if best_pair is None:
            return None
        rel_red = (nom_mse - best_mse) / max(nom_mse, 1e-8)
        if rel_red < 0.30:
            return None
        mb, db = best_pair
        eye64 = torch.eye(act_dim, device=dev, dtype=torch.float64)
        w_ctrl = torch.linalg.solve(mb.T @ mb + 0.08 * eye64, mb.T)
        sv_max = float(torch.linalg.svdvals(w_ctrl).max().item())
        if sv_max > 2.2:
            w_ctrl = w_ctrl * (2.2 / sv_max)
        b_ctrl = -(w_ctrl @ db)
        return _EphemeralMidGauge(
            w_ctrl=w_ctrl.to(device=dev, dtype=dt),
            b_ctrl=b_ctrl.to(device=dev, dtype=dt).clamp(-1.0, 1.0),
            m_fwd=mb.to(device=dev, dtype=dt),
            d_fwd=db.to(device=dev, dtype=dt),
            rel_mse_reduction=float(rel_red),
        )


# ---------------------------------------------------------------------------
# Main Controller: AutonomousMQRJEPAController
# ---------------------------------------------------------------------------


class AutonomousMQRJEPAController:
    """Autonomous 3-timescale MQR-JEPA-Grow controller (ZERO pre-built bank, ZERO task IDs/boundaries).

    Implements the ``ContinualStreamAgent`` protocol of ``continual_stream_v4.py``:
    - ``calibrate_nominal(nominal_episodes)`` (source Phase-A data ONLY)
    - ``reset_episode(goal_obs, pre_obs_seq=None, pre_act_seq=None)``
    - ``act(obs, step_idx, prev_action) -> np.ndarray``
    - ``observe_transition(obs, action, next_obs, info=None) -> dict``
    - ``observe_episode_end(...) -> dict``
    - ``get_state_summary() -> dict``
    """

    def __init__(
        self,
        base_model: MQRJEPAGrowWorldModel,
        cfg: Optional[AutonomousAdmissionConfig] = None,
        *,
        online_cfg: Optional[OnlineLearnerConfig] = None,
    ) -> None:
        if not isinstance(base_model, MQRJEPAGrowWorldModel):
            raise TypeError(
                f"AutonomousMQRJEPAController requires MQRJEPAGrowWorldModel, got {type(base_model).__name__}"
            )
        self.cfg = cfg or AutonomousAdmissionConfig()
        self.model = base_model.clone_model().eval()
        self._base_params = int(self.model.parameter_count())
        self._base_bytes = int(self.model.resident_bytes())

        # Effective noise-gate toggle (supports structure_mode="no_noise_gate" ablation cleanly)
        if self.cfg.structure_mode == "no_noise_gate":
            self._use_noise_gate = False
        else:
            self._use_noise_gate = bool(self.cfg.use_noise_reject_gate)

        # Protected medium-timescale learner (reuses OrthogonalGradientMemory + project_halfspaces!)
        if online_cfg is not None:
            l_cfg = copy.deepcopy(online_cfg)
        else:
            l_cfg = OnlineLearnerConfig(
                lr=0.025,
                l_pred=0.6,
                l_sadl=0.0 if self.cfg.preserve_nominal_exact else 0.15,
                l_old=0.5,
                l_beh=1.2,
                l_local_act=0.25,
                l_gate=0.01,
                ogd_mode="per_group",
                ogd_max_rank=16,
                use_ogd=True,
                use_halfspaces=True,
                use_trust_region=True,
                old_score_tolerance=float(self.cfg.utility.old_tolerance),
                anchor_loss_slack=0.03,
                max_update_norm=0.60,
                n_steps=int(self.cfg.ogd_update_steps),
                freeze_bn_stats=True,
            )
        self.learner = OnlineJEPAWindowLearner(self.model, l_cfg)

        # ZERO pre-built bank: starts strictly with Slot 0 (immutable nominal base)!
        self.slots: List[RegimeSlot] = [
            RegimeSlot(
                slot_id=0,
                name="nominal",
                kind="nominal",
                ring_ids=(0,),
                readout_idx=0,
                dynamics_slot=0,
                created_episode=0,
                anchored=False,
            )
        ]
        self.active_slot_idx: int = 0
        self.preferred_slot_idx: int = 0
        self.is_preallocated_arm: bool = False

        # Calibrated nominal source statistics (set strictly on Phase-A nominal data)
        self.nominal_mean_e0: float = 0.04
        self.nominal_std_e0: float = 0.03
        self.nominal_p95_e0: float = 0.12
        self.nominal_p99_e0: float = 0.18
        self.nominal_accel_var: Optional[float] = None
        self._nominal_delta_probe: Optional[np.ndarray] = None
        self._motion_threshold: Optional[Tuple[np.ndarray, float]] = None
        self._motion_votes: deque[bool] = deque(maxlen=3)
        self._gauge_misses = 0
        self.calibrated: bool = False
        self._auto_cal_surprises: List[float] = []
        self._auto_cal_accels: List[float] = []
        self._auto_cal_eps: int = 0

        # Per-episode causal execution & fast-timescale surprise state
        self._z_goal: Optional[torch.Tensor] = None
        self._nom_state: Optional[GrowOnlineState] = None
        self._nom_ring_readouts: Optional[List[torch.Tensor]] = None
        self._group_states: Dict[Tuple[Tuple[int, ...], int], GrowOnlineState] = {}
        self._group_readouts: Dict[Tuple[Tuple[int, ...], int], List[torch.Tensor]] = {}
        self._last_z_nom: Optional[torch.Tensor] = None
        self._cum_fast: Optional[torch.Tensor] = None
        self._cum_long: Optional[torch.Tensor] = None
        self._eff_fast: float = 0.0
        self._eff_long: float = 0.0
        self._recent_errs: deque[torch.Tensor] = deque(maxlen=max(2, int(self.cfg.recent_window)))
        self._contact_errs: deque[Tuple[int, torch.Tensor]] = deque(maxlen=max(4, int(self.cfg.recent_window) * 2))
        self._ep_live_transitions: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._ep_live_obs: List[np.ndarray] = []
        self._ep_nominal_dyn: List[torch.Tensor] = []
        self._ep_errors: List[torch.Tensor] = []
        self._consec_jump_steps: int = 0
        self._jump_start_idx: Optional[int] = None
        self._pre_jump_err_sum: float = 0.0
        self._pre_jump_err_cnt: int = 0
        self._ephemeral_gauge: Optional[_EphemeralMidGauge] = None
        self._mid_switches_ep: int = 0
        self._mid_switches_total: int = 0
        self._route_vote: Optional[int] = None
        self._route_streak = 0
        self._episode_active: bool = False

        # Slow-timescale sliding episode window & audit logs
        self._ep_window: deque[_EpisodeRecord] = deque(maxlen=max(2, int(self.cfg.window_size)))
        self._episode_counter: int = 0
        self._last_operation: str = "nominal"
        self._grew_this_episode: bool = False
        self._noise_rejected_this_episode: bool = False
        self._last_utility: float = 0.0
        self._last_decision_diag: Dict[str, Any] = {}
        self._last_ogd_max_abs_ip: float = 0.0
        self.decision_log: List[Dict[str, Any]] = []
        self.prediction_gate_counts: Dict[str, int] = {}
        self._pending_prediction: Optional[_PendingPrediction] = None
        self.adapt_ms_history: List[float] = []

    # ------------------------------------------------------------------
    # Source-Only Pre-Stream Nominal Calibration
    # ------------------------------------------------------------------

    @torch.no_grad()
    def calibrate_nominal(
        self,
        nominal_episodes: Sequence[Any],
        *,
        max_anchor_episodes: int = 4,
    ) -> Dict[str, float]:
        """Calibrate nominal JEPA surprise floor, accel variance, and nominal anchors on source data ONLY."""
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        nom_mask = [i == 0 for i in range(self.model.n_rings)]
        surprises: List[float] = []
        accels: List[float] = []
        # Cap nominal anchor size to 2 episodes for fast O(1) anchor verification
        max_anchor_episodes = min(int(max_anchor_episodes), 2)
        anchor_windows: List[OnlineWindowBatch] = []

        self._nominal_delta_probe = _fit_nominal_delta_probe(nominal_episodes)
        self._motion_threshold = None
        if self.cfg.persistent_routing and self._nominal_delta_probe is not None:
            self._motion_threshold = _source_motion_threshold(nominal_episodes)
        for ep in nominal_episodes:
            nav_o = _ep_field(ep, "nav_obs", "full_obs", "obs")
            nav_a = _ep_field(ep, "nav_actions", "full_actions", "actions")
            if nav_o is None or nav_a is None or len(nav_a) < 2:
                continue
            t_len = min(len(nav_a), len(nav_o) - 1)
            if t_len <= 0:
                continue

            o_arr = torch.as_tensor(nav_o, device=dev, dtype=dt)
            a_arr = torch.as_tensor(nav_a, device=dev, dtype=dt)
            pre_o = _ep_field(ep, "obs_seq", "hist_obs")
            pre_a = _ep_field(ep, "hist_actions")

            st = self._init_state_with_mask(nom_mask, dynamics_slot=0, batch_size=1)
            if pre_o is not None and len(pre_o) > 1:
                st, _ = self._step_prefix_state(st, pre_o, pre_a, ring_mask=nom_mask, dynamics_slot=0)

            # The first navigation frame follows the last staging action.
            pa0 = torch.zeros(1, self.model.cfg.action_dim, device=dev, dtype=dt)
            previous = _ep_field(ep, "prev_action")
            if previous is None and pre_o is not None and len(pre_o) > 1 and pre_a is not None and len(pre_a):
                previous = pre_a[min(len(pre_o) - 2, len(pre_a) - 1)]
            if previous is not None:
                pa0 = torch.as_tensor(previous, device=dev, dtype=dt).reshape(1, -1)
            _, z_cur, st, _ = self.model.step_online_rings(
                o_arr[0:1], pa0, st, active_ring_mask=nom_mask, dynamics_slot=0
            )
            for t in range(t_len):
                # Use the same full predictor as _score_all_slots_step, including h_dyn.
                pred = self.model.predict_next(z_cur, st.m_t, a_arr[t : t + 1], h_dyn=st.h_dyn)
                _, z_cur, st, _ = self.model.step_online_rings(
                    o_arr[t + 1 : t + 2], a_arr[t : t + 1], st, active_ring_mask=nom_mask, dynamics_slot=0
                )
                surprises.append(float((z_cur - pred).square().sum()))

            accels.extend(_compute_step_accels(nav_o[: t_len + 1]))

            if len(anchor_windows) < int(max_anchor_episodes):
                goal_o = _ep_field(ep, "goal_obs")
                if goal_o is not None:
                    trim = min(t_len, int(self.cfg.max_train_nav_steps))
                    anchor_windows.append(
                        OnlineWindowBatch.from_trajectory(
                            np.asarray(nav_o[:trim], dtype=np.float32),
                            np.asarray(nav_a[:trim], dtype=np.float32),
                            np.asarray(nav_o[1 : trim + 1], dtype=np.float32),
                            np.asarray(goal_o, dtype=np.float32),
                            pre_obs_seq=None if pre_o is None else np.asarray(pre_o, dtype=np.float32),
                            pre_act_seq=None if pre_a is None else np.asarray(pre_a, dtype=np.float32),
                            target_actions=np.asarray(nav_a[:trim], dtype=np.float32),
                            readout_idx=0,
                            dynamics_slot=0,
                            active_ring_mask=tuple(nom_mask),
                        )
                    )

        if surprises:
            arr = np.asarray(surprises, dtype=np.float64)
            self.nominal_mean_e0 = float(max(arr.mean(), 1e-5))
            self.nominal_std_e0 = float(arr.std(ddof=1)) if len(arr) > 1 else 0.01
            self.nominal_p95_e0 = float(max(np.percentile(arr, 95), 2.0 * self.nominal_mean_e0))
            self.nominal_p99_e0 = float(max(np.percentile(arr, 99), 2.5 * self.nominal_mean_e0))
            self.calibrated = True
        if accels:
            self.nominal_accel_var = float(max(np.median(accels), 1e-6))

        if anchor_windows:
            # Stack nominal anchor episodes into one vectorized batch (4x faster anchor eval & halfspaces!)
            stacked_anchor = OnlineWindowBatch.stack(anchor_windows)
            with torch.enable_grad():
                scope = "online_default" if not self.cfg.preserve_nominal_exact else "ring_readout_only"
                self.learner.consolidate_anchors(
                    [stacked_anchor],
                    name_prefix="nominal",
                    scope=scope,
                    ring_ids=[0],
                    readout_idx=0,
                    dynamics_slot=0,
                    record_ogd=True,
                )
            self.slots[0].anchored = True

        return {
            "n_transitions": float(len(surprises)),
            "nominal_mean_e0": self.nominal_mean_e0,
            "nominal_std_e0": self.nominal_std_e0,
            "nominal_p95_e0": self.nominal_p95_e0,
            "nominal_p99_e0": self.nominal_p99_e0,
            "nominal_accel_var": float(self.nominal_accel_var or 0.0),
            "n_nominal_anchors": float(len(anchor_windows)),
        }

    # ------------------------------------------------------------------
    # Causal Ring State Helpers (Bit-Exact Nominal Path!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _init_state_with_mask(
        self,
        ring_mask: Sequence[bool],
        *,
        dynamics_slot: int = 0,
        readout_idx: int = 0,
        batch_size: int = 1,
    ) -> GrowOnlineState:
        dev, dt = _model_dev_dt(self.model)
        h_rings = [r.init_state(batch_size, device=dev, dtype=dt) for r in self.model.rings]
        h_dyn = self.model.surprise_ring.init_state(batch_size, device=dev, dtype=dt)
        z_zero = torch.zeros(batch_size, self.model.cfg.latent_dim, device=dev, dtype=dt)
        m_0, alpha_0, _ = self.model.aggregate_memory(h_rings, z_zero, z_zero, active_ring_mask=ring_mask)
        return GrowOnlineState(
            h_rings=h_rings,
            h_dyn=h_dyn,
            m_t=m_0,
            alpha_rings=alpha_0,
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.model.cfg.action_dim, device=dev, dtype=dt),
            step=0,
            active_readout_idx=int(readout_idx),
            active_dynamics_slot=int(dynamics_slot),
        )

    @torch.no_grad()
    def _step_prefix_state(
        self,
        state: GrowOnlineState,
        pre_obs_seq: np.ndarray | torch.Tensor,
        pre_act_seq: Optional[np.ndarray | torch.Tensor],
        *,
        ring_mask: Sequence[bool],
        dynamics_slot: int,
    ) -> Tuple[GrowOnlineState, float]:
        dev, dt = _model_dev_dt(self.model)
        pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
        n_frames = int(pre_o.shape[0])
        if n_frames <= 1:
            return state, 0.0
        n_pre = n_frames - 1
        zeros_a = torch.zeros(1, self.model.cfg.action_dim, device=dev, dtype=dt)
        pre_a = (
            torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
            if pre_act_seq is not None and len(pre_act_seq) > 0
            else None
        )
        cur = state
        surp_sum = 0.0
        surp_cnt = 0
        for t_p in range(n_pre):
            # Strictly causal previous action (zero at t_p == 0, pre_a[t_p - 1] for t_p >= 1)
            if pre_a is None or t_p == 0:
                pa_step = zeros_a
            else:
                idx_p = min(t_p - 1, int(pre_a.shape[0]) - 1)
                pa_step = pre_a[idx_p : idx_p + 1]
            _, _, cur, diag = self.model.step_online_rings(
                pre_o[t_p : t_p + 1], pa_step, cur, active_ring_mask=ring_mask, dynamics_slot=int(dynamics_slot)
            )
            if t_p >= 1:
                surp_sum += float(diag["jepa_surprise_sq"][0].item())
                surp_cnt += 1
        return cur, (surp_sum / max(surp_cnt, 1)) if surp_cnt > 0 else 0.0

    def reset_episode_prior(self, slot_idx: int = 0) -> None:
        """Reset episode-prior slot index cleanly (e.g. before standalone mid-episode switch eval)."""
        idx = int(max(0, min(slot_idx, len(self.slots) - 1)))
        self.preferred_slot_idx = idx
        self.active_slot_idx = idx
        self._sync_model_active_ring_mask()

    def _sync_model_active_ring_mask(self) -> None:
        slot = self.slots[int(self.active_slot_idx)]
        mask = slot.active_ring_mask(self.model.n_rings)
        for i, flag in enumerate(mask):
            self.model.set_ring_active(i, flag)

    # ------------------------------------------------------------------
    # ContinualStreamAgent Protocol: Fast Timescale (reset_episode / act / observe_transition)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def reset_episode(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> None:
        """Reset per-episode causal ring states and fast-timescale surprise accumulators."""
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        g_t = torch.as_tensor(goal_obs, device=dev, dtype=dt).view(1, -1)
        _, self._z_goal = self.model.encode(g_t, update_bn=False)

        n_rings = self.model.n_rings
        nom_mask = [i == 0 for i in range(n_rings)]
        nom_st = self._init_state_with_mask(nom_mask, dynamics_slot=0, readout_idx=0, batch_size=1)
        pre_err_nom = 0.0
        has_pre = pre_obs_seq is not None and len(pre_obs_seq) > 1
        if has_pre:
            nom_st, pre_err_nom = self._step_prefix_state(
                nom_st, pre_obs_seq, pre_act_seq, ring_mask=nom_mask, dynamics_slot=0
            )
        self._nom_state = nom_st
        self._nom_ring_readouts = None

        # Maintain causally warmed state for every unique non-nominal (ring_ids, dynamics_slot) group
        self._group_states = {}
        self._group_readouts = {}
        group_pre_errs: Dict[Tuple[Tuple[int, ...], int], float] = {((0,), 0): pre_err_nom}
        for slot in self.slots[1:]:
            key = (slot.ring_ids, int(slot.dynamics_slot))
            if key == ((0,), 0) or key in self._group_states:
                continue
            r_mask = slot.active_ring_mask(n_rings)
            st_g = self._init_state_with_mask(r_mask, dynamics_slot=slot.dynamics_slot, batch_size=1)
            pre_err_g = 0.0
            if has_pre:
                st_g, pre_err_g = self._step_prefix_state(
                    st_g, pre_obs_seq, pre_act_seq, ring_mask=r_mask, dynamics_slot=slot.dynamics_slot
                )
            self._group_states[key] = st_g
            group_pre_errs[key] = pre_err_g

        m_slots = len(self.slots)
        init_slot = int(min(self.preferred_slot_idx, m_slots - 1))
        # If reset_episode is invoked back-to-back without observe_episode_end (rollout-only evaluation
        # such as mid-episode switch testing), reset conservatively to nominal Slot 0!
        if self._episode_active:
            init_slot = 0
        elif init_slot > 0 and self.slots[init_slot].dynamics_slot > 0:
            # Causal prefix dynamics check: if prior slot uses a shifted dynamics gauge (dynamics_slot > 0)
            # yet the current episode's causal prefix is nominal, fall back safely to Slot 0!
            pref = self.slots[init_slot]
            pref_key = (pref.ring_ids, int(pref.dynamics_slot))
            pre_err_pref = group_pre_errs.get(pref_key, pre_err_nom)
            nom_ok = (not self.calibrated) or (pre_err_nom <= max(1.45 * self.nominal_p95_e0, 2.2 * self.nominal_mean_e0))
            if not has_pre or (nom_ok and pre_err_pref >= 0.90 * max(pre_err_nom, 1e-8)):
                init_slot = 0
        self._episode_active = True
        self.active_slot_idx = init_slot
        self._sync_model_active_ring_mask()

        self._last_z_nom = None
        self._cum_fast = torch.zeros(m_slots, dtype=torch.float64)
        self._cum_long = torch.zeros(m_slots, dtype=torch.float64)
        self._eff_fast = 0.0
        self._eff_long = 0.0
        self._recent_errs.clear()
        self._motion_votes.clear()
        self._gauge_misses = 0
        self._contact_errs.clear()
        self._ep_live_transitions = []
        self._ep_live_obs = []
        self._ep_nominal_dyn.clear()
        self._ep_errors.clear()
        self._consec_jump_steps = 0
        self._jump_start_idx = None
        self._pre_jump_err_sum = 0.0
        self._pre_jump_err_cnt = 0
        self._ephemeral_gauge = None
        self._mid_switches_ep = 0
        self._route_vote = None
        self._route_streak = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        """Compute live closed-loop action with bit-exact ``max_action_diff == 0.0`` when routed to Slot 0!"""
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        o_t = torch.as_tensor(obs, device=dev, dtype=dt).view(1, -1)
        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt).view(1, -1)
        n_rings = self.model.n_rings
        nom_mask = [i == 0 for i in range(n_rings)]

        if self._nom_state is None:
            self._nom_state = self._init_state_with_mask(nom_mask, dynamics_slot=0, batch_size=1)
        assert self._z_goal is not None

        # 1) Always step dedicated nominal state verbatim (guarantees exact 0.0 diff whenever active_slot_idx == 0!)
        _, z_nom, next_nom, diag_nom = self.model.step_online_rings(
            o_t, pa_t, self._nom_state, active_ring_mask=nom_mask, dynamics_slot=0
        )
        self._nom_state = next_nom
        self._nom_ring_readouts = diag_nom["ring_readouts"]
        self._last_z_nom = z_nom

        # 2) Advance any distinct non-nominal (ring_ids, dynamics_slot) live states causally
        for key in list(self._group_states.keys()):
            r_ids, d_slot = key
            r_mask = [i in r_ids for i in range(n_rings)]
            _, _, st_next, d_g = self.model.step_online_rings(
                o_t, pa_t, self._group_states[key], active_ring_mask=r_mask, dynamics_slot=d_slot
            )
            self._group_states[key] = st_next
            self._group_readouts[key] = d_g["ring_readouts"]

        # 3) BIT-EXACT NOMINAL EQUIVALENCE SHORT-CIRCUIT (active_slot_idx == 0 and no mid-episode emergency)
        if self.active_slot_idx == 0 and self._ephemeral_gauge is None:
            if self.cfg.control_mode == "guarded":
                act_t = self.model.act_guarded(
                    z_nom, next_nom.m_t, next_nom.h_dyn, self._z_goal, pa_t,
                    readout_idx=0, dynamics_slot=0, seed=self.cfg.seed + int(step_idx),
                )
            else:
                act_t = self.model.act_direct(
                    z_nom, next_nom.m_t, next_nom.h_dyn, self._z_goal, pa_t,
                    readout_idx=0, dynamics_slot=0,
                )
            return act_t[0].detach().cpu().numpy().astype(np.float32)

        # 4) Ephemeral mid-episode emergency gauge (only active after verified unseen mid-episode jump!)
        if self._ephemeral_gauge is not None:
            a_base = self.model.act_direct(
                z_nom, next_nom.m_t, next_nom.h_dyn, self._z_goal, pa_t, readout_idx=0, dynamics_slot=0
            )
            eg = self._ephemeral_gauge
            act_t = (a_base @ eg.w_ctrl.T + eg.b_ctrl.unsqueeze(0)).clamp(-1.0, 1.0)
            return act_t[0].detach().cpu().numpy().astype(np.float32)

        # 5) Active learned non-nominal slot
        slot = self.slots[int(self.active_slot_idx)]
        key = (slot.ring_ids, int(slot.dynamics_slot))
        if key == ((0,), 0) or key not in self._group_states:
            st_s = self._nom_state
            ro_s = self._nom_ring_readouts
        else:
            st_s = self._group_states[key]
            ro_s = self._group_readouts[key]

        if self.cfg.control_mode == "guarded":
            act_t = self.model.act_guarded(
                z_nom, st_s.m_t, st_s.h_dyn, self._z_goal, pa_t,
                ring_readouts=ro_s,
                readout_idx=slot.readout_idx,
                dynamics_slot=slot.dynamics_slot,
                seed=self.cfg.seed + int(step_idx),
            )
        else:
            act_t = self.model.act_direct(
                z_nom, st_s.m_t, st_s.h_dyn, self._z_goal, pa_t,
                ring_readouts=ro_s,
                readout_idx=slot.readout_idx,
                dynamics_slot=slot.dynamics_slot,
            )
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _score_all_slots_step(
        self,
        z_cur: torch.Tensor,
        a_t: torch.Tensor,
        z_next: torch.Tensor,
    ) -> torch.Tensor:
        """Compute instantaneous JEPA surprise ``e_t^(s) = ||z_next - P_hat_s||_2^2`` across all slots."""
        errs: List[float] = []
        assert self._nom_state is not None
        for slot in self.slots:
            key = (slot.ring_ids, int(slot.dynamics_slot))
            st_s = self._nom_state if (key == ((0,), 0) or key not in self._group_states) else self._group_states[key]
            z_hat = self.model.predict_next(
                z_cur, st_s.m_t, a_t, h_dyn=st_s.h_dyn, dynamics_slot=int(slot.dynamics_slot)
            )
            errs.append(float((z_next - z_hat).pow(2).sum().item()))
        return torch.tensor(errs, dtype=torch.float64)

    def _confirmed_route(self, proposal: int, instant: torch.Tensor) -> int:
        """Require fresh wins and matching short/long evidence before changing an executed slot."""
        current = self.active_slot_idx
        if not self.cfg.persistent_routing:
            return proposal
        supported = (proposal != current and self._cum_fast is not None and self._cum_long is not None
                     and instant[proposal] < instant[current] and self._cum_fast[proposal] < self._cum_fast[current]
                     and self._cum_long[proposal] < self._cum_long[current])
        if not supported:
            self._route_vote, self._route_streak = None, 0
            return current
        self._route_streak = self._route_streak + 1 if self._route_vote == proposal else 1
        self._route_vote = proposal
        if self._route_streak < 2:
            return current
        self._route_vote, self._route_streak = None, 0
        return proposal

    @torch.no_grad()
    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Per-step causal online surprise monitor & mid-episode sudden physics switch handler."""
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        o_t = torch.as_tensor(obs, device=dev, dtype=dt).view(1, -1)
        a_t = torch.as_tensor(action, device=dev, dtype=dt).view(1, -1)
        on_t = torch.as_tensor(next_obs, device=dev, dtype=dt).view(1, -1)

        z_cur = self._last_z_nom
        if z_cur is None:
            _, z_cur = self.model.encode(o_t, update_bn=False)
        _, z_next = self.model.encode(on_t, update_bn=False)

        if self._nom_state is None:
            nom_mask = [i == 0 for i in range(self.model.n_rings)]
            self._nom_state = self._init_state_with_mask(nom_mask, dynamics_slot=0, batch_size=1)

        inst_err = self._score_all_slots_step(z_cur, a_t, z_next)
        if self._cum_fast is None or len(self._cum_fast) != len(self.slots):
            self._cum_fast = torch.zeros(len(self.slots), dtype=torch.float64)
            self._cum_long = torch.zeros(len(self.slots), dtype=torch.float64)
        assert self._cum_long is not None

        step_idx = int((info or {}).get("step", len(self._ep_live_transitions)))
        g_f = float(self.cfg.discount_gamma)
        g_l = float(self.cfg.long_gamma)
        self._cum_fast = g_f * self._cum_fast + inst_err
        self._eff_fast = g_f * self._eff_fast + 1.0
        self._cum_long = g_l * self._cum_long + inst_err
        self._eff_long = g_l * self._eff_long + 1.0
        self._recent_errs.append(inst_err)
        self._ep_live_transitions.append((z_cur.detach(), self._nom_state.m_t.detach(), a_t.detach(), z_next.detach()))
        self._ep_errors.append(inst_err)
        self._ep_nominal_dyn.append(self._nom_state.h_dyn.detach())
        self._ep_live_obs.append(np.asarray(obs, dtype=np.float32))

        if bool((info or {}).get("pusher_cube_contact", False)):
            self._contact_errs.append((step_idx, inst_err))
        # Prune stale pre-switch contact samples so sudden mid-episode switches are NEVER diluted!
        max_age = int(self.cfg.contact_window_max_age)
        while self._contact_errs and (step_idx - self._contact_errs[0][0]) > max_age:
            self._contact_errs.popleft()

        switched = False
        regime_shift_detected = False
        motion_alarm = False
        if self._motion_threshold is not None and self._nominal_delta_probe is not None:
            scale, limit = self._motion_threshold
            delta = np.r_[obs, action, 1.] @ self._nominal_delta_probe
            residual = np.asarray(next_obs) - np.asarray(obs) - delta
            score = np.square(residual / scale).mean()
            self._motion_votes.append(bool(score > limit))
            motion_alarm = len(self._motion_votes) == 3 and sum(self._motion_votes) >= 2
            if self._ephemeral_gauge is not None:
                eg = self._ephemeral_gauge
                corrected = (a_t @ eg.m_fwd.T + eg.d_fwd).clamp(-1.5, 1.5)
                estimate = self.model.predict_next(
                    z_cur, self._nom_state.m_t, corrected, h_dyn=self._nom_state.h_dyn)
                helps = bool((estimate - z_next).square().sum() < inst_err[0])
                self._gauge_misses = 0 if helps and motion_alarm else self._gauge_misses + 1
                if self._gauge_misses >= 2:
                    self._ephemeral_gauge = None
                    self._gauge_misses = 0

        if self.cfg.allow_mid_episode_switch and step_idx >= int(self.cfg.min_switch_step):
            recent_mean = torch.stack(list(self._recent_errs), dim=0).mean(dim=0)
            if len(self._contact_errs) >= 2 and (step_idx - self._contact_errs[-1][0]) <= 2:
                contact_mean = torch.stack([e for _, e in self._contact_errs], dim=0).mean(dim=0)
                # Keep relative comparison consistent across slots on the active window
                score_vec = contact_mean if float(contact_mean[0].item()) > float(recent_mean[0].item()) else recent_mean
            else:
                score_vec = recent_mean

            cur_idx = int(self.active_slot_idx)
            r0 = float(score_vec[0].item())
            r_cur = float(score_vec[cur_idx].item())

            # 1) Switch among dynamically registered existing slots (wake_existing mid-episode!)
            if len(self.slots) > 1:
                best_non0 = 1 + int(torch.argmin(score_vec[1:]).item())
                r_best = float(score_vec[best_non0].item())
                rel_gain = (r0 - r_best) / max(r0, 1e-6)
                anom = (not self.calibrated) or (
                    r0 > float(self.cfg.nominal_anom_mult) * self.nominal_mean_e0
                    and r0 > float(self.cfg.nominal_p95_mult) * self.nominal_p95_e0
                )
                new_idx = cur_idx
                if cur_idx == 0:
                    # A contact spike can dominate the recent window. Require
                    # the discounted predictor to favor the same alternative.
                    supported = (not self.cfg.protect_nominal_routing or
                                 self._cum_fast[best_non0] < self._cum_fast[0])
                    if anom and supported and rel_gain >= float(self.cfg.tau_switch):
                        new_idx = best_non0
                else:
                    if r0 < r_cur * (1.0 - float(self.cfg.tau_hysteresis)) and (
                        not self.calibrated or r0 <= float(self.cfg.nominal_anom_mult) * self.nominal_mean_e0
                    ):
                        new_idx = 0
                    elif best_non0 != cur_idx and r_best < r_cur * (1.0 - float(self.cfg.tau_hysteresis)):
                        new_idx = best_non0

                new_idx = self._confirmed_route(new_idx, inst_err)
                if new_idx != cur_idx:
                    self.active_slot_idx = new_idx
                    if self.cfg.persistent_routing and new_idx == 0:
                        # Do not resurrect a rejected prior solely because the episode later fails.
                        self.preferred_slot_idx = 0
                    self._ephemeral_gauge = None
                    self._sync_model_active_ring_mask()
                    switched = True
                    regime_shift_detected = True
                    self._mid_switches_ep += 1
                    self._mid_switches_total += 1
                    self._consec_jump_steps = 0

            # 2) Online change-point / CUSUM detector for UNSEEN sudden mid-episode physics switches!
            if not switched and self._ephemeral_gauge is None:
                e_active_inst = float(inst_err[self.active_slot_idx].item())
                pre_base = (
                    (self._pre_jump_err_sum / max(self._pre_jump_err_cnt, 1))
                    if self._pre_jump_err_cnt >= 3
                    else self.nominal_mean_e0
                )
                ref_floor = max(pre_base, self.nominal_mean_e0)
                jump_thresh = max(
                    float(self.cfg.mid_switch_cusum_mult) * self.nominal_p95_e0,
                    float(self.cfg.mid_switch_p99_mult) * self.nominal_p99_e0,
                    float(self.cfg.mid_switch_jump_ratio) * ref_floor,
                )
                # Guard against pure white-noise observation jitter triggering mid-episode switch
                live_jitter_ok = True
                if len(self._ep_live_obs) >= 4 and self.nominal_accel_var is not None:
                    tail_acc = _compute_step_accels(np.stack(self._ep_live_obs[-5:], axis=0))
                    if tail_acc:
                        denom_a = max(float(self.nominal_accel_var), 1e-3)
                        if float(np.median(tail_acc)) / denom_a > float(self.cfg.noise_severe_jitter_ratio):
                            live_jitter_ok = False

                if e_active_inst > jump_thresh and live_jitter_ok:
                    if self._consec_jump_steps == 0:
                        self._jump_start_idx = len(self._ep_live_transitions) - 1
                    self._consec_jump_steps += 1
                    required = max(int(self.cfg.mid_switch_consec_steps), 3 if self.cfg.persistent_routing else 1)
                    if self.cfg.persistent_routing:
                        regime_shift_detected = self._consec_jump_steps >= required
                    elif self._consec_jump_steps >= required:
                        regime_shift_detected = True
                        switched = True
                        self._mid_switches_ep += 1
                        self._mid_switches_total += 1
                        if self.cfg.enable_ephemeral_mid_gauge and self._jump_start_idx is not None:
                            post_trans = self._ep_live_transitions[self._jump_start_idx :]
                            if len(post_trans) >= 3:
                                eg = _fit_ephemeral_mid_gauge(
                                    self.model, post_trans, h_dyn=torch.cat(self._ep_nominal_dyn[self._jump_start_idx:])
                                )
                                if eg is not None:
                                    self._ephemeral_gauge = eg
                else:
                    self._consec_jump_steps = 0
                    self._jump_start_idx = None
                    self._pre_jump_err_sum += e_active_inst
                    self._pre_jump_err_cnt += 1
                # Corroboration can raise an alert without overriding the policy.
                # Require lower latent AND physical error on the fresh step.
                if (self.cfg.persistent_routing and (motion_alarm or regime_shift_detected) and live_jitter_ok
                        and self.active_slot_idx == 0 and len(self._ep_live_transitions) >= 4
                        and float(recent_mean[0]) > self.nominal_mean_e0):
                    regime_shift_detected = True
                    if (self.cfg.enable_ephemeral_mid_gauge and motion_alarm
                            and self._consec_jump_steps >= max(3, int(self.cfg.mid_switch_consec_steps))):
                        eg = _fit_ephemeral_mid_gauge(
                            self.model, self._ep_live_transitions[-4:-1],
                            h_dyn=torch.cat(self._ep_nominal_dyn[-4:-1]))
                        if eg is not None:
                            corrected = (a_t @ eg.m_fwd.T + eg.d_fwd).clamp(-1.5, 1.5)
                            pred = self.model.predict_next(
                                z_cur, self._nom_state.m_t, corrected, h_dyn=self._nom_state.h_dyn)
                            diff = (corrected - a_t)[0].detach().cpu().numpy()
                            change = diff @ self._nominal_delta_probe[-len(diff)-1:-1]
                            physical = np.square((residual - change) / scale).mean()
                            if physical < score and (pred - z_next).square().sum() < 0.7 * e_active_inst:
                                self._ephemeral_gauge = eg
                                self._gauge_misses = 0
                                self._mid_switches_ep += 1
                                self._mid_switches_total += 1
                                switched = True
            elif (not self.cfg.persistent_routing and self._ephemeral_gauge is None
                  and self._jump_start_idx is not None and self.cfg.enable_ephemeral_mid_gauge):
                # Try fitting emergency gauge once 3 post-jump transitions have arrived
                post_trans = self._ep_live_transitions[self._jump_start_idx :]
                if len(post_trans) >= 3:
                    eg = _fit_ephemeral_mid_gauge(
                        self.model, post_trans, h_dyn=torch.cat(self._ep_nominal_dyn[self._jump_start_idx:])
                    )
                    if eg is not None:
                        self._ephemeral_gauge = eg

        return {
            "active_slot_idx": int(self.active_slot_idx),
            "switched": bool(switched),
            "regime_shift_detected": bool(regime_shift_detected),
            "motion_alarm": bool(motion_alarm),
            "ephemeral_gauge_active": bool(self._ephemeral_gauge is not None),
            "inst_surprise_nominal": float(inst_err[0].item()),
            "inst_surprise_active": float(inst_err[self.active_slot_idx].item()),
        }

    # ------------------------------------------------------------------
    # Window Builders & Candidate Scoring Helpers (Slow Timescale)
    # ------------------------------------------------------------------

    def _query_feedback_cached(self, rec: _EpisodeRecord) -> Optional[Dict[str, Any]]:
        if not self.cfg.allow_behavior_feedback:
            return None
        if rec.feedback_payload is None:
            rec.feedback_payload = rec.feedback_oracle()
        return rec.feedback_payload

    def _build_episode_window(
        self,
        rec: _EpisodeRecord,
        *,
        include_targets: bool,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Optional[OnlineWindowBatch]:
        t_nav = min(len(rec.obs_traj), len(rec.act_traj), len(rec.next_obs_traj))
        if t_nav <= 0:
            return None
        trim = min(t_nav, int(self.cfg.max_train_nav_steps))
        tgt_arr: Optional[np.ndarray] = None
        act_mask: Optional[np.ndarray] = None
        if include_targets:
            fb = self._query_feedback_cached(rec)
            if fb is None or "expert_actions" not in fb or len(fb["expert_actions"]) == 0:
                return None
            trim = min(trim, len(fb["expert_actions"]))
            tgt_arr = np.asarray(fb["expert_actions"][:trim], dtype=np.float32)
            if fb.get("action_mask") is not None:
                act_mask = np.asarray(fb["action_mask"][:trim], dtype=np.float32)

        return OnlineWindowBatch.from_trajectory(
            rec.obs_traj[:trim],
            rec.act_traj[:trim],
            rec.next_obs_traj[:trim],
            rec.goal_obs,
            pre_obs_seq=rec.pre_obs_seq,
            pre_act_seq=rec.pre_act_seq,
            target_actions=tgt_arr,
            action_mask=act_mask,
            readout_idx=int(readout_idx),
            dynamics_slot=int(dynamics_slot),
            active_ring_mask=active_ring_mask,
        )

    @torch.no_grad()
    def _evaluate_slot_on_windows(
        self,
        windows: Sequence[OnlineWindowBatch],
        *,
        ring_ids: Sequence[int],
        readout_idx: int,
        dynamics_slot: int,
    ) -> Dict[str, float]:
        """Compute bounded behavioral + prediction score ``R_new in (0, 1]`` on held-out windows."""
        was_train = self.model.training
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        r_mask = [i in ring_ids for i in range(self.model.n_rings)]
        act_mses: List[float] = []
        pred_mses: List[float] = []
        try:
            for raw_w in windows:
                if raw_w.n_transitions <= 0:
                    continue
                w = raw_w.to(dev, dt, obs_mode=self.model.cfg.obs_mode)
                t_act = w.n_transitions
                bsz = w.batch_size
                act_pad = torch.cat(
                    [w.act_seq[:, :t_act], w.act_seq.new_zeros(bsz, 1, self.model.cfg.action_dim)], dim=1
                )
                pa_seq = torch.cat(
                    [act_pad.new_zeros(bsz, 1, self.model.cfg.action_dim), act_pad[:, :-1]], dim=1
                )
                roll = self.model.forward_sequence(
                    w.obs_seq,
                    act_pad,
                    proprio_seq=w.proprio_seq,
                    active_ring_mask=r_mask,
                    dynamics_slot=int(dynamics_slot),
                )
                _, z_goal = self.model.encode(w.goal_obs, w.goal_proprio, update_bn=False)
                z_cur = roll["z_seq"][:, :-1].reshape(bsz * t_act, -1)
                m_cur = roll["m_seq"][:, :-1].reshape(bsz * t_act, -1)
                hd_cur = roll["h_dyn_seq"][:, :-1].reshape(bsz * t_act, -1)
                a_cur = act_pad[:, :-1].reshape(bsz * t_act, -1)
                pa_cur = pa_seq[:, :-1].reshape(bsz * t_act, -1)
                zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
                ro_cur = [rs[:, :-1].reshape(bsz * t_act, -1) for rs in roll["ring_readouts_seq"]]

                z_pred = self.model.predict_next(
                    z_cur, m_cur, a_cur, h_dyn=hd_cur, dynamics_slot=int(dynamics_slot)
                ).view(bsz, t_act, -1)
                vm = w.valid_mask if w.valid_mask is not None else z_cur.new_ones(bsz, t_act)
                if w.control_mask is not None:
                    vm = vm * w.control_mask
                p_err = (z_pred - roll["z_seq"][:, 1:]).pow(2).mean(dim=-1)
                p_mse = float(((p_err * vm).sum() / vm.sum().clamp_min(1.0)).item())
                pred_mses.append(p_mse)

                if w.target_act_seq is not None:
                    a_pred = self.model.act_direct(
                        z_cur, m_cur, hd_cur, zg_rep, pa_cur,
                        ring_readouts=ro_cur,
                        readout_idx=int(readout_idx),
                        dynamics_slot=int(dynamics_slot),
                    ).view(bsz, t_act, -1)
                    cm = vm
                    a_err = (a_pred - w.target_act_seq[:, :t_act]).pow(2).mean(dim=-1)
                    a_mse = float(((a_err * cm).sum() / cm.sum().clamp_min(1.0)).item())
                    act_mses.append(a_mse)
        finally:
            self.model.train(was_train)

        mean_pred_mse = float(np.mean(pred_mses)) if pred_mses else 0.0
        mean_act_mse = float(np.mean(act_mses)) if act_mses else 0.0
        e0_scale = max(self.nominal_mean_e0 / max(float(self.model.cfg.latent_dim), 1.0), 0.02)
        if act_mses:
            r_score = 0.85 * math.exp(-mean_act_mse) + 0.15 * math.exp(-mean_pred_mse / max(e0_scale * 4.0, 0.05))
        else:
            r_score = math.exp(-mean_pred_mse / max(e0_scale * 4.0, 0.05))
        return {
            "r_score": float(r_score),
            "act_mse": float(mean_act_mse),
            "pred_mse": float(mean_pred_mse),
        }

    @torch.no_grad()
    def _evaluate_slot_from_cache(
        self,
        frozen_cache: Dict[str, Any],
        batch_indices: Sequence[int],
        *,
        readout_idx: int,
        dynamics_slot: int,
    ) -> Dict[str, float]:
        """Exact O(1) evaluation of any readout_idx on precomputed frozen rollout (~0.5 ms on CPU!)."""
        was_train = self.model.training
        self.model.eval()
        try:
            w = frozen_cache["w"]
            b_idx = list(batch_indices)
            t_act = w.n_transitions
            bsz = len(b_idx)
            if t_act <= 0 or bsz == 0:
                return {"r_score": 1.0, "act_mse": 0.0, "pred_mse": 0.0}
            z_seq = frozen_cache["z_seq"][b_idx]
            z_cur = z_seq[:, :-1].reshape(bsz * t_act, -1)
            m_cur = frozen_cache["m_seq"][b_idx, :-1].reshape(bsz * t_act, -1)
            hd_cur = frozen_cache["h_dyn_seq"][b_idx, :-1].reshape(bsz * t_act, -1)
            a_cur = frozen_cache["act_pad"][b_idx, :-1].reshape(bsz * t_act, -1)
            pa_cur = frozen_cache["pa_seq"][b_idx, :-1].reshape(bsz * t_act, -1)
            zg_rep = frozen_cache["z_goal"][b_idx].unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            ro_cur = [rs[b_idx, :-1].reshape(bsz * t_act, -1) for rs in frozen_cache["ro_seqs"]]

            z_pred = self.model.predict_next(
                z_cur, m_cur, a_cur, h_dyn=hd_cur, dynamics_slot=int(dynamics_slot)
            ).view(bsz, t_act, -1)
            vm = w.valid_mask[b_idx] if w.valid_mask is not None else z_cur.new_ones(bsz, t_act)
            if w.control_mask is not None:
                vm = vm * w.control_mask[b_idx]
            p_err = (z_pred - z_seq[:, 1:]).pow(2).mean(dim=-1)
            mean_pred_mse = float(((p_err * vm).sum() / vm.sum().clamp_min(1.0)).item())

            mean_act_mse = 0.0
            has_act = w.target_act_seq is not None
            if has_act and w.target_act_seq is not None:
                a_pred = self.model.act_direct(
                    z_cur, m_cur, hd_cur, zg_rep, pa_cur,
                    ring_readouts=ro_cur,
                    readout_idx=int(readout_idx),
                    dynamics_slot=int(dynamics_slot),
                ).view(bsz, t_act, -1)
                cm = vm
                a_err = (a_pred - w.target_act_seq[b_idx, :t_act]).pow(2).mean(dim=-1)
                mean_act_mse = float(((a_err * cm).sum() / cm.sum().clamp_min(1.0)).item())
        finally:
            self.model.train(was_train)

        e0_scale = max(self.nominal_mean_e0 / max(float(self.model.cfg.latent_dim), 1.0), 0.02)
        if has_act:
            r_score = 0.85 * math.exp(-mean_act_mse) + 0.15 * math.exp(-mean_pred_mse / max(e0_scale * 4.0, 0.05))
        else:
            r_score = math.exp(-mean_pred_mse / max(e0_scale * 4.0, 0.05))
        return {"r_score": float(r_score), "act_mse": float(mean_act_mse), "pred_mse": float(mean_pred_mse)}

    def _slot_trainable_custom_params(
        self,
        *,
        ring_ids: Sequence[int],
        readout_idx: int,
        dynamics_slot: int,
    ) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
        """Build canonical disjoint OGD parameter groups for a slot while respecting immutable nominal base."""
        groups: Dict[str, List[Tuple[str, nn.Parameter]]] = {}
        for r_i in ring_ids:
            idx = int(r_i)
            if idx == 0 and (self.cfg.preserve_nominal_exact or not self.cfg.allow_base_ogd):
                continue
            groups[f"ring_proj_{idx}"] = self.model.named_ring_projection_parameters(idx)
            if idx > 0:
                groups[f"ring_gate_{idx}"] = [
                    (f"ring_gates.{idx}.{n}", p) for n, p in self.model.ring_gates[idx].named_parameters()
                ]
            groups[f"ring_{idx}"] = self.model.named_ring_parameters(idx, include_projection=False, include_gate=False)
        if int(readout_idx) > 0:
            groups[f"readout_{int(readout_idx)}"] = self.model.named_readout_parameters(int(readout_idx))
        elif (not self.cfg.preserve_nominal_exact) and self.cfg.allow_base_ogd:
            groups["action"] = self.model.named_action_head_parameters()
        if int(dynamics_slot) > 0:
            groups[f"dynamics_slot_{int(dynamics_slot)}"] = self.model.named_dynamics_slot_parameters(int(dynamics_slot))
        return {k: v for k, v in groups.items() if v}

    def _auto_consolidate_slot_if_stable(self, rec: _EpisodeRecord) -> None:
        """Auto-anchor a newly learned non-nominal slot once it proves stable across consecutive successes."""
        idx = int(self.active_slot_idx)
        if idx <= 0 or idx >= len(self.slots):
            return
        slot = self.slots[idx]
        if rec.success:
            slot.stable_success_streak += 1
        else:
            slot.stable_success_streak = 0
        if slot.anchored or slot.stable_success_streak < int(self.cfg.consolidate_after_successes):
            return
        if len(self.learner.anchors) >= int(self.cfg.max_total_anchors):
            slot.anchored = True
            return
        w_anc = self._build_episode_window(
            rec,
            include_targets=False,
            readout_idx=slot.readout_idx,
            dynamics_slot=slot.dynamics_slot,
            active_ring_mask=slot.active_ring_mask(self.model.n_rings),
        )
        if w_anc is None:
            return
        custom = self._slot_trainable_custom_params(
            ring_ids=slot.ring_ids, readout_idx=slot.readout_idx, dynamics_slot=slot.dynamics_slot
        )
        if custom:
            self.learner.consolidate_anchors(
                [w_anc],
                name_prefix=slot.name,
                record_ogd=True,
                custom_named_params=custom,
            )
            slot.anchored = True

    def _window_first_target_action(self, w: OnlineWindowBatch) -> Optional[np.ndarray]:
        if w.target_act_seq is None or w.n_transitions <= 0:
            return None
        cm = w.control_mask
        if cm is not None:
            idx = (cm[0] > 0.5).nonzero(as_tuple=False).squeeze(-1)
            t0 = int(idx[0].item()) if idx.numel() > 0 else 0
        else:
            t0 = 0
        return w.target_act_seq[0, t0].detach().cpu().numpy().astype(np.float64)

    def _has_diverse_targets(self, windows: Sequence[OnlineWindowBatch]) -> bool:
        acts = [a for w in windows if (a := self._window_first_target_action(w)) is not None]
        if len(acts) < 2:
            return False
        for i in range(len(acts)):
            ni = float(np.linalg.norm(acts[i]))
            for j in range(i + 1, len(acts)):
                nj = float(np.linalg.norm(acts[j]))
                if float(np.dot(acts[i], acts[j]) / max(ni * nj, 1e-6)) < 0.35:
                    return True
        return False

    def _split_train_val_indices(
        self,
        windows: Sequence[OnlineWindowBatch],
    ) -> Tuple[List[int], List[int]]:
        """Stratified episode indices keeping opposite action directions represented in train."""
        n = len(windows)
        if n <= 1:
            return [0], [0]
        if n == 2:
            return [0], [1]
        acts = [self._window_first_target_action(w) for w in windows]
        # With opposing commands, a single held-out direction may already be
        # solved by a constant policy. Keep a representative of each in both folds.
        if n >= 4 and all(a is not None for a in acts):
            commands = np.stack(acts)
            directions = commands / np.maximum(np.linalg.norm(commands, axis=1, keepdims=True), 1e-6)
            cosine = directions @ directions.T
            for i in range(n - 1, 0, -1):
                for j in range(i - 1, -1, -1):
                    keep = [k for k in range(n) if k not in (i, j)]
                    if cosine[i, j] < 0 and all(cosine[k, keep].max() > 0.35 for k in (i, j)):
                        return keep, [j, i]
        val_idx = n - 1
        for cand in range(n - 1, -1, -1):
            a_c = acts[cand]
            if a_c is None:
                continue
            nc = float(np.linalg.norm(a_c))
            has_peer = False
            for j in range(n):
                if j == cand or acts[j] is None:
                    continue
                nj = float(np.linalg.norm(acts[j]))
                if float(np.dot(a_c, acts[j]) / max(nc * nj, 1e-6)) > 0.35:
                    has_peer = True
                    break
            if has_peer:
                val_idx = cand
                break
        tr_idx = [i for i in range(n) if i != val_idx]
        return tr_idx, [val_idx]

    def _split_train_val_windows(
        self,
        windows: Sequence[OnlineWindowBatch],
    ) -> Tuple[OnlineWindowBatch, List[OnlineWindowBatch]]:
        """Stratified out-of-sample split keeping opposite action directions represented in train."""
        tr_idx, va_idx = self._split_train_val_indices(windows)
        w_tr = windows[tr_idx[0]] if len(tr_idx) == 1 else OnlineWindowBatch.stack([windows[i] for i in tr_idx])
        w_va = [windows[i] for i in va_idx]
        return w_tr, w_va

    @torch.no_grad()
    def _precompute_frozen_rollout(
        self,
        w_all: OnlineWindowBatch,
        *,
        ring_ids: Sequence[int],
        dynamics_slot: int,
    ) -> Dict[str, Any]:
        """Run ONE frozen forward_sequence over ``w_all`` reused by readout & grow_ring candidates."""
        was_train = self.model.training
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        r_mask = [i in ring_ids for i in range(self.model.n_rings)]
        w = w_all.to(dev, dt, obs_mode=self.model.cfg.obs_mode)
        t_act = w.n_transitions
        bsz = w.batch_size
        try:
            act_pad = torch.cat(
                [w.act_seq[:, :t_act], w.act_seq.new_zeros(bsz, 1, self.model.cfg.action_dim)], dim=1
            )
            pa_seq = torch.cat(
                [act_pad.new_zeros(bsz, 1, self.model.cfg.action_dim), act_pad[:, :-1]], dim=1
            )
            roll = self.model.forward_sequence(
                w.obs_seq,
                act_pad,
                proprio_seq=w.proprio_seq,
                active_ring_mask=r_mask,
                dynamics_slot=int(dynamics_slot),
            )
            _, z_goal = self.model.encode(w.goal_obs, w.goal_proprio, update_bn=False)
            z_seq = roll["z_seq"].detach()
            m_seq = roll["m_seq"].detach()
            h_dyn_seq = roll["h_dyn_seq"].detach()
            ro_seqs = [rs.detach() for rs in roll["ring_readouts_seq"]]

            # These are the actual innovations driving the live rings. The loss
            # separately includes the dynamics surprise state in predict_next.
            dj_seq = torch.cat([torch.zeros_like(z_seq[:, :1]),
                                z_seq[:, 1:] - roll["z_hat_seq"]], dim=1).detach()
        finally:
            self.model.train(was_train)
        return {
            "w": w,
            "act_pad": act_pad,
            "pa_seq": pa_seq,
            "z_seq": z_seq,
            "m_seq": m_seq,
            "h_dyn_seq": h_dyn_seq,
            "ro_seqs": ro_seqs,
            "z_goal": z_goal.detach(),
            "dj_seq": dj_seq,
        }

    @torch.no_grad()
    def _select_best_dynamics_slot(self, w_all: OnlineWindowBatch) -> int:
        """Select nominal dynamics_slot=0 unless an existing gauge reduces JEPA MSE by >= 20%."""
        if self.model.n_dynamics_slots <= 1:
            return 0
        e0 = self._evaluate_slot_on_windows([w_all], ring_ids=(0,), readout_idx=0, dynamics_slot=0)["pred_mse"]
        best_ds = 0
        best_mse = e0
        for ds in range(1, self.model.n_dynamics_slots):
            eds = self._evaluate_slot_on_windows([w_all], ring_ids=(0,), readout_idx=0, dynamics_slot=ds)["pred_mse"]
            if eds < best_mse:
                best_mse = eds
                best_ds = ds
        if best_ds > 0 and best_mse <= 0.80 * max(e0, 1e-8):
            return best_ds
        return 0

    def _train_readout_slot_fast(
        self,
        window: OnlineWindowBatch,
        *,
        ring_ids: Sequence[int],
        readout_idx: int,
        dynamics_slot: int,
        n_steps: int,
        lr: float,
        old_ref_cache: Optional[Dict[str, Any]] = None,
        frozen_cache: Optional[Dict[str, Any]] = None,
        batch_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Exact frozen-feature trainer for a brand-new disjoint ``GrowReadoutSlot`` (~10 ms on CPU)."""
        if int(readout_idx) <= 0 or int(readout_idx) > len(self.model.readout_slots):
            return {"accepted": False, "rolled_back": True, "anchor_violations": 1, "r_old_after": 0.0, "r_old_ref": 1.0, "r_old_drop": 1.0, "ogd_max_abs_inner_product": 0.0}

        was_train = self.model.training
        self.model.eval()
        dev, dt = _model_dev_dt(self.model)
        r_mask = [i in ring_ids for i in range(self.model.n_rings)]

        if frozen_cache is not None:
            w = frozen_cache["w"]
            b_idx = list(range(w.batch_size)) if batch_indices is None else list(batch_indices)
            t_act = w.n_transitions
            bsz = len(b_idx)
            if t_act <= 0 or w.target_act_seq is None:
                self.model.train(was_train)
                old_now = old_ref_cache if old_ref_cache is not None else self.learner.evaluate_old_behavior()
                return {
                    "accepted": False, "rolled_back": False,
                    "anchor_violations": int(old_now["anchor_violations"]),
                    "r_old_after": float(old_now["r_old"]), "r_old_ref": float(old_now["r_old_ref"]),
                    "r_old_drop": float(old_now["r_old_drop"]), "ogd_max_abs_inner_product": 0.0,
                }
            with torch.no_grad():
                z_s = frozen_cache["z_seq"][b_idx, :-1]
                m_s = frozen_cache["m_seq"][b_idx, :-1]
                hd_s = frozen_cache["h_dyn_seq"][b_idx, :-1]
                pa_s = frozen_cache["pa_seq"][b_idx, :-1]
                zg_s = frozen_cache["z_goal"][b_idx]
                tgt_s = w.target_act_seq[b_idx, :t_act]
                cm = w.control_mask[b_idx] if w.control_mask is not None else z_s.new_ones(bsz, t_act)
                mask_b = (cm > 0.5).reshape(-1)
                if not bool(mask_b.any()):
                    mask_b = torch.ones_like(mask_b, dtype=torch.bool)
                z_m = z_s.reshape(bsz * t_act, -1)[mask_b].detach()
                m_m = m_s.reshape(bsz * t_act, -1)[mask_b].detach()
                hd_m = hd_s.reshape(bsz * t_act, -1)[mask_b].detach()
                pa_m = pa_s.reshape(bsz * t_act, -1)[mask_b].detach()
                zg_m = zg_s.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)[mask_b].detach()
                tgt_m = tgt_s.reshape(bsz * t_act, -1)[mask_b].detach()
                ro_m = [rs[b_idx, :-1].reshape(bsz * t_act, -1)[mask_b].detach() for rs in frozen_cache["ro_seqs"]]
        else:
            w = window.to(dev, dt, obs_mode=self.model.cfg.obs_mode)
            t_act = w.n_transitions
            bsz = w.batch_size
            if t_act <= 0 or w.target_act_seq is None:
                self.model.train(was_train)
                old_now = old_ref_cache if old_ref_cache is not None else self.learner.evaluate_old_behavior()
                return {
                    "accepted": False, "rolled_back": False,
                    "anchor_violations": int(old_now["anchor_violations"]),
                    "r_old_after": float(old_now["r_old"]), "r_old_ref": float(old_now["r_old_ref"]),
                    "r_old_drop": float(old_now["r_old_drop"]), "ogd_max_abs_inner_product": 0.0,
                }
            with torch.no_grad():
                act_pad = torch.cat(
                    [w.act_seq[:, :t_act], w.act_seq.new_zeros(bsz, 1, self.model.cfg.action_dim)], dim=1
                )
                pa_seq = torch.cat(
                    [act_pad.new_zeros(bsz, 1, self.model.cfg.action_dim), act_pad[:, :-1]], dim=1
                )
                roll = self.model.forward_sequence(
                    w.obs_seq,
                    act_pad,
                    proprio_seq=w.proprio_seq,
                    active_ring_mask=r_mask,
                    dynamics_slot=int(dynamics_slot),
                )
                _, z_goal = self.model.encode(w.goal_obs, w.goal_proprio, update_bn=False)
                cm = w.control_mask if w.control_mask is not None else roll["z_seq"].new_ones(bsz, t_act)
                mask_b = (cm > 0.5).reshape(-1)
                if not bool(mask_b.any()):
                    mask_b = torch.ones_like(mask_b, dtype=torch.bool)
                z_m = roll["z_seq"][:, :-1].reshape(bsz * t_act, -1)[mask_b].detach()
                m_m = roll["m_seq"][:, :-1].reshape(bsz * t_act, -1)[mask_b].detach()
                hd_m = roll["h_dyn_seq"][:, :-1].reshape(bsz * t_act, -1)[mask_b].detach()
                pa_m = pa_seq[:, :-1].reshape(bsz * t_act, -1)[mask_b].detach()
                zg_m = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)[mask_b].detach()
                tgt_m = w.target_act_seq[:, :t_act].reshape(bsz * t_act, -1)[mask_b].detach()
                ro_m = [rs[:, :-1].reshape(bsz * t_act, -1)[mask_b].detach() for rs in roll["ring_readouts_seq"]]

        with torch.no_grad():
            h_d_ro = self.model.surprise_ring.readout(hd_m) if self.model._surprise_active() else torch.zeros_like(hd_m)
            intent_m = zg_m - z_m
            parts = [z_m, m_m, h_d_ro, intent_m]
            if self.model.cfg.use_intact_bilinear:
                parts.append(z_m * intent_m)
            parts.append(pa_m)
            base_logits = self.model.action_operator(torch.cat(parts, dim=-1)).detach()

        ro_slot = self.model.readout_slots[int(readout_idx) - 1]
        dyn_slot_mod = self.model._get_dynamics_slot(int(dynamics_slot))
        named_ro = self.model.named_readout_parameters(int(readout_idx))
        init_vals = {n: p.detach().clone() for n, p in named_ro}
        params_ro = [p for _, p in named_ro]
        g_key_ro = f"readout_{int(readout_idx)}"
        has_ogd_basis = self.learner.ogd.has_group(g_key_ro)
        max_abs_ip = 0.0

        try:
            if has_ogd_basis:
                # Existing anchored readout slot -> route every step through OrthogonalGradientMemory!
                param_map_ro = {n: p for n, p in named_ro}
                adam_m_ro = {n: torch.zeros_like(p) for n, p in named_ro}
                adam_v_ro = {n: torch.zeros_like(p) for n, p in named_ro}
                b1, b2, eps_a = 0.9, 0.999, 1e-8
                for step_i in range(1, max(4, int(n_steps)) + 1):
                    with torch.enable_grad():
                        logits = base_logits + ro_slot(z_m, ro_m, intent_m, pa_m)
                        a_base = torch.tanh(logits)
                        a_pred = dyn_slot_mod.control_gauge(a_base) if dyn_slot_mod is not None else a_base
                        loss = F.mse_loss(a_pred, tgt_m)
                        grads = torch.autograd.grad(loss, params_ro, allow_unused=True)
                    bc1, bc2 = 1.0 - (b1 ** step_i), 1.0 - (b2 ** step_i)
                    entries = []
                    for (name, p), g in zip(named_ro, grads):
                        g_raw = torch.zeros_like(p) if g is None else g.detach()
                        adam_m_ro[name].mul_(b1).add_(g_raw, alpha=1.0 - b1)
                        adam_v_ro[name].mul_(b2).addcmul_(g_raw, g_raw, value=1.0 - b2)
                        g_eff = (adam_m_ro[name] / bc1) / ((adam_v_ro[name] / bc2).sqrt() + eps_a)
                        entries.append((name, g_eff, float(lr)))
                    delta_map, ogd_audit = self.learner.ogd.compute_protected_step(
                        {g_key_ro: entries}, use_ogd=True, use_halfspaces=False, max_update_norm=0.6
                    )
                    max_abs_ip = max(max_abs_ip, float(ogd_audit.get("ogd_max_abs_inner_product", 0.0)))
                    with torch.no_grad():
                        for name, d_p in delta_map.items():
                            param_map_ro[name].add_(d_p)
            else:
                opt = torch.optim.AdamW(params_ro, lr=float(lr), weight_decay=1e-4)
                with torch.enable_grad():
                    for _ in range(max(6, int(n_steps))):
                        opt.zero_grad()
                        logits = base_logits + ro_slot(z_m, ro_m, intent_m, pa_m)
                        a_base = torch.tanh(logits)
                        a_pred = dyn_slot_mod.control_gauge(a_base) if dyn_slot_mod is not None else a_base
                        loss = F.mse_loss(a_pred, tgt_m)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params_ro, 5.0)
                        opt.step()
        finally:
            self.model.train(was_train)

        cum_delta = {n: (p.detach() - init_vals[n]) for n, p in named_ro}
        ogd_v = self.learner.ogd.verify_orthogonality(cum_delta)
        max_abs_ip = max(max_abs_ip, float(ogd_v["ogd_max_abs_inner_product"]))
        # Disjoint brand-new readout slot cannot affect any existing anchor (verified explicitly at commit!)
        old_after = old_ref_cache if (old_ref_cache is not None and not has_ogd_basis) else self.learner.evaluate_old_behavior()
        ok = (
            int(old_after["anchor_violations"]) == 0
            and float(old_after["r_old_drop"]) <= float(self.cfg.utility.old_tolerance)
        )
        return {
            "accepted": bool(ok),
            "rolled_back": not bool(ok),
            "anchor_violations": int(old_after["anchor_violations"]),
            "r_old_after": float(old_after["r_old"]),
            "r_old_ref": float(old_after["r_old_ref"]),
            "r_old_drop": float(old_after["r_old_drop"]),
            "ogd_max_abs_inner_product": float(max_abs_ip),
        }

    def _train_grown_ring_ogd_fast(
        self,
        window: OnlineWindowBatch,
        *,
        new_ring_idx: int,
        ring_ids: Sequence[int],
        readout_idx: int,
        dynamics_slot: int,
        n_steps: int,
        lr: float,
        old_ref_cache: Optional[Dict[str, Any]] = None,
        frozen_cache: Optional[Dict[str, Any]] = None,
        batch_indices: Optional[Sequence[int]] = None,
        prediction_only: bool = False,
    ) -> Dict[str, Any]:
        """Fast frozen-encoder protected-OGD trainer for newly grown ring ``R_{N+1}`` (~60 ms on CPU).

        Precomputes frozen encoder/projector/existing-ring sequences once, unrolls ONLY the newly
        grown orthogonal ring ``rings[new_ring_idx]`` + ``B_{new_ring_idx}`` + ``ring_gates[new_ring_idx]``
        (+ optional ``readout_slots[readout_idx - 1]``), routes every descent step through
        ``self.learner.ogd.compute_protected_step(...)``, and verifies both exact ``<g_old, delta> == 0``
        and ``R_old >= R_old_ref - eps``!
        """
        if frozen_cache is None:
            frozen_cache = self._precompute_frozen_rollout(
                window, ring_ids=tuple(i for i in ring_ids if i != new_ring_idx), dynamics_slot=dynamics_slot
            )
        w = frozen_cache["w"]
        if prediction_only and (w.has_behavior_targets or window.has_behavior_targets or readout_idx):
            raise ValueError("Prediction-only growth requires unlabeled windows and no readout")
        if not prediction_only and w.target_act_seq is None:
            raise ValueError("Behavioral growth requires action targets")
        b_idx = list(range(w.batch_size)) if batch_indices is None else list(batch_indices)
        t_act, t_seq, bsz = w.n_transitions, w.seq_len, len(b_idx)
        dev, dt = _model_dev_dt(self.model)
        act_pad = frozen_cache["act_pad"][b_idx]
        pa_seq = frozen_cache["pa_seq"][b_idx]
        z_seq = frozen_cache["z_seq"][b_idx]
        base_m_seq = frozen_cache["m_seq"][b_idx]
        h_dyn_seq = frozen_cache["h_dyn_seq"][b_idx]
        z_goal = frozen_cache["z_goal"][b_idx]
        dj_seq = frozen_cache["dj_seq"][b_idx]
        base_ro_seqs = [rs[b_idx] for rs in frozen_cache["ro_seqs"]]
        while len(base_ro_seqs) < self.model.n_rings:
            base_ro_seqs.append(z_seq.new_zeros(bsz, t_seq, self.model.rings[len(base_ro_seqs)].state_dim))
        cm_b = z_seq.new_ones(bsz, t_act)
        for mask in (w.valid_mask, w.control_mask):
            if mask is not None:
                cm_b = cm_b * mask[b_idx]
        ctrl_idx = (cm_b.reshape(-1) > 0).nonzero(as_tuple=True)[0]
        if not ctrl_idx.numel():
            old_now = old_ref_cache or self.learner.evaluate_old_behavior()
            return {"accepted": False, "rolled_back": False,
                    "anchor_violations": int(old_now["anchor_violations"]),
                    "r_old_after": float(old_now["r_old"]), "r_old_ref": float(old_now["r_old_ref"]),
                    "r_old_drop": float(old_now["r_old_drop"]), "ogd_max_abs_inner_product": 0.0}
        was_train = self.model.training
        self.model.eval()
        with torch.no_grad():
            z_cur_f = z_seq[:, :-1].reshape(bsz * t_act, -1)
            z_nxt_f = z_seq[:, 1:].reshape(bsz * t_act, -1)
            dj_cur_f = dj_seq[:, :-1].reshape(bsz * t_act, -1)
            base_m_cur_f = base_m_seq[:, :-1].reshape(bsz * t_act, -1)
            hd_cur_f = h_dyn_seq[:, :-1].reshape(bsz * t_act, -1)
            a_cur_f = act_pad[:, :-1].reshape(bsz * t_act, -1)
            pa_cur_f = pa_seq[:, :-1].reshape(bsz * t_act, -1)
            zg_rep_f = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            base_ro_cur_f = [rs[:, :-1].reshape(bsz * t_act, -1) for rs in base_ro_seqs]
            z_c = z_cur_f[ctrl_idx]
            z_nc = z_nxt_f[ctrl_idx]
            dj_c = dj_cur_f[ctrl_idx]
            base_m_c = base_m_cur_f[ctrl_idx]
            hd_c = hd_cur_f[ctrl_idx]
            a_c = a_cur_f[ctrl_idx]
            pa_c = pa_cur_f[ctrl_idx]
            zg_c = zg_rep_f[ctrl_idx]
            base_ro_c = [rs[ctrl_idx] for rs in base_ro_cur_f]
            pairs = tgt_c = None
            if not prediction_only:
                tgt_c = w.target_act_seq[b_idx, :t_act].reshape(bsz * t_act, -1)[ctrl_idx]
                if self.cfg.history_separation_weight > 0:
                    # Match control steps across episodes, excluding prefixes and padding.
                    times = (cm_b > 0).cumsum(1).reshape(-1)[ctrl_idx]
                    pairs = (times[:, None] == times[None, :]) & ((tgt_c @ tgt_c.T) < 0)
                    if not pairs.any():
                        pairs = None

        custom_gr = self._slot_trainable_custom_params(
            ring_ids=(int(new_ring_idx),), readout_idx=int(readout_idx), dynamics_slot=0
        )
        if prediction_only:
            custom_gr.pop("action", None)
        # Freeze all non-target params temporarily so autograd only computes grads for the grown ring/readout
        target_id_set = {id(p) for items in custom_gr.values() for _, p in items}
        saved_req = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(id(p) in target_id_set)

        param_map: Dict[str, nn.Parameter] = {}
        init_vals: Dict[str, torch.Tensor] = {}
        adam_m: Dict[str, torch.Tensor] = {}
        adam_v: Dict[str, torch.Tensor] = {}
        step_scales: Dict[str, float] = {}
        for g_key, items in custom_gr.items():
            g_scale = 1.0
            if g_key.startswith("ring_proj_") or g_key.startswith("readout_"):
                g_scale = 1.65
            elif g_key.startswith("ring_gate_"):
                g_scale = 0.65
            elif g_key.startswith("ring_"):
                g_scale = 1.15
            for name, p in items:
                param_map[name] = p
                init_vals[name] = p.detach().clone()
                adam_m[name] = torch.zeros_like(p)
                adam_v[name] = torch.zeros_like(p)
                step_scales[name] = float(lr) * g_scale

        ring_new = self.model.rings[int(new_ring_idx)]
        proj_new = self.model.ring_projections[int(new_ring_idx)]
        gate_new = self.model.ring_gates[int(new_ring_idx)]
        beta1, beta2, eps_a = 0.9, 0.999, 1e-8
        max_abs_ip = 0.0
        use_fast_vec_ring = (not ring_new.non_orthogonal) and (ring_new.param_mode == "cyclic_givens")
        from .grow_world_model import apply_cyclic_givens

        try:
            ring_new.train()  # Enable STE gate grads on newly grown ring while keeping BN/backbone strictly eval()!
            flat_params = list(param_map.values())
            flat_names = list(param_map.keys())
            z_flat_all = z_seq.reshape(bsz * t_seq, -1)
            dj_flat_all = dj_seq.reshape(bsz * t_seq, -1)
            h_dim_r = int(ring_new.in_gate.out_features)
            half_r = int(ring_new.state_dim) // 2

            for step_i in range(1, max(4, int(n_steps)) + 1):
                with torch.enable_grad():
                    h_cur = ring_new.init_state(bsz, device=dev, dtype=dt)
                    strict = prediction_only and self.cfg.strict_prediction
                    if strict:
                        # Candidate memory changes the next surprise and thus *all* ring states.
                        # Recompute recurrent contexts with it active during training as in replay.
                        roll = self.model.forward_sequence(
                            w.obs_seq[b_idx], act_pad,
                            proprio_seq=None if w.proprio_seq is None else w.proprio_seq[b_idx],
                            active_ring_mask=[i in ring_ids for i in range(self.model.n_rings)],
                            dynamics_slot=dynamics_slot,
                        )
                        errors = open_loop_errors(
                            self.model, roll["z_seq"], roll["m_seq"], roll["h_dyn_seq"],
                            act_pad, cm_b, int(dynamics_slot))
                        loss = sum(e[n > 0].mean() / h for h, (e, n) in errors.items())
                    elif use_fast_vec_ring:
                        # Exact algebraic hoisting of all h-independent projections outside the time loop (~4x faster!)
                        feat_seq = ring_new._encode_content(z_flat_all, dj_flat_all).view(bsz, t_seq, h_dim_r)
                        assert ring_new.rot_head is not None
                        rot_raw_seq = ring_new.base_rot.view(1, 1, -1) + math.pi * torch.tanh(ring_new.rot_head(feat_seq))
                        wr_w_f, wr_w_h = ring_new.wr_gate_head.weight[:, :h_dim_r], ring_new.wr_gate_head.weight[:, h_dim_r:]
                        rg_w_f, rg_w_h = ring_new.rot_gate_head.weight[:, :h_dim_r], ring_new.rot_gate_head.weight[:, h_dim_r:]
                        rs_w_f, rs_w_h = ring_new.reset_head.weight[:, :h_dim_r], ring_new.reset_head.weight[:, h_dim_r:]
                        cd_w_f, cd_w_h = ring_new.cand_head.weight[:, :h_dim_r], ring_new.cand_head.weight[:, h_dim_r:]

                        # Fuse the 3 recurrent gate projections into ONE matmul per step (exact math, ~30% fewer ops!)
                        w_gates_f = torch.cat([wr_w_f, rg_w_f, rs_w_f], dim=0)
                        b_gates = torch.cat([ring_new.wr_gate_head.bias, ring_new.rot_gate_head.bias, ring_new.reset_head.bias], dim=0)
                        w_gates_h = torch.cat([wr_w_h, rg_w_h, rs_w_h], dim=0)
                        gates_f_seq = F.linear(feat_seq, w_gates_f, b_gates)
                        cd_f_seq = F.linear(feat_seq, cd_w_f, ring_new.cand_head.bias)

                        h_steps: List[torch.Tensor] = []
                        wl = float(ring_new.write_leak)
                        d_r = int(ring_new.state_dim)
                        for t in range(t_seq):
                            g_all_t = gates_f_seq[:, t] + F.linear(h_cur, w_gates_h)
                            wr_log, rg_log, rs_log = g_all_t.split(d_r, dim=-1)
                            g_wr, _ = ring_new._hard_zero_gate(wr_log)
                            g_rot, _ = ring_new._hard_zero_gate(rg_log)
                            r_rst = torch.sigmoid(rs_log)
                            rr = rot_raw_seq[:, t]
                            h_rot = apply_cyclic_givens(h_cur, g_rot[:, :half_r] * rr[:, :half_r], g_rot[:, half_r:] * rr[:, half_r:])
                            cand = torch.tanh(cd_f_seq[:, t] + F.linear(r_rst * h_rot, cd_w_h))
                            keep = (1.0 - wl * g_wr).clamp(0.0, 1.0) if wl > 0.0 else torch.ones_like(g_wr)
                            h_cur = keep * h_rot + g_wr * cand
                            h_steps.append(h_cur)
                        ro_new_seq = ring_new.readout(torch.stack(h_steps, dim=1))
                    else:
                        ro_steps: List[torch.Tensor] = []
                        for t in range(t_seq):
                            h_cur, _ = ring_new.step(h_cur, z_seq[:, t], dj_seq[:, t])
                            ro_steps.append(ring_new.readout(h_cur))
                        ro_new_seq = torch.stack(ro_steps, dim=1)  # [B, T, d_r]
                    if not strict:
                        ro_new_cur_f = ro_new_seq[:, :-1].reshape(bsz * t_act, -1)[ctrl_idx]
                        alpha_new = gate_new(z_c, dj_c, ro_new_cur_f)
                        m_cur_c = base_m_c + alpha_new * proj_new(ro_new_cur_f)
                        z_pred = self.model.predict_next(
                            z_c, m_cur_c, a_c, h_dyn=hd_c, dynamics_slot=int(dynamics_slot)
                        )
                        loss = F.mse_loss(z_pred, z_nc)
                    if tgt_c is not None:
                        all_ro_c = list(base_ro_c)
                        all_ro_c[int(new_ring_idx)] = ro_new_cur_f
                        a_pred = self.model.act_direct(
                            z_c, m_cur_c, hd_c, zg_c, pa_c, ring_readouts=all_ro_c,
                            readout_idx=int(readout_idx), dynamics_slot=int(dynamics_slot),
                        )
                        loss = F.mse_loss(a_pred, tgt_c) + 0.20 * loss
                        if pairs is not None:
                            unit = F.normalize(ro_new_cur_f, dim=-1)
                            # Opposing actions should not share the same memory direction.
                            margin = ((unit @ unit.T)[pairs] - 0.5).relu().mean()
                            loss = loss + self.cfg.history_separation_weight * margin
                    grads = torch.autograd.grad(loss, flat_params, allow_unused=True)

                grad_by_name = {
                    n: (torch.zeros_like(p) if g is None else g.detach())
                    for n, p, g in zip(flat_names, flat_params, grads)
                }

                # Adam-preconditioned descent direction projected through OrthogonalGradientMemory!
                bc1 = 1.0 - (beta1 ** step_i)
                bc2 = 1.0 - (beta2 ** step_i)
                needs_ogd_proj = any(self.learner.ogd.has_group(g_k) for g_k in custom_gr)
                if needs_ogd_proj:
                    grouped_entries: Dict[str, List[Tuple[str, torch.Tensor, float]]] = {}
                    for g_key, items in custom_gr.items():
                        g_list = []
                        for name, _ in items:
                            g_raw = grad_by_name[name]
                            adam_m[name].mul_(beta1).add_(g_raw, alpha=1.0 - beta1)
                            adam_v[name].mul_(beta2).addcmul_(g_raw, g_raw, value=1.0 - beta2)
                            m_hat = adam_m[name] / bc1
                            v_hat = adam_v[name] / bc2
                            g_eff = m_hat / (v_hat.sqrt() + eps_a)
                            g_list.append((name, g_eff, step_scales[name]))
                        grouped_entries[g_key] = g_list

                    delta_map, ogd_audit = self.learner.ogd.compute_protected_step(
                        grouped_entries,
                        use_ogd=True,
                        use_halfspaces=False,
                        max_update_norm=0.75,
                    )
                    max_abs_ip = max(max_abs_ip, float(ogd_audit.get("ogd_max_abs_inner_product", 0.0)))
                    with torch.no_grad():
                        for name, delta in delta_map.items():
                            param_map[name].add_(delta)
                else:
                    # Brand-new disjoint groups have empty OGD rank (exact <g_old, delta> == 0); apply bounded Adam step!
                    raw_deltas: Dict[str, torch.Tensor] = {}
                    sq_norm = 0.0
                    for name, p in param_map.items():
                        g_raw = grad_by_name[name]
                        adam_m[name].mul_(beta1).add_(g_raw, alpha=1.0 - beta1)
                        adam_v[name].mul_(beta2).addcmul_(g_raw, g_raw, value=1.0 - beta2)
                        m_hat = adam_m[name] / bc1
                        v_hat = adam_v[name] / bc2
                        d_p = -step_scales[name] * (m_hat / (v_hat.sqrt() + eps_a))
                        raw_deltas[name] = d_p
                        sq_norm += float(d_p.pow(2).sum().item())
                    scale = min(1.0, 0.75 / max(math.sqrt(sq_norm), 1e-12))
                    with torch.no_grad():
                        for name, d_p in raw_deltas.items():
                            param_map[name].add_(d_p, alpha=scale)
        finally:
            for p, rg in zip(self.model.parameters(), saved_req):
                p.requires_grad_(rg)
            self.model.train(was_train)

        cum_delta = {n: (p.detach() - init_vals[n]) for n, p in param_map.items()}
        ogd_v = self.learner.ogd.verify_orthogonality(cum_delta, step_sizes_by_name=step_scales)
        max_abs_ip = max(max_abs_ip, float(ogd_v["ogd_max_abs_inner_product"]))
        old_after = old_ref_cache if old_ref_cache is not None else self.learner.evaluate_old_behavior()
        ok = (
            int(old_after["anchor_violations"]) == 0
            and float(old_after["r_old_drop"]) <= float(self.cfg.utility.old_tolerance)
        )
        return {
            "accepted": bool(ok),
            "rolled_back": not bool(ok),
            "anchor_violations": int(old_after["anchor_violations"]),
            "r_old_after": float(old_after["r_old"]),
            "r_old_ref": float(old_after["r_old_ref"]),
            "r_old_drop": float(old_after["r_old_drop"]),
            "ogd_max_abs_inner_product": float(max_abs_ip),
        }

    def _try_prediction_ring(
        self, windows: Sequence[OnlineWindowBatch], slot: RegimeSlot
    ) -> bool:
        """Try a ring using only JEPA prediction on target transitions.

        The older half of the episodes supplies gradients. The newer half is
        replayed through the complete model with the candidate on and off.
        Neither the actor nor an existing ring/slot may change.
        """
        if len(windows) < 4 or any(w.has_behavior_targets for w in windows):
            raise ValueError("Prediction-only growth needs at least four unlabeled episodes")
        if any(w.batch_size != 1 for w in windows):
            raise ValueError("Provide separate episode windows for prediction-only growth")
        if self.cfg.strict_prediction:
            if self._pending_prediction is not None:
                raise RuntimeError("Finish the prospective evaluation before trying another ring")
            if len({episode_key(w) for w in windows}) != len(windows):
                self.decision_log.append(dict(episode=self._episode_counter, stage="prediction_only_ring",
                                              committed=False, reason="duplicate_episode"))
                return False
        cut = len(windows) // 2
        train = OnlineWindowBatch.stack(windows[:cut])
        validation = windows[cut:]
        start = time.perf_counter()
        before = self.learner.snapshot()
        bytes_before = self._current_total_bytes()
        accepted = False
        try:
            idx = self.model.grow_ring(
                ring_dim=self.cfg.new_ring_dim, init_b_scale=0.0,
                seed=self.cfg.seed + self._episode_counter * 43 + 9,
            )
            new_ids = (*slot.ring_ids, idx)
            update = self._train_grown_ring_ogd_fast(
                train, new_ring_idx=idx, ring_ids=new_ids, readout_idx=0,
                dynamics_slot=slot.dynamics_slot, n_steps=self.cfg.grow_ring_train_steps,
                lr=self.cfg.grow_ring_train_lr, prediction_only=True,
            )

            def errors(ring_ids: Tuple[int, ...]) -> np.ndarray:
                return np.array([
                    self._evaluate_slot_on_windows(
                        [w], ring_ids=ring_ids, readout_idx=slot.readout_idx, dynamics_slot=slot.dynamics_slot
                    )["pred_mse"] for w in validation
                ])

            off, on = errors(slot.ring_ids), errors(new_ids)
            audit = None
            if self.cfg.strict_prediction:
                audit = audit_prediction_ring(
                    self.model, validation, parent_ids=slot.ring_ids, candidate=idx,
                    dynamics_slot=slot.dynamics_slot, min_reduction=self.cfg.dyn_min_cv_mse_reduction)
            rel_gain = float((off.mean() - on.mean()) / max(off.mean(), 1e-8))
            old = self.learner.evaluate_old_behavior()
            utility, feasible = compute_candidate_utility(
                operation="grow_ring", d_r_new=math.exp(min(0.0, rel_gain - 1.0)) - math.exp(-1.0),
                r_old=old["r_old"], r_old_ref=old["r_old_ref"],
                feasible=bool(update["accepted"] and not old["anchor_violations"]
                              and np.isfinite(rel_gain) and np.all(on < off)),
                c_compute=time.perf_counter() - start,
                c_memory=max(0, self._current_total_bytes() - bytes_before) / 1024.0,
                c_feedback=0.0, weights=self.cfg.utility,
            )
            ok = bool(feasible and utility > 0 and rel_gain >= self.cfg.dyn_min_cv_mse_reduction)
            diag = {
                "stage": "prediction_only_ring", "committed": ok,
                "train_episodes": cut, "validation_episodes": len(validation),
                "off_pred_mse": float(off.mean()), "on_pred_mse": float(on.mean()),
                "rel_cv_mse_reduction": rel_gain, "utility": utility,
                "r_old_drop": float(old["r_old_drop"]),
            }
            if audit is not None:
                # A rejected candidate is also scored out-of-sample for diagnostics.
                # It can never be promoted by the later observations.
                row = dict(diag, episode=self._episode_counter, committed=False, validation=audit,
                           eligible=bool(ok and audit["passed"]), future_status="pending")
                self.decision_log.append(row)
                self._last_decision_diag = row
                self._pending_prediction = _PendingPrediction(
                    idx, slot.slot_id, [copy.deepcopy(m.state_dict()) for m in self._ring_modules(idx)],
                    {episode_key(w) for w in windows}, row)
                self._ep_window.clear()
                return False
            if ok:
                sid = self._get_or_register_composed_slot(
                    ring_ids=new_ids, readout_idx=slot.readout_idx, dynamics_slot=slot.dynamics_slot,
                    kind="ring", extra_diag=diag,
                )
                self.preferred_slot_idx = self.active_slot_idx = sid
                self._sync_model_active_ring_mask()
                self._last_operation = "grow_ring"
                self._last_utility = utility
                self._grew_this_episode = True
                self._last_ogd_max_abs_ip = max(self._last_ogd_max_abs_ip, update["ogd_max_abs_inner_product"])
                accepted = True
            self._last_decision_diag = diag
            self.decision_log.append({"episode": self._episode_counter, **diag})
            return accepted
        finally:
            if not accepted:
                self.learner.restore(before)

    def _ring_modules(self, idx: int) -> Tuple[nn.Module, ...]:
        return self.model.rings[idx], self.model.ring_projections[idx], self.model.ring_gates[idx]

    def _cancel_prediction(self, reason: str) -> None:
        if self._pending_prediction is not None:
            self._pending_prediction.record["future_status"] = reason
            self._pending_prediction = None

    def _confirm_prediction(self, windows: Sequence[OnlineWindowBatch]) -> bool:
        """Verify frozen weights on the two immediately following episodes, before any update."""
        pending = self._pending_prediction
        if pending is None:
            return False
        if len(windows) != 2 or any(w.has_behavior_targets or w.batch_size != 1 for w in windows):
            raise ValueError("Expected two independent, unlabeled future episodes")
        keys = {episode_key(w) for w in windows}
        if len(keys) != 2 or pending.used.intersection(keys):
            self._cancel_prediction("duplicate_episode")
            return False
        if self.model.n_rings != pending.idx or pending.idx >= self.cfg.max_rings or len(self.slots) >= self.cfg.max_slots:
            self._cancel_prediction("topology_changed")
            return False
        start = time.perf_counter()
        before = self.learner.snapshot()
        slot = self.slots[pending.parent]
        row = pending.record
        self._pending_prediction = None
        committed = False
        try:
            idx = self.model.grow_ring(ring_dim=self.cfg.new_ring_dim, init_b_scale=0.0, seed=self.cfg.seed)
            for module, weights in zip(self._ring_modules(idx), pending.weights):
                module.load_state_dict(weights)
            self.model.eval()
            audit = audit_prediction_ring(
                self.model, windows, parent_ids=slot.ring_ids, candidate=idx,
                dynamics_slot=slot.dynamics_slot, min_reduction=self.cfg.dyn_min_cv_mse_reduction)
            old = self.learner.evaluate_old_behavior()
            row.update(future_status="evaluated", future=audit, confirmed_episode=self._episode_counter)
            gain = audit.get("horizons", {}).get("1", {}).get("reduction", 0.0)
            utility, feasible = compute_candidate_utility(
                operation="grow_ring", d_r_new=math.exp(min(0.0, gain - 1.0)) - math.exp(-1.0),
                r_old=old["r_old"], r_old_ref=old["r_old_ref"],
                feasible=bool(row["eligible"] and audit["passed"] and not old["anchor_violations"]
                              and self.active_slot_idx == pending.parent and self.cfg.allow_ring_growth),
                c_compute=time.perf_counter() - start, c_memory=pending.storage_bytes / 1024.0,
                c_feedback=0.0, weights=self.cfg.utility,
            )
            row["future_utility"] = utility
            if not feasible or utility <= 0:
                return False
            sid = self._get_or_register_composed_slot(
                ring_ids=(*slot.ring_ids, idx), readout_idx=slot.readout_idx, dynamics_slot=slot.dynamics_slot,
                kind="ring", extra_diag={"trial_episode": row["episode"]})
            self.preferred_slot_idx = self.active_slot_idx = sid
            self._sync_model_active_ring_mask()
            self._last_utility = utility
            self._last_operation = "grow_ring"
            self._last_decision_diag = row
            row.update(committed=True, slot_id=sid, new_ring_id=idx)
            self._grew_this_episode = committed = True
            return True
        finally:
            if not committed:
                self.learner.restore(before)

    def _get_or_register_composed_slot(
        self,
        *,
        ring_ids: Tuple[int, ...],
        readout_idx: int,
        dynamics_slot: int,
        kind: str = "composed",
        extra_diag: Optional[Dict[str, Any]] = None,
    ) -> int:
        for s in self.slots:
            if s.ring_ids == ring_ids and s.readout_idx == int(readout_idx) and s.dynamics_slot == int(dynamics_slot):
                return int(s.slot_id)
        sid = len(self.slots)
        self.slots.append(
            RegimeSlot(
                slot_id=sid,
                name=f"{kind}_{sid}_r{''.join(str(i) for i in ring_ids)}_ro{readout_idx}_d{dynamics_slot}",
                kind=kind,
                ring_ids=ring_ids,
                readout_idx=int(readout_idx),
                dynamics_slot=int(dynamics_slot),
                created_episode=int(self._episode_counter),
                extra_diag=dict(extra_diag or {}),
            )
        )
        return sid

    # ------------------------------------------------------------------
    # ContinualStreamAgent Protocol: Slow Timescale (observe_episode_end)
    # ------------------------------------------------------------------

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
        """Slow-timescale online diagnostic monitor, noise rejection, and utility-gated admission."""
        t_start = time.perf_counter()
        self._episode_active = False
        self._episode_counter += 1
        self._grew_this_episode = False
        self._noise_rejected_this_episode = False
        self._last_utility = 0.0
        self._last_decision_diag = {}
        self._last_operation = "nominal" if self.active_slot_idx == 0 else "reuse"
        self.slots[int(self.active_slot_idx)].usage_count += 1

        # Contact and recent EMAs are for the fast switch monitor. The slow gate
        # and its CV check both average all transitions within each episode.
        nominal_context = None
        mean_nom_err = mean_act_err = 0.0
        if self._ep_errors:
            ep_mean = torch.stack(self._ep_errors).mean(0)
            mean_nom_err = float(ep_mean[0])
            mean_act_err = float(ep_mean[self.active_slot_idx])
            nominal_context = (
                torch.cat([step[1] for step in self._ep_live_transitions]),
                torch.cat(self._ep_nominal_dyn),
            )

        obs_arr = np.asarray(obs_traj, dtype=np.float32)
        act_arr = np.asarray(act_traj, dtype=np.float32)
        nxt_arr = np.asarray(next_obs_traj, dtype=np.float32)

        # Online causal nominal self-calibration fallback if caller did not invoke calibrate_nominal() upfront
        if not self.calibrated and self.active_slot_idx == 0 and len(self.slots) == 1 and len(obs_arr) >= 4:
            self._auto_cal_accels.extend(_compute_step_accels(obs_arr))
            self._auto_cal_surprises.extend(float(err[0]) for err in self._ep_errors)
            self._auto_cal_eps += 1
            if self._auto_cal_eps >= 2 and len(self._auto_cal_surprises) >= 10:
                arr = np.asarray(self._auto_cal_surprises, dtype=np.float64)
                self.nominal_mean_e0 = float(max(arr.mean(), 1e-5))
                self.nominal_std_e0 = float(arr.std(ddof=1)) if len(arr) > 1 else 0.01
                self.nominal_p95_e0 = float(max(np.percentile(arr, 95), 2.0 * self.nominal_mean_e0))
                self.nominal_p99_e0 = float(max(np.percentile(arr, 99), 2.5 * self.nominal_mean_e0))
                if self._auto_cal_accels:
                    self.nominal_accel_var = float(max(np.median(self._auto_cal_accels), 1e-6))
                self.calibrated = True
                if not self.slots[0].anchored:
                    w_anc0 = OnlineWindowBatch.from_trajectory(
                        obs_arr[: int(self.cfg.max_train_nav_steps)],
                        act_arr[: int(self.cfg.max_train_nav_steps)],
                        nxt_arr[: int(self.cfg.max_train_nav_steps)],
                        np.asarray(goal_obs, dtype=np.float32),
                        pre_obs_seq=None if pre_obs_seq is None else np.asarray(pre_obs_seq, dtype=np.float32),
                        pre_act_seq=None if pre_act_seq is None else np.asarray(pre_act_seq, dtype=np.float32),
                        readout_idx=0,
                        dynamics_slot=0,
                        active_ring_mask=(True,),
                    )
                    scope0 = "online_default" if not self.cfg.preserve_nominal_exact else "ring_readout_only"
                    self.learner.consolidate_anchors(
                        [w_anc0], name_prefix="nominal_auto", scope=scope0, ring_ids=[0],
                        readout_idx=0, dynamics_slot=0, record_ogd=True,
                    )
                    self.slots[0].anchored = True

        # ------------------------------------------------------------------
        # Stage 1: Single-Episode Causal Noise Guard (blocks Phase N immediately!)
        # ------------------------------------------------------------------
        if self._use_noise_gate and len(obs_arr) >= 6:
            ep_diag = diagnose_predictability_vs_noise(
                self.model,
                [obs_arr],
                [act_arr],
                [nxt_arr],
                contexts=[nominal_context],
                min_transitions=5,
                r2_threshold=float(self.cfg.noise_cv_min_r2),
                cross_ep_min_r2=float(self.cfg.cross_ep_dyn_min_r2),
                jitter_ratio_max=float(self.cfg.noise_jitter_ratio_max),
                severe_jitter_ratio=float(self.cfg.noise_severe_jitter_ratio),
                nominal_accel_var=self.nominal_accel_var,
            )
            # Single-episode fast guard triggers strictly on high-frequency observation jitter
            # (multi-episode episode-fold CV in Stage 2 handles pure action-noise cleanly!)
            if bool(ep_diag["jitter_flag"]) and bool(ep_diag["is_noise"]):
                self._cancel_prediction("noise")
                self.active_slot_idx = 0
                self.preferred_slot_idx = 0
                self._sync_model_active_ring_mask()
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
                self._last_decision_diag = {"stage": "single_ep_noise_gate", **ep_diag}
                self._ep_window.clear()
                return self.get_state_summary()

        rec = _EpisodeRecord(
            obs_traj=obs_arr,
            act_traj=act_arr,
            next_obs_traj=nxt_arr,
            goal_obs=np.asarray(goal_obs, dtype=np.float32),
            pre_obs_seq=None if pre_obs_seq is None else np.asarray(pre_obs_seq, dtype=np.float32),
            pre_act_seq=None if pre_act_seq is None else np.asarray(pre_act_seq, dtype=np.float32),
            success=bool(success),
            final_dist=float(final_dist),
            mean_nom_err=mean_nom_err,
            mean_act_err=mean_act_err,
            active_slot_idx=int(self.active_slot_idx),
            feedback_oracle=feedback_oracle,
            nominal_context=nominal_context,
        )
        self._ep_window.append(rec)
        if self._pending_prediction is not None:
            if len(self._ep_window) < 2:
                return self.get_state_summary()
            future = [self._build_episode_window(r, include_targets=False) for r in self._ep_window]
            if any(w is None for w in future):
                self._cancel_prediction("no_transitions")
            elif self._confirm_prediction(future):
                self._ep_window.clear()
                return self.get_state_summary()

        # Wait for sliding window to gather min_window_for_escalation episodes
        if len(self._ep_window) < int(self.cfg.min_window_for_escalation):
            if success and self.active_slot_idx != self.preferred_slot_idx:
                self.preferred_slot_idx = self.active_slot_idx
                self._last_operation = "wake_existing"
            self._auto_consolidate_slot_if_stable(rec)
            return self.get_state_summary()

        win_list = list(self._ep_window)
        win_succ = float(np.mean([float(r.success) for r in win_list]))
        win_nom_err = float(np.mean([r.mean_nom_err for r in win_list]))
        win_act_err = float(np.mean([r.mean_act_err for r in win_list]))
        dyn_anomalous = win_nom_err > float(self.cfg.surprise_shift_mult) * self.nominal_mean_e0
        active_dyn_anomalous = win_act_err > float(self.cfg.surprise_shift_mult) * self.nominal_mean_e0
        beh_failing = win_succ < float(self.cfg.success_drop_thresh)

        # Healthy regime -> stay put, consolidate anchors if newly stable!
        keep_source = self.cfg.protect_nominal_routing and self.active_slot_idx == 0 and success
        if (not beh_failing or keep_source) and not active_dyn_anomalous:
            if self.active_slot_idx != self.preferred_slot_idx:
                self.preferred_slot_idx = self.active_slot_idx
                self._last_operation = "wake_existing"
            self._auto_consolidate_slot_if_stable(rec)
            return self.get_state_summary()

        # ------------------------------------------------------------------
        # Stage 2: Window-Level Lagged-Instrument Noise Rejection (Tier 1)
        # ------------------------------------------------------------------
        pred_diag = diagnose_predictability_vs_noise(
            self.model,
            [r.obs_traj for r in win_list],
            [r.act_traj for r in win_list],
            [r.next_obs_traj for r in win_list],
            contexts=[r.nominal_context for r in win_list],
            r2_threshold=float(self.cfg.noise_cv_min_r2),
            cross_ep_min_r2=float(self.cfg.cross_ep_dyn_min_r2),
            jitter_ratio_max=float(self.cfg.noise_jitter_ratio_max),
            severe_jitter_ratio=float(self.cfg.noise_severe_jitter_ratio),
            nominal_accel_var=self.nominal_accel_var,
        )
        if self._use_noise_gate and (dyn_anomalous or bool(pred_diag["jitter_flag"])) and bool(pred_diag["is_noise"]):
            self.active_slot_idx = 0
            self.preferred_slot_idx = 0
            self._sync_model_active_ring_mask()
            self._last_operation = "reject_noise"
            self._noise_rejected_this_episode = True
            self._last_decision_diag = {"stage": "window_noise_gate", **pred_diag}
            self._ep_window.clear()
            return self.get_state_summary()

        # ------------------------------------------------------------------
        # Stage 3: Zero-Feedback Dynamics wake_existing (0 growth, 0 feedback!)
        # ------------------------------------------------------------------
        unlab_windows = [
            w
            for r in win_list
            if (w := self._build_episode_window(r, include_targets=False)) is not None
        ]
        if len(self.slots) > 1 and active_dyn_anomalous and unlab_windows:
            slot_dyn_mses: List[float] = []
            for s in self.slots:
                ev = self._evaluate_slot_on_windows(
                    unlab_windows, ring_ids=s.ring_ids, readout_idx=s.readout_idx, dynamics_slot=s.dynamics_slot
                )
                slot_dyn_mses.append(ev["pred_mse"])
            best_j = int(np.argmin(slot_dyn_mses))
            cur_mse = slot_dyn_mses[int(self.active_slot_idx)]
            supported = best_j != int(self.active_slot_idx) and slot_dyn_mses[best_j] <= 0.74 * max(cur_mse, 1e-8)
            if supported and self.cfg.persistent_routing:
                def replay_mse(s: RegimeSlot, w: OnlineWindowBatch) -> float:
                    return self._evaluate_slot_on_windows(
                        [w], ring_ids=s.ring_ids, readout_idx=s.readout_idx, dynamics_slot=s.dynamics_slot
                    )["pred_mse"]
                supported = len(unlab_windows) >= 2 and all(
                    replay_mse(self.slots[best_j], w) < replay_mse(self.slots[self.active_slot_idx], w)
                    for w in unlab_windows[-2:])
            if supported:
                self.active_slot_idx = best_j
                self.preferred_slot_idx = best_j
                self._sync_model_active_ring_mask()
                self._last_operation = "wake_existing"
                self._last_decision_diag = {
                    "stage": "zero_feedback_dynamics_wake",
                    "woken_slot": best_j,
                    "mse_before": cur_mse,
                    "mse_after": slot_dyn_mses[best_j],
                }
                self._ep_window.clear()
                return self.get_state_summary()

        # ------------------------------------------------------------------
        # Stage 4: Zero-Feedback Self-Supervised calibrate_dynamics (Phase C!)
        # ------------------------------------------------------------------
        cur_slot = self.slots[int(self.active_slot_idx)]
        can_dyn_calib = (
            self.cfg.structure_mode in ("dynamic", "no_noise_gate")
            and dyn_anomalous
            and bool(pred_diag["is_shared_dynamics_shift"])
            and self.model.n_dynamics_slots < int(self.cfg.max_dynamics_slots)
            and len(self.slots) < int(self.cfg.max_slots)
            and not (beh_failing and cur_slot.kind == "dynamics")
        )
        physical_gain = True
        if can_dyn_calib:
            t_dc0 = time.perf_counter()
            snap_before = self.learner.snapshot()
            bytes_before = self._current_total_bytes()
            r_old_before = self.learner.evaluate_old_behavior()
            new_ds = self.model.add_dynamics_slot(
                use_residual_mlp=bool(self.cfg.dynamics_use_residual_mlp),
                seed=self.cfg.seed + self._episode_counter * 17 + 3,
            )
            cal_info = fit_dynamics_slot_self_supervised(
                self.model,
                new_ds,
                [r.obs_traj for r in win_list],
                [r.act_traj for r in win_list],
                [r.next_obs_traj for r in win_list],
                ring_ids=(0,),
                contexts=[r.nominal_context for r in win_list],
                nominal_delta_probe=self._nominal_delta_probe,
                steps=int(self.cfg.dyn_calib_steps),
                lr=float(self.cfg.dyn_calib_lr),
                max_transitions=int(self.cfg.dyn_calib_max_transitions),
                seed=self.cfg.seed + self._episode_counter,
            )
            r_old_after = self.learner.evaluate_old_behavior()
            elapsed_dc = time.perf_counter() - t_dc0
            added_b = max(0, self._current_total_bytes() - bytes_before)
            rel_red = float(cal_info["rel_cv_mse_reduction"])
            nom_cv_sum = float(cal_info["nominal_cv_mse"]) * float(self.model.cfg.latent_dim)
            cv_actually_anomalous = (not self.calibrated) or (
                nom_cv_sum > float(self.cfg.surprise_shift_mult) * self.nominal_mean_e0
            )
            ratio = max(0.0, 1.0 - rel_red)
            d_r_dyn = math.exp(-ratio) - math.exp(-1.0)
            u_dyn, ok_old = compute_candidate_utility(
                operation="calibrate_dynamics",
                d_r_new=d_r_dyn,
                r_old=r_old_after["r_old"],
                r_old_ref=r_old_before["r_old_ref"],
                feasible=(r_old_after["anchor_violations"] == 0 and cv_actually_anomalous),
                c_compute=elapsed_dc,
                c_memory=added_b / 1024.0,
                c_feedback=0.0,
                weights=self.cfg.utility,
            )
            physical_gain = not cal_info.get("delta_probe_available") or cal_info["delta_probe_gain"] > 0.0
            if ok_old and physical_gain and rel_red >= float(self.cfg.dyn_min_cv_mse_reduction) and u_dyn > 0.0:
                sid = self._get_or_register_composed_slot(
                    ring_ids=(0,),
                    readout_idx=0,
                    dynamics_slot=new_ds,
                    kind="dynamics",
                    extra_diag=cal_info,
                )
                self.active_slot_idx = sid
                self.preferred_slot_idx = sid
                self._sync_model_active_ring_mask()
                self._grew_this_episode = True
                self._last_operation = "calibrate_dynamics"
                self._last_utility = float(u_dyn)
                self._last_decision_diag = {
                    "stage": "zero_feedback_calibrate_dynamics",
                    "slot_id": sid,
                    "dynamics_slot": new_ds,
                    "utility": float(u_dyn),
                    **cal_info,
                }
                self.adapt_ms_history.append((time.perf_counter() - t_start) * 1000.0)
                self.decision_log.append({"episode": self._episode_counter, **self._last_decision_diag})
                self._ep_window.clear()
                return self.get_state_summary()
            # Rejected -> exact atomic rollback!
            self.learner.restore(snap_before)
            self.decision_log.append({"episode": self._episode_counter, "stage": "rejected_dynamics", **cal_info})

        # Prediction-only expansion is opt-in. Always try reuse and the
        # smaller physical calibration first, without consulting the oracle.
        reason = "disabled"
        if self.cfg.enable_self_supervised_growth:
            reason = "trial"
            if not self.cfg.allow_ring_growth or self.cfg.structure_mode not in ("dynamic", "no_noise_gate"):
                reason = "disabled"
            elif not active_dyn_anomalous:
                reason = "below_surprise_threshold"
            elif not pred_diag["is_predictable"] or pred_diag["jitter_flag"]:
                reason = "unpredictable"
            elif self.model.n_rings >= self.cfg.max_rings or len(self.slots) >= self.cfg.max_slots:
                reason = "at_capacity"
            elif len(unlab_windows) < 4:
                reason = "insufficient_episodes"
            self.prediction_gate_counts[reason] = self.prediction_gate_counts.get(reason, 0) + 1
        if reason == "trial":
            committed = self._try_prediction_ring(unlab_windows, cur_slot)
            if committed or self._pending_prediction is not None or not self.cfg.allow_behavior_feedback:
                self._ep_window.clear()
                self.adapt_ms_history.append((time.perf_counter() - t_start) * 1000.0)
                return self.get_state_summary()

        # ------------------------------------------------------------------
        # Stage 5: Full Behavioral Diagnostic Escalation & Utility Competition
        # ------------------------------------------------------------------
        if not self.cfg.allow_behavior_feedback or not beh_failing:
            return self.get_state_summary()

        # Query metered feedback_oracle on buffered failing episodes
        lab_windows: List[OnlineWindowBatch] = []
        labeled_records = []
        for r in win_list:
            w = self._build_episode_window(
                r,
                include_targets=True,
                readout_idx=cur_slot.readout_idx,
                dynamics_slot=cur_slot.dynamics_slot,
                active_ring_mask=cur_slot.active_ring_mask(self.model.n_rings),
            )
            if w is not None:
                lab_windows.append(w)
                labeled_records.append(r)
        if len(lab_windows) < 2:
            return self.get_state_summary()
        win_list = labeled_records

        tr_indices, va_indices = self._split_train_val_indices(lab_windows)
        w_tr = lab_windows[tr_indices[0]] if len(tr_indices) == 1 else OnlineWindowBatch.stack([lab_windows[i] for i in tr_indices])
        w_va = [OnlineWindowBatch.stack([lab_windows[i] for i in va_indices])]
        w_all = OnlineWindowBatch.stack(lab_windows)
        fb_cost = float(len(lab_windows)) / 10.0

        # 5a) Evaluate incumbent reference + ALL existing slots (caching frozen rollouts per (ring_ids, dyn_slot)!)
        roll_cache_by_key: Dict[Tuple[Tuple[int, ...], int], Dict[str, Any]] = {}

        def _eval_cached(
            r_ids: Tuple[int, ...], ro_i: int, ds_i: int, indices: Sequence[int] = va_indices
        ) -> Dict[str, float]:
            ckey = (tuple(r_ids), int(ds_i))
            if ckey not in roll_cache_by_key:
                roll_cache_by_key[ckey] = self._precompute_frozen_rollout(w_all, ring_ids=r_ids, dynamics_slot=ds_i)
            return self._evaluate_slot_from_cache(
                roll_cache_by_key[ckey], indices, readout_idx=int(ro_i), dynamics_slot=int(ds_i)
            )

        ref_eval = _eval_cached(cur_slot.ring_ids, cur_slot.readout_idx, cur_slot.dynamics_slot)
        ref_r_new = float(ref_eval["r_score"])
        ref_act_mse = float(ref_eval["act_mse"])
        old_ref_info = self.learner.evaluate_old_behavior()
        r_old_ref = float(old_ref_info["r_old_ref"])

        reports: List[CandidateReport] = []
        wake_configs: Dict[str, Tuple[Optional[int], Tuple[int, ...], int, int]] = {}

        # A frozen slot can be checked on both folds without training on
        # either. Do not leave the source based on a single favorable episode.
        check_departure = self.cfg.protect_nominal_routing and self.active_slot_idx == 0
        if check_departure:
            source_fit = _eval_cached(cur_slot.ring_ids, cur_slot.readout_idx, cur_slot.dynamics_slot, tr_indices)

        def _wake_supported(r_ids: Tuple[int, ...], ro_i: int, ds_i: int) -> bool:
            if not check_departure:
                return True
            other_fit = _eval_cached(r_ids, ro_i, ds_i, tr_indices)
            if self.cfg.persistent_routing:
                # Earlier failures may belong to a different regime.
                for j in range(len(lab_windows) - 2, len(lab_windows)):
                    baseline = _eval_cached(cur_slot.ring_ids, cur_slot.readout_idx, cur_slot.dynamics_slot, [j])
                    if _eval_cached(r_ids, ro_i, ds_i, [j])["act_mse"] >= baseline["act_mse"]:
                        return False
            return other_fit["act_mse"] < source_fit["act_mse"]

        # Existing registered slots (ALWAYS includes Slot 0 nominal!)
        for s in self.slots:
            if s.slot_id == int(self.active_slot_idx):
                continue
            ev = _eval_cached(s.ring_ids, s.readout_idx, s.dynamics_slot)
            d_r = float(ev["r_score"]) - ref_r_new
            u_val, ok_old = compute_candidate_utility(
                operation="wake_existing",
                d_r_new=d_r,
                r_old=old_ref_info["r_old"],
                r_old_ref=r_old_ref,
                feasible=_wake_supported(s.ring_ids, s.readout_idx, s.dynamics_slot),
                c_compute=0.0,
                c_memory=0.0,
                c_feedback=0.0,
                weights=self.cfg.utility,
            )
            cname = f"wake_slot_{s.slot_id}"
            wake_configs[cname] = (s.slot_id, s.ring_ids, s.readout_idx, s.dynamics_slot)
            reports.append(
                CandidateReport(
                    name=cname,
                    operation="wake_existing",
                    feasible=ok_old,
                    r_new_cv=float(ev["r_score"]),
                    d_r_new=d_r,
                    r_old=float(old_ref_info["r_old"]),
                    r_old_ref=r_old_ref,
                    r_old_drop=float(r_old_ref - old_ref_info["r_old"]),
                    c_compute=0.0,
                    c_memory=0.0,
                    c_feedback=0.0,
                    struct_penalty=float(self.cfg.utility.pen_wake),
                    utility=float(u_val),
                    added_bytes=0,
                    added_params=0,
                    details={"act_mse": float(ev["act_mse"]), "pred_mse": float(ev["pred_mse"]), "slot_id": s.slot_id},
                )
            )

        # Zero-parameter compositions of existing (rings, readout, dynamics) -> Phase E forward transfer!
        if (len(self.slots) < self.cfg.max_slots and self.model.n_dynamics_slots > 1
                and (self.model.n_readout_slots > 1 or self.model.n_rings > 1)):
            seen_tuples = {(s.ring_ids, s.readout_idx, s.dynamics_slot) for s in self.slots}
            ring_sets = sorted({s.ring_ids for s in self.slots})
            ro_ids = sorted({s.readout_idx for s in self.slots})
            ds_ids = sorted({s.dynamics_slot for s in self.slots})
            for r_ids in ring_sets:
                for ro_i in ro_ids:
                    if ro_i > 0:
                        bound = self.model.readout_slots[ro_i - 1].bound_ring_ids
                        if not all(b in r_ids for b in bound):
                            continue
                    for ds_i in ds_ids:
                        if (r_ids, ro_i, ds_i) in seen_tuples:
                            continue
                        ev = _eval_cached(r_ids, ro_i, ds_i)
                        d_r = float(ev["r_score"]) - ref_r_new
                        u_val, ok_old = compute_candidate_utility(
                            operation="wake_existing",
                            d_r_new=d_r,
                            r_old=old_ref_info["r_old"],
                            r_old_ref=r_old_ref,
                            feasible=_wake_supported(r_ids, ro_i, ds_i),
                            c_compute=0.0,
                            c_memory=0.0,
                            c_feedback=0.0,
                            weights=self.cfg.utility,
                        )
                        cname = f"wake_compose_r{''.join(str(x) for x in r_ids)}_ro{ro_i}_d{ds_i}"
                        wake_configs[cname] = (None, r_ids, ro_i, ds_i)
                        reports.append(
                            CandidateReport(
                                name=cname,
                                operation="wake_existing",
                                feasible=ok_old,
                                r_new_cv=float(ev["r_score"]),
                                d_r_new=d_r,
                                r_old=float(old_ref_info["r_old"]),
                                r_old_ref=r_old_ref,
                                r_old_drop=float(r_old_ref - old_ref_info["r_old"]),
                                c_compute=0.0,
                                c_memory=0.0,
                                c_feedback=0.0,
                                struct_penalty=float(self.cfg.utility.pen_wake),
                                utility=float(u_val),
                                added_bytes=0,
                                added_params=0,
                                details={"act_mse": float(ev["act_mse"]), "pred_mse": float(ev["pred_mse"]), "composed": True},
                            )
                        )

        # Fast-path immediate wake ONLY if an existing slot already matches target behavior tightly (A_revisit / D_revisit!)
        best_wake: Optional[CandidateReport] = None
        for rep in reports:
            if rep.feasible and rep.utility > 0.0:
                if best_wake is None or rep.utility > best_wake.utility:
                    best_wake = rep
        if best_wake is not None:
            w_mse = float(best_wake.details.get("act_mse", 1.0))
            if w_mse <= float(self.cfg.wake_max_action_mse) or (
                w_mse <= 0.16
                and w_mse <= (1.0 - float(self.cfg.wake_min_rel_improve)) * max(ref_act_mse, 1e-6)
            ):
                sid_opt, r_ids, ro_i, ds_i = wake_configs[best_wake.name]
                sid = (
                    int(sid_opt)
                    if sid_opt is not None
                    else self._get_or_register_composed_slot(
                        ring_ids=r_ids, readout_idx=ro_i, dynamics_slot=ds_i, kind="composed"
                    )
                )
                self.active_slot_idx = sid
                self.preferred_slot_idx = sid
                self._sync_model_active_ring_mask()
                self._last_operation = "wake_existing"
                self._last_utility = float(best_wake.utility)
                self._last_decision_diag = {
                    "stage": "behavioral_wake_existing",
                    "woken_slot": sid,
                    "candidate": best_wake.name,
                    "utility": float(best_wake.utility),
                    "act_mse": w_mse,
                    "ref_act_mse": ref_act_mse,
                }
                self.adapt_ms_history.append((time.perf_counter() - t_start) * 1000.0)
                self.decision_log.append({"episode": self._episode_counter, **self._last_decision_diag})
                self._ep_window.clear()
                return self.get_state_summary()

        # Wait for enough diverse failing episodes before evaluating structural behavioral growth
        if len(lab_windows) < int(self.cfg.min_behavioral_growth_window) or (
            len(lab_windows) < int(self.cfg.window_size) and
            (not self._has_diverse_targets(lab_windows) or len(va_indices) == 1)
        ):
            return self.get_state_summary()

        # Anti-redundancy guard: if the currently active slot ALREADY matches expert actions tightly
        # (act_mse <= 0.10), do NOT allocate a redundant duplicate slot (prevents revisit over-growth!)
        if ref_act_mse <= 0.10:
            self._last_operation = "nominal" if self.active_slot_idx == 0 else "reuse"
            self._ep_window.clear()
            return self.get_state_summary()

        best_dyn_slot = self._select_best_dynamics_slot(w_tr)
        avail_ring_ids = tuple(range(self.model.n_rings))
        avail_key = (avail_ring_ids, int(best_dyn_slot))
        if avail_key in roll_cache_by_key:
            frozen_cache = roll_cache_by_key[avail_key]
        else:
            frozen_cache = self._precompute_frozen_rollout(
                w_all, ring_ids=avail_ring_ids, dynamics_slot=best_dyn_slot
            )
            roll_cache_by_key[avail_key] = frozen_cache

        # 5b) Explicit Diagnostic Probe on Existing Ring States (decodability vs history collision!)
        probe_diag = diagnose_ring_decodability_and_collision(
            self.model,
            [w_all],
            ring_ids=avail_ring_ids,
            dynamics_slot=best_dyn_slot,
            ridge_lambda=float(self.cfg.probe_ridge_lambda),
            probe_r2_thresh=float(self.cfg.readout_probe_r2_thresh),
            collision_cos_thresh=float(self.cfg.collision_neighbor_cos_thresh),
            frozen_cache=frozen_cache,
        )

        snap_base = self.learner.snapshot()
        bytes_base = self._current_total_bytes()
        params_base = int(self.model.parameter_count())

        # Track commit recipes by candidate name
        commit_specs: Dict[str, Dict[str, Any]] = {}

        # 5c) Candidate: ogd_update (fast frozen-feature protected OGD on active non-nominal slot!)
        ogd_custom = self._slot_trainable_custom_params(
            ring_ids=cur_slot.ring_ids,
            readout_idx=cur_slot.readout_idx,
            dynamics_slot=cur_slot.dynamics_slot,
        )
        if ogd_custom:
            t_c0 = time.perf_counter()
            cur_key = (cur_slot.ring_ids, int(cur_slot.dynamics_slot))
            cur_fc = roll_cache_by_key.get(cur_key)
            is_fast_ro_ogd = (
                cur_slot.readout_idx > 0
                and cur_slot.dynamics_slot == 0
                and all(r == 0 for r in cur_slot.ring_ids)
                and self.cfg.preserve_nominal_exact
            )
            non0_rings = [r for r in cur_slot.ring_ids if r > 0]
            if is_fast_ro_ogd:
                upd_ogd = self._train_readout_slot_fast(
                    w_tr,
                    ring_ids=cur_slot.ring_ids,
                    readout_idx=cur_slot.readout_idx,
                    dynamics_slot=cur_slot.dynamics_slot,
                    n_steps=int(self.cfg.ogd_update_steps),
                    lr=float(self.cfg.readout_train_lr) * 0.65,
                    frozen_cache=cur_fc,
                    batch_indices=tr_indices,
                )
                ev_ogd = self._evaluate_slot_from_cache(
                    cur_fc, va_indices, readout_idx=cur_slot.readout_idx, dynamics_slot=cur_slot.dynamics_slot
                ) if cur_fc is not None else self._evaluate_slot_on_windows(
                    w_va, ring_ids=cur_slot.ring_ids, readout_idx=cur_slot.readout_idx, dynamics_slot=cur_slot.dynamics_slot
                )
            elif len(non0_rings) == 1 and cur_slot.dynamics_slot == 0 and self.cfg.preserve_nominal_exact:
                upd_ogd = self._train_grown_ring_ogd_fast(
                    w_tr,
                    new_ring_idx=non0_rings[0],
                    ring_ids=cur_slot.ring_ids,
                    readout_idx=cur_slot.readout_idx,
                    dynamics_slot=cur_slot.dynamics_slot,
                    n_steps=max(5, int(self.cfg.grow_ring_train_steps) - 2),
                    lr=float(self.cfg.grow_ring_train_lr) * 0.65,
                    # Recompute the memory without the ring being refined. The
                    # incumbent cache already contains its contribution.
                )
                ev_ogd = self._evaluate_slot_on_windows(
                    w_va, ring_ids=cur_slot.ring_ids, readout_idx=cur_slot.readout_idx, dynamics_slot=cur_slot.dynamics_slot
                )
            else:
                upd_ogd = self.learner.update_window(
                    w_tr,
                    readout_idx=cur_slot.readout_idx,
                    dynamics_slot=cur_slot.dynamics_slot,
                    active_ring_mask=cur_slot.active_ring_mask(self.model.n_rings),
                    n_steps=min(4, int(self.cfg.ogd_update_steps)),
                    lr_scale=float(self.cfg.candidate_lr_scale) * 0.75,
                    custom_named_params=ogd_custom,
                )
                ev_ogd = self._evaluate_slot_on_windows(
                    w_va,
                    ring_ids=cur_slot.ring_ids,
                    readout_idx=cur_slot.readout_idx,
                    dynamics_slot=cur_slot.dynamics_slot,
                )
            elapsed_c = time.perf_counter() - t_c0
            d_r = float(ev_ogd["r_score"]) - ref_r_new
            feas = bool(upd_ogd["accepted"]) and (not bool(upd_ogd["rolled_back"])) and int(upd_ogd["anchor_violations"]) == 0
            u_val, ok_old = compute_candidate_utility(
                operation="ogd_update",
                d_r_new=d_r,
                r_old=float(upd_ogd["r_old_after"]),
                r_old_ref=float(upd_ogd["r_old_ref"]),
                feasible=feas,
                c_compute=elapsed_c,
                c_memory=0.0,
                c_feedback=fb_cost,
                weights=self.cfg.utility,
            )
            reports.append(
                CandidateReport(
                    name="ogd_update",
                    operation="ogd_update",
                    feasible=ok_old,
                    r_new_cv=float(ev_ogd["r_score"]),
                    d_r_new=d_r,
                    r_old=float(upd_ogd["r_old_after"]),
                    r_old_ref=float(upd_ogd["r_old_ref"]),
                    r_old_drop=float(upd_ogd["r_old_drop"]),
                    c_compute=elapsed_c,
                    c_memory=0.0,
                    c_feedback=fb_cost,
                    struct_penalty=float(self.cfg.utility.pen_ogd_update),
                    utility=float(u_val),
                    added_bytes=0,
                    added_params=0,
                    ogd_max_abs_ip=float(upd_ogd["ogd_max_abs_inner_product"]),
                    details={"act_mse": float(ev_ogd["act_mse"])},
                )
            )
            if ok_old and u_val > 0:
                commit_specs["ogd_update"] = {
                    "snapshot": self.learner.snapshot(),
                    "ring_ids": cur_slot.ring_ids,
                    "readout_idx": cur_slot.readout_idx,
                    "dynamics_slot": cur_slot.dynamics_slot,
                }
            self.learner.restore(snap_base)

        # 5d) Candidate: add_readout (cheap zero-init readout on frozen existing rings!)
        best_readout_r_new = ref_r_new
        best_readout_act_mse = ref_act_mse
        can_add_ro = (
            self.cfg.structure_mode in ("dynamic", "readout_only", "no_noise_gate")
            and self.model.n_readout_slots < int(self.cfg.max_readouts)
            and len(self.slots) < int(self.cfg.max_slots)
        )
        if can_add_ro:
            t_c0 = time.perf_counter()
            ro_ring_ids = avail_ring_ids
            ro_dyn_slot = int(best_dyn_slot)
            new_ro = self.model.add_readout(
                hidden_dim=int(self.cfg.readout_hidden_dim),
                target_ring_ids=ro_ring_ids,
                seed=self.cfg.seed + self._episode_counter * 31 + 5,
            )
            upd_ro = self._train_readout_slot_fast(
                w_tr,
                ring_ids=ro_ring_ids,
                readout_idx=new_ro,
                dynamics_slot=ro_dyn_slot,
                n_steps=int(self.cfg.readout_train_steps),
                lr=float(self.cfg.readout_train_lr),
                old_ref_cache=old_ref_info,
                frozen_cache=frozen_cache,
                batch_indices=tr_indices,
            )
            ev_ro = self._evaluate_slot_from_cache(
                frozen_cache, va_indices, readout_idx=new_ro, dynamics_slot=ro_dyn_slot
            )
            elapsed_c = time.perf_counter() - t_c0
            added_b = max(0, self._current_total_bytes() - bytes_base)
            added_p = max(0, int(self.model.parameter_count()) - params_base)
            d_r = float(ev_ro["r_score"]) - ref_r_new
            best_readout_r_new = float(ev_ro["r_score"])
            best_readout_act_mse = float(ev_ro["act_mse"])
            feas = bool(upd_ro["accepted"]) and (not bool(upd_ro["rolled_back"])) and int(upd_ro["anchor_violations"]) == 0
            u_val, ok_old = compute_candidate_utility(
                operation="add_readout",
                d_r_new=d_r,
                r_old=float(upd_ro["r_old_after"]),
                r_old_ref=float(upd_ro["r_old_ref"]),
                feasible=feas,
                c_compute=elapsed_c,
                c_memory=added_b / 1024.0,
                c_feedback=fb_cost,
                weights=self.cfg.utility,
            )
            reports.append(
                CandidateReport(
                    name="add_readout",
                    operation="add_readout",
                    feasible=ok_old,
                    r_new_cv=float(ev_ro["r_score"]),
                    d_r_new=d_r,
                    r_old=float(upd_ro["r_old_after"]),
                    r_old_ref=float(upd_ro["r_old_ref"]),
                    r_old_drop=float(upd_ro["r_old_drop"]),
                    c_compute=elapsed_c,
                    c_memory=added_b / 1024.0,
                    c_feedback=fb_cost,
                    struct_penalty=float(self.cfg.utility.pen_add_readout),
                    utility=float(u_val),
                    added_bytes=added_b,
                    added_params=added_p,
                    ogd_max_abs_ip=float(upd_ro["ogd_max_abs_inner_product"]),
                    details={"act_mse": float(ev_ro["act_mse"]), "probe_cv_r2": probe_diag["probe_cv_r2"]},
                )
            )
            if ok_old and u_val > 0:
                commit_specs["add_readout"] = {
                    "snapshot": self.learner.snapshot(),
                    "ring_ids": ro_ring_ids,
                    "readout_idx": new_ro,
                    "dynamics_slot": ro_dyn_slot,
                }
            self.learner.restore(snap_base)

        # 5e) Candidate: calibrate_dynamics (if dynamics anomalous & predictable & not yet resolved)
        can_dyn_beh = (
            physical_gain
            and self.cfg.structure_mode in ("dynamic", "no_noise_gate")
            and dyn_anomalous
            and bool(pred_diag["is_predictable"])
            and self.model.n_dynamics_slots < int(self.cfg.max_dynamics_slots)
            and len(self.slots) < int(self.cfg.max_slots)
        )
        if can_dyn_beh:
            t_c0 = time.perf_counter()
            new_ds = self.model.add_dynamics_slot(
                use_residual_mlp=bool(self.cfg.dynamics_use_residual_mlp),
                seed=self.cfg.seed + self._episode_counter * 37 + 7,
            )
            cal_info = fit_dynamics_slot_self_supervised(
                self.model,
                new_ds,
                [win_list[i].obs_traj for i in tr_indices],
                [win_list[i].act_traj for i in tr_indices],
                [win_list[i].next_obs_traj for i in tr_indices],
                ring_ids=avail_ring_ids,
                contexts=[win_list[i].nominal_context for i in tr_indices] if len(avail_ring_ids) == 1 else None,
                nominal_delta_probe=self._nominal_delta_probe,
                steps=int(self.cfg.dyn_calib_steps),
                lr=float(self.cfg.dyn_calib_lr),
                max_transitions=int(self.cfg.dyn_calib_max_transitions),
                seed=self.cfg.seed + self._episode_counter + 11,
            )
            old_ds = self.learner.evaluate_old_behavior()
            ev_ds = self._evaluate_slot_on_windows(
                w_va, ring_ids=avail_ring_ids, readout_idx=cur_slot.readout_idx, dynamics_slot=new_ds
            )
            elapsed_c = time.perf_counter() - t_c0
            added_b = max(0, self._current_total_bytes() - bytes_base)
            added_p = max(0, int(self.model.parameter_count()) - params_base)
            d_r = float(ev_ds["r_score"]) - ref_r_new
            feas = (int(old_ds["anchor_violations"]) == 0
                    and (not cal_info.get("delta_probe_available") or cal_info["delta_probe_gain"] > 0))
            u_val, ok_old = compute_candidate_utility(
                operation="calibrate_dynamics",
                d_r_new=d_r,
                r_old=float(old_ds["r_old"]),
                r_old_ref=float(old_ds["r_old_ref"]),
                feasible=feas,
                c_compute=elapsed_c,
                c_memory=added_b / 1024.0,
                c_feedback=fb_cost,
                weights=self.cfg.utility,
            )
            reports.append(
                CandidateReport(
                    name="calibrate_dynamics",
                    operation="calibrate_dynamics",
                    feasible=ok_old,
                    r_new_cv=float(ev_ds["r_score"]),
                    d_r_new=d_r,
                    r_old=float(old_ds["r_old"]),
                    r_old_ref=float(old_ds["r_old_ref"]),
                    r_old_drop=float(old_ds["r_old_drop"]),
                    c_compute=elapsed_c,
                    c_memory=added_b / 1024.0,
                    c_feedback=fb_cost,
                    struct_penalty=float(self.cfg.utility.pen_calibrate_dynamics),
                    utility=float(u_val),
                    added_bytes=added_b,
                    added_params=added_p,
                    ogd_max_abs_ip=0.0,
                    details={"act_mse": float(ev_ds["act_mse"]), "rel_cv_mse_red": cal_info["rel_cv_mse_reduction"]},
                )
            )
            if ok_old and u_val > 0:
                commit_specs["calibrate_dynamics"] = {
                    "snapshot": self.learner.snapshot(),
                    "ring_ids": avail_ring_ids,
                    "readout_idx": cur_slot.readout_idx,
                    "dynamics_slot": new_ds,
                }
            self.learner.restore(snap_base)

        # 5f) Candidate: grow_ring — ONLY when existing rings collide / fail to decode cleanly AND not noise!
        readout_already_clean = (
            bool(probe_diag["linear_probe_decodes"])
            and best_readout_act_mse <= float(self.cfg.readout_sufficient_act_mse)
        )
        need_ring_growth = bool(
            (not readout_already_clean)
            and (probe_diag["collision_detected"] or best_readout_r_new < float(self.cfg.readout_sufficient_r_new))
        )
        can_grow_ring = (
            self.cfg.allow_ring_growth
            and self.cfg.structure_mode in ("dynamic", "no_noise_gate")
            and self.model.n_rings < int(self.cfg.max_rings)
            and len(self.slots) < int(self.cfg.max_slots)
            and need_ring_growth
            and not (self._use_noise_gate and bool(pred_diag["jitter_flag"]))
        )
        if can_grow_ring:
            t_c0 = time.perf_counter()
            new_r = self.model.grow_ring(
                ring_dim=self.cfg.new_ring_dim,
                init_b_scale=0.0,  # Exact B_{N+1} == 0 zero-disruption invariant!
                seed=self.cfg.seed + self._episode_counter * 43 + 9,
            )
            b_init_max = float(self.model.ring_projections[new_r].weight.detach().abs().max().item())
            new_ring_ids = tuple(sorted(set(avail_ring_ids) | {0, int(new_r)}))
            new_ro_for_ring = 0
            if self.cfg.grow_ring_attach_readout and self.model.n_readout_slots < int(self.cfg.max_readouts):
                new_ro_for_ring = self.model.add_readout(
                    name=f"readout_ring_{new_r}",
                    hidden_dim=int(self.cfg.readout_hidden_dim),
                    target_ring_ids=new_ring_ids,
                    seed=self.cfg.seed + self._episode_counter * 47 + 13,
                )
            upd_gr = self._train_grown_ring_ogd_fast(
                w_tr,
                new_ring_idx=new_r,
                ring_ids=new_ring_ids,
                readout_idx=new_ro_for_ring,
                dynamics_slot=int(best_dyn_slot),
                n_steps=int(self.cfg.grow_ring_train_steps),
                lr=float(self.cfg.grow_ring_train_lr),
                old_ref_cache=old_ref_info,
                frozen_cache=frozen_cache,
                batch_indices=tr_indices,
            )
            # A change of intent need not change the physics. Decide whether
            # to couple this ring to the predictor on TRAINING episodes only.
            # A zero projection still lets its readout distinguish histories.
            fit_before = self._evaluate_slot_from_cache(
                frozen_cache, tr_indices, readout_idx=0, dynamics_slot=int(best_dyn_slot)
            )
            fit_after = self._evaluate_slot_on_windows(
                [w_tr], ring_ids=new_ring_ids, readout_idx=new_ro_for_ring, dynamics_slot=int(best_dyn_slot)
            )
            readout_path_only = bool(new_ro_for_ring and fit_after["pred_mse"] >= fit_before["pred_mse"])
            if readout_path_only:
                with torch.no_grad():
                    self.model.ring_projections[new_r].weight.zero_()
            ev_gr = self._evaluate_slot_on_windows(
                w_va,
                ring_ids=new_ring_ids,
                readout_idx=new_ro_for_ring,
                dynamics_slot=int(best_dyn_slot),
            )
            ev_off = self._evaluate_slot_on_windows(
                w_va, ring_ids=avail_ring_ids, readout_idx=new_ro_for_ring, dynamics_slot=int(best_dyn_slot)
            )
            ring_gain = float(ev_gr["r_score"] - ev_off["r_score"])
            elapsed_c = time.perf_counter() - t_c0
            added_b = max(0, self._current_total_bytes() - bytes_base)
            added_p = max(0, int(self.model.parameter_count()) - params_base)
            d_r = float(ev_gr["r_score"]) - ref_r_new
            feas = (
                b_init_max == 0.0
                and ring_gain > 0.0
                and ev_gr["pred_mse"] <= ev_off["pred_mse"]
                and bool(upd_gr["accepted"])
                and (not bool(upd_gr["rolled_back"]))
                and int(upd_gr["anchor_violations"]) == 0
            )
            u_val, ok_old = compute_candidate_utility(
                operation="grow_ring",
                d_r_new=d_r,
                r_old=float(upd_gr["r_old_after"]),
                r_old_ref=float(upd_gr["r_old_ref"]),
                feasible=feas,
                c_compute=elapsed_c,
                c_memory=added_b / 1024.0,
                c_feedback=fb_cost,
                weights=self.cfg.utility,
            )
            reports.append(
                CandidateReport(
                    name="grow_ring",
                    operation="grow_ring",
                    feasible=ok_old,
                    r_new_cv=float(ev_gr["r_score"]),
                    d_r_new=d_r,
                    r_old=float(upd_gr["r_old_after"]),
                    r_old_ref=float(upd_gr["r_old_ref"]),
                    r_old_drop=float(upd_gr["r_old_drop"]),
                    c_compute=elapsed_c,
                    c_memory=added_b / 1024.0,
                    c_feedback=fb_cost,
                    struct_penalty=float(self.cfg.utility.pen_grow_ring),
                    utility=float(u_val),
                    added_bytes=added_b,
                    added_params=added_p,
                    ogd_max_abs_ip=float(upd_gr["ogd_max_abs_inner_product"]),
                    details={
                        "act_mse": float(ev_gr["act_mse"]),
                        "b_init_max_abs": b_init_max,
                        "ring_gain": ring_gain,
                        "readout_path_only": readout_path_only,
                        "train_pred_mse_gain": fit_before["pred_mse"] - fit_after["pred_mse"],
                        "act_mse_gain": ev_off["act_mse"] - ev_gr["act_mse"],
                        "pred_mse_gain": ev_off["pred_mse"] - ev_gr["pred_mse"],
                        "collision_detected": probe_diag["collision_detected"],
                        "collision_rate": probe_diag["collision_rate"],
                    },
                )
            )
            if ok_old and u_val > 0:
                commit_specs["grow_ring"] = {
                    "snapshot": self.learner.snapshot(),
                    "ring_ids": new_ring_ids,
                    "readout_idx": new_ro_for_ring,
                    "dynamics_slot": best_dyn_slot,
                }
            self.learner.restore(snap_base)

        # ------------------------------------------------------------------
        # Stage 6: Select Strict Net-Utility Winner & Commit Atomically!
        # ------------------------------------------------------------------
        winner: Optional[CandidateReport] = None
        max_d_r = max((r.d_r_new for r in reports), default=0.0)
        for rep in reports:
            if not rep.feasible:
                continue
            if not math.isfinite(rep.utility) or rep.utility <= 0.0:
                continue
            if rep.operation != "wake_existing" and rep.d_r_new < float(self.cfg.utility.min_new_gain):
                continue
            if winner is None or rep.utility > winner.utility:
                winner = rep

        if winner is None:
            # Tier-2 behavioral noise rejection: no candidate yields positive held-out CV utility!
            if self._use_noise_gate and max_d_r < float(self.cfg.beh_noise_min_cv_gain):
                self._last_operation = "reject_noise"
                self._noise_rejected_this_episode = True
            else:
                self._last_operation = "reuse"
            self._last_decision_diag = {
                "stage": "no_positive_utility_candidate",
                "max_d_r_new": float(max_d_r),
                "probe_diag": probe_diag,
                "candidates": [
                    {"name": r.name, "op": r.operation, "u": r.utility, "d_r": r.d_r_new, "feas": r.feasible, **r.details}
                    for r in reports
                ],
            }
            self.adapt_ms_history.append((time.perf_counter() - t_start) * 1000.0)
            self.decision_log.append({"episode": self._episode_counter, **self._last_decision_diag})
            self._ep_window.clear()
            return self.get_state_summary()

        # Commit the exact weights scored on validation. Re-fitting on the
        # validation episodes would invalidate the winner's utility estimate.
        commit_ok = self._commit_winner(winner, wake_configs, commit_specs)
        if not commit_ok:
            self.learner.restore(snap_base)
            self._last_operation = "reuse"
            self._grew_this_episode = False
        else:
            self._last_utility = float(winner.utility)
            self._last_ogd_max_abs_ip = max(self._last_ogd_max_abs_ip, float(winner.ogd_max_abs_ip))

        self._last_decision_diag = {
            "stage": "candidate_competition_commit",
            "winner": winner.name,
            "operation": self._last_operation,
            "committed": commit_ok,
            "utility": float(winner.utility),
            "d_r_new": float(winner.d_r_new),
            "r_old_drop": float(winner.r_old_drop),
            "ogd_max_abs_ip": float(winner.ogd_max_abs_ip),
            "probe_diag": probe_diag,
            "candidates": [
                {"name": r.name, "op": r.operation, "u": r.utility, "d_r": r.d_r_new, "feas": r.feasible, **r.details}
                for r in reports
            ],
        }
        self.adapt_ms_history.append((time.perf_counter() - t_start) * 1000.0)
        self.decision_log.append({"episode": self._episode_counter, **self._last_decision_diag})
        self._ep_window.clear()
        return self.get_state_summary()

    def _commit_winner(
        self,
        winner: CandidateReport,
        wake_configs: Dict[str, Tuple[Optional[int], Tuple[int, ...], int, int]],
        commit_specs: Dict[str, Dict[str, Any]],
    ) -> bool:
        """Restore the validated candidate and verify old behavior before changing routing."""
        if winner.operation == "wake_existing":
            sid_opt, r_ids, ro_i, ds_i = wake_configs[winner.name]
            sid = (
                int(sid_opt)
                if sid_opt is not None
                else self._get_or_register_composed_slot(
                    ring_ids=r_ids, readout_idx=ro_i, dynamics_slot=ds_i, kind="composed"
                )
            )
            self.active_slot_idx = sid
            self.preferred_slot_idx = sid
            self._sync_model_active_ring_mask()
            self._last_operation = "wake_existing"
            self._grew_this_episode = False
            return True

        spec = commit_specs[winner.name]
        self.learner.restore(spec["snapshot"])
        old = self.learner.evaluate_old_behavior()
        if old["anchor_violations"] or not (old["r_old_drop"] <= self.cfg.utility.old_tolerance):
            return False
        self._last_operation = winner.operation
        self._grew_this_episode = winner.operation != "ogd_update"
        if self._grew_this_episode:
            kind = {"add_readout": "readout", "calibrate_dynamics": "dynamics", "grow_ring": "ring"}
            sid = self._get_or_register_composed_slot(
                ring_ids=tuple(spec["ring_ids"]), readout_idx=int(spec["readout_idx"]),
                dynamics_slot=int(spec["dynamics_slot"]), kind=kind[winner.operation],
            )
            self.active_slot_idx = self.preferred_slot_idx = sid
            self._sync_model_active_ring_mask()
        return True

    # ------------------------------------------------------------------
    # Accounting, Summaries, & Exact Nominal Equivalence Helper
    # ------------------------------------------------------------------

    def _current_total_bytes(self) -> int:
        probe_bytes = 0 if self._nominal_delta_probe is None else self._nominal_delta_probe.nbytes
        if self._motion_threshold is not None:
            probe_bytes += self._motion_threshold[0].nbytes + 8
        pending = self._pending_prediction
        return int(self.model.resident_bytes() + self.learner.storage_bytes + probe_bytes
                   + (pending.storage_bytes if pending is not None else 0))

    def get_state_summary(self) -> Dict[str, Any]:
        """Return strict state & resource summary matching ``continual_stream_v4.py`` contract."""
        cur_slot = self.slots[int(self.active_slot_idx)]
        total_bytes = self._current_total_bytes()
        added_bytes = max(0, total_bytes - self._base_bytes)
        added_params = max(0, int(self.model.parameter_count()) - self._base_params)
        return {
            "active_rings": int(len(cur_slot.ring_ids)),
            "active_ring_ids": list(cur_slot.ring_ids),
            "ephemeral_gauge_active": self._ephemeral_gauge is not None,
            "total_rings": int(self.model.n_rings),
            "active_slots": int(len(self.slots)),
            "active_slot_idx": int(self.active_slot_idx),
            "active_readouts": int(self.model.n_readout_slots),
            "active_gauges": int(self.model.n_dynamics_slots - 1),
            "base_bytes": int(self._base_bytes),
            "added_capacity_bytes": int(added_bytes),
            "total_runtime_bytes": int(total_bytes),
            "added_params": int(added_params),
            "last_operation": str(self._last_operation),
            "grew_this_episode": bool(self._grew_this_episode),
            "noise_rejected_this_episode": bool(self._noise_rejected_this_episode),
            "mid_episode_switches": int(self._mid_switches_total),
            "ogd_rank_total": int(self.learner.ogd.total_rank),
            "last_utility": float(self._last_utility),
            "last_ogd_max_abs_ip": float(self._last_ogd_max_abs_ip),
        }

    def make_policy(
        self,
        goal_obs: np.ndarray,
        *,
        pre_obs_seq: Optional[np.ndarray] = None,
        pre_act_seq: Optional[np.ndarray] = None,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Convenience closure wrapping ``reset_episode`` + ``act`` for standalone policy rollout checks."""
        self.reset_episode(goal_obs, pre_obs_seq=pre_obs_seq, pre_act_seq=pre_act_seq)

        def _pol(obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
            return self.act(obs, step_idx, prev_action)

        return _pol


@torch.no_grad()
def verify_autonomous_nominal_equivalence(
    controller: AutonomousMQRJEPAController,
    standalone_base: MQRJEPAGrowWorldModel,
    obs_trajs: Sequence[np.ndarray],
    act_trajs: Sequence[np.ndarray],
    goal_obs_list: Sequence[np.ndarray],
    *,
    pre_obs_seqs: Optional[Sequence[Optional[np.ndarray]]] = None,
    pre_act_seqs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Dict[str, float | bool]:
    """Verify bit-exact ``max_action_diff == 0.0`` when controller is routed to nominal Slot 0."""
    saved_slot = controller.active_slot_idx
    saved_pref = controller.preferred_slot_idx
    saved_mid = controller.cfg.allow_mid_episode_switch
    max_diff = 0.0
    n_steps = 0

    try:
        controller.preferred_slot_idx = 0
        controller.active_slot_idx = 0
        controller.cfg.allow_mid_episode_switch = False
        standalone_base.eval()
        dev, dt = _model_dev_dt(standalone_base)

        for i, (obs_tr, act_tr, g_obs) in enumerate(zip(obs_trajs, act_trajs, goal_obs_list)):
            pre_o = None if pre_obs_seqs is None else pre_obs_seqs[i]
            pre_a = None if pre_act_seqs is None else pre_act_seqs[i]
            controller.reset_episode(g_obs, pre_obs_seq=pre_o, pre_act_seq=pre_a)

            # Exact standalone base rollout matching _OnlineModelSession
            _, z_g = standalone_base.encode(torch.as_tensor(g_obs, device=dev, dtype=dt).view(1, -1), update_bn=False)
            st_base = standalone_base.reset_episode_memory(1, device=dev, dtype=dt)
            if pre_o is not None and len(pre_o) > 1:
                po_t = torch.as_tensor(pre_o, device=dev, dtype=dt)
                pa_t_all = torch.as_tensor(pre_a, device=dev, dtype=dt) if (pre_a is not None and len(pre_a) > 0) else None
                zeros_a = torch.zeros(1, standalone_base.cfg.action_dim, device=dev, dtype=dt)
                for tp in range(po_t.shape[0] - 1):
                    pa_s = zeros_a if (pa_t_all is None or tp == 0) else pa_t_all[min(tp - 1, pa_t_all.shape[0] - 1) : min(tp - 1, pa_t_all.shape[0] - 1) + 1]
                    _, _, st_base, _ = standalone_base.step_online_rings(po_t[tp : tp + 1], pa_s, st_base)

            pa_prev = np.zeros(standalone_base.cfg.action_dim, dtype=np.float32)
            for t in range(len(obs_tr)):
                a_ctrl = controller.act(obs_tr[t], t, pa_prev)
                o_t = torch.as_tensor(obs_tr[t], device=dev, dtype=dt).view(1, -1)
                pa_t = torch.as_tensor(pa_prev, device=dev, dtype=dt).view(1, -1)
                _, z_b, st_base, _ = standalone_base.step_online_rings(o_t, pa_t, st_base)
                a_base = standalone_base.act_direct(z_b, st_base.m_t, st_base.h_dyn, z_g, pa_t)[0].cpu().numpy().astype(np.float32)
                max_diff = max(max_diff, float(np.max(np.abs(a_ctrl - a_base))))
                n_steps += 1
                pa_prev = act_tr[t] if t < len(act_tr) else a_base
    finally:
        controller.active_slot_idx = saved_slot
        controller.preferred_slot_idx = saved_pref
        controller.cfg.allow_mid_episode_switch = saved_mid
        controller._sync_model_active_ring_mask()

    return {
        "max_action_diff": float(max_diff),
        "n_steps_checked": float(n_steps),
        "exact_zero_passed": bool(max_diff == 0.0),
    }


# ---------------------------------------------------------------------------
# Deterministic CPU Self-Test Suite
# ---------------------------------------------------------------------------


def _run_self_tests() -> Dict[str, Any]:
    """Run deterministic CPU unit tests covering every autonomous admission invariant."""
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=12,
        action_dim=2,
        enc_dim=16,
        latent_dim=8,
        hidden_dim=32,
        mem_dim=8,
        ring_dim=8,
        dyn_dim=4,
        ring_hidden_dim=12,
        projector_norm="hidden_batch",
        sigreg_num_proj=64,
    )
    base_model = MQRJEPAGrowWorldModel(cfg).eval()

    # Build clean synthetic nominal trajectories governed by smooth linear-in-state dynamics
    def _make_synth_ep(
        ep_seed: int,
        *,
        act_gain: float = 1.0,
        act_bias: Tuple[float, float] = (0.0, 0.0),
        rule_sign: float = 1.0,
        obs_noise_std: float = 0.0,
        act_noise_std: float = 0.0,
        t_len: int = 14,
        pre_len: int = 5,
        hidden_cue_bit: Optional[float] = None,
    ) -> Dict[str, Any]:
        r = np.random.default_rng(ep_seed)
        state = r.normal(0.0, 0.25, size=(12,)).astype(np.float32)
        if hidden_cue_bit is not None:
            # Make post-prefix state identical across opposite prefix cues (pure colliding-history test!)
            state = np.zeros(12, dtype=np.float32)
            state[0] = 0.10
            state[1] = -0.05
        goal = np.zeros(12, dtype=np.float32)
        goal[0] = 0.5
        pre_obs = []
        pre_act = []
        for t in range(pre_len):
            s_frame = state.copy()
            if hidden_cue_bit is not None and t == 1:
                s_frame[8] = float(hidden_cue_bit) * 1.2
                s_frame[9] = -float(hidden_cue_bit) * 1.2
            pre_obs.append(s_frame)
            a = np.array([0.15 * math.cos(t), 0.15 * math.sin(t)], dtype=np.float32)
            if t < pre_len - 1:
                pre_act.append(a)
                if hidden_cue_bit is None:
                    state = 0.92 * state
                    state[0] += 0.12 * a[0]
                    state[1] += 0.12 * a[1]
        obs_l, act_l, nxt_l, exp_l = [], [], [], []
        for _ in range(t_len):
            o_noisy = state + (r.normal(0.0, obs_noise_std, size=state.shape).astype(np.float32) if obs_noise_std > 0 else 0.0)
            if hidden_cue_bit is not None:
                a_exp = np.array([0.85 * float(hidden_cue_bit), -0.65 * float(hidden_cue_bit)], dtype=np.float32)
                # Blind pre-adaptation rollout executes neutral action (zero cue leakage into nav_obs/prev_a!)
                a_cmd = np.array([0.05, -0.04], dtype=np.float32)
            else:
                a_exp = np.clip(rule_sign * np.tanh((goal[:2] - state[:2]) * 1.6), -1.0, 1.0).astype(np.float32)
                a_cmd = np.clip(a_exp + r.normal(0.0, 0.05, size=2).astype(np.float32), -1.0, 1.0)
            a_exec = np.clip(
                act_gain * a_cmd + np.asarray(act_bias, dtype=np.float32)
                + (r.normal(0.0, act_noise_std, size=2).astype(np.float32) if act_noise_std > 0 else 0.0),
                -1.0,
                1.0,
            )
            nxt = 0.92 * state
            nxt[0] += 0.15 * a_exec[0]
            nxt[1] += 0.15 * a_exec[1]
            nxt_noisy = nxt + (r.normal(0.0, obs_noise_std, size=nxt.shape).astype(np.float32) if obs_noise_std > 0 else 0.0)
            obs_l.append(o_noisy)
            act_l.append(a_cmd)
            nxt_l.append(nxt_noisy)
            exp_l.append(a_exp)
            state = nxt
        return {
            "nav_obs": np.stack(obs_l + [nxt_l[-1]], axis=0),
            "nav_actions": np.stack(act_l, axis=0),
            "obs_traj": np.stack(obs_l, axis=0),
            "act_traj": np.stack(act_l, axis=0),
            "next_obs_traj": np.stack(nxt_l, axis=0),
            "expert_actions": np.stack(exp_l, axis=0),
            "goal_obs": goal,
            "obs_seq": np.stack(pre_obs, axis=0),
            "hist_actions": np.stack(pre_act, axis=0),
        }

    # Quick base pretraining on nominal synthetic episodes so P_phi & act_direct are calibrated
    nom_eps = [_make_synth_ep(100 + i) for i in range(16)]
    opt = torch.optim.AdamW(base_model.parameters(), lr=3e-3, weight_decay=1e-4)
    base_model.train()
    w_pre = OnlineWindowBatch.stack(
        [
            OnlineWindowBatch.from_trajectory(
                e["obs_traj"], e["act_traj"], e["next_obs_traj"], e["goal_obs"],
                pre_obs_seq=e["obs_seq"], pre_act_seq=e["hist_actions"], target_actions=e["expert_actions"],
            )
            for e in nom_eps[:10]
        ]
    )
    for _ in range(45):
        opt.zero_grad()
        loss, _ = base_model.compute_online_window_loss(
            w_pre.obs_seq, w_pre.act_seq, w_pre.goal_obs,
            target_act_seq=w_pre.target_act_seq, valid_mask=w_pre.valid_mask, control_mask=w_pre.control_mask,
        )
        loss.backward()
        opt.step()
    base_model.eval()
    standalone_ref = base_model.clone_model().eval()

    # 1) Zero pre-built bank check
    ctrl = AutonomousMQRJEPAController(base_model, AutonomousAdmissionConfig(seed=42))
    s0 = ctrl.get_state_summary()
    assert s0["active_slots"] == 1 and s0["active_rings"] == 1 and s0["active_gauges"] == 0, f"Prebuilt bank: {s0}"
    ctrl.calibrate_nominal(nom_eps[:8])

    # 2) Pure stochastic noise rejection (MUST refuse to grow, 0 feedback!)
    noise_fb_calls = 0
    noise_grew = 0
    for i in range(4):
        ne = _make_synth_ep(500 + i, obs_noise_std=0.45, act_noise_std=0.40)
        ctrl.reset_episode(ne["goal_obs"], pre_obs_seq=ne["obs_seq"], pre_act_seq=ne["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(ne["obs_traj"])):
            _ = ctrl.act(ne["obs_traj"][t], t, pa)
            ctrl.observe_transition(ne["obs_traj"][t], ne["act_traj"][t], ne["next_obs_traj"][t], {"step": t})
            pa = ne["act_traj"][t]

        def _fb_noise(e=ne) -> Dict[str, Any]:
            nonlocal noise_fb_calls
            noise_fb_calls += 1
            return {"expert_actions": e["expert_actions"]}

        res = ctrl.observe_episode_end(
            ne["obs_traj"], ne["act_traj"], ne["next_obs_traj"],
            goal_obs=ne["goal_obs"], pre_obs_seq=ne["obs_seq"], pre_act_seq=ne["hist_actions"],
            success=False, final_dist=0.5, feedback_oracle=_fb_noise,
        )
        noise_grew += int(res["grew_this_episode"])
    assert noise_grew == 0, f"False growth on pure noise: {noise_grew}"
    assert noise_fb_calls == 0, f"Wasted feedback on pure noise: {noise_fb_calls}"

    # 3) Dynamics shift calibration (Phase C: polarity flip + bias -> zero-feedback calibrate_dynamics!)
    dyn_fb_calls = 0
    dyn_ops = []
    for i in range(3):
        de = _make_synth_ep(600 + i, act_gain=-1.0, act_bias=(0.30, -0.25))
        ctrl.reset_episode(de["goal_obs"], pre_obs_seq=de["obs_seq"], pre_act_seq=de["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(de["obs_traj"])):
            _ = ctrl.act(de["obs_traj"][t], t, pa)
            ctrl.observe_transition(de["obs_traj"][t], de["act_traj"][t], de["next_obs_traj"][t], {"step": t})
            pa = de["act_traj"][t]

        def _fb_dyn(e=de) -> Dict[str, Any]:
            nonlocal dyn_fb_calls
            dyn_fb_calls += 1
            return {"expert_actions": e["expert_actions"]}

        res = ctrl.observe_episode_end(
            de["obs_traj"], de["act_traj"], de["next_obs_traj"],
            goal_obs=de["goal_obs"], pre_obs_seq=de["obs_seq"], pre_act_seq=de["hist_actions"],
            success=False, final_dist=0.4, feedback_oracle=_fb_dyn,
        )
        dyn_ops.append(res["last_operation"])
    assert ctrl.model.n_dynamics_slots >= 2, f"Expected online dynamics calibration, ops={dyn_ops}"
    assert dyn_fb_calls == 0, f"Expected 0 feedback on pure dynamics shift, got {dyn_fb_calls}"

    # 4) Behavioral rule shift (Phase B: sign flip -> add_readout without unnecessary ring growth!)
    ctrl.reset_episode_prior(0)
    ctrl._ep_window.clear()
    b_ops = []
    for i in range(4):
        be = _make_synth_ep(700 + i, rule_sign=-1.0)
        ctrl.reset_episode(be["goal_obs"], pre_obs_seq=be["obs_seq"], pre_act_seq=be["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(be["obs_traj"])):
            _ = ctrl.act(be["obs_traj"][t], t, pa)
            ctrl.observe_transition(be["obs_traj"][t], be["act_traj"][t], be["next_obs_traj"][t], {"step": t})
            pa = be["act_traj"][t]
        res = ctrl.observe_episode_end(
            be["obs_traj"], be["act_traj"], be["next_obs_traj"],
            goal_obs=be["goal_obs"], pre_obs_seq=be["obs_seq"], pre_act_seq=be["hist_actions"],
            success=False, final_dist=0.4, feedback_oracle=lambda e=be: {"expert_actions": e["expert_actions"]},
        )
        b_ops.append(res["last_operation"])
    assert ctrl.model.n_readout_slots >= 2, f"Expected add_readout on rule shift, ops={b_ops}"
    assert ctrl.model.n_rings == 1, f"Should NOT grow ring on linear-decodable rule shift, n_rings={ctrl.model.n_rings}"

    # 5) Revisit nominal -> wake_existing back to slot 0 with 0 growth!
    n_slots_before_rev = len(ctrl.slots)
    rev_ops = []
    for i in range(3):
        re = nom_eps[10 + i]
        ctrl.reset_episode(re["goal_obs"], pre_obs_seq=re["obs_seq"], pre_act_seq=re["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(re["obs_traj"])):
            _ = ctrl.act(re["obs_traj"][t], t, pa)
            ctrl.observe_transition(re["obs_traj"][t], re["act_traj"][t], re["next_obs_traj"][t], {"step": t})
            pa = re["act_traj"][t]
        res = ctrl.observe_episode_end(
            re["obs_traj"], re["act_traj"], re["next_obs_traj"],
            goal_obs=re["goal_obs"], pre_obs_seq=re["obs_seq"], pre_act_seq=re["hist_actions"],
            success=False, final_dist=0.4, feedback_oracle=lambda e=re: {"expert_actions": e["expert_actions"]},
        )
        rev_ops.append(res["last_operation"])
    assert len(ctrl.slots) == n_slots_before_rev, f"Unexpected growth on nominal revisit: {rev_ops}"
    assert ctrl.active_slot_idx == 0, f"Expected wake_existing to slot 0, got {ctrl.active_slot_idx}, ops={rev_ops}"

    # 6) Genuine colliding-history autonomous grow_ring (freeze Ring 0 input gates so h_0 collides on cue!)
    col_model = base_model.clone_model().eval()
    with torch.no_grad():
        # Force Ring 0 write/rot gates fully closed so h_0 is strictly blind to prefix cue -> genuine history collision!
        col_model.rings[0].wr_gate_head.weight.zero_()
        col_model.rings[0].wr_gate_head.bias.fill_(-10.0)
        col_model.rings[0].rot_gate_head.weight.zero_()
        col_model.rings[0].rot_gate_head.bias.fill_(-10.0)
    col_ref = col_model.clone_model().eval()
    ctrl_col = AutonomousMQRJEPAController(col_model, AutonomousAdmissionConfig(seed=77))
    ctrl_col.calibrate_nominal(nom_eps[:6])
    col_ops = []
    for i, cue in enumerate([1.0, -1.0, 1.0, -1.0]):
        ce = _make_synth_ep(800 + i, hidden_cue_bit=cue, pre_len=6, t_len=10)
        ctrl_col.reset_episode(ce["goal_obs"], pre_obs_seq=ce["obs_seq"], pre_act_seq=ce["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(ce["obs_traj"])):
            _ = ctrl_col.act(ce["obs_traj"][t], t, pa)
            ctrl_col.observe_transition(ce["obs_traj"][t], ce["act_traj"][t], ce["next_obs_traj"][t], {"step": t})
            pa = ce["act_traj"][t]
        res = ctrl_col.observe_episode_end(
            ce["obs_traj"], ce["act_traj"], ce["next_obs_traj"],
            goal_obs=ce["goal_obs"], pre_obs_seq=ce["obs_seq"], pre_act_seq=ce["hist_actions"],
            success=False, final_dist=0.5, feedback_oracle=lambda e=ce: {"expert_actions": e["expert_actions"]},
        )
        col_ops.append(res["last_operation"])
    assert ctrl_col.model.n_rings >= 2, f"Expected autonomous grow_ring on colliding histories, ops={col_ops}, diag={ctrl_col._last_decision_diag}"
    col_trial = next(c for c in ctrl_col._last_decision_diag["candidates"] if c["op"] == "grow_ring")
    assert col_trial["act_mse_gain"] > 0 and col_trial["pred_mse_gain"] >= 0
    assert ctrl_col._last_ogd_max_abs_ip <= 1e-6, f"OGD orthogonality violated: {ctrl_col._last_ogd_max_abs_ip}"

    # Verify colliding-history revisit wakes the grown ring slot with 0 new growth!
    n_rings_after_col = ctrl_col.model.n_rings
    n_slots_after_col = len(ctrl_col.slots)
    ctrl_col.reset_episode_prior(0)
    ctrl_col._ep_window.clear()
    col_rev_ops = []
    for i, cue in enumerate([1.0, -1.0]):
        ce = _make_synth_ep(850 + i, hidden_cue_bit=cue, pre_len=6, t_len=10)
        ctrl_col.reset_episode(ce["goal_obs"], pre_obs_seq=ce["obs_seq"], pre_act_seq=ce["hist_actions"])
        pa = np.zeros(2, dtype=np.float32)
        for t in range(len(ce["obs_traj"])):
            _ = ctrl_col.act(ce["obs_traj"][t], t, pa)
            ctrl_col.observe_transition(ce["obs_traj"][t], ce["act_traj"][t], ce["next_obs_traj"][t], {"step": t})
            pa = ce["act_traj"][t]
        res = ctrl_col.observe_episode_end(
            ce["obs_traj"], ce["act_traj"], ce["next_obs_traj"],
            goal_obs=ce["goal_obs"], pre_obs_seq=ce["obs_seq"], pre_act_seq=ce["hist_actions"],
            success=False, final_dist=0.5, feedback_oracle=lambda e=ce: {"expert_actions": e["expert_actions"]},
        )
        col_rev_ops.append(res["last_operation"])
    assert ctrl_col.model.n_rings == n_rings_after_col and len(ctrl_col.slots) == n_slots_after_col, (
        f"Unexpected growth on colliding-history revisit: {col_rev_ops}"
    )

    assert ctrl_col.active_slot_idx > 0 and "wake_existing" in col_rev_ops, (
        f"Colliding-history revisit failed to wake its learned slot: {col_rev_ops}"
    )

    # 7) Mid-episode sudden physics switch (known shift + paired nominal no-switch control!)
    ctrl.reset_episode_prior(0)
    # 7a) Paired no-switch nominal control -> 0% false alarm!
    ctrl_ep = nom_eps[14]
    ctrl.reset_episode(ctrl_ep["goal_obs"], pre_obs_seq=ctrl_ep["obs_seq"], pre_act_seq=ctrl_ep["hist_actions"])
    pa = np.zeros(2, dtype=np.float32)
    no_switch_fa = False
    for t in range(len(ctrl_ep["obs_traj"])):
        _ = ctrl.act(ctrl_ep["obs_traj"][t], t, pa)
        td = ctrl.observe_transition(ctrl_ep["obs_traj"][t], ctrl_ep["act_traj"][t], ctrl_ep["next_obs_traj"][t], {"step": t})
        if td["active_slot_idx"] != 0:
            no_switch_fa = True
        pa = ctrl_ep["act_traj"][t]
    assert not no_switch_fa, "False alarm on nominal no-switch control episode!"

    # 7b) Live mid-episode switch at t_switch=6 -> nominal before, dynamics slot after!
    sw_nom = _make_synth_ep(910, t_len=16)
    sw_shift = _make_synth_ep(911, act_gain=-1.0, act_bias=(0.30, -0.25), t_len=16)
    ctrl.reset_episode(sw_nom["goal_obs"], pre_obs_seq=sw_nom["obs_seq"], pre_act_seq=sw_nom["hist_actions"])
    pa = np.zeros(2, dtype=np.float32)
    pre_sw_fa = False
    post_sw_detected = False
    for t in range(16):
        src = sw_nom if t < 6 else sw_shift
        a = ctrl.act(src["obs_traj"][t], t, pa)
        td = ctrl.observe_transition(src["obs_traj"][t], src["act_traj"][t], src["next_obs_traj"][t], {"step": t})
        if t < 6 and td["active_slot_idx"] != 0:
            pre_sw_fa = True
        if t >= 6 and (td["switched"] or td["active_slot_idx"] != 0):
            post_sw_detected = True
        pa = src["act_traj"][t]
    assert not pre_sw_fa, "Pre-switch false alarm before t_switch!"
    assert post_sw_detected, "Failed to detect live mid-episode dynamics switch!"

    # 8) Bit-exact 0.0 nominal equivalence AFTER growing rings, readouts, & gauges!
    nom_eq = verify_autonomous_nominal_equivalence(
        ctrl_col,
        col_ref,
        [e["obs_traj"] for e in nom_eps[12:15]],
        [e["act_traj"] for e in nom_eps[12:15]],
        [e["goal_obs"] for e in nom_eps[12:15]],
        pre_obs_seqs=[e["obs_seq"] for e in nom_eps[12:15]],
        pre_act_seqs=[e["hist_actions"] for e in nom_eps[12:15]],
    )
    assert nom_eq["exact_zero_passed"], f"Nominal equivalence broken: {nom_eq}"

    all_lat = list(ctrl.adapt_ms_history) + list(ctrl_col.adapt_ms_history)
    p95_ms = float(np.percentile(all_lat, 95)) if all_lat else 0.0
    assert p95_ms < 500.0, f"CPU adapt_ms_p95 exceeded 500ms budget: {p95_ms:.1f} ms"

    return {
        "zero_prebuilt_ok": True,
        "noise_grew": int(noise_grew),
        "noise_fb_calls": int(noise_fb_calls),
        "dyn_ops": dyn_ops,
        "b_ops": b_ops,
        "rev_ops": rev_ops,
        "col_ops": col_ops,
        "col_rev_ops": col_rev_ops,
        "col_ring_act_mse_gain": col_trial["act_mse_gain"],
        "col_ring_pred_mse_gain": col_trial["pred_mse_gain"],
        "col_readout_path_only": col_trial["readout_path_only"],
        "n_rings_col": int(ctrl_col.model.n_rings),
        "n_readouts": int(ctrl.model.n_readout_slots),
        "n_dynamics_slots": int(ctrl.model.n_dynamics_slots),
        "mid_switch_detected": bool(post_sw_detected),
        "no_switch_false_alarm": bool(no_switch_fa),
        "nominal_max_action_diff": float(nom_eq["max_action_diff"]),
        "adapt_ms_p95": round(p95_ms, 2),
        "all_passed": True,
    }


__all__ = [
    "AdmissionUtilityWeights",
    "AutonomousAdmissionConfig",
    "AutonomousMQRJEPAController",
    "CandidateReport",
    "RegimeSlot",
    "compute_candidate_utility",
    "diagnose_predictability_vs_noise",
    "diagnose_ring_decodability_and_collision",
    "fit_dynamics_slot_self_supervised",
    "verify_autonomous_nominal_equivalence",
]


if __name__ == "__main__":
    summary = _run_self_tests()
    print("[grow_admission self-test PASS]", summary)

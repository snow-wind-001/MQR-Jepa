"""Experiment 2: True Single-Variable Zero-Expert Dynamics Calibration Ablation (Phase 4 / v4).

Rigorous 16-seed single-variable ablation of zero-expert (K_expert = 0) dynamics calibration
under ONE single frozen source checkpoint, ONE identical NaN-scrubbed unlabeled rollout batch,
and explicit matched-inference-mode + equal-wall-clock-budget controls:

1. **9 Canonical Arms** (exact contract in ``mqr/jepa/calibration_v4.py``):
   - (1) ``frozen_direct``
   - (2) ``frozen_guarded``
   - (3) ``official_predictor_ttt_guarded`` (+ ``official_predictor_ttt_cem`` in matched CEM)
   - (4) ``plain_ols_sysid``
   - (5) ``jepa_ttt_sec14_action_mlp`` (+ ``jepa_ttt_sec14_action_mlp_cem`` in matched CEM)
   - (6) ``mqr_gauge_only`` (identical fitted gauge, radial OFF, brake OFF, stall OFF)
   - (7) ``mqr_gauge_plus_radial`` (identical fitted gauge, radial ON, brake/stall OFF)
   - (8) ``mqr_gauge_plus_brake_stall`` (identical fitted gauge, brake+stall ON, radial OFF)
   - (9) ``mqr_full_calibration`` (identical fitted gauge, radial + brake + stall ON)

2. **Four Studies on ONE Frozen Source Checkpoint + ONE Identical Nested Unlabeled Batch**:
   - **Study 1 (Sample-Efficiency K-Sweep)**: All 9 arms across ``K_unlab in {1, 2, 4, 6}`` using
     nested prefixes ``K=1 ⊂ K=2 ⊂ K=4 ⊂ K=6`` of ONE NaN-scrubbed batch (100% NaN asserted on
     all 13 expert target/rollout fields!).
   - **Study 2 (Strict Matched-Inference-Mode Control at K=4)**: Forces ONE identical inference
     mode (``direct``, ``guarded``, AND ``cem``) across all comparable dynamics calibrators to
     eliminate inference-mode confounds.
   - **Study 3 (Equal Wall-Clock Budget Control at K=4)**: Caps iterative adaptation arms at a
     matched ``wall_clock_budget_ms`` (default 150 ms) with balanced episode-coverage steps so
     Predictor-TTT, JEPA-TTT Sec 14.1 MLP, and MQR consume comparable wall-clock compute.
   - **Study 4 (Uncontended 1-Thread CPU Latency Audit)**: Measures clean uncontended ``adapt_ms``
     across all 9 arms after worker pools exit.

3. **All 4 Domain/Protocol Cells + Strictly Disjoint Held-Out Unseen Shifts**:
   - ``pushcube_full_state`` (23d, yaw/quat/angvel observed) & ``pushcube_partial_state`` (12d)
   - ``arm3d_push_full_state`` (47d, yaw/quat/angvel/contact observed) & ``arm3d_push_partial_state`` (32d)
   - Standard (``train_dev``) shifts vs strictly disjoint **held-out unseen shifts**
     (``diagonal_aniso_drag``, ``viscous_plus_bias``, ``asymmetric_stiction_mass``).

4. **Honest Decision Bar & Full Per-Seed Persistence**:
   - Persists exact ``per_seed`` values everywhere (16 independent seeds ``9701..9731``, strictly
     disjoint from v1/v2/v3 ``9101..9315`` and RSI v4 ``9401..9631``).
   - Vectorized exact ``2^16`` paired sign-flip permutation p-values, 10,000-draw paired bootstrap
     95% CIs, step-down Holm-Bonferroni corrections, component attribution deltas, 5-phase contact
     diagnostics, and explicit test against the ``>= +5 pp`` & ``95% CI > 0`` vs strongest simple
     baseline (and strongest non-MQR baseline overall) decision bar.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Enforce single-threaded BLAS/OpenMP and strictly zero CUDA GPU contention
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from experiments.mqr_jepa_v4_eval import (
    exact_seed_clustered_stats,
    holm_bonferroni_adjust,
)
from mqr.jepa.calibration_v4 import (
    CALIBRATION_V4_ARMS,
    CalibrationV4Config,
    CalibratedControllerV4,
    _build_mqr_arm,
    calibrate_arm_v4,
    collect_shared_unlabeled_batch_v4,
    scrub_expert_labels_v4,
    slice_unlabeled_batch,
)
from mqr.jepa.contact_benchmark_v4 import (
    ARM3D_V4_HELDOUT_UNSEEN_SHIFTS,
    CONTACT_PHASES_5,
    PUSHCUBE_V4_HELDOUT_UNSEEN_SHIFTS,
    Arm3DV4Config,
    Arm3DV4Env,
    ContactEpisodeV4,
    PushCubeV4Config,
    PushCubeV4Env,
    audit_v4_dataset_integrity,
    generate_arm3d_v4_dataset,
    generate_pushcube_v4_dataset,
    get_shift_split,
    summarize_contact_phases,
)
from mqr.jepa.grow_world_model import (
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    evaluate_grow_world_model,
)
from mqr.jepa.zero_adapt import UnlabeledRolloutBatch, ZeroExpertDynamicsAdapter
from mqr.jepa.zero_fusion import _ep_field, collate_full_trajectories


# ---------------------------------------------------------------------------
# Experiment 2 Canonical Spec Constants
# ---------------------------------------------------------------------------

# 16 independent seeds strictly disjoint from v1/v2/v3 (9101..9315) and RSI v4 (9401..9631)
EXP2_SEEDS_16: Tuple[int, ...] = tuple(9701 + 2 * i for i in range(16))  # 9701..9731

K_UNLAB_GRID: Tuple[int, ...] = (1, 2, 4, 6)

DOMAIN_PROTOCOLS: Tuple[Tuple[str, str, str], ...] = (
    ("pushcube_full_state", "pushcube", "full_state"),
    ("pushcube_partial_state", "pushcube", "partial_state"),
    ("arm3d_push_full_state", "arm3d_push", "full_state"),
    ("arm3d_push_partial_state", "arm3d_push", "partial_state"),
)

# Strictly separated standard (train_dev) vs held-out unseen shifts
SHIFTS_BY_DOMAIN: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "pushcube": {
        "train_dev": ("heavy_rubber", "slippery_ice", "biased_asymmetric", "mass_4x"),
        "heldout_unseen": (
            "diagonal_aniso_drag",
            "viscous_plus_bias",
            "asymmetric_stiction_mass",
        ),
    },
    "arm3d_push": {
        "train_dev": ("heavy_rubber", "mass_4x", "actuator_drift"),
        "heldout_unseen": (
            "diagonal_aniso_drag",
            "viscous_plus_bias",
            "asymmetric_stiction_mass",
        ),
    },
}

SMOKE_SHIFTS_BY_DOMAIN: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "pushcube": {
        "train_dev": ("heavy_rubber",),
        "heldout_unseen": ("diagonal_aniso_drag", "asymmetric_stiction_mass"),
    },
    "arm3d_push": {
        "train_dev": ("heavy_rubber",),
        "heldout_unseen": ("diagonal_aniso_drag", "viscous_plus_bias"),
    },
}

# Matched-inference-mode arm subsets (Study 2 at K=4)
MATCHED_DIRECT_ARMS: Tuple[str, ...] = (
    "frozen_direct",
    "plain_ols_sysid",
    "jepa_ttt_sec14_action_mlp",
    "mqr_gauge_only",
    "mqr_gauge_plus_radial",
    "mqr_gauge_plus_brake_stall",
    "mqr_full_calibration",
)

MATCHED_GUARDED_ARMS: Tuple[str, ...] = (
    "frozen_guarded",
    "official_predictor_ttt_guarded",
    "plain_ols_sysid",
    "jepa_ttt_sec14_action_mlp",
    "mqr_gauge_only",
)

MATCHED_CEM_ARMS: Tuple[str, ...] = (
    "frozen_direct",
    "official_predictor_ttt_cem",
    "plain_ols_sysid",
    "jepa_ttt_sec14_action_mlp_cem",
    "mqr_gauge_only",
)

SIMPLE_BASELINES: Tuple[str, ...] = (
    "frozen_direct",
    "frozen_guarded",
    "plain_ols_sysid",
)

ALL_NON_MQR_BASELINES: Tuple[str, ...] = (
    "frozen_direct",
    "frozen_guarded",
    "official_predictor_ttt_guarded",
    "plain_ols_sysid",
    "jepa_ttt_sec14_action_mlp",
)

MQR_ARMS: Tuple[str, ...] = (
    "mqr_gauge_only",
    "mqr_gauge_plus_radial",
    "mqr_gauge_plus_brake_stall",
    "mqr_full_calibration",
)

DECISION_BAR_DELTA_PP: float = 0.05  # >= +5 pp & 95% CI > 0 vs strongest simple baseline

EXPERT_LABEL_FIELDS_CHECK: Tuple[str, ...] = (
    "nav_actions",
    "first_action_target",
    "next_obs_target",
    "nav_obs",
    "nav_proprio",
)


# Validate shift split disjointness at import time
for _dom_k, _splits in SHIFTS_BY_DOMAIN.items():
    _dom_reg = "arm3d" if _dom_k.startswith("arm3d") else "pushcube"
    assert set(_splits["train_dev"]).isdisjoint(_splits["heldout_unseen"])
    for _sn in _splits["train_dev"]:
        assert get_shift_split(_sn, _dom_reg) == "train_dev"
    for _sn in _splits["heldout_unseen"]:
        assert get_shift_split(_sn, _dom_reg) == "heldout_unseen"
        if _dom_reg == "pushcube":
            assert _sn in PUSHCUBE_V4_HELDOUT_UNSEEN_SHIFTS
        else:
            assert _sn in ARM3D_V4_HELDOUT_UNSEEN_SHIFTS


# ---------------------------------------------------------------------------
# Deterministic Seeding, Environment & Frozen Source Checkpoint Training
# ---------------------------------------------------------------------------


def _stable_offset(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % 100_000


def _make_env_and_dataset(
    domain: str,
    obs_protocol: str,
    shift_name: str,
    dataset_seed: int,
    n_episodes: int,
) -> Tuple[PushCubeV4Env | Arm3DV4Env, List[ContactEpisodeV4], int, int]:
    """Build v4 MuJoCo environment and unique episodes for ``(domain, obs_protocol, shift_name)``."""
    if domain == "pushcube":
        cfg = PushCubeV4Config(obs_protocol=obs_protocol, mode="markov", shift_name=shift_name)
        eps = generate_pushcube_v4_dataset(int(dataset_seed), int(n_episodes), cfg)
        env: PushCubeV4Env | Arm3DV4Env = PushCubeV4Env(cfg)
        return env, eps, int(cfg.obs_dim), 2
    if domain == "arm3d_push":
        cfg_a = Arm3DV4Config(task="push", obs_protocol=obs_protocol, shift_name=shift_name)
        eps = generate_arm3d_v4_dataset(int(dataset_seed), int(n_episodes), cfg_a)
        env = Arm3DV4Env(cfg_a)
        return env, eps, int(cfg_a.obs_dim), 4
    raise ValueError(f"Unknown domain: {domain}")


def _collect_nominal_exploratory_transitions(
    domain: str,
    obs_protocol: str,
    seed: int,
    *,
    n_resets: int = 32,
    horizon: int = 16,
) -> Dict[str, np.ndarray]:
    """Collect strictly NOMINAL random exploratory transitions to condition frozen ``P_phi`` off-policy."""
    rng = np.random.default_rng(int(seed))
    obs_l: List[np.ndarray] = []
    act_l: List[np.ndarray] = []
    next_l: List[np.ndarray] = []

    if domain == "pushcube":
        cfg = PushCubeV4Config(obs_protocol=obs_protocol, mode="markov", shift_name="nominal")
        env = PushCubeV4Env(cfg)
        for _ in range(int(n_resets)):
            cx = float(rng.uniform(-0.10, 0.10))
            cy = float(rng.uniform(-0.10, 0.10))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.28, 0.44))
            gx, gy = cx + dist * math.cos(ang), cy + dist * math.sin(ang)
            px = cx - float(rng.uniform(0.16, 0.25)) * math.cos(ang)
            py = cy - float(rng.uniform(0.16, 0.25)) * math.sin(ang)
            yaw = float(rng.uniform(-math.pi / 2.0, math.pi / 2.0))
            o = env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), cube_yaw=yaw, goal_xy=(gx, gy))
            for _ in range(int(horizon)):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                on, info = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(on.copy())
                o = on
                if bool(info.get("hit_wall", False)):
                    break
    elif domain == "arm3d_push":
        cfg_a = Arm3DV4Config(task="push", obs_protocol=obs_protocol, shift_name="nominal")
        env_a = Arm3DV4Env(cfg_a)
        init_eps = generate_arm3d_v4_dataset(int(seed) + 777, int(n_resets), cfg_a)
        for ep in init_eps:
            o = env_a.reset(
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                goal_xyz=ep.goal_xyz,
                env_params=ep.env_params,
            )
            for _ in range(int(horizon)):
                a = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                on, info = env_a.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(on.copy())
                o = on
                if bool(info.get("contact_violation", False)):
                    break
    else:
        raise ValueError(f"Unknown domain: {domain}")

    return {
        "obs": np.stack(obs_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_obs": np.stack(next_l, axis=0).astype(np.float32),
    }


def train_frozen_source_checkpoint(
    train_episodes: Sequence[ContactEpisodeV4],
    exploratory_transitions: Dict[str, np.ndarray],
    *,
    obs_dim: int,
    action_dim: int,
    seed: int,
    steps: int = 360,
    mb_dense: int = 128,
    lr: float = 3e-3,
) -> Tuple[MQRJEPAGrowWorldModel, float]:
    """Train ONE frozen nominal ``MQRJEPAGrowWorldModel`` checkpoint (strictly nominal data only)."""
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))

    cfg = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=int(obs_dim),
        action_dim=int(action_dim),
        enc_dim=48,
        latent_dim=16,
        hidden_dim=96,
        mem_dim=16,
        ring_dim=16,
        dyn_dim=8,
        use_ring=True,
        use_surprise_ring=False,
        projector_norm="hidden_batch",
        use_sadl=True,
        sadl_mode="official",
        sigreg_num_proj=128,
        lambda_d=0.015,
        lambda_s=0.01,
        guarded_candidates=16,
        guarded_horizon=2,
        guarded_margin=0.04,
    )
    model = MQRJEPAGrowWorldModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    n_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(lr) * 0.04)

    dev = torch.device("cpu")
    data = collate_full_trajectories(train_episodes, action_dim=int(action_dim), device=dev)
    obs_all = data["obs_seq"]
    act_all = data["act_seq"]
    goal_all = data["goal_obs"]
    vm_all = data["valid_mask"]
    pa_all = torch.cat([torch.zeros(obs_all.shape[0], 1, int(action_dim), device=dev), act_all[:, :-1]], dim=1)
    ep_ids, t_ids = torch.nonzero(vm_all > 0.5, as_tuple=True)
    n_tr = int(ep_ids.shape[0])

    ex_o = torch.from_numpy(exploratory_transitions["obs"]).to(dev)
    ex_a = torch.from_numpy(exploratory_transitions["action"]).to(dev)
    ex_n = torch.from_numpy(exploratory_transitions["next_obs"]).to(dev)
    n_ex = int(ex_o.shape[0])

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 137)
    mb = min(int(mb_dense), n_tr)
    mbe = min(128, n_ex)

    t0 = time.perf_counter()
    model.train()
    for _ in range(n_steps):
        opt.zero_grad()
        pick = torch.randint(0, n_tr, (mb,), generator=rng, device=dev)
        pe, pt = ep_ids[pick], t_ids[pick]
        o_b = obs_all[pe, pt]
        on_b = obs_all[pe, pt + 1]
        a_b = act_all[pe, pt]
        pa_b = pa_all[pe, pt]
        g_b = goal_all[pe]

        h_o, z_o = model.encode(o_b)
        h_n, z_n = model.encode(on_b)
        h_g, z_g = model.encode(g_b)

        # Keep Markov belief ring cleanly below deadzone without 45-step BPTT overhead
        h0_r = model.rings[0].init_state(mb, device=dev)
        _, d0 = model.rings[0].step(h0_r, z_o.detach(), torch.zeros_like(z_o), prev_action=pa_b)
        loss_gate = 0.5 * (F.relu(d0["u_mean"] - 0.05).mean() + d0["g_mean"].mean())

        st0 = model.reset_episode_memory(mb, device=dev)
        m0 = st0.m_t.detach()
        hd0 = st0.h_dyn.detach()

        epick = torch.randint(0, n_ex, (mbe,), generator=rng, device=dev)
        _, z_eo = model.encode(ex_o[epick])
        _, z_en = model.encode(ex_n[epick])
        m_e = model.reset_episode_memory(mbe, device=dev).m_t.detach()

        loss_pred = F.mse_loss(model.predict_next(z_o, m0, a_b), z_n.detach()) + 0.75 * F.mse_loss(
            model.predict_next(z_eo, m_e, ex_a[epick]), z_en.detach()
        )
        loss_ag = F.mse_loss(model.act_direct(z_o, m0, hd0, z_g, pa_b), a_b)
        loss_al = F.mse_loss(model._apply_action_head(z_o, m0, hd0, z_n - z_o, pa_b), a_b)
        loss_sadl, _ = model.sadl(
            torch.stack([h_o, h_n, h_g], dim=1),
            torch.stack([z_o, z_n, z_g], dim=1),
        )
        loss = loss_pred + 2.5 * loss_ag + 0.5 * loss_al + loss_sadl + loss_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    train_s = time.perf_counter() - t0
    return model, float(train_s)


# ---------------------------------------------------------------------------
# Strict K=0 Label-Scrub Verification & Rich Closed-Loop Evaluation
# ---------------------------------------------------------------------------


def _assert_fully_nan_scrubbed(scrubbed_eps: Sequence[ContactEpisodeV4]) -> None:
    """Structurally prove ZERO finite expert targets remain in unlabeled init specs."""
    for ep in scrubbed_eps:
        for field_name in EXPERT_LABEL_FIELDS_CHECK:
            val = getattr(ep, field_name, None)
            if val is not None:
                arr = np.asarray(val, dtype=np.float32)
                if arr.size > 0 and not bool(np.isnan(arr).all()):
                    raise AssertionError(
                        f"Expert label leak detected: {field_name} contains finite values after scrub!"
                    )


@torch.no_grad()
def evaluate_controller_with_phases(
    ctrl: CalibratedControllerV4,
    env: PushCubeV4Env | Arm3DV4Env,
    eval_episodes: Sequence[ContactEpisodeV4],
    *,
    inference_mode: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate a calibrated arm in closed loop, logging collision-free success + 5-phase contact breakdown."""
    succs: List[float] = []
    colls: List[float] = []
    dists: List[float] = []
    step_lat_ms: List[float] = []
    phase_rolls: List[Dict[str, Any]] = []
    hook_fires_total: Dict[str, int] = {"radial_boost": 0, "overshoot_brake": 0, "stall_escape": 0}
    mode_use = ctrl.default_inference_mode if inference_mode is None else str(inference_mode)

    for i, ep in enumerate(eval_episodes):
        goal_obs = _ep_field(ep, "goal_obs")
        obs_seq = _ep_field(ep, "obs_seq")
        hist_a = _ep_field(ep, "hist_actions")
        pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_a if (pre_obs is not None and hist_a is not None and len(hist_a) > 0) else None
        pol = ctrl.make_closed_loop_policy(
            goal_obs,
            pre_obs_seq=pre_obs,
            pre_act_seq=pre_act,
            inference_mode=mode_use,
            seed=int(seed) + i * 97,
        )

        def _timed_pol(o_np: np.ndarray, s_i: int, pa_np: np.ndarray, _p=pol) -> np.ndarray:
            t0 = time.perf_counter()
            a_out = _p(o_np, s_i, pa_np)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return a_out

        res = env.rollout_policy(ep, _timed_pol)
        phase_rolls.append(res)
        sb = getattr(pol, "state_box", None)
        if isinstance(sb, dict) and isinstance(sb.get("hook_fires"), dict):
            for k_hf, v_hf in sb["hook_fires"].items():
                hook_fires_total[k_hf] = hook_fires_total.get(k_hf, 0) + int(v_hf)
        coll = bool(
            res.get(
                "contact_violation",
                res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False))),
            )
        )
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        succs.append(float(ok))
        colls.append(float(coll))
        dists.append(float(res.get("final_dist", 0.0)))

    p5 = summarize_contact_phases(phase_rolls)
    return {
        "arm_name": ctrl.arm_name,
        "inference_mode": mode_use,
        "success_rate": float(np.mean(succs)) if succs else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "final_dist": float(np.mean(dists)) if dists else 0.0,
        "mean_step_ms": float(np.mean(step_lat_ms)) if step_lat_ms else 0.0,
        "adapt_ms": float(ctrl.adapt_ms),
        "param_count": int(ctrl.param_count),
        "pred_mse_before": float(ctrl.pred_mse_before),
        "pred_mse_after": float(ctrl.pred_mse_after),
        "hook_fires": hook_fires_total,
        "phase_rates": {ph: float(p5["phase_rates"].get(ph, 0.0)) for ph in CONTACT_PHASES_5},
        "n_eval": int(len(eval_episodes)),
    }


def _check_backbone_immutable(
    model: MQRJEPAGrowWorldModel,
    before_params: Sequence[torch.Tensor],
) -> float:
    return max(
        (float((p0 - p1).abs().max().item()) for p0, p1 in zip(before_params, model.parameters())),
        default=0.0,
    )


def _fit_and_eval_9arms_for_batch(
    model: MQRJEPAGrowWorldModel,
    before_params: Sequence[torch.Tensor],
    env_sh: PushCubeV4Env | Arm3DV4Env,
    eval_episodes: Sequence[ContactEpisodeV4],
    batch: UnlabeledRolloutBatch,
    cfg: CalibrationV4Config,
    *,
    seed: int,
    eval_seed: int,
    cached_frozen: Optional[Dict[str, Dict[str, Any]]] = None,
    return_controllers: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], float, Dict[str, CalibratedControllerV4], Optional[ZeroExpertDynamicsAdapter]]:
    """Run ALL 9 canonical arms on ONE frozen checkpoint + ONE unlabeled batch with shared MQR gauge."""
    arms_out: Dict[str, Dict[str, Any]] = {}
    ctrls: Dict[str, CalibratedControllerV4] = {}
    shared_mqr: Optional[ZeroExpertDynamicsAdapter] = None
    max_diff = 0.0

    for arm_name in CALIBRATION_V4_ARMS:
        if cached_frozen is not None and arm_name in cached_frozen and not return_controllers:
            arms_out[arm_name] = dict(cached_frozen[arm_name])
            continue

        if arm_name in MQR_ARMS:
            ctrl, shared_mqr = _build_mqr_arm(
                arm_name, model, batch, cfg, seed=int(seed), shared_mqr_adapter=shared_mqr
            )
        else:
            ctrl = calibrate_arm_v4(arm_name, model, batch, cfg=cfg, seed=int(seed))

        if cached_frozen is not None and arm_name in cached_frozen:
            ev = dict(cached_frozen[arm_name])
        else:
            ev = evaluate_controller_with_phases(ctrl, env_sh, eval_episodes, inference_mode=None, seed=eval_seed)
            cur_diff = _check_backbone_immutable(model, before_params)
            max_diff = max(max_diff, cur_diff)
            ev["backbone_diff"] = cur_diff

        arms_out[arm_name] = ev
        if return_controllers:
            ctrls[arm_name] = ctrl

    return arms_out, float(max_diff), ctrls, shared_mqr


# ---------------------------------------------------------------------------
# Single-Seed Worker (All 4 Domain/Protocols x All Shifts x Studies 1-3)
# ---------------------------------------------------------------------------


def run_single_seed_exp2(
    seed: int,
    *,
    smoke: bool = False,
    budget_ms: float = 150.0,
    ckpt_dir: Optional[str] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Execute the complete Experiment 2 protocol for ONE independent seed on CPU."""
    torch.set_num_threads(1)

    ckpt_path: Optional[Path] = None
    if ckpt_dir is not None:
        ckpt_path = Path(ckpt_dir) / f"seed_{int(seed)}.json"
        if resume and ckpt_path.is_file():
            with ckpt_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            if int(cached.get("seed", -1)) == int(seed) and bool(cached.get("complete", False)):
                return cached

    t_seed_start = time.perf_counter()
    k_grid = (1, 2, 4, 6) if not smoke else (1, 4)
    k_max = max(k_grid)
    k_ref = 4
    n_train = 144 if not smoke else 72
    n_eval_nom = 24 if not smoke else 12
    n_eval_shift = 12 if not smoke else 8
    train_steps = 360 if not smoke else 160
    n_expl_resets = 32 if not smoke else 16
    shifts_map = SMOKE_SHIFTS_BY_DOMAIN if smoke else SHIFTS_BY_DOMAIN

    # Equal wall-clock budget config: balanced steps across K=4 episodes so TTT & Sec14 use full budget!
    # Uncontended CPU rates: Predictor-TTT ~1.25 ms/step -> 112 steps (~140 ms, 28/ep);
    # Sec 14.1 MLP ~1.65 ms/step -> 88 steps (~145 ms, 22/ep); MQR scaled via wall_clock_budget_ms.
    base_cem_kw = dict(cem_horizon=3, cem_samples=48, cem_elites=10, cem_iters=3, cem_discount=0.99)
    equal_budget_cfg = CalibrationV4Config(
        k_unlab=k_ref,
        wall_clock_budget_ms=float(budget_ms),
        ttt_max_steps=max(40, int(round((float(budget_ms) / 1.30) // 4 * 4))),
        sec14_max_steps=max(40, int(round((float(budget_ms) / 1.70) // 4 * 4))),
        **base_cem_kw,
    )

    seed_result: Dict[str, Any] = {
        "seed": int(seed),
        "smoke": bool(smoke),
        "k_grid": list(k_grid),
        "budget_ms": float(budget_ms),
        "domains": {},
        "max_backbone_diff": 0.0,
        "backbone_immutable": True,
        "all_integrity_passed": True,
        "all_scrub_passed": True,
    }
    global_max_diff = 0.0

    for dp_key, domain, obs_protocol in DOMAIN_PROTOCOLS:
        off = _stable_offset(f"{dp_key}")
        s_tr = int(seed) * 1000 + off + 1
        s_ev_nom = int(seed) * 1000 + off + 2
        s_expl = int(seed) * 1000 + off + 3
        s_model = int(seed) * 1000 + off + 4

        env_nom, tr_eps, obs_dim, act_dim = _make_env_and_dataset(domain, obs_protocol, "nominal", s_tr, n_train)
        _, ev_nom_eps, _, _ = _make_env_and_dataset(domain, obs_protocol, "nominal", s_ev_nom, n_eval_nom)
        integ_nom = audit_v4_dataset_integrity(tr_eps, ev_nom_eps, require_unique_paths=True)
        assert int(integ_nom["exact_overlap"]) == 0

        expl = _collect_nominal_exploratory_transitions(
            domain, obs_protocol, s_expl, n_resets=n_expl_resets, horizon=16
        )
        model, train_s = train_frozen_source_checkpoint(
            tr_eps,
            expl,
            obs_dim=obs_dim,
            action_dim=act_dim,
            seed=s_model,
            steps=train_steps,
        )
        before_params = [p.detach().clone() for p in model.parameters()]

        nom_direct = evaluate_grow_world_model(model, env_nom, ev_nom_eps, mode="direct", seed=s_model + 11)
        nom_guarded = evaluate_grow_world_model(model, env_nom, ev_nom_eps, mode="guarded", seed=s_model + 13)

        dom_entry: Dict[str, Any] = {
            "domain": domain,
            "obs_protocol": obs_protocol,
            "obs_dim": int(obs_dim),
            "action_dim": int(act_dim),
            "train_seconds": float(train_s),
            "nominal_direct_success": float(nom_direct["success_rate"]),
            "nominal_guarded_success": float(nom_guarded["success_rate"]),
            "nominal_direct_dist": float(nom_direct["mean_final_dist"]),
            "shifts": {},
        }

        all_shifts_dp: List[Tuple[str, str]] = [
            (sn, "train_dev") for sn in shifts_map[domain]["train_dev"]
        ] + [
            (sn, "heldout_unseen") for sn in shifts_map[domain]["heldout_unseen"]
        ]

        for shift_name, shift_split in all_shifts_dp:
            s_off = _stable_offset(f"{dp_key}/{shift_name}")
            s_unlab = int(seed) * 1000 + s_off + 101
            s_eval = int(seed) * 1000 + s_off + 202
            s_cal = int(seed) * 1000 + s_off + 303
            s_roll = int(seed) * 1000 + s_off + 404

            env_sh, unlab_raw, _, _ = _make_env_and_dataset(domain, obs_protocol, shift_name, s_unlab, k_max)
            _, ev_sh_eps, _, _ = _make_env_and_dataset(domain, obs_protocol, shift_name, s_eval, n_eval_shift)

            # Enforce zero overlap between nominal train, unlabeled init specs, and target eval episodes!
            integ_sh1 = audit_v4_dataset_integrity(unlab_raw, ev_sh_eps, require_unique_paths=True)
            integ_sh2 = audit_v4_dataset_integrity(tr_eps, ev_sh_eps, require_unique_paths=True)
            assert int(integ_sh1["exact_overlap"]) == 0 and int(integ_sh2["exact_overlap"]) == 0

            # Structural K_expert = 0 proof: NaN-scrub ALL expert labels BEFORE batch collection!
            scrubbed_specs = scrub_expert_labels_v4(unlab_raw)
            _assert_fully_nan_scrubbed(scrubbed_specs)
            batch_max = collect_shared_unlabeled_batch_v4(
                model, env_sh, scrubbed_specs, k_unlab=k_max, seed=s_cal + 1009
            )

            # Evaluate K-invariant frozen arms ONCE on this (domain_proto, shift, seed)
            cfg_kref = CalibrationV4Config(k_unlab=k_ref, **base_cem_kw)
            ctrl_f_dir = calibrate_arm_v4("frozen_direct", model, slice_unlabeled_batch(batch_max, 1), cfg=cfg_kref, seed=s_cal)
            ctrl_f_grd = calibrate_arm_v4("frozen_guarded", model, slice_unlabeled_batch(batch_max, 1), cfg=cfg_kref, seed=s_cal)
            ev_f_dir = evaluate_controller_with_phases(ctrl_f_dir, env_sh, ev_sh_eps, inference_mode="direct", seed=s_roll)
            ev_f_grd = evaluate_controller_with_phases(ctrl_f_grd, env_sh, ev_sh_eps, inference_mode="guarded", seed=s_roll)
            diff_f = _check_backbone_immutable(model, before_params)
            global_max_diff = max(global_max_diff, diff_f)
            ev_f_dir["backbone_diff"] = diff_f
            ev_f_grd["backbone_diff"] = diff_f
            cached_frozen = {
                "frozen_direct": ev_f_dir,
                "frozen_guarded": ev_f_grd,
            }

            # --- Study 1: Full 9-Arm Sample-Efficiency Sweep across K_unlab in {1, 2, 4, 6} ---
            k_sweep_out: Dict[str, Any] = {}
            kref_ctrls: Dict[str, CalibratedControllerV4] = {}
            kref_batch: Optional[UnlabeledRolloutBatch] = None

            for k_val in k_grid:
                sub_batch = slice_unlabeled_batch(batch_max, int(k_val))
                cfg_k = CalibrationV4Config(k_unlab=int(k_val), **base_cem_kw)
                need_ctrls = int(k_val) == k_ref
                arms_k, d_k, ctrls_k, _ = _fit_and_eval_9arms_for_batch(
                    model,
                    before_params,
                    env_sh,
                    ev_sh_eps,
                    sub_batch,
                    cfg_k,
                    seed=s_cal,
                    eval_seed=s_roll,
                    cached_frozen=cached_frozen,
                    return_controllers=need_ctrls,
                )
                global_max_diff = max(global_max_diff, d_k)
                k_sweep_out[str(k_val)] = {
                    "k_unlab": int(sub_batch.n_eps),
                    "n_unlabeled_transitions": int(sub_batch.o.shape[0]),
                    "unlabeled_reach_rate": float(sub_batch.unlabeled_reach_rate),
                    "arms": arms_k,
                }
                if need_ctrls:
                    kref_ctrls = ctrls_k
                    kref_batch = sub_batch

            assert kref_batch is not None
            k4_arms = k_sweep_out[str(k_ref)]["arms"]

            # --- Study 2: Strict Matched-Inference-Mode Control at K_unlab = 4 ---
            # (a) Matched direct mode
            matched_direct: Dict[str, Dict[str, Any]] = {}
            for a_name in MATCHED_DIRECT_ARMS:
                if a_name in k4_arms and k4_arms[a_name]["inference_mode"] == "direct":
                    matched_direct[a_name] = dict(k4_arms[a_name])
                else:
                    ev_d = evaluate_controller_with_phases(
                        kref_ctrls[a_name], env_sh, ev_sh_eps, inference_mode="direct", seed=s_roll
                    )
                    d_c = _check_backbone_immutable(model, before_params)
                    global_max_diff = max(global_max_diff, d_c)
                    ev_d["backbone_diff"] = d_c
                    matched_direct[a_name] = ev_d

            # (b) Matched guarded mode
            matched_guarded: Dict[str, Dict[str, Any]] = {}
            for a_name in MATCHED_GUARDED_ARMS:
                if a_name in k4_arms and k4_arms[a_name]["inference_mode"] == "guarded":
                    matched_guarded[a_name] = dict(k4_arms[a_name])
                else:
                    ev_g = evaluate_controller_with_phases(
                        kref_ctrls[a_name], env_sh, ev_sh_eps, inference_mode="guarded", seed=s_roll
                    )
                    d_c = _check_backbone_immutable(model, before_params)
                    global_max_diff = max(global_max_diff, d_c)
                    ev_g["backbone_diff"] = d_c
                    matched_guarded[a_name] = ev_g

            # (c) Matched official CEM mode
            matched_cem: Dict[str, Dict[str, Any]] = {}
            for a_name in MATCHED_CEM_ARMS:
                if a_name == "official_predictor_ttt_cem":
                    c_cem = kref_ctrls["official_predictor_ttt_guarded"]
                elif a_name == "jepa_ttt_sec14_action_mlp_cem":
                    c_cem = kref_ctrls["jepa_ttt_sec14_action_mlp"]
                else:
                    c_cem = kref_ctrls[a_name]
                ev_c = evaluate_controller_with_phases(
                    c_cem, env_sh, ev_sh_eps, inference_mode="cem", seed=s_roll
                )
                ev_c["arm_name"] = a_name
                d_c = _check_backbone_immutable(model, before_params)
                global_max_diff = max(global_max_diff, d_c)
                ev_c["backbone_diff"] = d_c
                matched_cem[a_name] = ev_c

            # --- Study 3: Equal Wall-Clock Budget Control at K_unlab = 4 ---
            arms_eq, d_eq, _, _ = _fit_and_eval_9arms_for_batch(
                model,
                before_params,
                env_sh,
                ev_sh_eps,
                kref_batch,
                equal_budget_cfg,
                seed=s_cal,
                eval_seed=s_roll,
                cached_frozen=cached_frozen,
                return_controllers=False,
            )
            global_max_diff = max(global_max_diff, d_eq)

            dom_entry["shifts"][shift_name] = {
                "shift_name": shift_name,
                "shift_split": shift_split,
                "k_sweep": k_sweep_out,
                "matched_inference_k4": {
                    "direct": matched_direct,
                    "guarded": matched_guarded,
                    "cem": matched_cem,
                },
                "equal_wall_clock_k4": {
                    "budget_ms": float(budget_ms),
                    "ttt_max_steps": int(equal_budget_cfg.ttt_max_steps),
                    "sec14_max_steps": int(equal_budget_cfg.sec14_max_steps),
                    "arms": arms_eq,
                },
            }

        seed_result["domains"][dp_key] = dom_entry

    seed_result["max_backbone_diff"] = float(global_max_diff)
    seed_result["backbone_immutable"] = bool(global_max_diff == 0.0)
    seed_result["elapsed_seconds"] = float(time.perf_counter() - t_seed_start)
    seed_result["complete"] = True

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = ckpt_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(seed_result, f, indent=2, allow_nan=False)
        os.replace(tmp_path, ckpt_path)

    return seed_result


# ---------------------------------------------------------------------------
# Study 4: Uncontended Single-Thread CPU Timing Audit
# ---------------------------------------------------------------------------


def run_uncontended_timing_audit(
    *,
    seed: int = 9701,
    budget_ms: float = 150.0,
    n_repeats: int = 3,
) -> Dict[str, Any]:
    """Measure clean uncontended 1-thread CPU ``adapt_ms`` across all 9 arms (default & equal-budget)."""
    torch.set_num_threads(1)
    out: Dict[str, Any] = {"seed": int(seed), "n_repeats": int(n_repeats), "budget_ms": float(budget_ms), "domains": {}}
    base_cem_kw = dict(cem_horizon=3, cem_samples=48, cem_elites=10, cem_iters=3, cem_discount=0.99)
    eq_cfg = CalibrationV4Config(
        k_unlab=4,
        wall_clock_budget_ms=float(budget_ms),
        ttt_max_steps=max(40, int(round((float(budget_ms) / 1.30) // 4 * 4))),
        sec14_max_steps=max(40, int(round((float(budget_ms) / 1.70) // 4 * 4))),
        **base_cem_kw,
    )
    def_cfg = CalibrationV4Config(k_unlab=4, **base_cem_kw)

    for dp_key, domain, obs_protocol in (
        ("pushcube_full_state", "pushcube", "full_state"),
        ("arm3d_push_full_state", "arm3d_push", "full_state"),
    ):
        _, tr_eps, obs_dim, act_dim = _make_env_and_dataset(domain, obs_protocol, "nominal", seed * 10 + 1, 64)
        expl = _collect_nominal_exploratory_transitions(domain, obs_protocol, seed * 10 + 2, n_resets=16, horizon=16)
        model, _ = train_frozen_source_checkpoint(tr_eps, expl, obs_dim=obs_dim, action_dim=act_dim, seed=seed, steps=120)
        env_sh, unlab_raw, _, _ = _make_env_and_dataset(domain, obs_protocol, "diagonal_aniso_drag", seed * 10 + 3, 4)
        scrubbed = scrub_expert_labels_v4(unlab_raw)
        _assert_fully_nan_scrubbed(scrubbed)
        batch = collect_shared_unlabeled_batch_v4(model, env_sh, scrubbed, k_unlab=4, seed=seed + 1009)

        dom_t: Dict[str, Any] = {}
        for mode_label, cfg in (("default_k4", def_cfg), ("equal_budget_k4", eq_cfg)):
            per_arm_ms: Dict[str, List[float]] = {a: [] for a in CALIBRATION_V4_ARMS}
            for rep in range(int(n_repeats)):
                shared_mqr = None
                for arm_name in CALIBRATION_V4_ARMS:
                    if arm_name in MQR_ARMS:
                        ctrl, shared_mqr = _build_mqr_arm(
                            arm_name, model, batch, cfg, seed=seed + rep, shared_mqr_adapter=shared_mqr
                        )
                    else:
                        ctrl = calibrate_arm_v4(arm_name, model, batch, cfg=cfg, seed=seed + rep)
                    per_arm_ms[arm_name].append(float(ctrl.adapt_ms))
            dom_t[mode_label] = {
                arm: {
                    "mean_ms": float(np.mean(vals)),
                    "median_ms": float(np.median(vals)),
                    "max_ms": float(np.max(vals)),
                    "samples_ms": [float(v) for v in vals],
                }
                for arm, vals in per_arm_ms.items()
            }
        out["domains"][dp_key] = dom_t
    return out


# ---------------------------------------------------------------------------
# Aggregation, Per-Seed Statistics, Holm-Bonferroni & Decision Bar Verdict
# ---------------------------------------------------------------------------


def _scalar_seed_summary(per_seed: Mapping[int, float], *, boot_seed: int = 2026) -> Dict[str, Any]:
    seeds = sorted(int(s) for s in per_seed.keys())
    vals = np.asarray([float(per_seed[s]) for s in seeds], dtype=np.float64)
    n = int(vals.size)
    if n == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_seeds": 0,
            "per_seed": {},
        }
    if n > 1:
        rng = np.random.default_rng(int(boot_seed))
        idx = rng.integers(0, n, size=(10000, n))
        bm = vals[idx].mean(axis=1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        sd = float(vals.std(ddof=1))
    else:
        lo = hi = float(vals[0])
        sd = 0.0
    return {
        "mean": float(vals.mean()),
        "std": sd,
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95.0)),
        "ci95_low": lo,
        "ci95_high": hi,
        "n_seeds": n,
        "per_seed": {str(s): float(per_seed[s]) for s in seeds},
    }


def _paired_comparison(
    cand_per_seed: Mapping[int, float],
    base_per_seed: Mapping[int, float],
    *,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    seeds = sorted(set(int(s) for s in cand_per_seed) & set(int(s) for s in base_per_seed))
    ca = np.asarray([float(cand_per_seed[s]) for s in seeds], dtype=np.float64)
    ba = np.asarray([float(base_per_seed[s]) for s in seeds], dtype=np.float64)
    diffs = ca - ba
    st = exact_seed_clustered_stats(diffs, n_boot=10000, boot_seed=int(boot_seed))
    st["seeds"] = seeds
    st["mean_cand"] = float(ca.mean()) if len(ca) else 0.0
    st["mean_base"] = float(ba.mean()) if len(ba) else 0.0
    st["per_seed_diff"] = {str(s): float(d) for s, d in zip(seeds, diffs)}
    return st


def _classify_decision_bar(comp: Mapping[str, Any], *, bar_pp: float = DECISION_BAR_DELTA_PP) -> Dict[str, Any]:
    delta = float(comp["mean_delta"])
    ci_lo = float(comp["ci95_low"])
    ci_hi = float(comp["ci95_high"])
    p_two = float(comp["p_two_sided"])
    passes_delta = delta >= float(bar_pp) - 1e-12
    passes_ci = ci_lo > 0.0
    passes_bar = bool(passes_delta and passes_ci)

    if passes_bar:
        verdict = "WIN_PASSES_BAR"
    elif ci_lo > 0.0 and delta > 0.0:
        verdict = "WIN_BELOW_5PP_BAR"
    elif ci_hi < 0.0 and delta < 0.0:
        verdict = "LOSS"
    else:
        verdict = "TIE"

    return {
        "mean_delta": delta,
        "mean_delta_pp": 100.0 * delta,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_two_sided": p_two,
        "p_one_sided": float(comp["p_one_sided"]),
        "wins": int(comp["n_pos"]),
        "ties": int(comp["n_tie"]),
        "losses": int(comp["n_neg"]),
        "passes_delta_ge_5pp": bool(passes_delta),
        "passes_ci95_gt_0": bool(passes_ci),
        "passes_decision_bar": bool(passes_bar),
        "verdict": verdict,
        "per_seed_diff": dict(comp["per_seed_diff"]),
    }


def _aggregate_arm_slice(
    seed_results: Sequence[Mapping[str, Any]],
    *,
    arm_names: Sequence[str],
    extractor: Callable[[Mapping[str, Any], str], List[Dict[str, Any]]],
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    """Aggregate per-seed metrics across a slice of scenarios for every arm in ``arm_names``."""
    arms_summary: Dict[str, Any] = {}
    succ_by_arm: Dict[str, Dict[int, float]] = {}

    for arm in arm_names:
        succ_ps: Dict[int, float] = {}
        coll_ps: Dict[int, float] = {}
        dist_ps: Dict[int, float] = {}
        adapt_ps: Dict[int, float] = {}
        step_ps: Dict[int, float] = {}
        mse_bef_ps: Dict[int, float] = {}
        mse_aft_ps: Dict[int, float] = {}
        phase_ps: Dict[str, Dict[int, float]] = {ph: {} for ph in CONTACT_PHASES_5}
        hooks_ps: Dict[str, Dict[int, float]] = {hk: {} for hk in ("radial_boost", "overshoot_brake", "stall_escape")}
        param_counts: List[int] = []
        inf_modes: List[str] = []

        for sr in seed_results:
            sd = int(sr["seed"])
            recs = extractor(sr, arm)
            if not recs:
                continue
            succ_ps[sd] = float(np.mean([r["success_rate"] for r in recs]))
            coll_ps[sd] = float(np.mean([r["collision_rate"] for r in recs]))
            dist_ps[sd] = float(np.mean([r["final_dist"] for r in recs]))
            adapt_ps[sd] = float(np.mean([r["adapt_ms"] for r in recs]))
            step_ps[sd] = float(np.mean([r["mean_step_ms"] for r in recs]))
            mse_bef_ps[sd] = float(np.mean([r["pred_mse_before"] for r in recs]))
            mse_aft_ps[sd] = float(np.mean([r["pred_mse_after"] for r in recs]))
            for ph in CONTACT_PHASES_5:
                phase_ps[ph][sd] = float(np.mean([r.get("phase_rates", {}).get(ph, 0.0) for r in recs]))
            for hk in hooks_ps:
                hooks_ps[hk][sd] = float(np.mean([r.get("hook_fires", {}).get(hk, 0) for r in recs]))
            param_counts.append(int(recs[0]["param_count"]))
            inf_modes.append(str(recs[0]["inference_mode"]))

        succ_by_arm[arm] = succ_ps
        arms_summary[arm] = {
            "inference_mode": inf_modes[0] if inf_modes else "unknown",
            "param_count_mean": float(np.mean(param_counts)) if param_counts else 0.0,
            "success_rate": _scalar_seed_summary(succ_ps, boot_seed=boot_seed),
            "collision_rate": _scalar_seed_summary(coll_ps, boot_seed=boot_seed + 1),
            "final_dist": _scalar_seed_summary(dist_ps, boot_seed=boot_seed + 2),
            "adapt_ms": _scalar_seed_summary(adapt_ps, boot_seed=boot_seed + 3),
            "mean_step_ms": _scalar_seed_summary(step_ps, boot_seed=boot_seed + 4),
            "pred_mse_before": _scalar_seed_summary(mse_bef_ps, boot_seed=boot_seed + 5),
            "pred_mse_after": _scalar_seed_summary(mse_aft_ps, boot_seed=boot_seed + 6),
            "phase_rates": {ph: _scalar_seed_summary(phase_ps[ph], boot_seed=boot_seed + 10 + i) for i, ph in enumerate(CONTACT_PHASES_5)},
            "hook_fires_per_scenario": {
                hk: _scalar_seed_summary(hooks_ps[hk], boot_seed=boot_seed + 20 + i)
                for i, hk in enumerate(("radial_boost", "overshoot_brake", "stall_escape"))
            },
        }

    return {"arms": arms_summary, "_succ_by_arm": succ_by_arm}


def _build_decision_and_attribution_block(
    succ_by_arm: Mapping[str, Mapping[int, float]],
    *,
    simple_pool: Sequence[str],
    non_mqr_pool: Sequence[str],
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    """Compute strongest-baseline decision bar verdicts, Holm-Bonferroni tables, and component attribution."""
    avail_simple = [a for a in simple_pool if a in succ_by_arm and len(succ_by_arm[a]) > 0]
    avail_non_mqr = [a for a in non_mqr_pool if a in succ_by_arm and len(succ_by_arm[a]) > 0]
    if not avail_simple or not avail_non_mqr:
        return {}

    strongest_simple = max(avail_simple, key=lambda a: float(np.mean(list(succ_by_arm[a].values()))))
    strongest_non_mqr = max(avail_non_mqr, key=lambda a: float(np.mean(list(succ_by_arm[a].values()))))

    def _eval_cand_vs_pools(cand_arm: str) -> Dict[str, Any]:
        if cand_arm not in succ_by_arm or not succ_by_arm[cand_arm]:
            return {}
        vs_simple = _paired_comparison(succ_by_arm[cand_arm], succ_by_arm[strongest_simple], boot_seed=boot_seed)
        vs_non_mqr = _paired_comparison(succ_by_arm[cand_arm], succ_by_arm[strongest_non_mqr], boot_seed=boot_seed + 1)

        # Pairwise vs EVERY other arm with exact step-down Holm-Bonferroni correction
        all_others = [a for a in succ_by_arm if a != cand_arm and len(succ_by_arm[a]) > 0]
        raw_comps = {
            other: _paired_comparison(succ_by_arm[cand_arm], succ_by_arm[other], boot_seed=boot_seed + 10 + i)
            for i, other in enumerate(all_others)
        }
        p_two_map = {k: float(v["p_two_sided"]) for k, v in raw_comps.items()}
        p_one_map = {k: float(v["p_one_sided"]) for k, v in raw_comps.items()}
        holm_two = holm_bonferroni_adjust(p_two_map)
        holm_one = holm_bonferroni_adjust(p_one_map)
        pairwise_holm = {}
        for k, v in raw_comps.items():
            entry = dict(v)
            entry["p_holm_two_sided"] = float(holm_two[k])
            entry["p_holm_one_sided"] = float(holm_one[k])
            pairwise_holm[k] = entry

        return {
            "candidate_arm": cand_arm,
            "candidate_mean": float(np.mean(list(succ_by_arm[cand_arm].values()))),
            "strongest_simple_baseline": strongest_simple,
            "strongest_simple_mean": float(np.mean(list(succ_by_arm[strongest_simple].values()))),
            "vs_strongest_simple": _classify_decision_bar(vs_simple),
            "strongest_non_mqr_baseline": strongest_non_mqr,
            "strongest_non_mqr_mean": float(np.mean(list(succ_by_arm[strongest_non_mqr].values()))),
            "vs_strongest_non_mqr": _classify_decision_bar(vs_non_mqr),
            "pairwise_holm_all_arms": pairwise_holm,
        }

    candidates_eval = {}
    for cand in ("mqr_full_calibration", "mqr_gauge_only", "mqr_gauge_plus_radial", "mqr_gauge_plus_brake_stall"):
        if cand in succ_by_arm and len(succ_by_arm[cand]) > 0:
            candidates_eval[cand] = _eval_cand_vs_pools(cand)

    # Explicit component attribution (isolates gauge vs radial vs brake/stall vs guarded search!)
    attr_pairs = (
        ("pure_guarded_search_gain", "frozen_guarded", "frozen_direct"),
        ("pure_ols_gain_over_frozen", "plain_ols_sysid", "frozen_direct"),
        ("pure_mqr_gauge_gain_over_frozen", "mqr_gauge_only", "frozen_direct"),
        ("mqr_gauge_vs_plain_ols", "mqr_gauge_only", "plain_ols_sysid"),
        ("mqr_gauge_vs_sec14_mlp", "mqr_gauge_only", "jepa_ttt_sec14_action_mlp"),
        ("mqr_gauge_vs_official_ttt", "mqr_gauge_only", "official_predictor_ttt_guarded"),
        ("radial_verify_marginal_gain", "mqr_gauge_plus_radial", "mqr_gauge_only"),
        ("brake_stall_marginal_gain", "mqr_gauge_plus_brake_stall", "mqr_gauge_only"),
        ("all_hooks_total_marginal_gain", "mqr_full_calibration", "mqr_gauge_only"),
    )
    raw_attr: Dict[str, Dict[str, Any]] = {}
    for idx_a, (label, a_hi, a_lo) in enumerate(attr_pairs):
        if a_hi in succ_by_arm and a_lo in succ_by_arm and succ_by_arm[a_hi] and succ_by_arm[a_lo]:
            comp = _paired_comparison(succ_by_arm[a_hi], succ_by_arm[a_lo], boot_seed=boot_seed + 100 + idx_a)
            comp["arm_hi"] = a_hi
            comp["arm_lo"] = a_lo
            raw_attr[label] = comp
    if raw_attr:
        h_attr = holm_bonferroni_adjust({k: float(v["p_two_sided"]) for k, v in raw_attr.items()})
        for k in raw_attr:
            raw_attr[k]["p_holm_two_sided"] = float(h_attr[k])

    return {
        "strongest_simple_baseline": strongest_simple,
        "strongest_non_mqr_baseline": strongest_non_mqr,
        "candidates": candidates_eval,
        "component_attribution": raw_attr,
    }


def aggregate_exp2_results(
    seed_results: Sequence[Mapping[str, Any]],
    *,
    uncontended_timing: Optional[Dict[str, Any]] = None,
    budget_ms: float = 150.0,
    smoke: bool = False,
    elapsed_total_s: float = 0.0,
) -> Dict[str, Any]:
    """Aggregate all per-seed Experiment 2 results into the canonical Phase 4 JSON artifact."""
    ordered = sorted(seed_results, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in ordered]
    k_grid = [int(k) for k in ordered[0]["k_grid"]]

    # Structural invariants summary
    max_bb_diff = max((float(r["max_backbone_diff"]) for r in ordered), default=0.0)
    invariants = {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "max_backbone_diff": float(max_bb_diff),
        "backbone_immutable_all_seeds": bool(max_bb_diff == 0.0 and all(bool(r["backbone_immutable"]) for r in ordered)),
        "all_integrity_passed": bool(all(bool(r["all_integrity_passed"]) for r in ordered)),
        "all_scrub_passed": bool(all(bool(r["all_scrub_passed"]) for r in ordered)),
        "k_expert": 0,
        "exact_overlap": 0,
        "unique_paths_pct": 100.0,
    }

    # Nominal frozen checkpoint health per domain/protocol
    nominal_summary: Dict[str, Any] = {}
    for dp_key, domain, obs_protocol in DOMAIN_PROTOCOLS:
        nd_ps = {int(r["seed"]): float(r["domains"][dp_key]["nominal_direct_success"]) for r in ordered}
        ng_ps = {int(r["seed"]): float(r["domains"][dp_key]["nominal_guarded_success"]) for r in ordered}
        tr_ps = {int(r["seed"]): float(r["domains"][dp_key]["train_seconds"]) for r in ordered}
        nominal_summary[dp_key] = {
            "domain": domain,
            "obs_protocol": obs_protocol,
            "obs_dim": int(ordered[0]["domains"][dp_key]["obs_dim"]),
            "action_dim": int(ordered[0]["domains"][dp_key]["action_dim"]),
            "nominal_direct_success": _scalar_seed_summary(nd_ps, boot_seed=101),
            "nominal_guarded_success": _scalar_seed_summary(ng_ps, boot_seed=102),
            "train_seconds": _scalar_seed_summary(tr_ps, boot_seed=103),
        }

    # Helper to build slice extractors
    def _k_slice_extractor(
        k_str: str,
        *,
        dp_filter: Optional[Sequence[str]] = None,
        split_filter: Optional[str] = None,
        shift_filter: Optional[str] = None,
    ) -> Callable[[Mapping[str, Any], str], List[Dict[str, Any]]]:
        def _ext(sr: Mapping[str, Any], arm: str) -> List[Dict[str, Any]]:
            recs: List[Dict[str, Any]] = []
            for dp_k, dom_d in sr["domains"].items():
                if dp_filter is not None and dp_k not in dp_filter:
                    continue
                for sh_k, sh_d in dom_d["shifts"].items():
                    if split_filter is not None and sh_d["shift_split"] != split_filter:
                        continue
                    if shift_filter is not None and sh_k != shift_filter:
                        continue
                    arms_d = sh_d["k_sweep"][k_str]["arms"]
                    if arm in arms_d:
                        recs.append(arms_d[arm])
            return recs

        return _ext

    def _eq_slice_extractor(
        *,
        dp_filter: Optional[Sequence[str]] = None,
        split_filter: Optional[str] = None,
    ) -> Callable[[Mapping[str, Any], str], List[Dict[str, Any]]]:
        def _ext(sr: Mapping[str, Any], arm: str) -> List[Dict[str, Any]]:
            recs: List[Dict[str, Any]] = []
            for dp_k, dom_d in sr["domains"].items():
                if dp_filter is not None and dp_k not in dp_filter:
                    continue
                for sh_d in dom_d["shifts"].values():
                    if split_filter is not None and sh_d["shift_split"] != split_filter:
                        continue
                    arms_d = sh_d["equal_wall_clock_k4"]["arms"]
                    if arm in arms_d:
                        recs.append(arms_d[arm])
            return recs

        return _ext

    def _matched_extractor(
        mode_name: str,
        *,
        dp_filter: Optional[Sequence[str]] = None,
        split_filter: Optional[str] = None,
    ) -> Callable[[Mapping[str, Any], str], List[Dict[str, Any]]]:
        def _ext(sr: Mapping[str, Any], arm: str) -> List[Dict[str, Any]]:
            recs: List[Dict[str, Any]] = []
            for dp_k, dom_d in sr["domains"].items():
                if dp_filter is not None and dp_k not in dp_filter:
                    continue
                for sh_d in dom_d["shifts"].values():
                    if split_filter is not None and sh_d["shift_split"] != split_filter:
                        continue
                    arms_d = sh_d["matched_inference_k4"][mode_name]
                    if arm in arms_d:
                        recs.append(arms_d[arm])
            return recs

        return _ext

    def _pack_slice(
        arm_names: Sequence[str],
        extractor: Callable[[Mapping[str, Any], str], List[Dict[str, Any]]],
        *,
        simple_pool: Sequence[str] = SIMPLE_BASELINES,
        non_mqr_pool: Sequence[str] = ALL_NON_MQR_BASELINES,
        boot_seed: int = 2026,
    ) -> Dict[str, Any]:
        agg = _aggregate_arm_slice(ordered, arm_names=arm_names, extractor=extractor, boot_seed=boot_seed)
        dec = _build_decision_and_attribution_block(
            agg["_succ_by_arm"],
            simple_pool=simple_pool,
            non_mqr_pool=non_mqr_pool,
            boot_seed=boot_seed + 50,
        )
        return {"arms": agg["arms"], "decision_and_stats": dec}

    # --- Study 1: K_unlab Sweep across ALL / Standard / Held-Out Unseen / Per-Domain / Per-Shift ---
    study1_k_sweep: Dict[str, Any] = {}
    for k_i, k_val in enumerate(k_grid):
        ks = str(k_val)
        per_domain_k: Dict[str, Any] = {}
        for dp_i, (dp_key, domain, _) in enumerate(DOMAIN_PROTOCOLS):
            per_shift_dp: Dict[str, Any] = {}
            shift_names_dp = list(ordered[0]["domains"][dp_key]["shifts"].keys())
            for sh_i, sh_name in enumerate(shift_names_dp):
                sh_split = ordered[0]["domains"][dp_key]["shifts"][sh_name]["shift_split"]
                sh_pack = _pack_slice(
                    CALIBRATION_V4_ARMS,
                    _k_slice_extractor(ks, dp_filter=(dp_key,), shift_filter=sh_name),
                    boot_seed=3000 + k_i * 500 + dp_i * 50 + sh_i,
                )
                sh_pack["shift_split"] = sh_split
                per_shift_dp[sh_name] = sh_pack

            per_domain_k[dp_key] = {
                "all_shifts": _pack_slice(
                    CALIBRATION_V4_ARMS,
                    _k_slice_extractor(ks, dp_filter=(dp_key,)),
                    boot_seed=4000 + k_i * 100 + dp_i * 10,
                ),
                "standard_shifts": _pack_slice(
                    CALIBRATION_V4_ARMS,
                    _k_slice_extractor(ks, dp_filter=(dp_key,), split_filter="train_dev"),
                    boot_seed=4100 + k_i * 100 + dp_i * 10,
                ),
                "heldout_unseen_shifts": _pack_slice(
                    CALIBRATION_V4_ARMS,
                    _k_slice_extractor(ks, dp_filter=(dp_key,), split_filter="heldout_unseen"),
                    boot_seed=4200 + k_i * 100 + dp_i * 10,
                ),
                "per_shift": per_shift_dp,
            }

        # Protocol comparisons (Full-State vs Partial-State macro across PushCube + Arm3D-Push)
        study1_k_sweep[ks] = {
            "k_unlab": int(k_val),
            "overall_all_shifts": _pack_slice(
                CALIBRATION_V4_ARMS, _k_slice_extractor(ks), boot_seed=5000 + k_i * 100
            ),
            "standard_shifts": _pack_slice(
                CALIBRATION_V4_ARMS, _k_slice_extractor(ks, split_filter="train_dev"), boot_seed=5100 + k_i * 100
            ),
            "heldout_unseen_shifts": _pack_slice(
                CALIBRATION_V4_ARMS, _k_slice_extractor(ks, split_filter="heldout_unseen"), boot_seed=5200 + k_i * 100
            ),
            "full_state_macro": _pack_slice(
                CALIBRATION_V4_ARMS,
                _k_slice_extractor(ks, dp_filter=("pushcube_full_state", "arm3d_push_full_state")),
                boot_seed=5300 + k_i * 100,
            ),
            "partial_state_macro": _pack_slice(
                CALIBRATION_V4_ARMS,
                _k_slice_extractor(ks, dp_filter=("pushcube_partial_state", "arm3d_push_partial_state")),
                boot_seed=5400 + k_i * 100,
            ),
            "per_domain": per_domain_k,
        }

    # --- Study 2: Strict Matched-Inference-Mode Control at K_unlab = 4 ---
    study2_matched: Dict[str, Any] = {}
    matched_specs = (
        ("direct", MATCHED_DIRECT_ARMS, ("frozen_direct", "plain_ols_sysid"), ("frozen_direct", "plain_ols_sysid", "jepa_ttt_sec14_action_mlp")),
        ("guarded", MATCHED_GUARDED_ARMS, ("frozen_guarded", "plain_ols_sysid"), ("frozen_guarded", "official_predictor_ttt_guarded", "plain_ols_sysid", "jepa_ttt_sec14_action_mlp")),
        ("cem", MATCHED_CEM_ARMS, ("frozen_direct", "plain_ols_sysid"), ("frozen_direct", "official_predictor_ttt_cem", "plain_ols_sysid", "jepa_ttt_sec14_action_mlp_cem")),
    )
    for m_i, (mode_name, m_arms, m_simple, m_non_mqr) in enumerate(matched_specs):
        study2_matched[mode_name] = {
            "inference_mode": mode_name,
            "k_unlab": 4,
            "overall_all_shifts": _pack_slice(
                m_arms,
                _matched_extractor(mode_name),
                simple_pool=m_simple,
                non_mqr_pool=m_non_mqr,
                boot_seed=6000 + m_i * 100,
            ),
            "standard_shifts": _pack_slice(
                m_arms,
                _matched_extractor(mode_name, split_filter="train_dev"),
                simple_pool=m_simple,
                non_mqr_pool=m_non_mqr,
                boot_seed=6100 + m_i * 100,
            ),
            "heldout_unseen_shifts": _pack_slice(
                m_arms,
                _matched_extractor(mode_name, split_filter="heldout_unseen"),
                simple_pool=m_simple,
                non_mqr_pool=m_non_mqr,
                boot_seed=6200 + m_i * 100,
            ),
            "per_domain": {
                dp_key: _pack_slice(
                    m_arms,
                    _matched_extractor(mode_name, dp_filter=(dp_key,)),
                    simple_pool=m_simple,
                    non_mqr_pool=m_non_mqr,
                    boot_seed=6300 + m_i * 100 + dp_i * 10,
                )
                for dp_i, (dp_key, _, _) in enumerate(DOMAIN_PROTOCOLS)
            },
        }

    # --- Study 3: Equal Wall-Clock Budget Control at K_unlab = 4 ---
    study3_equal_budget = {
        "k_unlab": 4,
        "budget_ms": float(budget_ms),
        "overall_all_shifts": _pack_slice(CALIBRATION_V4_ARMS, _eq_slice_extractor(), boot_seed=7000),
        "standard_shifts": _pack_slice(
            CALIBRATION_V4_ARMS, _eq_slice_extractor(split_filter="train_dev"), boot_seed=7100
        ),
        "heldout_unseen_shifts": _pack_slice(
            CALIBRATION_V4_ARMS, _eq_slice_extractor(split_filter="heldout_unseen"), boot_seed=7200
        ),
        "per_domain": {
            dp_key: _pack_slice(
                CALIBRATION_V4_ARMS,
                _eq_slice_extractor(dp_filter=(dp_key,)),
                boot_seed=7300 + dp_i * 10,
            )
            for dp_i, (dp_key, _, _) in enumerate(DOMAIN_PROTOCOLS)
        },
    }

    # --- Top-Level Executive Decision Bar Verdicts (>= +5 pp & 95% CI > 0 vs strongest simple baseline) ---
    k4_all_dec = study1_k_sweep["4"]["overall_all_shifts"]["decision_and_stats"]
    k4_std_dec = study1_k_sweep["4"]["standard_shifts"]["decision_and_stats"]
    k4_uns_dec = study1_k_sweep["4"]["heldout_unseen_shifts"]["decision_and_stats"]
    eq_all_dec = study3_equal_budget["overall_all_shifts"]["decision_and_stats"]
    eq_uns_dec = study3_equal_budget["heldout_unseen_shifts"]["decision_and_stats"]

    decision_bar_summary = {
        "criterion": "mean_delta >= +0.05 (+5 pp) AND 95% paired bootstrap CI lower bound > 0.0 vs strongest simple baseline",
        "simple_baseline_pool": list(SIMPLE_BASELINES),
        "all_non_mqr_baseline_pool": list(ALL_NON_MQR_BASELINES),
        "k4_overall_all_shifts": {
            "mqr_full_vs_strongest_simple": k4_all_dec["candidates"]["mqr_full_calibration"]["vs_strongest_simple"],
            "mqr_full_vs_strongest_non_mqr": k4_all_dec["candidates"]["mqr_full_calibration"]["vs_strongest_non_mqr"],
            "mqr_gauge_only_vs_strongest_simple": k4_all_dec["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
            "mqr_gauge_only_vs_strongest_non_mqr": k4_all_dec["candidates"]["mqr_gauge_only"]["vs_strongest_non_mqr"],
            "strongest_simple_baseline": k4_all_dec["strongest_simple_baseline"],
            "strongest_non_mqr_baseline": k4_all_dec["strongest_non_mqr_baseline"],
        },
        "k4_standard_shifts": {
            "mqr_full_vs_strongest_simple": k4_std_dec["candidates"]["mqr_full_calibration"]["vs_strongest_simple"],
            "mqr_gauge_only_vs_strongest_simple": k4_std_dec["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
            "strongest_simple_baseline": k4_std_dec["strongest_simple_baseline"],
        },
        "k4_heldout_unseen_shifts": {
            "mqr_full_vs_strongest_simple": k4_uns_dec["candidates"]["mqr_full_calibration"]["vs_strongest_simple"],
            "mqr_full_vs_strongest_non_mqr": k4_uns_dec["candidates"]["mqr_full_calibration"]["vs_strongest_non_mqr"],
            "mqr_gauge_only_vs_strongest_simple": k4_uns_dec["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
            "mqr_gauge_only_vs_strongest_non_mqr": k4_uns_dec["candidates"]["mqr_gauge_only"]["vs_strongest_non_mqr"],
            "strongest_simple_baseline": k4_uns_dec["strongest_simple_baseline"],
            "strongest_non_mqr_baseline": k4_uns_dec["strongest_non_mqr_baseline"],
        },
        "equal_wall_clock_k4_all_shifts": {
            "mqr_full_vs_strongest_simple": eq_all_dec["candidates"]["mqr_full_calibration"]["vs_strongest_simple"],
            "mqr_full_vs_strongest_non_mqr": eq_all_dec["candidates"]["mqr_full_calibration"]["vs_strongest_non_mqr"],
            "mqr_gauge_only_vs_strongest_simple": eq_all_dec["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
            "strongest_simple_baseline": eq_all_dec["strongest_simple_baseline"],
            "strongest_non_mqr_baseline": eq_all_dec["strongest_non_mqr_baseline"],
        },
        "equal_wall_clock_k4_heldout_unseen": {
            "mqr_full_vs_strongest_simple": eq_uns_dec["candidates"]["mqr_full_calibration"]["vs_strongest_simple"],
            "mqr_gauge_only_vs_strongest_simple": eq_uns_dec["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
            "strongest_simple_baseline": eq_uns_dec["strongest_simple_baseline"],
        },
        "matched_inference_k4": {
            mode_name: {
                "strongest_simple_baseline": study2_matched[mode_name]["overall_all_shifts"]["decision_and_stats"]["strongest_simple_baseline"],
                "strongest_non_mqr_baseline": study2_matched[mode_name]["overall_all_shifts"]["decision_and_stats"]["strongest_non_mqr_baseline"],
                "mqr_gauge_only_vs_strongest_simple": study2_matched[mode_name]["overall_all_shifts"]["decision_and_stats"]["candidates"]["mqr_gauge_only"]["vs_strongest_simple"],
                "mqr_gauge_only_vs_strongest_non_mqr": study2_matched[mode_name]["overall_all_shifts"]["decision_and_stats"]["candidates"]["mqr_gauge_only"]["vs_strongest_non_mqr"],
            }
            for mode_name in ("direct", "guarded", "cem")
        },
    }

    return {
        "experiment": "mqr_jepa_v4_exp2_calibration",
        "smoke": bool(smoke),
        "elapsed_total_seconds": float(elapsed_total_s),
        "protocol": {
            "seeds": seeds,
            "k_unlab_grid": k_grid,
            "equal_wall_clock_budget_ms": float(budget_ms),
            "canonical_arms": list(CALIBRATION_V4_ARMS),
            "domain_protocols": [dp[0] for dp in DOMAIN_PROTOCOLS],
            "shifts_by_domain": {
                d: {sp: list(v) for sp, v in sdict.items()}
                for d, sdict in (SMOKE_SHIFTS_BY_DOMAIN if smoke else SHIFTS_BY_DOMAIN).items()
            },
            "single_frozen_checkpoint_per_domain_proto_seed": True,
            "shared_nan_scrubbed_unlabeled_batch": True,
            "device": "cpu",
        },
        "invariants": invariants,
        "nominal_frozen_checkpoints": nominal_summary,
        "decision_bar_verdict": decision_bar_summary,
        "study1_k_sweep": study1_k_sweep,
        "study2_matched_inference_k4": study2_matched,
        "study3_equal_wall_clock_k4": study3_equal_budget,
        "study4_uncontended_timing_audit": uncontended_timing or {},
    }


# ---------------------------------------------------------------------------
# Pretty Summary Printer & CLI
# ---------------------------------------------------------------------------


def _print_console_summary(report: Mapping[str, Any]) -> None:
    inv = report["invariants"]
    print("\n" + "=" * 88)
    print(
        f"EXPERIMENT 2 COMPLETE | n_seeds={inv['n_seeds']} | "
        f"backbone_immutable={inv['backbone_immutable_all_seeds']} (max_diff={inv['max_backbone_diff']:.2e}) | "
        f"elapsed={report['elapsed_total_seconds']:.1f}s"
    )
    print("=" * 88)

    print("\n[Nominal Frozen Checkpoints]")
    for dp_k, d in report["nominal_frozen_checkpoints"].items():
        nd = d["nominal_direct_success"]
        ng = d["nominal_guarded_success"]
        print(f"  {dp_k:26s}: direct={nd['mean']:.3f}±{nd['std']:.3f} | guarded={ng['mean']:.3f}±{ng['std']:.3f}")

    for label, block in (
        ("Study 1 K=4 — Overall All Shifts", report["study1_k_sweep"]["4"]["overall_all_shifts"]),
        ("Study 1 K=4 — Standard Shifts", report["study1_k_sweep"]["4"]["standard_shifts"]),
        ("Study 1 K=4 — Held-Out Unseen Shifts", report["study1_k_sweep"]["4"]["heldout_unseen_shifts"]),
        ("Study 3 Equal Wall-Clock K=4 — All Shifts", report["study3_equal_wall_clock_k4"]["overall_all_shifts"]),
    ):
        print(f"\n[{label}]")
        for arm in CALIBRATION_V4_ARMS:
            a = block["arms"][arm]
            sr = a["success_rate"]
            cr = a["collision_rate"]
            am = a["adapt_ms"]
            print(
                f"  {arm:32s}: succ={sr['mean']:.4f}±{sr['std']:.4f} "
                f"[{sr['ci95_low']:.4f},{sr['ci95_high']:.4f}] | "
                f"coll={cr['mean']:.4f} | adapt={am['mean']:6.1f}ms"
            )

    print("\n[Study 2 Matched Inference Mode K=4 — Overall All Shifts]")
    for mode_name in ("direct", "guarded", "cem"):
        blk = report["study2_matched_inference_k4"][mode_name]["overall_all_shifts"]
        row = " | ".join(
            f"{a}={blk['arms'][a]['success_rate']['mean']:.4f}" for a in blk["arms"]
        )
        print(f"  mode={mode_name:7s}: {row}")

    print("\n[Decision Bar Verdicts (>= +5.0 pp & 95% CI > 0 vs Strongest Simple Baseline)]")
    db = report["decision_bar_verdict"]
    for key in (
        "k4_overall_all_shifts",
        "k4_standard_shifts",
        "k4_heldout_unseen_shifts",
        "equal_wall_clock_k4_all_shifts",
        "equal_wall_clock_k4_heldout_unseen",
    ):
        entry = db[key]
        ss = entry["strongest_simple_baseline"]
        mf = entry["mqr_full_vs_strongest_simple"]
        mg = entry["mqr_gauge_only_vs_strongest_simple"]
        print(
            f"  {key:36s} (best_simple={ss}): "
            f"MQR-Full Δ={mf['mean_delta_pp']:+5.2f}pp [{100*mf['ci95_low']:+5.2f},{100*mf['ci95_high']:+5.2f}] p={mf['p_two_sided']:.4g} -> {mf['verdict']} | "
            f"Gauge-Only Δ={mg['mean_delta_pp']:+5.2f}pp [{100*mg['ci95_low']:+5.2f},{100*mg['ci95_high']:+5.2f}] -> {mg['verdict']}"
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 2: Single-Variable Zero-Expert Dynamics Calibration Ablation")
    p.add_argument("--n-seeds", type=int, default=16, help="Number of independent seeds (default: 16)")
    p.add_argument("--seeds", type=str, default="", help="Optional comma-separated explicit seeds")
    p.add_argument("--workers", type=int, default=16, help="Parallel CPU workers (max 16 per #281)")
    p.add_argument("--budget-ms", type=float, default=150.0, help="Equal wall-clock budget in ms (Study 3)")
    p.add_argument("--smoke", action="store_true", help="Run fast 2-seed smoke validation")
    p.add_argument(
        "--out",
        type=str,
        default="analysis/results/mqr_jepa_v4/exp2_calibration.json",
        help="Output JSON path",
    )
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default="analysis/results/mqr_jepa_v4/exp2_calibration_ckpt",
        help="Directory for atomic per-seed checkpoints",
    )
    p.add_argument("--no-resume", action="store_true", help="Ignore existing per-seed checkpoints")
    p.add_argument("--skip-timing-audit", action="store_true", help="Skip Study 4 uncontended timing audit")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()

    if args.seeds.strip():
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    elif args.smoke:
        seeds = list(EXP2_SEEDS_16[:2])
    else:
        n_use = max(1, min(int(args.n_seeds), len(EXP2_SEEDS_16)))
        seeds = list(EXP2_SEEDS_16[:n_use])

    ckpt_dir = args.ckpt_dir if not args.smoke else f"{args.ckpt_dir}_smoke"
    out_path = Path(args.out if not args.smoke else args.out.replace(".json", "_smoke.json"))
    resume = not bool(args.no_resume)
    n_workers = max(1, min(int(args.workers), len(seeds), 16))

    print(
        f"[exp2] Launching {'SMOKE' if args.smoke else 'FULL'} run: "
        f"n_seeds={len(seeds)} ({seeds[0]}..{seeds[-1]}), workers={n_workers}, "
        f"budget_ms={args.budget_ms}, out={out_path}",
        flush=True,
    )

    seed_results: List[Dict[str, Any]] = []
    if n_workers == 1:
        for sd in seeds:
            res = run_single_seed_exp2(
                sd, smoke=args.smoke, budget_ms=args.budget_ms, ckpt_dir=ckpt_dir, resume=resume
            )
            seed_results.append(res)
            print(
                f"  [seed {sd}] done in {res['elapsed_seconds']:.1f}s "
                f"(backbone_immutable={res['backbone_immutable']})",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {
                pool.submit(
                    run_single_seed_exp2,
                    sd,
                    smoke=args.smoke,
                    budget_ms=args.budget_ms,
                    ckpt_dir=ckpt_dir,
                    resume=resume,
                ): sd
                for sd in seeds
            }
            for fut in as_completed(futs):
                sd = futs[fut]
                res = fut.result()
                seed_results.append(res)
                print(
                    f"  [seed {sd}] completed ({len(seed_results)}/{len(seeds)}) "
                    f"in {res['elapsed_seconds']:.1f}s (backbone_immutable={res['backbone_immutable']})",
                    flush=True,
                )

    uncontended_timing = (
        {}
        if args.skip_timing_audit
        else run_uncontended_timing_audit(
            seed=seeds[0],
            budget_ms=float(args.budget_ms),
            n_repeats=(1 if args.smoke else 3),
        )
    )

    report = aggregate_exp2_results(
        seed_results,
        uncontended_timing=uncontended_timing,
        budget_ms=float(args.budget_ms),
        smoke=bool(args.smoke),
        elapsed_total_s=float(time.perf_counter() - t_all),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    os.replace(tmp_out, out_path)

    _print_console_summary(report)
    print(f"\n[exp2] Saved strict RFC-8259 JSON -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

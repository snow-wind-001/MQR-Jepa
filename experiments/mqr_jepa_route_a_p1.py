"""Route A Stage P1 Benchmark & Single-Factor Causality Ablations (MuJoCo 3.3.7, NO ContactServo).

Evaluates ``BidirectionalMQRJEPAWorldModel``, ``CandidateMPCController``, and
``two_stage_ogd_ring_adapt`` on ``ProbeDynamicsPushSuite`` (plus companion ``ProbeGoalValueSuite``
for Stage P2 compatibility) in real MuJoCo 3.3.7 ``PushCubeV4Env``:

1. **True History-Dependent Physical Dynamics (``ProbeDynamicsPushSuite``)**:
   - Staging probe: 10 real transitions, 3 scripted fixture recentering transitions and
     3 zero-action MuJoCo transitions with a stationary sensor deadband, arriving at a
     regime-independent canonical start state distribution at $t = 16$ (``nav_obs[0]``).
   - Verified programmatically: linear & MLP classifiers on ``nav_obs[0]`` achieve chance accuracy
     ($\\le 0.30$ across 4 regimes, $\\le 0.55$ pairwise binary), while staging probe trajectory
     decodability is $\\ge 0.95$.
   - Four physical regimes: ``nominal``, ``slippery_light``, ``heavy_sticky``, ``aniso_lateral_skew``.

2. **Single-Factor Ablation Arms & Zero-Refit Causality Interventions**:
   - ``frozen_neural_mpc``
   - ``open_loop_gauge_only``
   - ``grown_ring_B_frozen_zero``
   - ``grown_ring_naive_1stage_no_ogd``
   - ``bidirectional_2stage_ogd_full`` (+ ``bidirectional_2stage_ogd_full_direct_actor``)
   - ``intervene_reset_predictor_no_refit`` (ZERO post-intervention refitting!)
   - ``intervene_mask_grown_B1`` (ZERO post-intervention refitting!)
   - ``retrain_no_jepa_pred_loss`` (+ ``retrain_no_jepa_pred_loss_direct_actor``)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_v4_eval import (
    RESERVED_EXTERNAL_SEED_RANGES,
    RETIRED_SPLIT_SEEDS,
    SPLIT_SEEDS,
)
from mqr.jepa.contact_benchmark_v4 import (
    ContactEpisodeV4,
    PushCubeV4Config,
    PushCubeV4Env,
    audit_v4_dataset_integrity,
    record_key_v4,
)
from mqr.jepa.route_a_p1_bidirectional import (
    HORIZONS_135,
    BidirectionalMQRJEPAWorldModel,
    CandidateMPCController,
    OnlineEpisodeRecord,
    RouteAP1Config,
    TwoStageOGDConfig,
    collate_episode_records,
    compute_multistep_jepa_errors,
    frozen_b0_separate_readout_adapt,
    naive_one_stage_ring_adapt,
    open_loop_gauge_adapt,
    train_bidirectional_source_model,
    two_stage_ogd_ring_adapt,
)
from mqr.jepa.sadl import effective_rank

# ---------------------------------------------------------------------------
# Strictly Disjoint Route A Stage P1 Seed Pools & Resource Partitioning
# ---------------------------------------------------------------------------

DEV_SEEDS: Tuple[int, ...] = (18101, 18103, 18105, 18107, 18109, 18111)
CONFIRM_SEEDS: Tuple[int, ...] = tuple(range(19101, 19132, 2))  # 16 locked confirmation seeds 19101..19131

FORBIDDEN_PREVIOUS_RANGES: Tuple[Tuple[int, int], ...] = (
    (14201, 14231),
    (16001, 16031),
    *tuple(RESERVED_EXTERNAL_SEED_RANGES.values()),
)

TARGET_REGIMES: Tuple[str, ...] = ("slippery_light", "heavy_sticky", "aniso_lateral_skew")
ALL_REGIMES: Tuple[str, ...] = ("nominal", *TARGET_REGIMES)

PROBE_DYNAMICS_REGIMES: Dict[str, Dict[str, float]] = {
    "nominal": {
        "cube_mass": 0.65,
        "floor_friction": 0.52,
        "pusher_gear": 18.0,
        "pusher_damping": 5.0,
        "gear_ratio_y": 1.0,
    },
    "slippery_light": {
        "cube_mass": 0.24,
        "floor_friction": 0.09,
        "pusher_gear": 27.0,
        "pusher_damping": 3.4,
        "gear_ratio_y": 1.0,
    },
    "heavy_sticky": {
        "cube_mass": 1.55,
        "floor_friction": 0.80,
        "pusher_gear": 17.5,
        "pusher_damping": 6.0,
        "stiction_pos_x": 1.45,
        "stiction_neg_x": 1.45,
        "viscous_drag": 2.3,
        "gear_ratio_y": 1.0,
    },
    "aniso_lateral_skew": {
        "cube_mass": 0.62,
        "floor_friction": 0.44,
        "pusher_gear": 19.5,
        "pusher_damping": 4.8,
        "aniso_drag_major": 3.8,
        "aniso_drag_minor": 0.35,
        "aniso_drag_angle": math.pi / 4.0,
        "yaw_spin_drag": 0.08,
        "gear_ratio_y": -1.0,
    },
}

STAGE_STEPS: int = 16
HOLD_START: int = 13
REST_TOLERANCE: float = 1e-7
MAX_NAV_STEPS: int = 50
GOAL_RADIUS: float = 0.115


def verify_seed_hygiene(seeds: Sequence[int]) -> None:
    """Assert 100% seed disjointness against all v1-v4 dev, holdout, fresh, retired, and replication pools."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be non-empty and strictly unique")
    assert set(DEV_SEEDS).isdisjoint(CONFIRM_SEEDS), "DEV_SEEDS and CONFIRM_SEEDS must be disjoint"
    retired_all = {s for pool in RETIRED_SPLIT_SEEDS.values() for s in pool}
    split_all = {s for pool in SPLIT_SEEDS.values() for s in pool}
    for s in seeds:
        si = int(s)
        if si in retired_all or si in split_all:
            raise ValueError(f"Seed {si} overlaps existing SPLIT_SEEDS / RETIRED_SPLIT_SEEDS!")
        for lo, hi in FORBIDDEN_PREVIOUS_RANGES:
            if lo <= si <= hi:
                raise ValueError(f"Seed {si} falls inside reserved range [{lo}, {hi}]!")


def validate_compute_device(device: str, workers: int) -> str:
    """Resolve a physical GPU by UUID before PyTorch initializes CUDA."""
    if workers < 1 or workers > 24:
        raise ValueError(f"CPU worker limit exceeded: workers={workers} must be in [1, 24]")
    if device == "cpu":
        return "cpu"
    if device not in ("cuda:0", "cuda:2"):
        raise ValueError(f"Unsupported device {device!r}")
    index = device.split(":")[1]
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", index, "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise RuntimeError(f"Could not resolve UUID for physical {device}")
    if torch.cuda.is_initialized() and os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("Cannot change physical GPU after CUDA initialization")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    if torch.cuda.device_count() != 1 or not torch.cuda.is_available():
        raise RuntimeError(f"Physical {device} is unavailable after UUID pinning")
    torch.cuda.set_per_process_memory_fraction(0.05, 0)
    return "cuda:0"


# ---------------------------------------------------------------------------
# Exact 2^N Paired Sign-Flip + Holm-Bonferroni + 20,000 Bootstrap CI Stats
# ---------------------------------------------------------------------------


def exact_paired_stats(a: Sequence[float], b: Sequence[float], *, n_boot: int = 20_000) -> Dict[str, Any]:
    """Exact 2^N two-sided paired sign-flip test + 20,000-resample 95% percentile bootstrap CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_a.shape != arr_b.shape or not (1 <= arr_a.size <= 20):
        raise ValueError(f"Expected two aligned 1D arrays of 1..20 seeds, got {arr_a.shape} vs {arr_b.shape}")
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        raise ValueError("Non-finite values in paired comparison")

    delta = arr_a - arr_b
    n = int(delta.size)

    p_two, ci95 = None, None
    if n > 1:
        null_sums = np.zeros(1, dtype=np.float64)
        for d in delta:
            null_sums = np.concatenate((null_sums + d, null_sums - d))
        obs_abs_sum = abs(float(delta.sum()))
        p_two = float((np.abs(null_sums) >= obs_abs_sum - 1e-12).mean())
        rng = np.random.default_rng(38291)
        boot_idx = rng.integers(0, n, size=(int(n_boot), n))
        ci95 = np.percentile(delta[boot_idx].mean(axis=1), [2.5, 97.5]).tolist()

    return {
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "delta_mean": float(delta.mean()),
        "ci95": ci95,
        "wins": int((delta > 1e-12).sum()),
        "ties": int((np.abs(delta) <= 1e-12).sum()),
        "losses": int((delta < -1e-12).sum()),
        "p_two": p_two,
        "per_seed_a": [float(x) for x in arr_a],
        "per_seed_b": [float(x) for x in arr_b],
        "per_seed_delta": [float(x) for x in delta],
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm step-down family-wise error correction preserving original order."""
    m = len(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(sorted(enumerate(p_values), key=lambda kv: kv[1])):
        if not (0.0 <= float(p_val) <= 1.0):
            raise ValueError(f"Invalid p-value: {p_val}")
        running_max = min(1.0, max(running_max, float(p_val) * float(m - rank)))
        adjusted[orig_idx] = running_max
    return adjusted


def _rankdata_avg_ties(x: np.ndarray) -> np.ndarray:
    """1D average-tie ranks without requiring scipy."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr, dtype=np.float64)
    i = 0
    n = arr.size
    while i < n:
        j = i
        while j + 1 < n and abs(arr[order[j + 1]] - arr[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * float(i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rankdata_avg_ties(x)
    ry = _rankdata_avg_ties(y)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    den = math.sqrt(float((rx_c * rx_c).sum() * (ry_c * ry_c).sum()))
    if den <= 1e-12:
        return 0.0
    return float((rx_c * ry_c).sum() / den)


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    n = a.size
    if n < 2:
        return 0.0
    dx = a[:, None] - a[None, :]
    dy = b[:, None] - b[None, :]
    iu = np.triu_indices(n, k=1)
    dx_u = dx[iu]
    dy_u = dy[iu]
    tx = np.abs(dx_u) <= 1e-12
    ty = np.abs(dy_u) <= 1e-12
    concordant = ((dx_u * dy_u) > 1e-24).sum()
    discordant = ((dx_u * dy_u) < -1e-24).sum()
    n0 = len(dx_u)
    n1 = int((tx & (~ty)).sum())
    n2 = int(((~tx) & ty).sum())
    both_tied = int((tx & ty).sum())
    eff_a = n0 - n1 - both_tied
    eff_b = n0 - n2 - both_tied
    den = math.sqrt(float(max(eff_a, 0) * max(eff_b, 0)))
    if den <= 1e-12:
        return 0.0
    return float(int(concordant) - int(discordant)) / den


# ---------------------------------------------------------------------------
# ProbeDynamicsPushSuite & Companion ProbeGoalValueSuite (Real MuJoCo 3.3.7)
# ---------------------------------------------------------------------------


def make_p1_env_config() -> PushCubeV4Config:
    return PushCubeV4Config(
        obs_protocol="partial_state",
        mode="memory_v4",
        include_memory_channels=True,
        max_steps=MAX_NAV_STEPS,
        goal_radius=GOAL_RADIUS,
        randomize_cube_yaw=False,
        cube_mass=0.65,
        floor_friction=0.52,
        pusher_gear=18.0,
        pusher_damping=5.0,
    )


def _physics_aware_expert(env: PushCubeV4Env, target_xy: Optional[Sequence[float]] = None) -> np.ndarray:
    """Evaluator/source-generator expert handling negative gear_ratio_y cleanly (NEVER exposed to learners!)."""
    gy_ratio = float(env._phys.get("gear_ratio_y", 1.0))
    if gy_ratio < 0.0:
        saved = env._phys["gear_ratio_y"]
        env._phys["gear_ratio_y"] = abs(saved)
        act = env.expert_action(target_xy=target_xy).copy()
        env._phys["gear_ratio_y"] = saved
        act[1] = float(np.clip(-act[1] / max(abs(saved), 0.25), -1.0, 1.0))
        return act.astype(np.float32)
    return env.expert_action(target_xy=target_xy).astype(np.float32)


def _stationary_reading(measured: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Suppress sub-resolution changes in the stationary fixture only, never in motion."""
    drift = float(np.max(np.abs(measured - reference)))
    if not np.isfinite(drift) or drift > REST_TOLERANCE:
        raise ValueError(f"Fixture moved beyond stationary sensor resolution: {drift}")
    return reference.copy()


def _build_probe_dynamics_episode(
    env: PushCubeV4Env,
    *,
    regime_name: str,
    geom_seed: int,
    phys_jitter_seed: int,
    shift_split: str,
    use_staging_probe: bool = True,
    custom_phys_override: Optional[Dict[str, float]] = None,
) -> ContactEpisodeV4:
    """Generate one ``ProbeDynamicsPushSuite`` episode with canonical matched ``nav_obs[0]`` at ``t = 16``."""
    # Draw canonical t=16 pre-control start geometry from geom_seed ONLY (100% independent of regime_name!)
    g_rng = np.random.default_rng(int(geom_seed))
    p_rng = np.random.default_rng(int(phys_jitter_seed))

    base_phys = dict(PROBE_DYNAMICS_REGIMES[regime_name])
    if custom_phys_override is not None:
        base_phys.update(custom_phys_override)
    env_params = dict(base_phys)
    for k in ("cube_mass", "floor_friction", "pusher_damping", "pusher_gear"):
        env_params[k] = float(base_phys[k] * p_rng.uniform(0.97, 1.03))

    # Canonical matched pre-control state s_16
    cx16 = float(g_rng.uniform(-0.025, 0.025))
    cy16 = float(g_rng.uniform(-0.030, 0.030))
    gx = float(cx16 + g_rng.uniform(0.37, 0.42))
    gy = float(cy16 + g_rng.uniform(-0.055, 0.055))
    px16 = float(cx16 - g_rng.uniform(0.165, 0.188))
    py16 = float(cy16 + g_rng.uniform(-0.025, 0.025))
    goal_xy = np.array([gx, gy], dtype=np.float32)

    # Probe arena initial micro-jitter (also drawn from g_rng so t=0 is regime-blind!)
    probe_cx0 = float(g_rng.uniform(-0.008, 0.008))
    probe_cy0 = float(g_rng.uniform(-0.008, 0.008))
    probe_px0 = float(probe_cx0 - 0.150 + g_rng.uniform(-0.004, 0.004))
    probe_py0 = float(probe_cy0 - 0.015 + g_rng.uniform(-0.004, 0.004))

    obs_frames: List[np.ndarray] = []
    prop_frames: List[np.ndarray] = []
    hist_acts: List[np.ndarray] = []

    if use_staging_probe:
        # Steps t = 0..11: standardized gentle diagonal probe tap + retract & slide observation in real MuJoCo
        o0 = env.reset(
            pusher_xy=(probe_px0, probe_py0),
            cube_xy=(probe_cx0, probe_cy0),
            cube_yaw=0.0,
            goal_xy=goal_xy,
            obs_goal_xy=goal_xy,
            regime=0,
            query_target=0,
            env_params=env_params,
        )
        obs_frames.append(o0.copy())
        prop_frames.append(env.get_proprio().copy())

        for t in range(10):
            if t < 3:
                a_t = np.array([0.64, 0.0], dtype=np.float32)
            elif t < 6:
                a_t = np.array([0.16, 0.72], dtype=np.float32)
            elif t < 9:
                a_t = np.array([-0.50, -0.44], dtype=np.float32)
            else:
                a_t = np.zeros(2, dtype=np.float32)
            hist_acts.append(a_t)
            o_nxt, _ = env.step_physics(a_t)
            obs_frames.append(o_nxt.copy())
            prop_frames.append(env.get_proprio().copy())

        # Steps t = 10..12: 3-step smooth fixture recentering to s_16 (avoids 1-frame teleport spike!)
        cur_px = float(env.data.qpos[env.j_px_q])
        cur_py = float(env.data.qpos[env.j_py_q])
        cur_cx = float(env.data.qpos[env.cube_q])
        cur_cy = float(env.data.qpos[env.cube_q + 1])
        o_hold0 = obs_frames[-1]
        for k_r in (1, 2, 3):
            frac = float(k_r) / 3.0
            a_zero = np.zeros(2, dtype=np.float32)
            hist_acts.append(a_zero)
            o_r = env.reset(
                pusher_xy=(px16, py16) if k_r == 3 else (cur_px + frac * (px16 - cur_px), cur_py + frac * (py16 - cur_py)),
                cube_xy=(cx16, cy16) if k_r == 3 else (cur_cx + frac * (cx16 - cur_cx), cur_cy + frac * (cy16 - cur_cy)),
                cube_yaw=0.0,
                goal_xy=goal_xy,
                obs_goal_xy=goal_xy,
                regime=0,
                query_target=0,
                env_params=env_params,
            )
            obs_frames.append(o_r.copy())
            prop_frames.append(env.get_proprio().copy())
            if k_r == 3:
                o_hold0 = o_r.copy()

        # Steps t = 13..15: 3 real MuJoCo zero-action hold steps arriving at canonical matched nav_obs[0] at t=16!
        hold_drift = 0.0
        for _ in range(3):
            a_zero = np.zeros(2, dtype=np.float32)
            hist_acts.append(a_zero)
            o_h, _ = env.step_physics(a_zero)
            hold_drift = max(hold_drift, float(np.max(np.abs(o_h - o_hold0))))
            obs_frames.append(_stationary_reading(o_h, o_hold0))
            prop_frames.append(_stationary_reading(env.get_proprio(), prop_frames[HOLD_START]))
    else:
        # Neutral non-contact staging motion ending at s_16
        o_start = env.reset(
            pusher_xy=(px16 - 0.08, py16),
            cube_xy=(cx16, cy16),
            cube_yaw=0.0,
            goal_xy=goal_xy,
            obs_goal_xy=goal_xy,
            regime=0,
            query_target=0,
            env_params=env_params,
        )
        obs_frames.append(o_start.copy())
        prop_frames.append(env.get_proprio().copy())
        for t in range(STAGE_STEPS):
            if t < 12:
                px_c, py_c = float(env.data.qpos[env.j_px_q]), float(env.data.qpos[env.j_py_q])
                pvx_c, pvy_c = float(env.data.qvel[env.j_px_v]), float(env.data.qvel[env.j_py_v])
                a_t = np.clip(
                    np.array([2.2 * (px16 - px_c) - 0.35 * pvx_c, 2.2 * (py16 - py_c) - 0.35 * pvy_c]),
                    -0.45,
                    0.45,
                ).astype(np.float32)
            else:
                if t == 12:
                    o_hold0 = env.reset(
                        pusher_xy=(px16, py16),
                        cube_xy=(cx16, cy16),
                        cube_yaw=0.0,
                        goal_xy=goal_xy,
                        obs_goal_xy=goal_xy,
                        regime=0,
                        query_target=0,
                        env_params=env_params,
                    )
                a_t = np.zeros(2, dtype=np.float32)
            hist_acts.append(a_t)
            o_nxt, _ = env.step_physics(a_t)
            obs_frames.append(_stationary_reading(o_nxt, o_hold0) if t >= 12 else o_nxt.copy())
            prop_frames.append(env.get_proprio().copy())
        hold_drift = 0.0

    assert len(obs_frames) == STAGE_STEPS + 1 and len(hist_acts) == STAGE_STEPS
    init_qpos = env.data.qpos.copy()
    init_qvel = env.data.qvel.copy()

    # Roll out internal physics-aware reference trajectory ONLY for dataset deduplication & oracle audit
    nav_obs_list = [obs_frames[-1].copy()]
    nav_prop_list = [prop_frames[-1].copy()]
    nav_acts_list: List[np.ndarray] = []
    hit_wall = False
    for _step in range(env.cfg.max_steps):
        a_exp = _physics_aware_expert(env)
        nav_acts_list.append(a_exp)
        o_n, info_n = env.step_physics(a_exp)
        nav_obs_list.append(o_n.copy())
        nav_prop_list.append(env.get_proprio().copy())
        hit_wall = hit_wall or bool(info_n["hit_wall"])
        if info_n["reached"] and info_n["cube_speed"] < 0.40 and not hit_wall:
            break

    obs_seq = np.stack(obs_frames, axis=0).astype(np.float32)
    prop_seq = np.stack(prop_frames, axis=0).astype(np.float32)
    hist_actions = np.stack(hist_acts, axis=0).astype(np.float32)
    nav_obs = np.stack(nav_obs_list, axis=0).astype(np.float32)
    nav_prop = np.stack(nav_prop_list, axis=0).astype(np.float32)
    nav_actions = np.stack(nav_acts_list, axis=0).astype(np.float32)
    g_obs = env.goal_obs(goal_xy)

    return ContactEpisodeV4(
        env_name="pushcube_v4",
        obs_protocol="partial_state",
        mode="memory_v4",
        shift_name=regime_name,
        shift_split=shift_split,
        obs_seq=obs_seq,
        proprio_seq=prop_seq,
        hist_actions=hist_actions,
        write_mask=np.ones(obs_seq.shape[0], dtype=np.float32),
        goal_obs=g_obs,
        prev_action=hist_actions[-1].copy(),
        first_action_target=nav_actions[0].copy(),
        next_obs_target=nav_obs[1].copy(),
        nav_obs=nav_obs,
        nav_proprio=nav_prop,
        nav_actions=nav_actions,
        regime=ALL_REGIMES.index(regime_name),
        query_target=0,
        cue_times=(0, 4),
        cue_bits=(1,),
        distractor_times=(12, 15),
        init_qpos=init_qpos,
        init_qvel=init_qvel,
        goal_xyz=np.array([goal_xy[0], goal_xy[1], 0.055], dtype=np.float32),
        env_params=env_params,
        meta={
            "task": "probe_dynamics_push",
            "reference_clean": bool(not hit_wall and info_n["reached"] and info_n["cube_speed"] < 0.40),
            "geometry_seed": int(geom_seed),
            "regime_name": regime_name,
            "obs_goal_xy": goal_xy.copy(),
            "hold_drift": hold_drift,
        },
    )


def _build_probe_goal_value_episode(
    env: PushCubeV4Env,
    *,
    goal_sign: int,
    rule_polarity: int,
    geom_seed: int,
) -> Tuple[ContactEpisodeV4, np.ndarray]:
    """Build companion ``ProbeGoalValueSuite`` episode (nominal physics, probe cue selects symmetric goal pad).

    Tests Stage P2 compatibility: ``delivered`` (reaching either symmetric pad cleanly) is separable
    from ``success`` (reaching the pad matching ``rule_polarity * cue_bit``).
    """
    rng = np.random.default_rng(int(geom_seed))
    cue_bit = int(goal_sign) * int(rule_polarity)  # true target goal_sign = rule_polarity * cue_bit
    env_params = dict(PROBE_DYNAMICS_REGIMES["nominal"])
    for k in ("cube_mass", "floor_friction", "pusher_damping", "pusher_gear"):
        env_params[k] = float(env_params[k] * rng.uniform(0.97, 1.03))

    cx16 = float(rng.uniform(-0.02, 0.02))
    cy16 = float(rng.uniform(-0.02, 0.02))
    gx_base = float(0.38 + rng.uniform(-0.02, 0.02))
    gy_mag = float(0.20 + rng.uniform(-0.015, 0.015))
    obs_goal_xy = np.array([gx_base, 0.0], dtype=np.float32)
    true_goal_xy = np.array([gx_base, float(goal_sign) * gy_mag], dtype=np.float32)
    pad_pos_xy = np.array([gx_base, +gy_mag], dtype=np.float32)
    pad_neg_xy = np.array([gx_base, -gy_mag], dtype=np.float32)
    px16 = float(cx16 - rng.uniform(0.17, 0.19))
    py16 = float(cy16 + rng.uniform(-0.02, 0.02))

    o0 = env.reset(
        pusher_xy=(px16, py16),
        cube_xy=(cx16, cy16),
        cube_yaw=0.0,
        goal_xy=true_goal_xy,
        obs_goal_xy=obs_goal_xy,
        regime=int(goal_sign),
        query_target=0,
        env_params=env_params,
    )
    # Staging t = 0..15: novel probe cue pulse on channel s_key_b during t = 2..5, zero for t = 6..16!
    obs_frames = [o0.copy()]
    prop_frames = [env.get_proprio().copy()]
    hist_acts: List[np.ndarray] = []
    for t in range(STAGE_STEPS):
        a_zero = np.zeros(2, dtype=np.float32)
        hist_acts.append(a_zero)
        s_kb = float(0.85 * cue_bit) if (2 <= t + 1 <= 5) else 0.0
        o_nxt, _ = env.step_physics(a_zero, s_key_b=s_kb)
        obs_frames.append(o_nxt.copy())
        prop_frames.append(env.get_proprio().copy())

    init_qpos = env.data.qpos.copy()
    init_qvel = env.data.qvel.copy()
    nav_obs_list = [obs_frames[-1].copy()]
    nav_prop_list = [prop_frames[-1].copy()]
    nav_acts_list: List[np.ndarray] = []
    hit_wall = False
    for _ in range(env.cfg.max_steps):
        a_exp = _physics_aware_expert(env, target_xy=true_goal_xy)
        nav_acts_list.append(a_exp)
        o_n, info_n = env.step_physics(a_exp)
        nav_obs_list.append(o_n.copy())
        nav_prop_list.append(env.get_proprio().copy())
        hit_wall = hit_wall or bool(info_n["hit_wall"])
        if info_n["reached"] and info_n["cube_speed"] < 0.40 and not hit_wall:
            break

    cand_goals = np.stack([env.goal_obs(pad_pos_xy), env.goal_obs(pad_neg_xy)], axis=0).astype(np.float32)
    ep = ContactEpisodeV4(
        env_name="pushcube_v4",
        obs_protocol="partial_state",
        mode="memory_v4",
        shift_name="nominal",
        shift_split="nominal",
        obs_seq=np.stack(obs_frames, axis=0).astype(np.float32),
        proprio_seq=np.stack(prop_frames, axis=0).astype(np.float32),
        hist_actions=np.stack(hist_acts, axis=0).astype(np.float32),
        write_mask=np.ones(STAGE_STEPS + 1, dtype=np.float32),
        goal_obs=env.goal_obs(obs_goal_xy),
        prev_action=np.zeros(2, dtype=np.float32),
        first_action_target=nav_acts_list[0].copy(),
        next_obs_target=nav_obs_list[1].copy(),
        nav_obs=np.stack(nav_obs_list, axis=0).astype(np.float32),
        nav_proprio=np.stack(nav_prop_list, axis=0).astype(np.float32),
        nav_actions=np.stack(nav_acts_list, axis=0).astype(np.float32),
        regime=int(goal_sign),
        query_target=0,
        cue_times=(2, 5),
        cue_bits=(int(cue_bit),),
        distractor_times=(),
        init_qpos=init_qpos,
        init_qvel=init_qvel,
        goal_xyz=np.array([true_goal_xy[0], true_goal_xy[1], 0.055], dtype=np.float32),
        env_params=env_params,
        meta={
            "task": "probe_goal_value",
            "reference_clean": bool(not hit_wall and info_n["reached"] and info_n["cube_speed"] < 0.40),
            "obs_goal_xy": obs_goal_xy.copy(),
            "pad_pos_xy": pad_pos_xy.copy(),
            "pad_neg_xy": pad_neg_xy.copy(),
            "cue_bit": int(cue_bit),
            "rule_polarity": int(rule_polarity),
        },
    )
    return ep, cand_goals


# ---------------------------------------------------------------------------
# Phase-0 Nominal Source Dataset Builder (Expert + Off-Policy Exploratory + CF Branches)
# ---------------------------------------------------------------------------


def build_nominal_source_training_data(
    seed: int,
    env: PushCubeV4Env,
    *,
    n_expert: int = 64,
    n_exploratory: int = 56,
) -> Tuple[List[ContactEpisodeV4], List[OnlineEpisodeRecord], Dict[str, np.ndarray]]:
    """Build strictly NOMINAL source dataset (demonstrations + diverse off-policy rollouts + CF branches).

    - The source mixes nominal probe demonstrations, neutral staging and mild
      intra-source jitter on exploratory trajectories.
    - Includes diverse off-policy nominal exploratory rollouts (over-thrust, under-thrust, braking,
      lateral perturbations, wrong-pad deliveries) + local contact perturbation transitions so
      ``P_phi``, ``V_psi``, ``D_psi``, and ``SurpriseRing`` ``d_t`` accurately rank off-policy
      candidate actions without ``ContactServo``.
    """
    rng = np.random.default_rng(int(seed) * 1009 + 31)
    raw_contact_eps: List[ContactEpisodeV4] = []
    records: List[OnlineEpisodeRecord] = []
    cf_obs_t: List[np.ndarray] = []
    cf_act_t: List[np.ndarray] = []
    cf_next_obs: List[np.ndarray] = []

    # 1) Clean nominal expert demonstrations (100% nominal physics ONLY; mix neutral & nominal staging probe
    # so P_phi predicts nominal probe dynamics accurately and delta_jepa ~ 0 on nominal probe!)
    for i in range(int(n_expert)):
        g_seed = int(seed) * 100_000 + 1000 + i
        p_seed = int(seed) * 100_000 + 5000 + i
        has_probe = bool(i % 2 == 0)
        ep = _build_probe_dynamics_episode(
            env,
            regime_name="nominal",
            geom_seed=g_seed,
            phys_jitter_seed=p_seed,
            shift_split="nominal",
            use_staging_probe=has_probe,
        )
        if not ep.meta["reference_clean"]:
            raise ValueError(f"Cannot use failed source rollout {g_seed} as a positive demonstration")
        raw_contact_eps.append(ep)
        full_obs = np.concatenate([ep.obs_seq[:-1], ep.nav_obs], axis=0).astype(np.float32)
        full_act = np.concatenate([ep.hist_actions, ep.nav_actions], axis=0).astype(np.float32)
        records.append(
            OnlineEpisodeRecord(
                obs_seq=full_obs,
                act_seq=full_act,
                goal_obs=ep.goal_obs.copy(),
                control_start=STAGE_STEPS,
                success=1.0,
                delivered=1.0,
                collided=0.0,
                is_expert=True,
                reset_boundary_step=11,
                metadata={"kind": "nominal_expert"},
            )
        )

        # Sample 3 states along this nominal rollout and step 5 counterfactual candidate actions
        nav_len = int(ep.nav_actions.shape[0])
        sample_steps = sorted({0, nav_len // 3, min(nav_len - 1, (2 * nav_len) // 3)})
        cand_probes = [
            np.array([0.95, 0.0], dtype=np.float32),
            np.array([0.25, 0.0], dtype=np.float32),
            np.array([-0.55, 0.0], dtype=np.float32),
            np.array([0.60, 0.55], dtype=np.float32),
            np.array([0.60, -0.55], dtype=np.float32),
        ]
        for st_idx in sample_steps:
            # Replay from init_qpos to st_idx to get exact MuJoCo physical state
            env.reset(
                goal_xy=ep.goal_xy,
                obs_goal_xy=ep.goal_xy,
                qpos=ep.init_qpos,
                qvel=ep.init_qvel,
                env_params=ep.env_params,
            )
            for k_s in range(st_idx):
                env.step_physics(ep.nav_actions[k_s])
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            snapshot = np.empty(mujoco.mj_stateSize(env.model, spec))
            mujoco.mj_getState(env.model, env.data, snapshot, spec)
            o_cur = env.get_obs() if st_idx else _stationary_reading(env.get_obs(), ep.obs_seq[-1])
            for a_cf in cand_probes:
                mujoco.mj_setState(env.model, env.data, snapshot, spec)
                mujoco.mj_forward(env.model, env.data)
                o_cf_next, _ = env.step_physics(a_cf)
                cf_obs_t.append(o_cur)
                cf_act_t.append(a_cf)
                cf_next_obs.append(o_cf_next.copy())

    # 2) Diverse off-policy exploratory nominal rollouts (calibrating V_psi, D_psi, P_phi, and SurpriseRing d_t!)
    for i in range(int(n_exploratory)):
        g_seed = int(seed) * 100_000 + 9000 + i
        p_seed = int(seed) * 100_000 + 13000 + i
        # Mild intra-nominal contact jitter (still centered strictly on nominal physics, NO probe tap!)
        mild_nom = {
            "cube_mass": float(rng.uniform(0.46, 0.86)),
            "floor_friction": float(rng.uniform(0.32, 0.68)),
            "pusher_gear": float(rng.uniform(15.5, 20.5)),
            "gear_ratio_y": float(rng.choice([1.0, 1.0, 0.75, 1.25])),
        }
        ep = _build_probe_dynamics_episode(
            env,
            regime_name="nominal",
            geom_seed=g_seed,
            phys_jitter_seed=p_seed,
            shift_split="nominal",
            use_staging_probe=False,
            custom_phys_override=mild_nom,
        )
        raw_contact_eps.append(ep)

        mode_idx = i % 5
        o_cur = env.reset(
            goal_xy=ep.goal_xy,
            obs_goal_xy=ep.goal_xy,
            qpos=ep.init_qpos,
            qvel=ep.init_qvel,
            env_params=ep.env_params,
        )
        nav_o = [_stationary_reading(o_cur, ep.obs_seq[-1])]
        nav_a: List[np.ndarray] = []
        hit_w = False
        reached_clean = False
        delivered_any = False
        wrong_goal = ep.goal_xy.copy()
        wrong_goal[1] = float(ep.goal_xy[1] + (0.26 if ep.goal_xy[1] <= 0.0 else -0.26))

        for step in range(env.cfg.max_steps):
            a_exp = _physics_aware_expert(env)
            if mode_idx == 0:
                # Over-thrust + no braking (causes overshoot / wall collision)
                act = np.clip(1.85 * a_exp + np.array([0.35, 0.0], dtype=np.float32), -1.0, 1.0)
            elif mode_idx == 1:
                # Under-thrust / premature stall
                act = np.clip(0.28 * a_exp, -1.0, 1.0)
            elif mode_idx == 2:
                # Lateral error / noisy exploration
                act = np.clip(a_exp + rng.normal(0.0, 0.42, size=2).astype(np.float32), -1.0, 1.0)
            elif mode_idx == 3:
                # Wrong-goal clean physical delivery (separates D_psi=1 from V_psi=0 for Stage P2!)
                act = _physics_aware_expert(env, target_xy=wrong_goal)
            else:
                # Slightly noisy near-expert success/near-miss
                act = np.clip(a_exp + rng.normal(0.0, 0.16, size=2).astype(np.float32), -1.0, 1.0)

            nav_a.append(act.astype(np.float32))
            o_cur, info = env.step_physics(act)
            nav_o.append(o_cur.copy())
            hit_w = hit_w or bool(info["hit_wall"])
            if mode_idx == 3:
                d_wrong = float(np.linalg.norm(info["cube_xy"] - wrong_goal.astype(np.float64)))
                if d_wrong <= env.cfg.goal_radius and info["cube_speed"] < 0.40 and not hit_w:
                    delivered_any = True
            if info["reached"] and info["cube_speed"] < 0.40 and not hit_w:
                reached_clean = True
                delivered_any = True
                break

        full_obs = np.concatenate([ep.obs_seq[:-1], np.stack(nav_o, axis=0)], axis=0).astype(np.float32)
        full_act = np.concatenate([ep.hist_actions, np.stack(nav_a, axis=0)], axis=0).astype(np.float32)
        records.append(
            OnlineEpisodeRecord(
                obs_seq=full_obs,
                act_seq=full_act,
                goal_obs=ep.goal_obs.copy(),
                control_start=STAGE_STEPS,
                success=1.0 if (reached_clean and not hit_w) else 0.0,
                delivered=1.0 if (delivered_any and not hit_w) else 0.0,
                collided=1.0 if hit_w else 0.0,
                is_expert=False,
                reset_boundary_step=11,
                metadata={"kind": f"nominal_explore_{mode_idx}"},
            )
        )

    # 3) 16 strictly nominal two-pad source demonstrations (teaching V_psi/D_psi cue-conditioned goal value on s_key_a
    # while leaving s_key_b 100% unseen for ProbeGoalValueSuite & Stage P2!)
    for i in range(16):
        gs = 1 if (i % 2 == 0) else -1
        ep_sym, cg_sym = _build_probe_goal_value_episode(
            env, goal_sign=gs, rule_polarity=1, geom_seed=int(seed) * 100_000 + 17_000 + i
        )
        if not ep_sym.meta["reference_clean"]:
            raise ValueError(f"Cannot use failed two-pad rollout {i} as a positive demonstration")
        # Move source cue onto s_key_a (channel 13) and keep s_key_b (channel 14) strictly 0.0!
        ep_sym.obs_seq[:, 13] = ep_sym.obs_seq[:, 14]
        ep_sym.obs_seq[:, 14] = 0.0
        raw_contact_eps.append(ep_sym)
        full_obs_s = np.concatenate([ep_sym.obs_seq[:-1], ep_sym.nav_obs], axis=0).astype(np.float32)
        full_act_s = np.concatenate([ep_sym.hist_actions, ep_sym.nav_actions], axis=0).astype(np.float32)
        true_pad_obs = cg_sym[0].copy() if gs > 0 else cg_sym[1].copy()
        wrong_pad_obs = cg_sym[1].copy() if gs > 0 else cg_sym[0].copy()
        records.append(
            OnlineEpisodeRecord(
                obs_seq=full_obs_s,
                act_seq=full_act_s,
                goal_obs=true_pad_obs,
                control_start=STAGE_STEPS,
                success=1.0,
                delivered=1.0,
                collided=0.0,
                is_expert=True,
                metadata={"kind": "nominal_twopad_pos"},
            )
        )
        records.append(
            OnlineEpisodeRecord(
                obs_seq=full_obs_s,
                act_seq=full_act_s,
                goal_obs=wrong_pad_obs,
                control_start=STAGE_STEPS,
                success=0.0,
                delivered=1.0,
                collided=0.0,
                is_expert=False,
                metadata={"kind": "nominal_twopad_wrong_goal"},
            )
        )

    cf_dict = {
        "obs_t": np.stack(cf_obs_t, axis=0).astype(np.float32),
        "action": np.stack(cf_act_t, axis=0).astype(np.float32),
        "next_obs": np.stack(cf_next_obs, axis=0).astype(np.float32),
    }
    return raw_contact_eps, records, cf_dict


# ---------------------------------------------------------------------------
# Regime-Blindness Gate Audit on nav_obs[0] (Linear & MLP Classifiers)
# ---------------------------------------------------------------------------


def audit_nav_obs0_regime_blindness(episodes_4regime: Sequence[ContactEpisodeV4], seed: int) -> Dict[str, Any]:
    """Verify ``nav_obs[0]`` at ``t = 16`` is statistically identical across all 4 physical regimes.

    Checks:
    1. Stratified 4-fold cross-validated Ridge/Linear 4-way classifier on ``nav_obs[0]`` (chance = 0.25, gate <= 0.30).
    2. Stratified 4-fold cross-validated 2-layer MLP 4-way classifier on ``nav_obs[0]`` (chance = 0.25, gate <= 0.30).
    3. Mean & worst pairwise binary linear classifier accuracy on ``nav_obs[0]`` (chance = 0.50).
    4. Staging probe trajectory ``obs_seq[0:12]`` 4-way linear oracle decodability (gate >= 0.90).
    """
    x_nav0 = np.stack([ep.nav_obs[0] for ep in episodes_4regime], axis=0).astype(np.float32)
    x_probe = np.stack([ep.obs_seq[:12].reshape(-1) for ep in episodes_4regime], axis=0).astype(np.float32)
    y = np.array([ALL_REGIMES.index(str(ep.meta["regime_name"])) for ep in episodes_4regime], dtype=np.int64)
    max_hold_drift = float(max(float(ep.meta.get("hold_drift", 0.0)) for ep in episodes_4regime))

    # Hold all physics variants of a geometry in the same fold. Equal inputs
    # with mutually exclusive labels provide a stronger check than probe scores.
    n_folds = 4
    geometry = np.array([int(ep.meta["geometry_seed"]) for ep in episodes_4regime])
    groups = np.unique(geometry)
    if groups.size < n_folds:
        raise ValueError("Need at least four independent, paired geometries")
    fold_ids = np.empty_like(y)
    rng = np.random.default_rng(int(seed) + 5501)
    for k, group in enumerate(rng.permutation(groups)):
        rows = np.flatnonzero(geometry == group)
        if sorted(y[rows]) != list(range(len(ALL_REGIMES))):
            raise ValueError("Each geometry must contain all four physical regimes exactly once")
        public = set()
        for i in rows:
            ep = episodes_4regime[i]
            public.add(tuple(a.tobytes() for a in (
                ep.obs_seq[HOLD_START:], ep.nav_obs[0], ep.goal_obs,
                ep.hist_actions[HOLD_START:], ep.prev_action, ep.proprio_seq[HOLD_START:],
            )))
        if len(public) != 1:
            raise ValueError("Physical regime visible in the paired pre-control observations")
        fold_ids[rows] = k % n_folds

    def _cv_ridge_multiclass(x_all: np.ndarray, n_classes: int, reg: float = 1.0) -> float:
        preds = np.zeros(len(y), dtype=np.int64)
        for f in range(n_folds):
            tr = fold_ids != f
            te = fold_ids == f
            mu = x_all[tr].mean(axis=0, keepdims=True)
            sd = x_all[tr].std(axis=0, keepdims=True) + 1e-5
            x_tr = np.hstack([(x_all[tr] - mu) / sd, np.ones((tr.sum(), 1), dtype=np.float32)])
            x_te = np.hstack([(x_all[te] - mu) / sd, np.ones((te.sum(), 1), dtype=np.float32)])
            y_oh = np.eye(n_classes, dtype=np.float64)[y[tr]]
            w = np.linalg.solve(x_tr.T @ x_tr + reg * np.eye(x_tr.shape[1]), x_tr.T @ y_oh)
            preds[te] = (x_te @ w).argmax(axis=1)
        return float((preds == y).mean())

    def _cv_mlp_multiclass(x_all: np.ndarray, n_classes: int) -> float:
        torch.manual_seed(int(seed) + 881)
        preds = np.zeros(len(y), dtype=np.int64)
        for f in range(n_folds):
            tr = fold_ids != f
            te = fold_ids == f
            mu = x_all[tr].mean(axis=0, keepdims=True)
            sd = x_all[tr].std(axis=0, keepdims=True) + 1e-5
            x_tr_t = torch.from_numpy((x_all[tr] - mu) / sd)
            y_tr_t = torch.from_numpy(y[tr])
            x_te_t = torch.from_numpy((x_all[te] - mu) / sd)
            mlp = nn.Sequential(nn.Linear(x_all.shape[1], 32), nn.GELU(), nn.Linear(32, n_classes))
            opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=1e-2)
            for _ in range(80):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(mlp(x_tr_t), y_tr_t).backward()
                opt.step()
            with torch.no_grad():
                preds[te] = mlp(x_te_t).argmax(dim=-1).numpy()
        return float((preds == y).mean())

    lin_4way = _cv_ridge_multiclass(x_nav0, len(ALL_REGIMES))
    mlp_4way = _cv_mlp_multiclass(x_nav0, len(ALL_REGIMES))
    probe_oracle_4way = _cv_ridge_multiclass(x_probe, len(ALL_REGIMES), reg=1e-2)

    # Pairwise binary linear checks on nav_obs[0]
    binary_accs: Dict[str, float] = {}
    for i in range(len(ALL_REGIMES)):
        for j in range(i + 1, len(ALL_REGIMES)):
            sub = (y == i) | (y == j)
            xs = x_nav0[sub]
            ys = (y[sub] == j).astype(np.float64)
            fs = fold_ids[sub]
            p_bin = np.zeros(len(ys), dtype=np.int64)
            for f in range(n_folds):
                tr, te = fs != f, fs == f
                mu = xs[tr].mean(axis=0, keepdims=True)
                sd = xs[tr].std(axis=0, keepdims=True) + 1e-5
                x_tr = np.hstack([(xs[tr] - mu) / sd, np.ones((tr.sum(), 1))])
                x_te = np.hstack([(xs[te] - mu) / sd, np.ones((te.sum(), 1))])
                w = np.linalg.solve(x_tr.T @ x_tr + 1.0 * np.eye(x_tr.shape[1]), x_tr.T @ (2.0 * ys[tr] - 1.0))
                p_bin[te] = ((x_te @ w) >= 0.0).astype(np.int64)
            binary_accs[f"{ALL_REGIMES[i]}_vs_{ALL_REGIMES[j]}"] = float((p_bin == ys).mean())

    mean_bin = float(np.mean(list(binary_accs.values())))
    return {
        "n_episodes": len(episodes_4regime),
        "bitwise_equal_geometry_groups": int(groups.size),
        "nav_obs0_4way_linear_acc": lin_4way,
        "nav_obs0_4way_mlp_acc": mlp_4way,
        "nav_obs0_binary_mean_acc": mean_bin,
        "nav_obs0_binary_pairs": binary_accs,
        "probe_prefix_4way_oracle_acc": probe_oracle_4way,
        "max_hold_drift": max_hold_drift,
        "blindness_gate_passed": bool(lin_4way <= 0.30 and mlp_4way <= 0.30 and mean_bin <= 0.55 and probe_oracle_4way >= 0.90),
    }


# ---------------------------------------------------------------------------
# Closed-Loop Rollout, Multi-Round Online Collection, & Candidate Ranking Audits
# ---------------------------------------------------------------------------


def rollout_closed_loop_episode(
    env: PushCubeV4Env,
    model: BidirectionalMQRJEPAWorldModel,
    ep: ContactEpisodeV4,
    *,
    use_direct_actor: bool = False,
    explore_temp: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    candidate_goal_obs: Optional[np.ndarray] = None,
    clear_probe: bool = False,
) -> Tuple[OnlineEpisodeRecord, Dict[str, Any]]:
    """Execute real closed-loop MuJoCo 3.3.7 rollout (ZERO ContactServo!) and record full trajectory."""
    mpc = CandidateMPCController(model)
    dev, dt = model.device, model.dtype
    model.eval()

    obs_goal = ep.meta.get("obs_goal_xy", ep.goal_xy)
    o_cur = env.reset(
        goal_xy=ep.goal_xy,
        obs_goal_xy=obs_goal,
        regime=ep.regime,
        query_target=ep.query_target,
        qpos=ep.init_qpos,
        qvel=ep.init_qvel,
        env_params=ep.env_params,
    )

    dynamics = ep.meta.get("task") == "probe_dynamics_push"
    if clear_probe and not dynamics:
        raise ValueError("The probe erasure is defined only for physical staging")
    if dynamics:
        o_cur = _stationary_reading(o_cur, ep.obs_seq[-1])
    start = HOLD_START if clear_probe else 0
    # Erasing the probe resets memory before the identical quiet tail.
    state = model.reset_online_state(1)
    pre_o = torch.as_tensor(ep.obs_seq, device=dev, dtype=dt)
    pre_a = torch.as_tensor(ep.hist_actions, device=dev, dtype=dt)
    zeros_a = torch.zeros(1, model.cfg.action_dim, device=dev, dtype=dt)
    with torch.no_grad():
        for t_p in range(start, int(pre_o.shape[0]) - 1):
            pa_step = zeros_a if t_p == start else pre_a[t_p - 1 : t_p]
            _, _, state, _ = model.step_online_rings(pre_o[t_p : t_p + 1], pa_step, state)
        _, z_g = model.encode(torch.as_tensor(ep.goal_obs, device=dev, dtype=dt).unsqueeze(0))
        cand_zg = None
        if candidate_goal_obs is not None:
            _, cand_zg = model.encode(torch.as_tensor(candidate_goal_obs, device=dev, dtype=dt))

    nav_obs_trace = [o_cur.copy()]
    nav_act_trace: List[np.ndarray] = []
    step_ms_list: List[float] = []
    prev_a = ep.prev_action.copy()
    hit_wall = False
    reached_clean = False

    for _step in range(env.cfg.max_steps):
        t_st = time.perf_counter()
        with torch.no_grad():
            _, z_t, state, _ = model.step_online_rings(o_cur, prev_a, state)
            pa_t = torch.as_tensor(prev_a, device=dev, dtype=dt).unsqueeze(0)

            if cand_zg is not None:
                best_sc = -float("inf")
                best_a: Optional[torch.Tensor] = None
                all_acts: List[torch.Tensor] = []
                all_scs: List[float] = []
                for k_g in range(int(cand_zg.shape[0])):
                    zg_k = cand_zg[k_g : k_g + 1]
                    ak, inf_k = mpc.evaluate_candidates(
                        z_t, state.m_t, zg_k, pa_t, ring_readouts=state.ring_readouts
                    )
                    sck = float(inf_k["scores"].max().item())
                    all_acts.append(ak)
                    all_scs.append(sck)
                    if sck > best_sc or best_a is None:
                        best_sc = sck
                        best_a = ak
                if explore_temp is not None and rng is not None and explore_temp > 0.0:
                    logits = np.array(all_scs, dtype=np.float64) / float(explore_temp)
                    logits -= logits.max()
                    probs = np.exp(logits) / np.exp(logits).sum()
                    pick = int(rng.choice(len(all_acts), p=probs))
                    act_t = all_acts[pick]
                else:
                    assert best_a is not None
                    act_t = best_a
            elif use_direct_actor:
                act_t = model.propose_action(z_t, state.m_t, z_g, pa_t, ring_readouts=state.ring_readouts)
            else:
                act_best, info_c = mpc.evaluate_candidates(
                    z_t, state.m_t, z_g, pa_t, ring_readouts=state.ring_readouts
                )
                if explore_temp is not None and rng is not None and explore_temp > 0.0:
                    sc_np = info_c["scores"][0].detach().cpu().numpy().astype(np.float64)
                    logits = (sc_np - sc_np.max()) / max(float(explore_temp), 1e-4)
                    probs = np.exp(logits)
                    probs = probs / probs.sum()
                    pick = int(rng.choice(len(probs), p=probs))
                    act_t = info_c["candidates"][0, pick : pick + 1, 0]
                else:
                    act_t = act_best

        step_ms_list.append((time.perf_counter() - t_st) * 1e3)
        act_np = act_t[0].detach().cpu().numpy().astype(np.float32)
        nav_act_trace.append(act_np)
        o_cur, info = env.step_physics(act_np)
        nav_obs_trace.append(o_cur.copy())
        prev_a = act_np
        hit_wall = hit_wall or bool(info["hit_wall"])
        if hit_wall:
            break
        if info["reached"] and info["cube_speed"] < 0.40:
            reached_clean = True
            break

    ok = bool(reached_clean and not hit_wall)
    # Check physical delivery (for ProbeGoalValueSuite, reaching EITHER symmetric pad counts as delivered!)
    delivered = ok
    if (not delivered) and (not hit_wall) and ("pad_pos_xy" in ep.meta) and ("pad_neg_xy" in ep.meta):
        c_xy = info["cube_xy"]
        d_pos = float(np.linalg.norm(c_xy - np.asarray(ep.meta["pad_pos_xy"], dtype=np.float64)))
        d_neg = float(np.linalg.norm(c_xy - np.asarray(ep.meta["pad_neg_xy"], dtype=np.float64)))
        if min(d_pos, d_neg) <= env.cfg.goal_radius and info["cube_speed"] < 0.40:
            delivered = True

    full_obs = np.concatenate([ep.obs_seq[start:-1], np.stack(nav_obs_trace, axis=0)], axis=0).astype(np.float32)
    full_act = np.concatenate([ep.hist_actions[start:], np.stack(nav_act_trace, axis=0)], axis=0).astype(np.float32)
    goal_used = ep.goal_obs.copy()
    if candidate_goal_obs is not None and len(nav_act_trace) > 0:
        # Store factual executedpad goal_obs when delivered to a candidate pad so V_psi binds factual (pad, outcome)
        c_xy = info["cube_xy"]
        d_pos = float(np.linalg.norm(c_xy - np.asarray(ep.meta["pad_pos_xy"], dtype=np.float64)))
        d_neg = float(np.linalg.norm(c_xy - np.asarray(ep.meta["pad_neg_xy"], dtype=np.float64)))
        goal_used = candidate_goal_obs[0].copy() if d_pos <= d_neg else candidate_goal_obs[1].copy()

    rec = OnlineEpisodeRecord(
        obs_seq=full_obs,
        act_seq=full_act,
        goal_obs=goal_used,
        control_start=STAGE_STEPS - start,
        success=1.0 if ok else 0.0,
        delivered=1.0 if delivered else 0.0,
        collided=1.0 if hit_wall else 0.0,
        is_expert=False,
        reset_boundary_step=(11 if dynamics and not clear_probe else None),
        metadata={"unsettled_at_timeout": bool(
            not ok and not hit_wall and info["goal_dist"] <= env.cfg.goal_radius
        )},
        candidate_goal_obs=candidate_goal_obs,
    )
    return rec, {
        "success": float(ok),
        "delivered": float(delivered),
        "collided": float(hit_wall),
        "final_dist": float(info["goal_dist"]),
        "steps": len(nav_act_trace),
        "step_ms_list": step_ms_list,
        "actions": np.stack(nav_act_trace, axis=0).astype(np.float32),
    }


@torch.no_grad()
def evaluate_prediction_and_value_on_records(
    model: BidirectionalMQRJEPAWorldModel,
    records: Sequence[OnlineEpisodeRecord],
) -> Dict[str, float]:
    """Evaluate 1/3/5-step JEPA latent prediction MSE (raw & persistence-normalized) and Value/Delivery Brier."""
    model.eval()
    batch = collate_episode_records(records, device=model.device)
    roll = model.forward_sequence(batch["obs_seq"], batch["act_seq"])
    z_seq = roll["z_seq"]
    m_seq = roll["m_seq"]
    ro_seq = roll["ring_readouts_seq"]
    cm = batch["control_mask"] * batch["valid_mask"]
    _, z_g = model.encode(batch["goal_obs"])

    ms = compute_multistep_jepa_errors(model, z_seq, m_seq, batch["act_seq"], cm, horizons=HORIZONS_135)
    out: Dict[str, float] = {}
    for h in HORIZONS_135:
        ep_mse, ep_cnt, _ = ms[h]
        valid_ep = ep_cnt > 0
        raw_mse = float(ep_mse[valid_ep].mean().item()) if bool(valid_ep.any()) else 0.0
        # Latent persistence baseline ||z_{t+h} - z_t||^2 on exact same origins
        valid_orig = (cm > 0.5).unfold(1, h, 1).all(dim=-1)
        pers_sq = (z_seq[:, h:] - z_seq[:, :-h]).pow(2).mean(dim=-1)
        ep_pers = (pers_sq * valid_orig).sum(dim=1) / valid_orig.sum(dim=1).clamp_min(1)
        pers_mean = float(ep_pers[valid_ep].mean().item()) if bool(valid_ep.any()) else 1.0
        out[f"pred_mse_{h}"] = raw_mse
        out[f"pred_norm_ratio_{h}"] = float(raw_mse / max(pers_mean, 1e-12))

    # Value & Delivery Brier scores on control steps
    z_c = z_seq[:, :-1]
    m_c = m_seq[:, :-1]
    zg_c = z_g.unsqueeze(1).expand_as(z_c)
    ro_c = [r[:, :-1] for r in ro_seq]
    v_prob, d_prob = model.predict_value_outcomes(z_c, m_c, zg_c, batch["act_seq"], ring_readouts=ro_c)
    y_s = batch["success"].unsqueeze(1).expand_as(cm)
    y_d = batch["delivered"].unsqueeze(1).expand_as(cm)
    cm_den = cm.sum().clamp_min(1.0)
    out["value_brier"] = float((((v_prob.squeeze(-1) - y_s).pow(2)) * cm).sum().div(cm_den).item())
    out["delivery_brier"] = float((((d_prob.squeeze(-1) - y_d).pow(2)) * cm).sum().div(cm_den).item())

    # Representation effective ranks on active control frames
    keep = cm > 0.5
    out["eff_rank_H"] = float(effective_rank(roll["h_enc_seq"][:, :-1][keep].double()))
    out["eff_rank_Z"] = float(effective_rank(z_c[keep].double()))
    out["eff_rank_m"] = float(effective_rank(m_c[keep].double()))
    return out


@torch.no_grad()
def evaluate_candidate_ranking_audit(
    env: PushCubeV4Env,
    model: BidirectionalMQRJEPAWorldModel,
    episodes: Sequence[ContactEpisodeV4],
    *,
    ref_model: Optional[BidirectionalMQRJEPAWorldModel] = None,
) -> Dict[str, float]:
    """Compare ``CandidateMPCController`` candidate rankings against horizon-matched ground-truth MuJoCo rollouts & reference."""
    model.eval()
    mpc = CandidateMPCController(model)
    ref_mpc = CandidateMPCController(ref_model) if ref_model is not None else None
    dev, dt = model.device, model.dtype

    oracle_spearmans: List[float] = []
    oracle_kendalls: List[float] = []
    oracle_top1s: List[float] = []
    ref_spearmans: List[float] = []
    ref_kendalls: List[float] = []
    ref_top1s: List[float] = []
    action_changed: List[float] = []
    action_l2_diffs: List[float] = []

    for ep in episodes:
        # Advance to active push contact state (step 4 along episode expert prefix from t=16)
        env.reset(
            goal_xy=ep.goal_xy,
            obs_goal_xy=ep.goal_xy,
            qpos=ep.init_qpos,
            qvel=ep.init_qvel,
            env_params=ep.env_params,
        )
        state = model.reset_online_state(1)
        pre_o = torch.as_tensor(ep.obs_seq, device=dev, dtype=dt)
        pre_a = torch.as_tensor(ep.hist_actions, device=dev, dtype=dt)
        zeros_a = torch.zeros(1, model.cfg.action_dim, device=dev, dtype=dt)
        for t_p in range(int(pre_o.shape[0]) - 1):
            pa_s = zeros_a if t_p == 0 else pre_a[t_p - 1 : t_p]
            _, _, state, _ = model.step_online_rings(pre_o[t_p : t_p + 1], pa_s, state)

        ref_state = None
        if ref_model is not None:
            ref_model.eval()
            ref_state = ref_model.reset_online_state(1)
            for t_p in range(int(pre_o.shape[0]) - 1):
                pa_s = zeros_a if t_p == 0 else pre_a[t_p - 1 : t_p]
                _, _, ref_state, _ = ref_model.step_online_rings(pre_o[t_p : t_p + 1], pa_s, ref_state)

        o_cur = ep.nav_obs[0].copy()
        pa_cur = ep.prev_action.copy()
        probe_steps = min(4, int(ep.nav_actions.shape[0]) - 1)
        for k_s in range(max(0, probe_steps)):
            _, _, state, _ = model.step_online_rings(o_cur, pa_cur, state)
            if ref_model is not None and ref_state is not None:
                _, _, ref_state, _ = ref_model.step_online_rings(o_cur, pa_cur, ref_state)
            pa_cur = ep.nav_actions[k_s].copy()
            o_cur, _ = env.step_physics(pa_cur)

        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        saved = np.empty(mujoco.mj_stateSize(env.model, spec))
        mujoco.mj_getState(env.model, env.data, saved, spec)
        qpos_origin = env.data.qpos.copy()
        init_c_xy = np.array([float(qpos_origin[env.cube_q]), float(qpos_origin[env.cube_q + 1])], dtype=np.float64)
        init_dist = float(np.linalg.norm(init_c_xy - ep.goal_xy.astype(np.float64)))

        _, z_t, state, _ = model.step_online_rings(o_cur, pa_cur, state)
        _, z_g = model.encode(torch.as_tensor(ep.goal_obs, device=dev, dtype=dt).unsqueeze(0))
        pa_t = torch.as_tensor(pa_cur, device=dev, dtype=dt).unsqueeze(0)

        # If ref_model is provided, score the EXACT SAME candidate action tensor under both models
        # AND evaluate true 3-step MuJoCo physical rollout outcome on those exact candidates!
        if ref_model is not None and ref_mpc is not None and ref_state is not None:
            _, z_t_ref, ref_state, _ = ref_model.step_online_rings(o_cur, pa_cur, ref_state)
            _, z_g_ref = ref_model.encode(torch.as_tensor(ep.goal_obs, device=dev, dtype=dt).unsqueeze(0))
            ref_act, ref_info = ref_mpc.evaluate_candidates(
                z_t_ref, ref_state.m_t, z_g_ref, pa_t, ring_readouts=ref_state.ring_readouts
            )
            cands = ref_info["candidates"]  # [1, C, H, A]
            ref_scores_np = ref_info["scores"][0].detach().cpu().numpy()

            # Score the exact same candidates under `model` via CandidateMPCController.score_action_sequences
            sc_cur, _ = mpc.score_action_sequences(
                z_t, state.m_t, z_g, cands, ring_readouts=state.ring_readouts
            )
            model_scores_np = sc_cur[0].detach().cpu().numpy()

            # Also get `model`'s own natural closed-loop action choice at this exact state
            own_act, _ = mpc.evaluate_candidates(z_t, state.m_t, z_g, pa_t, ring_readouts=state.ring_readouts)
            act_diff = float(torch.linalg.norm(own_act[0] - ref_act[0]).item())
            action_l2_diffs.append(act_diff)
            action_changed.append(1.0 if act_diff > 1e-4 else 0.0)
            ref_spearmans.append(spearman_corr(model_scores_np, ref_scores_np))
            ref_kendalls.append(kendall_tau_b(model_scores_np, ref_scores_np))
            ref_top1s.append(1.0 if int(np.argmax(model_scores_np)) == int(np.argmax(ref_scores_np)) else 0.0)
        else:
            _, info_c = mpc.evaluate_candidates(z_t, state.m_t, z_g, pa_t, ring_readouts=state.ring_readouts)
            cands = info_c["candidates"]
            model_scores_np = info_c["scores"][0].detach().cpu().numpy()

        # Ground-truth horizon-matched MuJoCo physical rollout score for each candidate sequence
        cands_np = cands[0].detach().cpu().numpy()  # [C, H, A]
        true_scores = np.zeros(cands_np.shape[0], dtype=np.float64)
        for c_i in range(cands_np.shape[0]):
            # Include contact warm-start, time and control state, not just pose and velocity.
            mujoco.mj_setState(env.model, env.data, saved, spec)
            mujoco.mj_forward(env.model, env.data)
            hit_w = False
            info_step: Dict[str, Any] = {"goal_dist": init_dist, "cube_speed": 0.0}
            for kh in range(cands_np.shape[1]):
                _, info_step = env.step_physics(cands_np[c_i, kh])
                hit_w = hit_w or bool(info_step["hit_wall"])
            # Physical progress toward goal minus near-goal excessive speed & collision penalty
            dist_end = float(info_step["goal_dist"])
            spd_end = float(info_step["cube_speed"])
            overshoot_pen = 0.25 * max(0.0, spd_end - 0.35) if dist_end <= 0.16 else 0.05 * max(0.0, spd_end - 0.85)
            true_scores[c_i] = (init_dist - dist_end) - overshoot_pen - (0.50 if hit_w else 0.0)

        oracle_spearmans.append(spearman_corr(model_scores_np, true_scores))
        oracle_kendalls.append(kendall_tau_b(model_scores_np, true_scores))
        best_pick = int(np.argmax(model_scores_np))
        top2_oracle = set(np.argsort(true_scores)[-2:].tolist())
        oracle_top1s.append(1.0 if best_pick in top2_oracle else 0.0)

    return {
        "oracle_spearman": float(np.mean(oracle_spearmans)),
        "oracle_kendall": float(np.mean(oracle_kendalls)),
        "oracle_top2_hit": float(np.mean(oracle_top1s)),
        "ref_spearman": float(np.mean(ref_spearmans)) if ref_spearmans else 1.0,
        "ref_kendall": float(np.mean(ref_kendalls)) if ref_kendalls else 1.0,
        "ref_top1_agreement": float(np.mean(ref_top1s)) if ref_top1s else 1.0,
        "action_change_rate_vs_full": float(np.mean(action_changed)) if action_changed else 0.0,
        "mean_action_l2_vs_full": float(np.mean(action_l2_diffs)) if action_l2_diffs else 0.0,
    }


# ---------------------------------------------------------------------------
# Full Single-Seed Pipeline (Source Train + Online Adapt + All Arms & Audits)
# ---------------------------------------------------------------------------


def source_model(
    records: Sequence[OnlineEpisodeRecord],
    cfg: RouteAP1Config,
    branches: Optional[Dict[str, np.ndarray]],
    *,
    seed: int,
    steps: int,
    device: str,
    cache: Optional[Path] = None,
) -> Tuple[BidirectionalMQRJEPAWorldModel, Dict[str, Any]]:
    """Reuse only source training with the same code, configuration, and inputs."""
    digest = sha256(json.dumps(
        [seed, steps, device, asdict(cfg), _code_hashes(), torch.__version__, mujoco.__version__],
        sort_keys=True,
    ).encode())
    for record in records:
        for array in [record.obs_seq, record.act_seq, record.goal_obs]:
            digest.update(array.tobytes())
        digest.update(str((record.control_start, record.reset_boundary_step, record.success,
                           record.delivered, record.collided, record.is_expert)).encode())
    for key, array in sorted((branches or {}).items()):
        digest.update(key.encode())
        digest.update(array.tobytes())
    fingerprint = digest.hexdigest()
    path = cache / f"{seed}-{fingerprint}.pt" if cache is not None else None
    if path is not None and path.exists():
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["info"]["source_key"] != fingerprint:
            raise ValueError("Source model cache mismatch")
        model = BidirectionalMQRJEPAWorldModel(cfg)
        model.load_state_dict(obj["weights"])
        return model.eval(), {**obj["info"], "cache_hit": True}
    model, info = train_bidirectional_source_model(
        records, cfg, counterfactual_transitions=branches, seed=seed, steps=steps,
        batch_size=24, lr=3.5e-3, device=device,
    )
    model = model.cpu().eval()
    info.update(source_key=fingerprint, cache_hit=False)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"weights": model.state_dict(), "info": info}, tmp)
        tmp.replace(path)
    return model, info


def run_single_seed(
    seed: int,
    *,
    device: str = "cpu",
    source_steps: int = 160,
    n_adapt_per_regime: int = 6,
    n_eval_per_regime: int = 8,
    n_nominal_eval: int = 12,
    source_cache: Optional[Path] = None,
    regimes: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Run complete Route A Stage P1 benchmark and all causality ablations for one independent seed."""
    verify_seed_hygiene([seed])
    torch.set_num_threads(1)
    t_seed_start = time.perf_counter()

    env_cfg = make_p1_env_config()
    env = PushCubeV4Env(env_cfg)

    # 1) Build strictly disjoint nominal source dataset, online adaptation stream, & held-out evaluation sets
    src_contact_eps, src_records, src_cf = build_nominal_source_training_data(
        seed, env, n_expert=64, n_exploratory=56
    )

    adapt_episodes: List[ContactEpisodeV4] = []
    # Interleave the 3 hidden target physical regimes across 3 online rounds (ZERO regime labels!)
    adapt_idx = 0
    for round_i in range(int(n_adapt_per_regime)):
        for reg_name in TARGET_REGIMES:
            g_seed = int(seed) * 100_000 + 21_000 + adapt_idx
            p_seed = int(seed) * 100_000 + 25_000 + adapt_idx
            adapt_episodes.append(
                _build_probe_dynamics_episode(
                    env,
                    regime_name=reg_name,
                    custom_phys_override=regimes[reg_name] if regimes is not None else None,
                    geom_seed=g_seed,
                    phys_jitter_seed=p_seed,
                    shift_split="heldout_unseen",
                    use_staging_probe=True,
                )
            )
            adapt_idx += 1

    target_eval_by_regime: Dict[str, List[ContactEpisodeV4]] = {r: [] for r in TARGET_REGIMES}
    eval_idx = 0
    for reg_name in TARGET_REGIMES:
        for _ in range(int(n_eval_per_regime)):
            g_seed = int(seed) * 100_000 + 31_000 + eval_idx
            p_seed = int(seed) * 100_000 + 35_000 + eval_idx
            target_eval_by_regime[reg_name].append(
                _build_probe_dynamics_episode(
                    env,
                    regime_name=reg_name,
                    custom_phys_override=regimes[reg_name] if regimes is not None else None,
                    geom_seed=g_seed,
                    phys_jitter_seed=p_seed,
                    shift_split="heldout_unseen",
                    use_staging_probe=True,
                )
            )
            eval_idx += 1

    nominal_revisit_eps: List[ContactEpisodeV4] = []
    for i in range(int(n_nominal_eval)):
        g_seed = int(seed) * 100_000 + 41_000 + i
        p_seed = int(seed) * 100_000 + 45_000 + i
        nominal_revisit_eps.append(
            _build_probe_dynamics_episode(
                env,
                regime_name="nominal",
                geom_seed=g_seed,
                phys_jitter_seed=p_seed,
                shift_split="nominal",
                use_staging_probe=True,
            )
        )

    all_target_eval = [ep for r in TARGET_REGIMES for ep in target_eval_by_regime[r]]
    all_eval_eps = adapt_episodes + all_target_eval + nominal_revisit_eps

    # Dataset integrity check: exact_overlap == 0 & 100% unique trajectories!
    integrity = audit_v4_dataset_integrity(src_contact_eps, all_eval_eps, require_unique_paths=True)

    # Dedicated balanced 4-regime start-state blindness check (16 episodes x 4 regimes = 64 episodes)
    blindness_pool: List[ContactEpisodeV4] = []
    b_idx = 0
    for reg_name in ALL_REGIMES:
        for geometry in range(16):
            blindness_pool.append(
                _build_probe_dynamics_episode(
                    env,
                    regime_name=reg_name,
                    custom_phys_override=regimes[reg_name] if regimes is not None else None,
                    geom_seed=int(seed) * 100_000 + 51_000 + geometry,
                    phys_jitter_seed=int(seed) * 100_000 + 55_000 + b_idx,
                    shift_split="nominal" if reg_name == "nominal" else "heldout_unseen",
                    use_staging_probe=True,
                )
            )
            b_idx += 1
    blindness_audit = audit_nav_obs0_regime_blindness(blindness_pool, seed=seed)
    if not blindness_audit["blindness_gate_passed"]:
        raise ValueError(f"Paired probe validation failed: {blindness_audit}")

    # 2) Train Phase-0 nominal BidirectionalMQRJEPAWorldModel + matched w_pred=0 ablation model
    model_cfg = RouteAP1Config(obs_dim=env_cfg.obs_dim, action_dim=env_cfg.action_dim)
    base_model, train_info = source_model(
        src_records, model_cfg, src_cf, seed=seed, steps=source_steps, device=device, cache=source_cache
    )

    no_pred_cfg = RouteAP1Config(**{**asdict(model_cfg), "w_pred": 0.0})
    no_pred_base, no_pred_train_info = source_model(
        src_records, no_pred_cfg, None, seed=seed, steps=source_steps, device=device, cache=source_cache
    )

    # Verify bit-exact 0.0 ring insertion invariance on live nominal revisit batch
    nom_check_obs = np.stack([e.obs_seq for e in nominal_revisit_eps[:4]], axis=0)
    nom_check_act = np.stack([e.hist_actions for e in nominal_revisit_eps[:4]], axis=0)
    nom_check_goal = np.stack([e.goal_obs for e in nominal_revisit_eps[:4]], axis=0)
    zero_disruption = base_model.verify_zero_disruption_insertion(
        nom_check_obs, nom_check_act, nom_check_goal, ring_seed=seed + 303
    )
    assert zero_disruption["exact_zero_passed"] == 1.0, f"Zero-disruption insertion failed: {zero_disruption}"

    # Build nominal source anchor records WITH staging probe (executed closed-loop by frozen nominal source model
    # on a separate nominal anchor slice so nominal probe trajectory distribution is represented without target leak!)
    nominal_anchor_records: List[OnlineEpisodeRecord] = []
    for i in range(12):
        ep_anc = _build_probe_dynamics_episode(
            env,
            regime_name="nominal",
            geom_seed=int(seed) * 100_000 + 61_000 + i,
            phys_jitter_seed=int(seed) * 100_000 + 65_000 + i,
            shift_split="nominal",
            use_staging_probe=True,
        )
        assert record_key_v4(ep_anc) not in {record_key_v4(x) for x in all_eval_eps}
        rec_anc, _ = rollout_closed_loop_episode(env, base_model, ep_anc)
        nominal_anchor_records.append(rec_anc)

    ogd_cfg = TwoStageOGDConfig()

    # Helper to collect closed-loop online target experience in 3 rounds x 6 episodes (18 episodes total)
    def _collect_and_adapt_online(
        init_model: BidirectionalMQRJEPAWorldModel,
        adapt_fn: Optional[Callable[[BidirectionalMQRJEPAWorldModel, List[OnlineEpisodeRecord]], Dict[str, Any]]],
    ) -> Tuple[BidirectionalMQRJEPAWorldModel, Dict[str, Any], List[float]]:
        work_model = init_model.clone_model()
        if adapt_fn is None:
            return work_model, {"adapt_ms": 0.0}, []

        rng_online = np.random.default_rng(int(seed) + 707)
        memory_buffer: List[OnlineEpisodeRecord] = []
        online_curve: List[float] = []
        n_rounds = 3
        per_round = max(1, len(adapt_episodes) // n_rounds)
        total_adapt_ms = 0.0
        last_meta: Dict[str, Any] = {}

        # Snapshot initial grown/attached state so each cumulative window refines cleanly from 0 or incremental
        base_adapted_snap = work_model.snapshot_state()
        for r_i in range(n_rounds):
            sl = adapt_episodes[r_i * per_round : (r_i + 1) * per_round if r_i < n_rounds - 1 else len(adapt_episodes)]
            # Mild candidate Boltzmann exploration in early round so off-policy braking/y-flip transitions are observed!
            temp = 0.45 if r_i == 0 else (0.12 if r_i == 1 else None)
            for ep_on in sl:
                rec_on, info_on = rollout_closed_loop_episode(
                    env, work_model, ep_on, explore_temp=temp, rng=rng_online
                )
                memory_buffer.append(rec_on)
                online_curve.append(float(info_on["success"]))

            work_model.restore_state(base_adapted_snap)
            last_meta = adapt_fn(work_model.to(device), memory_buffer)
            work_model.cpu()
            total_adapt_ms += float(last_meta.get("adapt_ms", 0.0))

        last_meta["adapt_ms_total_3rounds"] = total_adapt_ms
        return work_model, last_meta, online_curve

    # 3) Construct & Adapt All Primary Single-Factor Arms
    models_by_arm: Dict[str, BidirectionalMQRJEPAWorldModel] = {}
    adapt_meta_by_arm: Dict[str, Dict[str, Any]] = {}
    online_curves: Dict[str, List[float]] = {}

    # Arm 1: frozen_neural_mpc
    models_by_arm["frozen_neural_mpc"] = base_model.clone_model()
    adapt_meta_by_arm["frozen_neural_mpc"] = {"adapt_ms": 0.0}

    # Arm 2: open_loop_gauge_only
    m_gauge_init = base_model.clone_model()
    m_gauge, meta_gauge, curve_gauge = _collect_and_adapt_online(
        m_gauge_init,
        lambda m, buf: open_loop_gauge_adapt(m, buf, cfg=ogd_cfg),
    )
    models_by_arm["open_loop_gauge_only"] = m_gauge
    adapt_meta_by_arm["open_loop_gauge_only"] = meta_gauge
    online_curves["open_loop_gauge_only"] = curve_gauge

    # Arm 3: grown_ring_B_frozen_zero
    m_b0_init = base_model.clone_model()
    r1_b0 = m_b0_init.grow_ring(name="ring_1_b0_frozen", seed=seed + 303)
    m_b0, meta_b0, curve_b0 = _collect_and_adapt_online(
        m_b0_init,
        lambda m, buf: frozen_b0_separate_readout_adapt(m, r1_b0, buf, cfg=ogd_cfg, seed=seed + 404),
    )
    models_by_arm["grown_ring_B_frozen_zero"] = m_b0
    adapt_meta_by_arm["grown_ring_B_frozen_zero"] = meta_b0
    online_curves["grown_ring_B_frozen_zero"] = curve_b0

    # Arm 4: grown_ring_naive_1stage_no_ogd
    m_naive_init = base_model.clone_model()
    r1_naive = m_naive_init.grow_ring(name="ring_1_naive_1stage", seed=seed + 303)
    m_naive, meta_naive, curve_naive = _collect_and_adapt_online(
        m_naive_init,
        lambda m, buf: asdict(naive_one_stage_ring_adapt(m, r1_naive, buf, nominal_anchor_records, cfg=ogd_cfg)),
    )
    models_by_arm["grown_ring_naive_1stage_no_ogd"] = m_naive
    adapt_meta_by_arm["grown_ring_naive_1stage_no_ogd"] = meta_naive
    online_curves["grown_ring_naive_1stage_no_ogd"] = curve_naive

    # Arm 5: bidirectional_2stage_ogd_full
    m_full_init = base_model.clone_model()
    r1_full = m_full_init.grow_ring(name="ring_1_bidirectional_ogd", seed=seed + 303)
    m_full, meta_full, curve_full = _collect_and_adapt_online(
        m_full_init,
        lambda m, buf: asdict(two_stage_ogd_ring_adapt(m, r1_full, buf, nominal_anchor_records, cfg=ogd_cfg)),
    )
    models_by_arm["bidirectional_2stage_ogd_full"] = m_full
    adapt_meta_by_arm["bidirectional_2stage_ogd_full"] = meta_full
    online_curves["bidirectional_2stage_ogd_full"] = curve_full

    # Post-Learning Causality Interventions on bidirectional_2stage_ogd_full (ZERO post-intervention refitting!)
    m_reset_pred = m_full.clone_model()
    m_reset_pred.reset_predictor_no_refit(seed=seed + 7919)
    models_by_arm["intervene_reset_predictor_no_refit"] = m_reset_pred
    adapt_meta_by_arm["intervene_reset_predictor_no_refit"] = {"adapt_ms": 0.0, "post_intervention_refit_steps": 0}

    m_mask_b1 = m_full.clone_model()
    m_mask_b1.mask_grown_ring_projection(ring_idx=1)
    models_by_arm["intervene_mask_grown_B1"] = m_mask_b1
    adapt_meta_by_arm["intervene_mask_grown_B1"] = {"adapt_ms": 0.0, "post_intervention_refit_steps": 0}

    # Retrained from scratch with w_pred = 0
    m_nopred_init = no_pred_base.clone_model()
    r1_nopred = m_nopred_init.grow_ring(name="ring_1_no_jepa_loss", seed=seed + 303)
    nopred_ogd_cfg = TwoStageOGDConfig(**{**asdict(ogd_cfg), "w_pred": 0.0})
    m_nopred, meta_nopred, curve_nopred = _collect_and_adapt_online(
        m_nopred_init,
        lambda m, buf: asdict(two_stage_ogd_ring_adapt(m, r1_nopred, buf, nominal_anchor_records, cfg=nopred_ogd_cfg)),
    )
    models_by_arm["retrain_no_jepa_pred_loss"] = m_nopred
    adapt_meta_by_arm["retrain_no_jepa_pred_loss"] = meta_nopred
    online_curves["retrain_no_jepa_pred_loss"] = curve_nopred

    # 4) Evaluate ALL arms on identical held-out Target Regimes & Revisited Nominal Source
    # First collect factual reference trajectories from `bidirectional_2stage_ogd_full` for matched-trajectory 1/3/5-step MSE comparisons!
    arm_eval_ORDER: Tuple[Tuple[str, str, bool], ...] = (
        ("bidirectional_2stage_ogd_full", "bidirectional_2stage_ogd_full", False),
        ("bidirectional_2stage_ogd_full_direct_actor", "bidirectional_2stage_ogd_full", True),
        ("frozen_neural_mpc", "frozen_neural_mpc", False),
        ("frozen_direct_actor", "frozen_neural_mpc", True),
        ("open_loop_gauge_only", "open_loop_gauge_only", False),
        ("grown_ring_B_frozen_zero", "grown_ring_B_frozen_zero", False),
        ("grown_ring_naive_1stage_no_ogd", "grown_ring_naive_1stage_no_ogd", False),
        ("intervene_reset_predictor_no_refit", "intervene_reset_predictor_no_refit", False),
        ("intervene_mask_grown_B1", "intervene_mask_grown_B1", False),
        ("retrain_no_jepa_pred_loss", "retrain_no_jepa_pred_loss", False),
        ("retrain_no_jepa_pred_loss_direct_actor", "retrain_no_jepa_pred_loss", True),
    )

    arm_summaries: Dict[str, Dict[str, Any]] = {}
    ref_target_records: List[OnlineEpisodeRecord] = []
    ref_nominal_records: List[OnlineEpisodeRecord] = []

    for arm_label, model_key, direct_actor in arm_eval_ORDER:
        mdl = models_by_arm[model_key]
        per_regime_succ: Dict[str, float] = {}
        per_regime_coll: Dict[str, float] = {}
        own_target_records: List[OnlineEpisodeRecord] = []
        all_step_ms: List[float] = []

        for reg_name in TARGET_REGIMES:
            r_succs, r_colls = [], []
            for ep_ev in target_eval_by_regime[reg_name]:
                rec_ev, info_ev = rollout_closed_loop_episode(
                    env, mdl, ep_ev, use_direct_actor=direct_actor
                )
                own_target_records.append(rec_ev)
                r_succs.append(info_ev["success"])
                r_colls.append(info_ev["collided"])
                all_step_ms.extend(info_ev["step_ms_list"])
            per_regime_succ[reg_name] = float(np.mean(r_succs))
            per_regime_coll[reg_name] = float(np.mean(r_colls))

        nom_succs, nom_colls = [], []
        own_nom_records: List[OnlineEpisodeRecord] = []
        for ep_nom in nominal_revisit_eps:
            rec_nom, info_nom = rollout_closed_loop_episode(
                env, mdl, ep_nom, use_direct_actor=direct_actor
            )
            own_nom_records.append(rec_nom)
            nom_succs.append(info_nom["success"])
            nom_colls.append(info_nom["collided"])
            all_step_ms.extend(info_nom["step_ms_list"])

        if arm_label == "bidirectional_2stage_ogd_full":
            ref_target_records = list(own_target_records)
            ref_nominal_records = list(own_nom_records)

        # Evaluate 1/3/5-step JEPA MSE on BOTH matched reference trajectories (exact paired delta_pred_1/3/5!)
        # AND on each arm's own factual executed trajectories (for Value/Delivery Brier on factual outcomes!)
        matched_tgt_pred = evaluate_prediction_and_value_on_records(mdl, ref_target_records)
        matched_nom_pred = evaluate_prediction_and_value_on_records(mdl, ref_nominal_records)
        factual_tgt_pv = evaluate_prediction_and_value_on_records(mdl, own_target_records)
        factual_nom_pv = evaluate_prediction_and_value_on_records(mdl, own_nom_records)

        # Candidate ranking audit on held-out target regimes
        rank_audit = {} if direct_actor else evaluate_candidate_ranking_audit(
            env, mdl, all_target_eval, ref_model=models_by_arm["bidirectional_2stage_ogd_full"],
        )

        cap = mdl.capacity_summary()
        ad_meta = adapt_meta_by_arm.get(model_key, {})
        arm_summaries[arm_label] = {
            "policy": "direct" if direct_actor else "candidate_mpc",
            "target_macro_success": float(np.mean(list(per_regime_succ.values()))),
            "target_per_regime_success": per_regime_succ,
            "target_outcomes": [[int(r.success), int(r.collided)] for r in own_target_records],
            "nominal_outcomes": [[int(r.success), int(r.collided)] for r in own_nom_records],
            "target_unsettled_timeouts": sum(int(r.metadata["unsettled_at_timeout"]) for r in own_target_records),
            "nominal_unsettled_timeouts": sum(int(r.metadata["unsettled_at_timeout"]) for r in own_nom_records),
            "target_collision_rate": float(np.mean(list(per_regime_coll.values()))),
            "nominal_revisit_success": float(np.mean(nom_succs)),
            "nominal_revisit_collision_rate": float(np.mean(nom_colls)),
            "matched_target_pred_mse_1": matched_tgt_pred["pred_mse_1"],
            "matched_target_pred_mse_3": matched_tgt_pred["pred_mse_3"],
            "matched_target_pred_mse_5": matched_tgt_pred["pred_mse_5"],
            "matched_target_pred_norm_1": matched_tgt_pred["pred_norm_ratio_1"],
            "matched_target_pred_norm_3": matched_tgt_pred["pred_norm_ratio_3"],
            "matched_target_pred_norm_5": matched_tgt_pred["pred_norm_ratio_5"],
            "matched_nominal_pred_mse_1": matched_nom_pred["pred_mse_1"],
            "matched_nominal_pred_mse_3": matched_nom_pred["pred_mse_3"],
            "matched_nominal_pred_mse_5": matched_nom_pred["pred_mse_5"],
            "matched_target_value_brier": matched_tgt_pred["value_brier"],
            "matched_target_delivery_brier": matched_tgt_pred["delivery_brier"],
            "target_value_brier": factual_tgt_pv["value_brier"],
            "target_delivery_brier": factual_tgt_pv["delivery_brier"],
            "nominal_value_brier": factual_nom_pv["value_brier"],
            "eff_rank_H": matched_tgt_pred["eff_rank_H"],
            "eff_rank_Z": matched_tgt_pred["eff_rank_Z"],
            "eff_rank_m": matched_tgt_pred["eff_rank_m"],
            "ranking": rank_audit,
            "resident_bytes": int(cap["total_runtime_bytes"]),
            "added_bytes": int(cap["added_runtime_bytes"]),
            "total_params": int(cap["total_params"]),
            "added_params": int(cap["added_params"]),
            "adapt_ms": float(ad_meta.get("adapt_ms", 0.0)),
            "adapt_ms_total_3rounds": float(ad_meta.get("adapt_ms_total_3rounds", ad_meta.get("adapt_ms", 0.0))),
            "mpc_step_ms_median": float(np.median(all_step_ms)) if all_step_ms else 0.0,
            "mpc_step_ms_p95": float(np.percentile(all_step_ms, 95)) if all_step_ms else 0.0,
            "adapt_details": ad_meta,
            "capacity": cap,
        }

    # Compute raw untruncated nominal drop relative to frozen_neural_mpc AND exact delta_pred_1/3/5 under B1 mask
    frozen_nom_succ = arm_summaries["frozen_neural_mpc"]["nominal_revisit_success"]
    for arm_label, summary in arm_summaries.items():
        source = "frozen_direct_actor" if summary["policy"] == "direct" else "frozen_neural_mpc"
        summary["raw_nominal_drop"] = float(
            arm_summaries[source]["nominal_revisit_success"] - summary["nominal_revisit_success"]
        )

    full_s = arm_summaries["bidirectional_2stage_ogd_full"]
    mask_s = arm_summaries["intervene_mask_grown_B1"]
    reset_s = arm_summaries["intervene_reset_predictor_no_refit"]
    # Erase only pre-hold history after adaptation, with identical weights,
    # identical real starting states and the same remaining observation stream.
    erased = [rollout_closed_loop_episode(env, m_full, ep, clear_probe=True)[0] for ep in all_target_eval]
    first_delta = [
        float(np.linalg.norm(r.act_seq[r.control_start] - e.act_seq[e.control_start]))
        for r, e in zip(ref_target_records, erased)
    ]
    probe_ablation = {
        "success": float(np.mean([r.success for r in erased])),
        "outcomes": [[int(r.success), int(r.collided)] for r in erased],
        "first_action_l2": first_delta,
        "post_intervention_refit_steps": 0,
    }
    causality_deltas = {
        "mask_B1_delta_pred_mse_1": float(mask_s["matched_target_pred_mse_1"] - full_s["matched_target_pred_mse_1"]),
        "mask_B1_delta_pred_mse_3": float(mask_s["matched_target_pred_mse_3"] - full_s["matched_target_pred_mse_3"]),
        "mask_B1_delta_pred_mse_5": float(mask_s["matched_target_pred_mse_5"] - full_s["matched_target_pred_mse_5"]),
        "mask_B1_delta_target_success": float(full_s["target_macro_success"] - mask_s["target_macro_success"]),
        "reset_P_delta_pred_mse_1": float(reset_s["matched_target_pred_mse_1"] - full_s["matched_target_pred_mse_1"]),
        "reset_P_delta_pred_mse_3": float(reset_s["matched_target_pred_mse_3"] - full_s["matched_target_pred_mse_3"]),
        "reset_P_delta_pred_mse_5": float(reset_s["matched_target_pred_mse_5"] - full_s["matched_target_pred_mse_5"]),
        "reset_P_delta_oracle_spearman": float(
            full_s["ranking"]["oracle_spearman"] - reset_s["ranking"]["oracle_spearman"]
        ),
        "reset_P_action_change_rate": float(reset_s["ranking"]["action_change_rate_vs_full"]),
        "reset_P_delta_target_success": float(full_s["target_macro_success"] - reset_s["target_macro_success"]),
    }

    # 5) Companion Probe-Dependent Goal/Value Shift Check (reusing exact same base_model for Stage P2 readiness!)
    gv_adapt_eps: List[Tuple[ContactEpisodeV4, np.ndarray]] = []
    for i in range(12):
        gs = 1 if (i % 2 == 0) else -1
        gv_adapt_eps.append(
            _build_probe_goal_value_episode(env, goal_sign=gs, rule_polarity=-1, geom_seed=int(seed) * 100_000 + 71_000 + i)
        )
    gv_eval_eps: List[Tuple[ContactEpisodeV4, np.ndarray]] = []
    for i in range(12):
        gs = 1 if (i % 2 == 0) else -1
        gv_eval_eps.append(
            _build_probe_goal_value_episode(env, goal_sign=gs, rule_polarity=-1, geom_seed=int(seed) * 100_000 + 75_000 + i)
        )

    gv_frozen_succ, gv_frozen_deliv = [], []
    for ep_gv, cg_gv in gv_eval_eps:
        _, inf_gv = rollout_closed_loop_episode(env, base_model, ep_gv, candidate_goal_obs=cg_gv)
        gv_frozen_succ.append(inf_gv["success"])
        gv_frozen_deliv.append(inf_gv["delivered"])

    m_gv = base_model.clone_model()
    r1_gv = m_gv.grow_ring(name="ring_1_goal_value", seed=seed + 909)
    rng_gv = np.random.default_rng(int(seed) + 919)
    gv_buf: List[OnlineEpisodeRecord] = []
    gv_snap = m_gv.snapshot_state()
    gv_cfg = TwoStageOGDConfig(
        **{
            **asdict(ogd_cfg),
            "stage1_lr": 0.22,
            "stage2_lr": 0.08,
            "w_pred": 0.20,
            "w_value": 1.85,
            "w_act_reinforce": 0.85,
        }
    )
    for r_i in range(2):
        for ep_gv, cg_gv in gv_adapt_eps[r_i * 6 : (r_i + 1) * 6]:
            rec_gv, _ = rollout_closed_loop_episode(
                env, m_gv, ep_gv, explore_temp=(0.75 if r_i == 0 else None), rng=rng_gv, candidate_goal_obs=cg_gv
            )
            gv_buf.append(rec_gv)
        m_gv.restore_state(gv_snap)
        two_stage_ogd_ring_adapt(m_gv.to(device), r1_gv, gv_buf, nominal_anchor_records, cfg=gv_cfg)
        m_gv.cpu()

    gv_adapt_succ, gv_adapt_deliv = [], []
    for ep_gv, cg_gv in gv_eval_eps:
        _, inf_gv = rollout_closed_loop_episode(env, m_gv, ep_gv, candidate_goal_obs=cg_gv)
        gv_adapt_succ.append(inf_gv["success"])
        gv_adapt_deliv.append(inf_gv["delivered"])
    gv_nom_revisit = [
        rollout_closed_loop_episode(env, m_gv, ep_nom)[1]["success"] for ep_nom in nominal_revisit_eps[:8]
    ]

    companion_goal_value = {
        "frozen_goal_success": float(np.mean(gv_frozen_succ)),
        "frozen_physical_delivery": float(np.mean(gv_frozen_deliv)),
        "adapted_2stage_ogd_goal_success": float(np.mean(gv_adapt_succ)),
        "adapted_2stage_ogd_physical_delivery": float(np.mean(gv_adapt_deliv)),
        "adapted_nominal_revisit_success": float(np.mean(gv_nom_revisit)),
    }

    elapsed_s = float(time.perf_counter() - t_seed_start)
    print(
        f"[RouteA-P1 seed={seed}] nom_frozen={frozen_nom_succ:.3f} "
        f"tgt_frozen={arm_summaries['frozen_neural_mpc']['target_macro_success']:.3f} "
        f"tgt_gauge={arm_summaries['open_loop_gauge_only']['target_macro_success']:.3f} "
        f"tgt_B0={arm_summaries['grown_ring_B_frozen_zero']['target_macro_success']:.3f} "
        f"tgt_naive={arm_summaries['grown_ring_naive_1stage_no_ogd']['target_macro_success']:.3f} "
        f"(nom_drop={arm_summaries['grown_ring_naive_1stage_no_ogd']['raw_nominal_drop']:+.3f}) "
        f"tgt_full={full_s['target_macro_success']:.3f} (nom_drop={full_s['raw_nominal_drop']:+.3f}) "
        f"resetP={reset_s['target_macro_success']:.3f} maskB1={mask_s['target_macro_success']:.3f} "
        f"noPred={arm_summaries['retrain_no_jepa_pred_loss']['target_macro_success']:.3f} "
        f"gv={companion_goal_value['frozen_goal_success']:.2f}->{companion_goal_value['adapted_2stage_ogd_goal_success']:.2f} "
        f"({elapsed_s:.1f}s)",
        flush=True,
    )

    return {
        "seed": int(seed),
        "elapsed_seconds": elapsed_s,
        "integrity": integrity,
        "nav_obs0_regime_blindness": blindness_audit,
        "zero_disruption_insertion": zero_disruption,
        "source_training": train_info,
        "no_pred_source_training": no_pred_train_info,
        "online_adaptation_curves": online_curves,
        "probe_ablation": probe_ablation,
        "arms": arm_summaries,
        "causality_deltas": causality_deltas,
        "companion_probe_goal_value": companion_goal_value,
    }


# ---------------------------------------------------------------------------
# Aggregate Across Seeds & Run Pre-Specified Paired Hypothesis Family
# ---------------------------------------------------------------------------


def aggregate_seed_records(records: Sequence[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
    """Aggregate per-seed metrics and compute exact 2^N paired sign-flip + Holm p-values & 95% CIs."""
    if not records or len({r["seed"] for r in records}) != len(records):
        raise ValueError("Independent, nonempty seed records required")
    arm_names = list(records[0]["arms"].keys())
    agg_arms: Dict[str, Dict[str, Any]] = {}

    scalar_keys = (
        "target_macro_success",
        "target_collision_rate",
        "nominal_revisit_success",
        "nominal_revisit_collision_rate",
        "raw_nominal_drop",
        "matched_target_pred_mse_1",
        "matched_target_pred_mse_3",
        "matched_target_pred_mse_5",
        "matched_target_pred_norm_1",
        "matched_target_pred_norm_3",
        "matched_target_pred_norm_5",
        "matched_nominal_pred_mse_1",
        "matched_nominal_pred_mse_3",
        "matched_nominal_pred_mse_5",
        "target_value_brier",
        "target_delivery_brier",
        "nominal_value_brier",
        "eff_rank_H",
        "eff_rank_Z",
        "eff_rank_m",
        "resident_bytes",
        "added_bytes",
        "total_params",
        "added_params",
        "adapt_ms",
        "adapt_ms_total_3rounds",
        "mpc_step_ms_median",
        "mpc_step_ms_p95",
    )

    for arm in arm_names:
        d: Dict[str, Any] = {}
        matched = ("matched_target_value_brier", "matched_target_delivery_brier")
        for k in scalar_keys + tuple(k for k in matched if k in records[0]["arms"][arm]):
            vals = [float(r["arms"][arm][k]) for r in records]
            d[k] = float(np.mean(vals))
            d[f"{k}_std"] = float(np.std(vals, ddof=0))
        d["target_per_regime_success"] = {
            reg: float(np.mean([float(r["arms"][arm]["target_per_regime_success"][reg]) for r in records]))
            for reg in TARGET_REGIMES
        }
        d["ranking"] = {
            rk: float(np.mean([float(r["arms"][arm]["ranking"][rk]) for r in records]))
            for rk in records[0]["arms"][arm]["ranking"].keys()
        }
        agg_arms[arm] = d

    # Pre-specified primary paired hypothesis comparisons (Holm-Bonferroni corrected across entire family!)
    def _arm_vec(arm: str, key: str) -> List[float]:
        return [float(r["arms"][arm][key]) for r in records]

    def _rank_vec(arm: str, rk: str) -> List[float]:
        return [float(r["arms"][arm]["ranking"][rk]) for r in records]

    raw_comparisons: List[Tuple[str, List[float], List[float]]] = [
        # 1. Target closed-loop MuJoCo control success comparisons (higher is better)
        ("target_success_full_vs_frozen", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("frozen_neural_mpc", "target_macro_success")),
        ("target_success_full_vs_open_loop_gauge", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("open_loop_gauge_only", "target_macro_success")),
        ("target_success_full_vs_B_frozen_zero", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("grown_ring_B_frozen_zero", "target_macro_success")),
        ("target_success_full_vs_naive_1stage_no_ogd", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("grown_ring_naive_1stage_no_ogd", "target_macro_success")),
        ("target_success_full_vs_reset_predictor_no_refit", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("intervene_reset_predictor_no_refit", "target_macro_success")),
        ("target_success_full_vs_mask_grown_B1", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("intervene_mask_grown_B1", "target_macro_success")),
        ("target_success_full_vs_retrain_no_jepa_pred_loss", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("retrain_no_jepa_pred_loss", "target_macro_success")),
        ("target_success_mpc_vs_direct_actor_on_full", _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"), _arm_vec("bidirectional_2stage_ogd_full_direct_actor", "target_macro_success")),
        # 2. Revisited nominal source retention (full vs naive_1stage_no_ogd)
        ("nominal_revisit_full_vs_naive_1stage_no_ogd", _arm_vec("bidirectional_2stage_ogd_full", "nominal_revisit_success"), _arm_vec("grown_ring_naive_1stage_no_ogd", "nominal_revisit_success")),
        # 3. 1 / 3 / 5-step JEPA latent prediction MSE reductions (mask_B1 - full > 0 proves grown B1 genuinely reduces MSE!)
        ("pred_mse_1_reduction_full_vs_mask_B1", _arm_vec("intervene_mask_grown_B1", "matched_target_pred_mse_1"), _arm_vec("bidirectional_2stage_ogd_full", "matched_target_pred_mse_1")),
        ("pred_mse_3_reduction_full_vs_mask_B1", _arm_vec("intervene_mask_grown_B1", "matched_target_pred_mse_3"), _arm_vec("bidirectional_2stage_ogd_full", "matched_target_pred_mse_3")),
        ("pred_mse_5_reduction_full_vs_mask_B1", _arm_vec("intervene_mask_grown_B1", "matched_target_pred_mse_5"), _arm_vec("bidirectional_2stage_ogd_full", "matched_target_pred_mse_5")),
        # Compare predictions on identical trajectories whenever available.
        ("value_brier_reduction_full_vs_frozen", *[
            _arm_vec(arm, "matched_target_value_brier" if "matched_target_value_brier" in records[0]["arms"][arm]
                     else "target_value_brier")
            for arm in ("frozen_neural_mpc", "bidirectional_2stage_ogd_full")
        ]),
        # 5. Candidate ranking Spearman correlation (full vs reset_predictor_no_refit & vs B_frozen_zero)
        ("ranking_spearman_full_vs_reset_predictor", _rank_vec("bidirectional_2stage_ogd_full", "oracle_spearman"), _rank_vec("intervene_reset_predictor_no_refit", "oracle_spearman")),
        ("ranking_spearman_full_vs_B_frozen_zero", _rank_vec("bidirectional_2stage_ogd_full", "oracle_spearman"), _rank_vec("grown_ring_B_frozen_zero", "oracle_spearman")),
        # 6. Companion ProbeGoalValueSuite adaptation gain
        (
            "companion_goal_value_full_vs_frozen",
            [float(r["companion_probe_goal_value"]["adapted_2stage_ogd_goal_success"]) for r in records],
            [float(r["companion_probe_goal_value"]["frozen_goal_success"]) for r in records],
        ),
    ]

    if "frozen_direct_actor" in arm_names:
        for metric in ("target_macro_success", "nominal_revisit_success"):
            raw_comparisons.append((
                f"{metric}_full_direct_vs_frozen_direct",
                _arm_vec("bidirectional_2stage_ogd_full_direct_actor", metric),
                _arm_vec("frozen_direct_actor", metric),
            ))
    if "probe_ablation" in records[0]:
        raw_comparisons.append((
            "target_success_full_vs_erased_probe",
            _arm_vec("bidirectional_2stage_ogd_full", "target_macro_success"),
            [r["probe_ablation"]["success"] for r in records],
        ))
    if "matched_target_value_brier" in records[0]["arms"]["bidirectional_2stage_ogd_full"]:
        for metric in ("matched_target_value_brier", "matched_target_delivery_brier"):
            raw_comparisons.append((
                f"{metric}_reduction_full_vs_mask_B1",
                _arm_vec("intervene_mask_grown_B1", metric),
                _arm_vec("bidirectional_2stage_ogd_full", metric),
            ))
    comparisons: Dict[str, Dict[str, Any]] = {}
    p_list: List[float] = []
    comp_names: List[str] = []
    for cname, va, vb in raw_comparisons:
        st = exact_paired_stats(va, vb)
        comparisons[cname] = st
        st["p_holm"] = None
        if st["p_two"] is not None:
            p_list.append(st["p_two"])
            comp_names.append(cname)

    holm_ps = holm_bonferroni(p_list)
    for cname, p_h in zip(comp_names, holm_ps):
        comparisons[cname]["p_holm"] = float(p_h)

    # Structural & protocol gates summary across seeds
    gates = {
        "all_exact_overlap_zero": bool(all(int(r["integrity"]["exact_overlap"]) == 0 for r in records)),
        "all_zero_disruption_exact": bool(
            all(float(r["zero_disruption_insertion"]["exact_zero_passed"]) == 1.0 for r in records)
        ),
        "mean_nav_obs0_4way_linear_acc": float(
            np.mean([float(r["nav_obs0_regime_blindness"]["nav_obs0_4way_linear_acc"]) for r in records])
        ),
        "mean_nav_obs0_4way_mlp_acc": float(
            np.mean([float(r["nav_obs0_regime_blindness"]["nav_obs0_4way_mlp_acc"]) for r in records])
        ),
        "mean_nav_obs0_binary_acc": float(
            np.mean([float(r["nav_obs0_regime_blindness"]["nav_obs0_binary_mean_acc"]) for r in records])
        ),
        "mean_probe_prefix_4way_oracle_acc": float(
            np.mean([float(r["nav_obs0_regime_blindness"]["probe_prefix_4way_oracle_acc"]) for r in records])
        ),
        "max_hold_drift": float(max(float(r["nav_obs0_regime_blindness"]["max_hold_drift"]) for r in records)),
        "max_step0_ring_grad_norm_at_B0": float(
            max(
                float(r["arms"]["bidirectional_2stage_ogd_full"]["adapt_details"].get("step0_ring_internal_grad_norm", 0.0))
                for r in records
            )
        ),
        "max_ogd_abs_inner_product": float(
            max(
                float(r["arms"]["bidirectional_2stage_ogd_full"]["adapt_details"].get("ogd_max_abs_inner_product", 0.0))
                for r in records
            )
        ),
        "nominal_source_success_mean": float(agg_arms["frozen_neural_mpc"]["nominal_revisit_success"]),
        "full_raw_nominal_drop_mean": float(agg_arms["bidirectional_2stage_ogd_full"]["raw_nominal_drop"]),
        "naive_raw_nominal_drop_mean": float(agg_arms["grown_ring_naive_1stage_no_ogd"]["raw_nominal_drop"]),
    }

    companion_summary = {
        k: float(np.mean([float(r["companion_probe_goal_value"][k]) for r in records]))
        for k in records[0]["companion_probe_goal_value"].keys()
    }

    return {
        "split": split_name,
        "n_seeds": len(records),
        "descriptive_only": len(records) == 1,
        "seeds": [int(r["seed"]) for r in records],
        "gates_and_invariants": gates,
        "arms_summary": agg_arms,
        "paired_comparisons": comparisons,
        "companion_probe_goal_value_summary": companion_summary,
    }


def _json_default(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    raise TypeError(f"Object of type {type(val).__name__} is not JSON serializable")


def save_strict_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON with strict ``allow_nan=False``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, default=_json_default, allow_nan=False)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _code_hashes() -> Dict[str, str]:
    tracked = (
        ROOT / "mqr" / "jepa" / "route_a_p1_bidirectional.py",
        ROOT / "experiments" / "mqr_jepa_route_a_p1.py",
        ROOT / "mqr" / "jepa" / "contact_benchmark_v4.py",
        ROOT / "mqr" / "jepa" / "grow_world_model.py",
        ROOT / "mqr" / "jepa" / "grow_online.py",
        ROOT / "mqr" / "jepa" / "zero_fusion.py",
        ROOT / "mqr" / "jepa" / "sadl.py",
        ROOT / "mqr" / "online.py",
        ROOT / "mqr" / "go_cone.py",
    )
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}


def _worker_entry(args_tuple: Tuple[int, str, int, int, int, int, Optional[Path], dict]) -> Dict[str, Any]:
    seed, device, source_steps, n_adapt, n_eval, n_nom, cache, regimes = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return run_single_seed(
        seed, device=device, source_steps=source_steps, n_adapt_per_regime=n_adapt,
        n_eval_per_regime=n_eval, n_nominal_eval=n_nom, source_cache=cache, regimes=regimes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "confirm", "custom"), default="dev")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--allow-oneshot-confirm", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda:0", "cuda:2"), default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source-steps", type=int, default=160)
    parser.add_argument("--adapt-per-regime", type=int, default=6)
    parser.add_argument("--eval-per-regime", type=int, default=8)
    parser.add_argument("--nominal-eval", type=int, default=12)
    parser.add_argument("--source-cache", type=Path, help="Optional local cache of source weights, no target data")
    parser.add_argument("--physics-reference", type=Path, help="Use only protocol.regimes from a prior dev JSON")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "dev":
        seeds = list(DEV_SEEDS) if args.seeds is None else [int(s) for s in args.seeds]
        if not set(seeds).issubset(DEV_SEEDS):
            raise ValueError("Use only development seeds in --split dev")
        out_path = args.out or (ROOT / "analysis" / "results" / "mqr_jepa_v4" / "route_a" / "p1_temporal_dev.json")
    elif args.split == "confirm":
        if not args.allow_oneshot_confirm:
            raise PermissionError("Confirmation split requires explicit --allow-oneshot-confirm flag!")
        if args.seeds is not None and tuple(int(s) for s in args.seeds) != CONFIRM_SEEDS:
            raise ValueError("CONFIRM_SEEDS is locked to 19101..19131 (16 seeds)!")
        seeds = list(CONFIRM_SEEDS)
        out_path = args.out or (ROOT / "analysis" / "results" / "mqr_jepa_v4" / "route_a" / "p1_confirmation.json")
        if out_path.exists():
            raise FileExistsError(
                f"ONE-SHOT LOCK: confirmation output {out_path} already exists; refusing to re-run CONFIRM_SEEDS!"
            )
    else:
        if not args.seeds:
            raise ValueError("--seeds required when --split custom")
        seeds = [int(s) for s in args.seeds]
        if any(s in CONFIRM_SEEDS for s in seeds):
            raise PermissionError("Custom runs MUST NEVER touch locked CONFIRM_SEEDS 19101..19131!")
        if args.out is None:
            raise ValueError("--out required when --split custom")
        out_path = args.out

    verify_seed_hygiene(seeds)
    if out_path.exists():
        raise FileExistsError(f"Choose a new --out to preserve the existing study: {out_path}")
    if len(seeds) > 20 or min(args.source_steps, args.adapt_per_regime, args.eval_per_regime, args.nominal_eval) < 1:
        raise ValueError("At most 20 seeds and positive training / episode counts are required")
    regimes = PROBE_DYNAMICS_REGIMES
    if args.physics_reference is not None:
        if args.split != "dev":
            raise ValueError("Physics reference is only for paired development comparisons")
        regimes = json.loads(args.physics_reference.read_text())["protocol"]["regimes"]
        if set(regimes) != set(ALL_REGIMES) or regimes["nominal"] != PROBE_DYNAMICS_REGIMES["nominal"]:
            raise ValueError("Expected the same nominal source and regime names")
    resolved_train_device = validate_compute_device(args.device, args.workers)
    if args.physics_reference is not None and args.out is None:
        raise ValueError("Use a distinct --out path for a paired physics comparison")
    hashes_before = _code_hashes()
    t0 = time.perf_counter()

    tasks = [
        (s, resolved_train_device, int(args.source_steps), int(args.adapt_per_regime),
         int(args.eval_per_regime), int(args.nominal_eval), args.source_cache, regimes)
        for s in seeds
    ]
    eff_workers = 1 if (args.device != "cpu" or args.workers == 1 or len(tasks) == 1) else min(int(args.workers), len(tasks))

    if eff_workers == 1:
        records = [_worker_entry(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
            futures = [pool.submit(_worker_entry, t) for t in tasks]
            records = [f.result() for f in futures]

    if hashes_before != _code_hashes():
        raise RuntimeError("TOCTOU violation: source files changed during evaluation!")

    summary = aggregate_seed_records(records, split_name=args.split)
    payload = {
        "benchmark": "MQR-JEPA Route A Stage P1 Bidirectional Fusion & Candidate MPC",
        "split": args.split,
        "torch_version": str(torch.__version__),
        "mujoco_version": str(mujoco.__version__),
        "device": args.device,
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES") if args.device != "cpu" else None,
        "workers": eff_workers,
        "wall_clock_seconds": float(time.perf_counter() - t0),
        "protocol": {
            "revision": "paired-rest-v1",
            "success": "distance within goal radius, cube speed < 0.40, no wall hit",
            "stationary_sensor_tolerance": REST_TOLERANCE,
            "hold_start": HOLD_START,
            "support_collection": "per-policy, three cumulative refits from initial weights",
            "stage_steps": STAGE_STEPS,
            "max_nav_steps": MAX_NAV_STEPS,
            "goal_radius": GOAL_RADIUS,
            "source_steps": int(args.source_steps),
            "adapt_per_regime": int(args.adapt_per_regime),
            "eval_per_regime": int(args.eval_per_regime),
            "nominal_eval": int(args.nominal_eval),
            "regimes": regimes,
            "model": asdict(RouteAP1Config(obs_dim=make_p1_env_config().obs_dim)),
            "online": asdict(TwoStageOGDConfig()),
        },
        "file_sha256": hashes_before,
        "summary": summary,
        "per_seed_records": records,
    }
    save_strict_json(out_path, payload)
    print(f"[RouteA-P1] Saved {args.split} results ({len(records)} seeds) to {out_path} in {payload['wall_clock_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Route A Stage P0 Memory & Capacity Stress-Test Suite for MQR-JEPA v4.

Tests whether non-commutative orthogonal rings and dynamic ring growth provide genuine
advantages over commutative accumulators, equal-byte ordered caches, fixed-capacity
orthogonal rings, readout-only upgrades, GRU, and unconstrained non-orthogonal RNNs
under identical 27-D raw MuJoCo 3.3.7 inputs (``neutral_body = False``), shared frozen
JEPA latents, identical online binary outcome supervision, and unified ``ContactServo``
closed-loop physical execution.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..online import OrthogonalGradientMemory
from .contact_benchmark_v4 import PushCubeV4Config, PushCubeV4Env
from .grow_world_model import (
    GrowableOrthogonalRing,
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    OfficialSADLLoss,
    official_transmission,
)
from .push_dynamics import ContactServo, FreeMotion, PushGeometry, SourcePush
from .zero_fusion import apply_cyclic_givens


# ---------------------------------------------------------------------------
# Locked Disjoint Seed Pools & Arm Registry
# ---------------------------------------------------------------------------

DEV_SEEDS: Tuple[int, ...] = (18101, 18103, 18105, 18107, 18109, 18111)
CONFIRM_SEEDS: Tuple[int, ...] = tuple(range(19101, 19132, 2))

assert set(DEV_SEEDS).isdisjoint(CONFIRM_SEEDS), "DEV_SEEDS and CONFIRM_SEEDS must be 100% disjoint"
assert len(DEV_SEEDS) == 6 and len(CONFIRM_SEEDS) == 16

P0_ARM_NAMES: Tuple[str, ...] = (
    "commutative_accumulator",
    "equal_byte_ordered_cache",
    "fixed_small_ortho_ring",
    "readout_upgrade_only",
    "fixed_final_ortho_ring",
    "matched_gru",
    "matched_free_rnn",
    "dynamic_noncomm_ortho_ring",
    "event_gru",
)

T2_DELAYS: Tuple[int, ...] = (16, 32, 64, 96)
T3_PHASES: Tuple[str, ...] = ("S1", "S2", "S3", "S4", "S1_revisit", "S2_revisit")


@dataclass(frozen=True)
class P0ProtocolConfig:
    """Configuration for Route A Stage P0 Memory & Capacity Stress-Test."""

    # JEPA backbone dimensions (D_Z=20 >= 18 active 27-D full-state axes -> zero directional bottleneck)
    obs_dim: int = 27
    action_dim: int = 2
    enc_dim: int = 36
    latent_dim: int = 20
    jepa_hidden_dim: int = 64
    innov_dim: int = 6
    source_jepa_episodes: int = 96
    source_jepa_steps: int = 180
    source_dyn_steps: int = 350

    # Source 1-write calibration episodes (trains frozen d=6 ring for readout_upgrade_only & calibrates PushGeometry)
    source_latch_episodes: int = 240
    source_latch_steps: int = 180

    # Ring & matched baseline dimensions (d_0 = 6 -> 4 rings = D = 24)
    ring_dim: int = 6
    max_rings: int = 4
    mem_dim: int = 16
    ring_hidden_dim: int = 10
    readout_hidden_dim: int = 20
    cache_slots: int = 14
    gate_deadzone: float = 0.15

    # Pulse amplitude distribution (IDENTICAL L2 norm Uniform(amp_lo, amp_hi) for task keys & distractors)
    amp_lo: float = 0.84
    amp_hi: float = 0.96
    min_key_distractor_angle_gap: float = 0.38

    # Suite episode budgets (identical across all 8 arms)
    t1_online_episodes: int = 1680
    t1_eval_pairs: int = 48          # 96 closed-loop MuJoCo rollouts (48 exact bilateral counterexample pairs)
    t2_source_episodes: int = 720
    t2_target_episodes: int = 1680
    t2_eval_pairs_per_delay: int = 48  # 96 episodes (48 pairs) per delay L in {16, 32, 64, 96} = 384 rollouts
    t3_episodes_per_phase: int = 760   # 6 phases * 760 = 4560 online stream episodes
    t3_eval_episodes_per_phase: int = 96  # Held-out zero-sum 4-write paired eval probes at end of each phase

    # Online optimizer & replay window (strictly identical across all online arms)
    online_lr: float = 4.8e-3
    weight_decay: float = 1.5e-4
    grad_clip: float = 1.0
    replay_capacity: int = 1680
    update_every: int = 16
    updates_per_tick: int = 10
    batch_size: int = 64
    ogd_max_rank: int = 10

    # MuJoCo PushCubeV4 execution parameters
    max_push_steps: int = 75
    substeps: int = 5
    goal_radius: float = 0.120
    max_shortcut_acc: float = 0.55

    # The CLI resolves the physical GPU before calling the library. CPU remains
    # available for offline invariants and compatibility with existing callers.
    train_device: str = "cpu"


# ---------------------------------------------------------------------------
# Episode Dataclass & Real MuJoCo 3.3.7 Episode / Execution Layer
# ---------------------------------------------------------------------------


@dataclass
class P0PhysicalEpisode:
    """Single 27-D raw MuJoCo 3.3.7 episode with neutral_body=False staging and hidden lateral goal."""

    suite: str
    split: str                             # "train" or "eval"
    phase_name: str
    delay: int
    prefix_obs: np.ndarray                 # float32[T_stage + 1, 27] (neutral_body = False!)
    staging_actions: np.ndarray            # float32[T_stage, 2]
    neutral_goal_obs: np.ndarray           # float32[27] (gy = 0.0 neutral!)
    obs_goal_xy: np.ndarray                # float32[2] (bx, 0.0)
    true_goal_xy: np.ndarray               # float32[2] (bx, target_side * by) — NEVER exposed to models!
    init_qpos: np.ndarray                  # float64[nq] at decision frame t = T_stage
    init_qvel: np.ndarray                  # float64[nv] at decision frame t = T_stage
    prev_action: np.ndarray                # float32[2]
    env_params: Dict[str, float]
    target_side: int                       # +1 or -1 (NEVER exposed to models; arms only see ContactServo outcome)
    queried_key_idx: int                   # diagnostic ONLY
    key_write_times: Tuple[int, ...]       # diagnostic ONLY
    distractor_times: Tuple[int, ...]      # diagnostic ONLY
    pair_id: int = -1                      # >= 0 for exact bilateral counterexample pairs
    z_seq: Optional[np.ndarray] = None     # float32[T_stage + 1, D_Z] filled by SharedFrozenJEPABackbone
    delta_seq: Optional[np.ndarray] = None # float32[T_stage + 1, K_INNOV] filled by SharedFrozenJEPABackbone


@dataclass(frozen=True)
class ServoOutcome:
    """Closed-loop physical outcome of executing ContactServo in real MuJoCo 3.3.7."""

    chosen_side: int
    success: bool
    delivered: bool
    wall_collision: bool
    steps: int
    impacts: int
    final_dist: float
    servo_ms: float
    actions_sha256: str


def episode_content_hash(ep: P0PhysicalEpisode) -> str:
    """Content digest over full physical observations, staging actions, and goal for zero-overlap audits."""
    h = hashlib.sha256()
    h.update(ep.prefix_obs.tobytes())
    h.update(ep.staging_actions.tobytes())
    h.update(ep.true_goal_xy.tobytes())
    return h.hexdigest()


def _angle_diff(a: float, b: float) -> float:
    return abs((float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi)


def seed_key_angles(seed: int) -> Tuple[float, float, float, float]:
    """Deterministically sample 4 orthogonal unit-circle key angles with random global phase per seed."""
    rng = np.random.default_rng(int(seed) * 7919 + 101)
    base = float(rng.uniform(0.0, 2.0 * math.pi))
    return tuple((base + 0.5 * math.pi * k) % (2.0 * math.pi) for k in range(4))  # type: ignore[return-value]


def _sample_distractor_angle(
    rng: np.random.Generator,
    forbidden_angles: Sequence[float],
    used_distractor_angles: Sequence[float],
    min_key_gap: float,
) -> float:
    """Sample a distractor angle strictly separated from task keys and spread across the unit circle."""
    for _ in range(60):
        cand = float(rng.uniform(0.0, 2.0 * math.pi))
        if all(_angle_diff(cand, ka) >= min_key_gap for ka in forbidden_angles):
            if all(_angle_diff(cand, da) >= 0.22 for da in used_distractor_angles):
                return cand
    for _ in range(60):
        cand = float(rng.uniform(0.0, 2.0 * math.pi))
        if all(_angle_diff(cand, ka) >= min_key_gap for ka in forbidden_angles):
            return cand
    return float((forbidden_angles[0] + 0.78) % (2.0 * math.pi))


def generate_physical_episode(
    env: PushCubeV4Env,
    rng: np.random.Generator,
    *,
    cfg: P0ProtocolConfig,
    suite: str,
    split: str,
    phase_name: str,
    active_key_angles: Sequence[float],
    all_forbidden_key_angles: Sequence[float],
    delay: int,
    event_window: Optional[int] = None,
    rule_mode: str = "penultimate",  # "penultimate", "single_latch", or "ambient_unlabeled"
    zerosum_only: bool = False,
    forced_queried_key: Optional[int] = None,
    forced_pattern: Optional[Tuple[int, int, int, int]] = None,
    pair_id: int = -1,
) -> P0PhysicalEpisode:
    """Step real MuJoCo 3.3.7 PushCubeV4Env (neutral_body=False) to construct one staging episode.

    Enforces:
      1. Stationary random-phase harmonic physical pusher motion behind the cube (zero timestamp clock leak,
         ``neutral_body = False``, 100% reliable ``FreeMotion.identify``).
      2. Identical marginal L2 amplitude distribution ``Uniform(amp_lo, amp_hi)`` on ``obs[:, 23:26]``
         across all task-key pulses and all distractor pulses.
      3. Ongoing equal-amplitude distractor pulses across BOTH the event window and the physical delay window.
    """
    n_keys = len(active_key_angles)
    if event_window is None:
        writes_per_key = 1 if rule_mode == "single_latch" else 4
        event_window = max(16, n_keys * writes_per_key + 6)
    t_stage = int(event_window) + int(delay)

    base_phys = env.cfg.resolved_physics()
    env_params = dict(base_phys)
    for k in ("cube_mass", "floor_friction", "pusher_damping", "pusher_gear"):
        env_params[k] = float(base_phys[k] * rng.uniform(0.96, 1.04))

    cx = float(rng.uniform(-0.04, 0.04))
    cy = float(rng.uniform(-0.04, 0.04))
    cube_yaw = float(rng.uniform(-0.5 * math.pi, 0.5 * math.pi))
    bx = float(0.38 + rng.uniform(-0.03, 0.03))
    by = float(0.28 + rng.uniform(-0.03, 0.03))
    stage_x = cx - 0.23
    stage_y = cy
    ph_x = float(rng.uniform(0.0, 2.0 * math.pi))
    ph_y = float(rng.uniform(0.0, 2.0 * math.pi))
    om_x = float(rng.uniform(0.30, 0.50))
    om_y = float(rng.uniform(0.35, 0.55))

    sched = np.zeros((t_stage + 1, 4), dtype=np.float32)
    key_write_times: List[int] = []
    distractor_times: List[int] = []

    if rule_mode == "ambient_unlabeled":
        # Isotropic full-circle pulses exciting [0, 2*pi) uniformly without privileging any task angle
        cand_slots = list(range(1, t_stage))
        n_pulses = max(6, (len(cand_slots) // 4) * 2)
        p_times = sorted(int(x) for x in rng.choice(cand_slots, size=min(len(cand_slots), n_pulses), replace=False))
        for idx_p in range(0, len(p_times) - 1, 2):
            r_amp = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            for sgn, t_p in ((1.0, p_times[idx_p]), (-1.0, p_times[idx_p + 1])):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                sched[t_p, 0] = sgn * r_amp / math.sqrt(2.0)
                sched[t_p, 1] = (r_amp / math.sqrt(2.0)) * math.cos(ang)
                sched[t_p, 2] = (r_amp / math.sqrt(2.0)) * math.sin(ang)
                distractor_times.append(t_p)
        rq = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
        ang_q = float(rng.uniform(0.0, 2.0 * math.pi))
        q_pol = float(rng.choice([-1.0, 1.0]))
        sched[t_stage, 1] = (rq / math.sqrt(2.0)) * math.cos(ang_q)
        sched[t_stage, 2] = (rq / math.sqrt(2.0)) * math.sin(ang_q)
        sched[t_stage, 3] = 0.85 * q_pol
        # Also excite channel 3 sparsely during ambient unlabeled staging so self-supervised JEPA preserves all 4 channels
        rem_q = [t for t in range(1, t_stage) if t not in distractor_times]
        for tq in rng.choice(rem_q, size=min(len(rem_q), 3), replace=False):
            sched[int(tq), 3] = 0.85 * float(rng.choice([-1.0, 1.0]))
        target_side = int(rng.choice([-1, 1]))
        qk = 0
    elif rule_mode == "single_latch":
        slots = list(range(1, int(event_window)))
        rng.shuffle(slots)
        used_slots: set[int] = set()
        latched: Dict[int, int] = {}
        for ki, ang in enumerate(active_key_angles):
            tw = int(slots[ki])
            used_slots.add(tw)
            key_write_times.append(tw)
            sv = int(rng.choice([-1, 1]))
            r_amp = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            sched[tw, 0] = float(sv) * r_amp / math.sqrt(2.0)
            sched[tw, 1] = (r_amp / math.sqrt(2.0)) * math.cos(ang)
            sched[tw, 2] = (r_amp / math.sqrt(2.0)) * math.sin(ang)
            latched[ki] = sv
        rem = [t for t in range(1, t_stage) if t not in used_slots]
        n_dist = ((min(len(rem), max(4, t_stage // 5))) // 2) * 2
        d_times = sorted(int(x) for x in rng.choice(rem, size=n_dist, replace=False))
        d_angs: List[float] = []
        for idx_d in range(0, n_dist, 2):
            r_amp = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            for sgn, td in ((1.0, d_times[idx_d]), (-1.0, d_times[idx_d + 1])):
                ang_d = _sample_distractor_angle(rng, all_forbidden_key_angles, d_angs, cfg.min_key_distractor_angle_gap)
                d_angs.append(ang_d)
                sched[td, 0] = sgn * r_amp / math.sqrt(2.0)
                sched[td, 1] = (r_amp / math.sqrt(2.0)) * math.cos(ang_d)
                sched[td, 2] = (r_amp / math.sqrt(2.0)) * math.sin(ang_d)
                distractor_times.append(td)
        qk = int(forced_queried_key) if forced_queried_key is not None else int(rng.integers(0, n_keys))
        rq = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
        sched[t_stage, 1] = (rq / math.sqrt(2.0)) * math.cos(active_key_angles[qk])
        sched[t_stage, 2] = (rq / math.sqrt(2.0)) * math.sin(active_key_angles[qk])
        sched[t_stage, 3] = 0.85
        target_side = int(latched[qk])
    else:
        # Non-commutative 4-write penultimate overwrite rule
        slots = list(range(1, int(event_window)))
        rng.shuffle(slots)
        used_slots = set()
        penult: Dict[int, int] = {}
        pats4: Tuple[Tuple[int, int, int, int], ...] = (
            (1, -1, 1, -1),
            (1, 1, -1, -1),
            (-1, 1, -1, 1),
            (-1, -1, 1, 1),
        )
        qk = int(forced_queried_key) if forced_queried_key is not None else int(rng.integers(0, n_keys))
        for ki, ang in enumerate(active_key_angles):
            kt = sorted(int(x) for x in slots[4 * ki : 4 * (ki + 1)])
            used_slots.update(kt)
            if ki == qk:
                key_write_times.extend(kt)
            if forced_pattern is not None and ki == qk:
                pat = forced_pattern
            elif zerosum_only:
                pat = pats4[int(rng.integers(0, 4))]
            else:
                pat = (
                    pats4[int(rng.integers(0, 4))]
                    if float(rng.random()) < 0.50
                    else tuple(int(v) for v in rng.choice([-1, 1], size=4))  # type: ignore[assignment]
                )
            # Order-statistic pair {max(ra, rb), min(ra, rb)} from i.i.d. Uniform(amp_lo, amp_hi):
            # 0.5 * F_max(r) + 0.5 * F_min(r) == F(r) preserves exact marginal Uniform(amp_lo, amp_hi)
            # while giving outer writes (t_0, t_3) r_hi and inner writes (t_1, t_2) r_lo so balanced
            # 4-write histories have exact zero sum, identical +/- peak, and zero Top-2 novelty tie leak.
            ra = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            rb = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            r_hi, r_lo = (ra, rb) if ra >= rb else (rb, ra)
            slot_amps = (r_hi, r_lo, r_lo, r_hi)
            for idx_w, (sv, tw) in enumerate(zip(pat, kt)):
                r_amp = slot_amps[idx_w]
                sched[tw, 0] = float(sv) * r_amp / math.sqrt(2.0)
                sched[tw, 1] = (r_amp / math.sqrt(2.0)) * math.cos(ang)
                sched[tw, 2] = (r_amp / math.sqrt(2.0)) * math.sin(ang)
            penult[ki] = int(pat[-2])

        # Ongoing equal-amplitude distractors across BOTH event_window and the delay tail (scales with delay L!)
        rem_win = [t for t in range(1, int(event_window)) if t not in used_slots]
        rem_tail = list(range(int(event_window), t_stage))
        n_d_win = min(len(rem_win), 2)
        n_d_tail = min(len(rem_tail), max(4, (int(delay) // 6) * 2))
        n_dist_tot = ((n_d_win + n_d_tail) // 2) * 2
        n_d_tail_eff = min(len(rem_tail), max(0, n_dist_tot - n_d_win))
        n_d_win_eff = min(len(rem_win), max(0, n_dist_tot - n_d_tail_eff))
        chosen_d: List[int] = []
        if n_d_win_eff > 0:
            chosen_d.extend(int(x) for x in rng.choice(rem_win, size=n_d_win_eff, replace=False))
        if n_d_tail_eff > 0:
            chosen_d.extend(int(x) for x in rng.choice(rem_tail, size=n_d_tail_eff, replace=False))
        chosen_d = sorted(chosen_d[: (len(chosen_d) // 2) * 2])

        d_angs = []
        for idx_d in range(0, len(chosen_d), 2):
            r_amp = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
            for sgn, td in ((1.0, chosen_d[idx_d]), (-1.0, chosen_d[idx_d + 1])):
                ang_d = _sample_distractor_angle(rng, all_forbidden_key_angles, d_angs, cfg.min_key_distractor_angle_gap)
                d_angs.append(ang_d)
                sched[td, 0] = sgn * r_amp / math.sqrt(2.0)
                sched[td, 1] = (r_amp / math.sqrt(2.0)) * math.cos(ang_d)
                sched[td, 2] = (r_amp / math.sqrt(2.0)) * math.sin(ang_d)
                distractor_times.append(td)

        rq = float(rng.uniform(cfg.amp_lo, cfg.amp_hi))
        sched[t_stage, 1] = (rq / math.sqrt(2.0)) * math.cos(active_key_angles[qk])
        sched[t_stage, 2] = (rq / math.sqrt(2.0)) * math.sin(active_key_angles[qk])
        sched[t_stage, 3] = 0.85
        target_side = int(penult[qk])

    obs_goal_xy = np.array([bx, 0.0], dtype=np.float32)
    true_goal_xy = np.array([bx, float(target_side) * by], dtype=np.float32)
    px0 = stage_x + 0.045 * math.cos(ph_x)
    py0 = stage_y + 0.075 * math.sin(ph_y)

    env.reset(
        pusher_xy=(px0, py0),
        cube_xy=(cx, cy),
        cube_yaw=cube_yaw,
        goal_xy=true_goal_xy,
        obs_goal_xy=obs_goal_xy,
        regime=target_side,
        query_target=1,
        env_params=env_params,
    )
    frames = [env.get_obs(s_val=0.0, s_key_a=0.0, s_key_b=0.0, s_query=0.0)]
    acts: List[np.ndarray] = []
    for t in range(t_stage):
        wx = stage_x + 0.045 * math.cos(om_x * (t + 1) + ph_x)
        wy = stage_y + 0.075 * math.sin(om_y * (t + 1) + ph_y)
        px_c = float(env.data.qpos[env.j_px_q])
        py_c = float(env.data.qpos[env.j_py_q])
        pvx_c = float(env.data.qvel[env.j_px_v])
        pvy_c = float(env.data.qvel[env.j_py_v])
        u_eff = np.clip(
            np.array([3.0 * (wx - px_c) - 0.35 * pvx_c, 3.0 * (wy - py_c) - 0.35 * pvy_c]),
            -0.75,
            0.75,
        )
        a_t = env._invert_ctrl(u_eff)
        acts.append(a_t)
        sv, sa, sb, sq = (float(v) for v in sched[t + 1])
        o_nxt, _ = env.step_physics(a_t, s_val=sv, s_key_a=sa, s_key_b=sb, s_query=sq)
        frames.append(o_nxt)

    prefix_obs = np.stack(frames, axis=0)
    staging_actions = np.stack(acts, axis=0)
    neutral_goal_obs = env.goal_obs(obs_goal_xy)
    init_qpos = env.data.qpos.copy()
    init_qvel = env.data.qvel.copy()

    # Enforce strict neutral_body = False invariant!
    body_variation = float(np.std(prefix_obs[:, :4]))
    if body_variation <= 1e-4:
        raise RuntimeError("neutral_body=False violated: staging body coordinates are static")

    return P0PhysicalEpisode(
        suite=suite,
        split=split,
        phase_name=phase_name,
        delay=int(delay),
        prefix_obs=prefix_obs,
        staging_actions=staging_actions,
        neutral_goal_obs=neutral_goal_obs,
        obs_goal_xy=obs_goal_xy,
        true_goal_xy=true_goal_xy,
        init_qpos=init_qpos,
        init_qvel=init_qvel,
        prev_action=staging_actions[-1].copy(),
        env_params=env_params,
        target_side=int(target_side),
        queried_key_idx=int(qk),
        key_write_times=tuple(key_write_times),
        distractor_times=tuple(distractor_times),
        pair_id=int(pair_id),
    )


def generate_paired_counterexamples(
    env: PushCubeV4Env,
    rng: np.random.Generator,
    *,
    cfg: P0ProtocolConfig,
    suite: str,
    phase_name: str,
    active_key_angles: Sequence[float],
    all_forbidden_key_angles: Sequence[float],
    delay: int,
    n_pairs: int,
    pair_id_offset: int = 0,
) -> List[P0PhysicalEpisode]:
    """Construct exact paired histories (ep_1, ep_2) matching counts, first event, last event,
    timestamps, interleaved distractor-key writes, physical staging motion, and trailing tail:
      - Even pairs: (K+ K- K+ K-) [penult=+1] vs (K+ K+ K- K-) [penult=-1]
      - Odd pairs:  (K- K+ K- K+) [penult=-1] vs (K- K- K+ K+) [penult=+1]
    """
    out: List[P0PhysicalEpisode] = []
    n_keys = len(active_key_angles)
    for p in range(int(n_pairs)):
        qk = p % n_keys
        if (p // max(1, n_keys)) % 2 == 0:
            pat1: Tuple[int, int, int, int] = (1, -1, 1, -1)
            pat2: Tuple[int, int, int, int] = (1, 1, -1, -1)
        else:
            pat1 = (-1, 1, -1, 1)
            pat2 = (-1, -1, 1, 1)
        saved_state = copy.deepcopy(rng.bit_generator.state)
        ep1 = generate_physical_episode(
            env,
            rng,
            cfg=cfg,
            suite=suite,
            split="eval",
            phase_name=phase_name,
            active_key_angles=active_key_angles,
            all_forbidden_key_angles=all_forbidden_key_angles,
            delay=delay,
            rule_mode="penultimate",
            zerosum_only=True,
            forced_queried_key=qk,
            forced_pattern=pat1,
            pair_id=pair_id_offset + p,
        )
        rng.bit_generator.state = saved_state
        ep2 = generate_physical_episode(
            env,
            rng,
            cfg=cfg,
            suite=suite,
            split="eval",
            phase_name=phase_name,
            active_key_angles=active_key_angles,
            all_forbidden_key_angles=all_forbidden_key_angles,
            delay=delay,
            rule_mode="penultimate",
            zerosum_only=True,
            forced_queried_key=qk,
            forced_pattern=pat2,
            pair_id=pair_id_offset + p,
        )
        # Verify exact structural counterexample invariants!
        assert ep1.target_side == -ep2.target_side, "Paired counterexample branches must have opposite targets"
        assert ep1.key_write_times == ep2.key_write_times, "Paired counterexample timestamps must match"
        assert np.allclose(ep1.prefix_obs[:, :23], ep2.prefix_obs[:, :23], atol=1e-6), "Physical body prefixes must match"
        assert np.allclose(ep1.prefix_obs.sum(axis=0), ep2.prefix_obs.sum(axis=0), atol=1e-5), (
            "Paired counterexample commutative frame sum must be identical"
        )
        t_first, t_last = ep1.key_write_times[0], ep1.key_write_times[-1]
        assert np.allclose(ep1.prefix_obs[t_first], ep2.prefix_obs[t_first], atol=1e-6), "First write must match"
        assert np.allclose(ep1.prefix_obs[t_last], ep2.prefix_obs[t_last], atol=1e-6), "Last write must match"
        out.append(ep1)
        out.append(ep2)
    return out


def generate_source_demonstrations(
    env: PushCubeV4Env,
    rng: np.random.Generator,
    *,
    cfg: P0ProtocolConfig,
    n_demos: int = 32,
) -> List[SourcePush]:
    """Generate nominal SourcePush trajectories for PushGeometry.calibrate()."""
    demos: List[SourcePush] = []
    for i in range(int(n_demos)):
        side = 1 if i % 2 == 0 else -1
        ep = generate_physical_episode(
            env,
            rng,
            cfg=cfg,
            suite="source_calib",
            split="train",
            phase_name="nominal_calib",
            active_key_angles=(0.0,),
            all_forbidden_key_angles=(0.0,),
            delay=16,
            event_window=16,
            rule_mode="ambient_unlabeled",
        )
        # Re-align hidden goal side cleanly for demonstration balance
        true_goal = np.array([float(ep.obs_goal_xy[0]), float(side) * abs(float(ep.true_goal_xy[1]))], dtype=np.float32)
        s_q = ep.prefix_obs[-1, 23:27].copy()
        obs0 = env.reset(
            goal_xy=true_goal,
            obs_goal_xy=ep.obs_goal_xy,
            regime=side,
            query_target=1,
            qpos=ep.init_qpos,
            qvel=ep.init_qvel,
            env_params=ep.env_params,
        )
        obs0[23:27] = s_q
        nav_obs = [obs0]
        nav_acts: List[np.ndarray] = []
        wall = False
        for _ in range(cfg.max_push_steps):
            a_exp = env.expert_action()
            nxt, info = env.step_physics(
                a_exp,
                s_val=float(s_q[0]),
                s_key_a=float(s_q[1]),
                s_key_b=float(s_q[2]),
                s_query=float(s_q[3]),
            )
            nav_acts.append(a_exp.astype(np.float32))
            nav_obs.append(nxt)
            wall |= bool(info["contact_violation"])
            if info["reached"] and not wall:
                break
        demos.append(
            SourcePush(
                prefix=ep.prefix_obs,
                staging_actions=ep.staging_actions,
                goal_obs=ep.neutral_goal_obs,
                observations=np.stack(nav_obs, axis=0),
                actions=np.stack(nav_acts, axis=0),
            )
        )
    return demos


def execute_contact_servo(
    env: PushCubeV4Env,
    geometry: PushGeometry,
    ep: P0PhysicalEpisode,
    chosen_side: int,
) -> ServoOutcome:
    """Execute closed-loop ContactServo in real MuJoCo 3.3.7 for ``chosen_side in {-1, +1}``."""
    side = 1 if int(chosen_side) >= 0 else -1
    t0 = time.perf_counter()
    flow = FreeMotion.identify(ep.prefix_obs, ep.staging_actions, geometry.nominal)
    aim = geometry.aim(ep.neutral_goal_obs, side)
    servo = ContactServo(geometry, flow, aim, compensate=True, fit_response=True)

    s_q = ep.prefix_obs[-1, 23:27]
    obs_cur = env.reset(
        goal_xy=ep.true_goal_xy,
        obs_goal_xy=ep.obs_goal_xy,
        regime=ep.target_side,
        query_target=1,
        qpos=ep.init_qpos,
        qvel=ep.init_qvel,
        env_params=ep.env_params,
    )
    obs_cur = obs_cur.copy()
    obs_cur[23:27] = s_q

    acts: List[np.ndarray] = []
    wall = False
    success = False
    final_dist = float("inf")
    for _ in range(env.cfg.max_steps):
        act = servo.action(obs_cur)
        nxt, info = env.step_physics(
            act,
            s_val=float(s_q[0]),
            s_key_a=float(s_q[1]),
            s_key_b=float(s_q[2]),
            s_query=float(s_q[3]),
        )
        hit = bool(info["pusher_cube_contact"])
        collision = bool(info["contact_violation"])
        servo.observe(obs_cur, act, nxt, contact=hit, wall=collision)
        acts.append(act)
        obs_cur = nxt
        wall |= collision
        final_dist = float(info["goal_dist"])
        if bool(info["reached"]) and not wall:
            success = True
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    act_arr = np.stack(acts, axis=0)
    return ServoOutcome(
        chosen_side=side,
        success=bool(success),
        delivered=bool(servo.delivered),
        wall_collision=bool(wall),
        steps=len(acts),
        impacts=int(servo.impacts),
        final_dist=final_dist,
        servo_ms=elapsed_ms,
        actions_sha256=hashlib.sha256(act_arr.tobytes()).hexdigest(),
    )


# ---------------------------------------------------------------------------
# Shared Frozen 27-D JEPA Backbone (MQRJEPAGrowWorldModel + 3D OfficialSADLLoss)
# ---------------------------------------------------------------------------


class SharedFrozenJEPABackbone(nn.Module):
    """Seed-specific shared frozen 27-D JEPA backbone (E + J + 3D OfficialSADLLoss + causal innovation).

    Trained strictly ONCE per seed on unlabeled nominal 27-D MuJoCo trajectories where ambient
    pulses excite the full 360-degree unit circle ``[cos(phi), sin(phi)]`` without any knowledge
    of task labels or post-source task angles. Frozen prior to creating any of the 8 arms.
    """

    def __init__(self, cfg: P0ProtocolConfig, seed: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        grow_cfg = MQRJEPAGrowConfig(
            obs_mode="state",
            obs_dim=cfg.obs_dim,
            action_dim=cfg.action_dim,
            enc_dim=cfg.enc_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.jepa_hidden_dim,
            mem_dim=cfg.mem_dim,
            ring_dim=cfg.ring_dim,
            ring_hidden_dim=cfg.ring_hidden_dim,
            projector_norm="hidden_batch",
            sadl_mode="official",
            sadl_demand_type="sigreg",
            sigreg_num_proj=64,
            lambda_d=0.05,
            lambda_s=0.15,
        )
        self.world_model = MQRJEPAGrowWorldModel(grow_cfg)
        self.sadl_3d = OfficialSADLLoss(
            lambda_d=0.05,
            lambda_s=0.15,
            demand_type="sigreg",
            sigreg_num_proj=64,
        )
        self.view_predictor = nn.Sequential(
            nn.Linear(cfg.latent_dim, 40),
            nn.GELU(),
            nn.Linear(40, cfg.latent_dim),
        )
        self.causal_dyn_predictor = nn.Sequential(
            nn.Linear(2 * cfg.latent_dim + 2 * cfg.action_dim, cfg.jepa_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.jepa_hidden_dim, cfg.latent_dim),
        )
        self.register_buffer("obs_mean", torch.zeros(1, cfg.obs_dim))
        self.register_buffer("obs_std", torch.ones(1, cfg.obs_dim))
        self.register_buffer("delta_mean", torch.zeros(1, cfg.latent_dim))
        self.register_buffer("w_innov", torch.zeros(cfg.latent_dim, cfg.innov_dim))
        self.register_buffer("idle_dz", torch.tensor(1.0, dtype=torch.float32))
        self.health_summary: Dict[str, Any] = {}

    def _causal_dyn_inputs(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        bsz = z_seq.shape[0]
        z_prev2 = torch.cat([z_seq[:, 0:1], z_seq[:, :-2]], dim=1)
        a_prev2 = torch.cat(
            [torch.zeros(bsz, 1, self.cfg.action_dim, device=z_seq.device, dtype=z_seq.dtype), act_seq[:, :-1]],
            dim=1,
        )
        return torch.cat([z_prev2, a_prev2, z_seq[:, :-1], act_seq], dim=-1)

    @staticmethod
    def _bimodal_low_threshold(norms_1d: torch.Tensor) -> float:
        """Label-free 1D 2-means threshold separating quiet physical residuals from sparse innovation pulses."""
        c_lo = float(torch.quantile(norms_1d, 0.20).item())
        c_hi = float(torch.quantile(norms_1d, 0.85).item())
        for _ in range(12):
            mid = 0.5 * (c_lo + c_hi)
            lo_m = norms_1d <= mid
            hi_m = ~lo_m
            if lo_m.any() and hi_m.any():
                c_lo = float(norms_1d[lo_m].mean().item())
                c_hi = float(norms_1d[hi_m].mean().item())
        return 0.70 * c_lo + 0.30 * c_hi

    def fit_unlabeled_source(
        self,
        unlabeled_episodes: Sequence[P0PhysicalEpisode],
        heldout_probe_episodes: Sequence[P0PhysicalEpisode],
    ) -> Dict[str, Any]:
        """Train (E, J, P_nominal) self-supervised with 3D OfficialSADLLoss, calibrate innovation PCA, and freeze."""
        torch.manual_seed(self.seed + 17)
        obs_b = torch.from_numpy(np.stack([e.prefix_obs for e in unlabeled_episodes], axis=0))
        act_b = torch.from_numpy(np.stack([e.staging_actions for e in unlabeled_episodes], axis=0))
        obs_b, act_b = obs_b.to(self.obs_mean.device), act_b.to(self.obs_mean.device)
        n_ep, t1, d_obs = obs_b.shape

        flat_obs = obs_b.reshape(-1, d_obs)
        self.obs_mean.copy_(flat_obs.mean(dim=0, keepdim=True))
        self.obs_std.copy_(flat_obs.std(dim=0, keepdim=True).clamp_min(0.05))
        active_cols = flat_obs.std(dim=0) > 1e-3

        self.train()
        enc = self.world_model.encoder
        proj = self.world_model.projector
        opt = torch.optim.AdamW(
            list(enc.parameters()) + list(proj.parameters()) + list(self.view_predictor.parameters()),
            lr=4.0e-3,
            weight_decay=1.0e-4,
        )
        last_sadl_info: Dict[str, Any] = {}
        last_ftr = 0.0
        bsz = min(32, n_ep)
        for _ in range(self.cfg.source_jepa_steps):
            idx = torch.randint(0, n_ep, (bsz,))
            xb = (obs_b[idx] - self.obs_mean) / self.obs_std
            n1 = 0.015 * torch.randn_like(xb)
            n2 = 0.015 * torch.randn_like(xb)
            h1 = enc((xb + n1).reshape(-1, d_obs)).view(bsz, t1, self.cfg.enc_dim)
            z1 = proj(h1.reshape(-1, self.cfg.enc_dim)).view(bsz, t1, self.cfg.latent_dim)
            with torch.no_grad():
                z2 = proj(enc((xb + n2).reshape(-1, d_obs))).view(bsz, t1, self.cfg.latent_dim)
            l_view = (self.view_predictor(z1.reshape(-1, self.cfg.latent_dim)).view(bsz, t1, -1) - z2).pow(2).mean()
            # OfficialSADLLoss takes [B,T,D] and transposes internally for SIGReg.
            l_sadl, last_sadl_info = self.sadl_3d(h1, z1)
            l_var = F.relu(1.0 - z1.reshape(-1, self.cfg.latent_dim).std(dim=0)).mean()
            f_tr = official_transmission(
                z1.reshape(-1, self.cfg.latent_dim).double(),
                xb.reshape(-1, d_obs)[:, active_cols].double().detach(),
            )
            last_ftr = float(f_tr.detach().item())
            # Self-supervised isotropic translation-equivariance (flat chart across all 27-D coordinates)
            xf = xb.reshape(-1, d_obs)
            pairs = min(128, len(xf) // 2)
            perm = torch.randperm(xf.shape[0], device=xf.device)[:2 * pairs]
            xa, xb2 = xf[perm[:pairs]], xf[perm[pairs:]]
            disp = 0.35 * torch.randn_like(xa)
            l_flat = ((proj(enc(xa + disp)) - proj(enc(xa))) - (proj(enc(xb2 + disp)) - proj(enc(xb2)))).pow(2).mean()
            loss = l_view + l_sadl + 2.0 * l_var + 3.0 * (1.0 - f_tr).pow(2) + 2.0 * l_flat
            opt.zero_grad()
            loss.backward()
            opt.step()

        self.eval()
        with torch.no_grad():
            z_src = proj(enc(((obs_b - self.obs_mean) / self.obs_std).reshape(-1, d_obs))).view(
                n_ep, t1, self.cfg.latent_dim
            )

        # 2-pass EM causal pulse-filtered physical dynamics fit + orthonormal innovation subspace
        z_clean_train = z_src.clone()
        evals = torch.ones(self.cfg.latent_dim, dtype=torch.float32)
        for em in range(2):
            self.causal_dyn_predictor.train()
            opt_dyn = torch.optim.AdamW(self.causal_dyn_predictor.parameters(), lr=4.0e-3, weight_decay=1.0e-3)
            din_src = self._causal_dyn_inputs(z_clean_train, act_b)
            n_dyn_steps = (self.cfg.source_dyn_steps + 1 - em) // 2
            for _ in range(n_dyn_steps):
                pred = self.causal_dyn_predictor(din_src)
                l_dyn = torch.sqrt((pred - z_src[:, 1:]).pow(2) + 1.0e-4).mean()
                opt_dyn.zero_grad()
                l_dyn.backward()
                opt_dyn.step()
            self.eval()
            with torch.no_grad():
                d_raw = (z_src[:, 1:] - self.causal_dyn_predictor(din_src)).reshape(-1, self.cfg.latent_dim)
                if em == 0:
                    d_mean = d_raw.mean(dim=0, keepdim=True)
                else:
                    r_n = torch.linalg.norm(d_raw - d_raw.mean(dim=0, keepdim=True), dim=-1)
                    d_mean = d_raw[r_n <= torch.quantile(r_n, 0.45)].mean(dim=0, keepdim=True)
                self.delta_mean.copy_(d_mean)
                dc = d_raw - self.delta_mean
                cov = (dc.T @ dc) / float(len(dc))
                ev_l, evec_l = torch.linalg.eigh(cov)
                order = torch.argsort(ev_l, descending=True)
                evals = ev_l[order]
                evecs = evec_l[:, order]
                w_in = evecs[:, : self.cfg.innov_dim] / math.sqrt(max(float(evals[0].item()), 1.0e-4))
                self.w_innov.copy_(w_in)
                u_norms = torch.linalg.norm(dc @ self.w_innov, dim=-1)
                self.idle_dz.fill_(self._bimodal_low_threshold(u_norms))
                _, z_clean_train = self._rollout_pulse_filtered_innovations(z_src, act_b)

        # Freeze 100% of backbone parameters & verify directional R^2 on held-out episodes
        self.eval().requires_grad_(False)
        self.encode_episodes_inplace(unlabeled_episodes)
        self.encode_episodes_inplace(heldout_probe_episodes)
        y_train = np.concatenate([e.prefix_obs[1:, 23:27] for e in unlabeled_episodes], axis=0)
        x_train = np.concatenate([e.delta_seq[1:] for e in unlabeled_episodes], axis=0)
        x_fit = np.column_stack([x_train, np.ones(len(x_train), dtype=np.float64)])
        y_true = np.concatenate([e.prefix_obs[1:, 23:27] for e in heldout_probe_episodes], axis=0)
        x_lat = np.concatenate([e.delta_seq[1:] for e in heldout_probe_episodes if e.delta_seq is not None], axis=0)
        x_aug = np.column_stack([x_lat, np.ones(len(x_lat), dtype=np.float64)])
        w_ls = np.linalg.lstsq(x_fit, y_train, rcond=None)[0]
        y_hat = x_aug @ w_ls
        r2_vec = 1.0 - np.sum((y_true - y_hat) ** 2, axis=0) / np.maximum(
            np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0), 1.0e-8
        )
        self.health_summary = {
            "eff_rank_h": float(last_sadl_info.get("eff_rank_h", 0.0)),
            "eff_rank_z": float(last_sadl_info.get("eff_rank_z", 0.0)),
            "sadl_transmission_hz": float(last_sadl_info.get("tr", 0.0)),
            "sadl_transmission_xz": float(last_ftr),
            "idle_surprise_deadzone": float(self.idle_dz.item()),
            "top_innovation_eigenvalues": [float(v) for v in evals[: self.cfg.innov_dim].tolist()],
            "heldout_pulse_r2": {
                "val": float(r2_vec[0]),
                "addr_x": float(r2_vec[1]),
                "addr_y": float(r2_vec[2]),
                "query": float(r2_vec[3]),
                "min_r2": float(np.min(r2_vec)),
            },
            "backbone_param_count": int(sum(p.numel() for p in self.parameters())),
            "backbone_bytes": int(
                sum(p.numel() * p.element_size() for p in self.parameters())
                + sum(b.numel() * b.element_size() for b in self.buffers())
            ),
        }
        return dict(self.health_summary)

    @torch.no_grad()
    def _rollout_pulse_filtered_innovations(
        self,
        z_b: torch.Tensor,
        a_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """2-step causal physical tracker filtering 1-frame pulses out of the motion state to prevent 2-gram echoes."""
        bsz, t1, _ = z_b.shape
        d_b = torch.zeros(bsz, t1, self.cfg.innov_dim, dtype=torch.float32, device=z_b.device)
        z_prev2 = z_b[:, 0]
        z_prev1 = z_b[:, 0]
        a_zero = torch.zeros(bsz, self.cfg.action_dim, dtype=z_b.dtype, device=z_b.device)
        z_clean_list = [z_b[:, 0]]
        dz_thresh = float(self.idle_dz.item())
        for t in range(t1 - 1):
            a_prev2 = a_zero if t == 0 else a_t[:, t - 1]
            z_pred = self.causal_dyn_predictor(torch.cat([z_prev2, a_prev2, z_prev1, a_t[:, t]], dim=-1))
            raw_d = z_b[:, t + 1] - z_pred - self.delta_mean
            u_next = torch.matmul(raw_d, self.w_innov)
            d_b[:, t + 1] = u_next
            is_pulse = torch.linalg.norm(u_next, dim=-1, keepdim=True) > dz_thresh
            z_cur = torch.where(is_pulse, z_pred, z_b[:, t + 1])
            z_clean_list.append(z_cur)
            z_prev2, z_prev1 = z_prev1, z_cur
        return d_b, torch.stack(z_clean_list, dim=1)

    @torch.no_grad()
    def encode_episodes_inplace(self, episodes: Sequence[P0PhysicalEpisode]) -> None:
        """Populate identical frozen ``(z_seq, delta_seq)`` across episodes grouped by sequence length."""
        self.eval()
        by_len: Dict[int, List[P0PhysicalEpisode]] = {}
        for ep in episodes:
            by_len.setdefault(int(ep.prefix_obs.shape[0]), []).append(ep)
        enc = self.world_model.encoder
        proj = self.world_model.projector
        for t1, group in by_len.items():
            for start in range(0, len(group), 128):
                chunk = group[start : start + 128]
                bsz = len(chunk)
                o_t = torch.from_numpy(np.stack([e.prefix_obs for e in chunk], axis=0))
                a_t = torch.from_numpy(np.stack([e.staging_actions for e in chunk], axis=0))
                o_t, a_t = o_t.to(self.obs_mean.device), a_t.to(self.obs_mean.device)
                x_n = ((o_t - self.obs_mean) / self.obs_std).reshape(-1, self.cfg.obs_dim)
                z_b = proj(enc(x_n)).view(bsz, t1, self.cfg.latent_dim)
                d_b, _ = self._rollout_pulse_filtered_innovations(z_b, a_t)
                z_np = z_b.cpu().numpy()
                d_np = d_b.cpu().numpy()
                for i, ep in enumerate(chunk):
                    ep.z_seq = z_np[i]
                    ep.delta_seq = d_np[i]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Anti-Shortcut Gate (Structural Paired Checks + All 7 Statistical Probes <= 0.55)
# ---------------------------------------------------------------------------


def _std_1nn_acc(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray) -> float:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1.0e-4
    z_tr = (x_tr - mu) / sd
    z_ev = (x_ev - mu) / sd
    # Chunked pairwise Euclidean distance
    preds: List[int] = []
    for i in range(z_ev.shape[0]):
        idx = int(np.square(z_tr - z_ev[i]).sum(axis=1).argmin())
        preds.append(int(y_tr[idx]))
    return float(np.mean(np.asarray(preds) == y_ev))


def _std_ridge_acc(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, reg: float = 15.0) -> float:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1.0e-4
    z_tr = np.column_stack([(x_tr - mu) / sd, np.ones(len(x_tr), dtype=np.float64)])
    z_ev = np.column_stack([(x_ev - mu) / sd, np.ones(len(x_ev), dtype=np.float64)])
    eye = np.eye(z_tr.shape[1], dtype=np.float64) * float(reg)
    eye[-1, -1] = 1.0e-4
    w = np.linalg.solve(z_tr.T @ z_tr + eye, z_tr.T @ y_tr.astype(np.float64))
    pred = np.where((z_ev @ w) >= 0.0, 1, -1)
    return float(np.mean(pred == y_ev))


def _knn_novelty_scores(seq: np.ndarray, k: int = 5) -> np.ndarray:
    x = seq.astype(np.float64)
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1.0e-4
    xn = (x - mu) / sd
    diff = xn[:, None, :] - xn[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    k_eff = min(int(k), max(2, x.shape[0] - 1))
    return np.sort(dist, axis=1)[:, k_eff - 1]


def audit_p0_antishortcut_suite(
    train_eps: Sequence[P0PhysicalEpisode],
    eval_eps: Sequence[P0PhysicalEpisode],
    *,
    max_shortcut_acc: float = 0.55,
) -> Dict[str, Any]:
    """Audit dataset zero-overlap, amplitude distribution parity, and all 7 anti-shortcut probes."""
    tr_hashes = {episode_content_hash(e) for e in train_eps}
    ev_hashes = [episode_content_hash(e) for e in eval_eps]
    exact_overlap = sum(1 for h in ev_hashes if h in tr_hashes)

    # 1. Verify marginal L2 amplitude distribution parity between task-key writes and distractors
    key_norms: List[float] = []
    dist_norms: List[float] = []
    for ep in list(train_eps[:128]) + list(eval_eps):
        for tk in ep.key_write_times:
            key_norms.append(float(np.linalg.norm(ep.prefix_obs[tk, 23:26])))
        for td in ep.distractor_times:
            dist_norms.append(float(np.linalg.norm(ep.prefix_obs[td, 23:26])))
    kn = np.asarray(key_norms, dtype=np.float64)
    dn = np.asarray(dist_norms, dtype=np.float64)
    amp_mean_gap = abs(float(kn.mean()) - float(dn.mean())) if (len(kn) and len(dn)) else 0.0
    amp_std_gap = abs(float(kn.std()) - float(dn.std())) if (len(kn) and len(dn)) else 0.0

    tr_sub = list(train_eps[: min(len(train_eps), 256)])
    y_tr = np.array([e.target_side for e in tr_sub], dtype=np.int64)
    y_ev = np.array([e.target_side for e in eval_eps], dtype=np.int64)

    # Probe 1 & 2: First-Event & Last-Event (both raw pulse AND oracle queried-key first/last pulse!)
    first_raw_ok, first_key_ok, last_raw_ok, last_key_ok = 0, 0, 0, 0
    for ep in eval_eps:
        sens = ep.prefix_obs[:-1, 23:26]
        active = np.where(np.linalg.norm(sens, axis=1) > 0.25)[0]
        b_first_raw = (1 if sens[int(active[0]), 0] >= 0.0 else -1) if len(active) > 0 else 1
        b_last_raw = (1 if sens[int(active[-1]), 0] >= 0.0 else -1) if len(active) > 0 else 1
        # Even stronger oracle key-matched first/last probe using decision-frame query direction!
        q_dir = ep.prefix_obs[-1, 24:26].astype(np.float64)
        q_dir = q_dir / max(float(np.linalg.norm(q_dir)), 1.0e-8)
        key_hits = [
            int(t)
            for t in active
            if float(np.dot(sens[int(t), 1:3] / max(float(np.linalg.norm(sens[int(t), 1:3])), 1.0e-8), q_dir)) > 0.94
        ]
        b_first_key = (1 if sens[key_hits[0], 0] >= 0.0 else -1) if key_hits else b_first_raw
        b_last_key = (1 if sens[key_hits[-1], 0] >= 0.0 else -1) if key_hits else b_last_raw
        first_raw_ok += int(b_first_raw == ep.target_side)
        first_key_ok += int(b_first_key == ep.target_side)
        last_raw_ok += int(b_last_raw == ep.target_side)
        last_key_ok += int(b_last_key == ep.target_side)

    n_ev = float(max(len(eval_eps), 1))
    first_acc = max(first_raw_ok / n_ev, first_key_ok / n_ev)
    last_acc = max(last_raw_ok / n_ev, last_key_ok / n_ev)

    # Probe 3: Commutative-Sum (includes linear sum/mean/std AND bilinear sum(val * addr) + query!)
    def _comm_feat(ep: P0PhysicalEpisode) -> np.ndarray:
        p = ep.prefix_obs[:-1].astype(np.float64)
        val = p[:, 23:24]
        addr = p[:, 24:26]
        bilin_sum = (val * addr).sum(axis=0)
        q_frame = ep.prefix_obs[-1, 23:27].astype(np.float64)
        q_dot = float(np.dot(bilin_sum, q_frame[1:3]))
        return np.concatenate([p[:, 23:26].sum(axis=0), p[:, 23:26].std(axis=0), bilin_sum, [q_dot], q_frame], axis=0)

    x_c_tr = np.stack([_comm_feat(e) for e in tr_sub], axis=0)
    x_c_ev = np.stack([_comm_feat(e) for e in eval_eps], axis=0)
    comm_acc = max(_std_1nn_acc(x_c_tr, y_tr, x_c_ev, y_ev), _std_ridge_acc(x_c_tr, y_tr, x_c_ev, y_ev))

    # Probe 4: Top-2 Novelty (k=5 NN novelty on prefix[:-1, 23:27] + query)
    def _top2_feat(ep: P0PhysicalEpisode) -> np.ndarray:
        p = ep.prefix_obs[:-1, 23:27].astype(np.float64)
        nov = _knn_novelty_scores(p, k=5)
        top_idx = sorted(int(i) for i in np.argsort(-nov)[:2])
        return np.concatenate([p[top_idx].reshape(-1), ep.prefix_obs[-1, 23:27].astype(np.float64)], axis=0)

    x_n_tr = np.stack([_top2_feat(e) for e in tr_sub], axis=0)
    x_n_ev = np.stack([_top2_feat(e) for e in eval_eps], axis=0)
    top2_acc = max(_std_1nn_acc(x_n_tr, y_tr, x_n_ev, y_ev), _std_ridge_acc(x_n_tr, y_tr, x_n_ev, y_ev))

    # Probe 5: EMA (alpha=0.15 across full 27-D observation + query)
    def _ema_feat(ep: P0PhysicalEpisode, alpha: float = 0.15) -> np.ndarray:
        h = ep.prefix_obs[:-1].astype(np.float64)
        ema = h[0].copy()
        for t in range(1, len(h)):
            ema = (1.0 - alpha) * ema + alpha * h[t]
        return np.concatenate([ema, ep.prefix_obs[-1, 23:27].astype(np.float64)], axis=0)

    x_e_tr = np.stack([_ema_feat(e) for e in tr_sub], axis=0)
    x_e_ev = np.stack([_ema_feat(e) for e in eval_eps], axis=0)
    ema_acc = max(_std_1nn_acc(x_e_tr, y_tr, x_e_ev, y_ev), _std_ridge_acc(x_e_tr, y_tr, x_e_ev, y_ev))

    # Probe 6: Peak (signed max-|obs| per channel + query)
    def _peak_feat(ep: P0PhysicalEpisode) -> np.ndarray:
        h = ep.prefix_obs[:-1].astype(np.float64)
        pk = h[np.abs(h).argmax(axis=0), np.arange(h.shape[1])]
        return np.concatenate([pk, ep.prefix_obs[-1, 23:27].astype(np.float64)], axis=0)

    x_p_tr = np.stack([_peak_feat(e) for e in tr_sub], axis=0)
    x_p_ev = np.stack([_peak_feat(e) for e in eval_eps], axis=0)
    peak_acc = max(_std_1nn_acc(x_p_tr, y_tr, x_p_ev, y_ev), _std_ridge_acc(x_p_tr, y_tr, x_p_ev, y_ev))

    # Probe 7: Query-Only (decision frame obs[-1])
    x_q_tr = np.stack([e.prefix_obs[-1].astype(np.float64) for e in tr_sub], axis=0)
    x_q_ev = np.stack([e.prefix_obs[-1].astype(np.float64) for e in eval_eps], axis=0)
    q_pos_rate = float(np.mean(y_ev == 1))
    query_acc = max(
        _std_1nn_acc(x_q_tr, y_tr, x_q_ev, y_ev),
        _std_ridge_acc(x_q_tr, y_tr, x_q_ev, y_ev),
        max(q_pos_rate, 1.0 - q_pos_rate),
    )

    probes = {
        "first_event_acc": float(first_acc),
        "last_event_acc": float(last_acc),
        "commutative_sum_acc": float(comm_acc),
        "top2_novelty_acc": float(top2_acc),
        "ema_acc": float(ema_acc),
        "peak_acc": float(peak_acc),
        "query_only_acc": float(query_acc),
    }
    max_probe = max(probes.values())
    passed = (
        exact_overlap == 0
        and len(set(ev_hashes)) == len(eval_eps)
        and amp_mean_gap <= 0.03
        and amp_std_gap <= 0.03
        and max_probe <= float(max_shortcut_acc)
    )
    return {
        "exact_overlap": int(exact_overlap),
        "unique_eval_episodes": len(set(ev_hashes)),
        "eval_count": len(eval_eps),
        "key_l2_mean": float(kn.mean()) if len(kn) else 0.0,
        "distractor_l2_mean": float(dn.mean()) if len(dn) else 0.0,
        "amp_mean_gap": float(amp_mean_gap),
        "amp_std_gap": float(amp_std_gap),
        "probes": probes,
        "max_probe_acc": float(max_probe),
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Step Equivalence for GrowableOrthogonalRing & Shared Readout
# ---------------------------------------------------------------------------


def _pack_active_frames(
    u_seq: torch.Tensor,
    idle_dz: float,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, int]:
    """Causally pack salient frames ``||u_t|| > idle_dz`` once so multi-ring networks share packing overhead."""
    bsz, t_steps, d_in = u_seq.shape
    surp = torch.linalg.norm(u_seq, dim=-1)  # [B, T]
    active = surp > float(idle_dz)  # [B, T]
    counts = active.sum(dim=1)  # [B]
    max_m = int(counts.max().item()) if bsz > 0 else 0
    if max_m == 0:
        return None, None, counts, 0
    t_idx = torch.arange(t_steps, device=u_seq.device).unsqueeze(0).expand(bsz, -1)
    sort_key = torch.where(active, t_idx, t_idx + t_steps)
    order = torch.argsort(sort_key, dim=1)[:, :max_m]
    u_packed = torch.gather(u_seq, 1, order.unsqueeze(-1).expand(-1, -1, d_in))
    valid_packed = (torch.arange(max_m, device=u_seq.device).unsqueeze(0) < counts.unsqueeze(1)).unsqueeze(-1)
    return u_packed, valid_packed, counts, max_m


def _rollout_ring_on_packed(
    ring: GrowableOrthogonalRing,
    u_packed: Optional[torch.Tensor],
    valid_packed: Optional[torch.Tensor],
    counts: torch.Tensor,
    max_m: int,
    *,
    bsz: int,
    t_steps: int,
    d_in: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, int]:
    d_s = ring.state_dim
    half = d_s // 2
    hid = ring.in_gate.out_features
    base_f = 4 * (2 * d_in + 1) * hid + 8 * hid + 2 * hid * d_s
    step_f = 2 * (hid + d_s) * (4 * d_s) + 18 * d_s
    h = ring.init_state(bsz, device=device, dtype=dtype)
    if max_m == 0 or u_packed is None or valid_packed is None:
        return h, 0

    flat_u = u_packed.reshape(bsz * max_m, d_in)
    feat_packed = ring._encode_content(flat_u, flat_u).view(bsz, max_m, -1)
    assert ring.rot_head is not None
    rot_packed = ring.base_rot.view(1, 1, -1) + math.pi * torch.tanh(ring.rot_head(feat_packed))

    w_cat = torch.cat([ring.wr_gate_head.weight, ring.rot_gate_head.weight, ring.reset_head.weight], dim=0)
    b_cat = torch.cat([ring.wr_gate_head.bias, ring.rot_gate_head.bias, ring.reset_head.bias], dim=0)

    for m_step in range(max_m):
        vm = valid_packed[:, m_step]
        ft = feat_packed[:, m_step]
        fh = torch.cat([ft, h], dim=-1)
        gates_raw = F.linear(fh, w_cat, b_cat)
        g_wr, _ = ring._hard_zero_gate(gates_raw[:, :d_s])
        g_rot, _ = ring._hard_zero_gate(gates_raw[:, d_s : 2 * d_s])
        r_res = torch.sigmoid(gates_raw[:, 2 * d_s :])
        ang = g_rot * rot_packed[:, m_step]
        h_rot = apply_cyclic_givens(h, ang[:, :half], ang[:, half:])
        cand = torch.tanh(ring.cand_head(torch.cat([ft, r_res * h_rot], dim=-1)))
        keep = (1.0 - ring.write_leak * g_wr).clamp(min=0.0, max=1.0)
        h_cand = keep * h_rot + g_wr * cand
        h = torch.where(vm, h_cand, h)

    act_frac = float(counts.float().mean().item()) / float(max(t_steps, 1))
    # Logical recurrent arithmetic on active events only, excluding
    # compaction, the shared JEPA, final readout and padding work.
    mean_flops = int(round(act_frac * (base_f + step_f)))
    return h, mean_flops


def fast_growable_ring_rollout(
    ring: GrowableOrthogonalRing,
    u_seq: torch.Tensor,
    idle_dz: float,
) -> Tuple[torch.Tensor, int]:
    """Exact vectorized rollout of ``GrowableOrthogonalRing`` with idle-frame surprise deadzone."""
    bsz, t_steps, d_in = u_seq.shape
    u_packed, valid_packed, counts, max_m = _pack_active_frames(u_seq, idle_dz)
    return _rollout_ring_on_packed(
        ring,
        u_packed,
        valid_packed,
        counts,
        max_m,
        bsz=bsz,
        t_steps=t_steps,
        d_in=d_in,
        device=u_seq.device,
        dtype=u_seq.dtype,
    )


class BilinearQueryMemoryReadout(nn.Module):
    """Shared bilinear query-memory readout head ``Readout(m_T, u_T) -> scalar logit``."""

    def __init__(self, mem_dim: int = 24, query_dim: int = 6, hidden_dim: int = 28) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.query_dim = int(query_dim)
        self.hidden_dim = int(hidden_dim)
        self.q_net = nn.Sequential(
            nn.Linear(self.query_dim, self.mem_dim),
            nn.LayerNorm(self.mem_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * self.mem_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, m_t: torch.Tensor, q_t: torch.Tensor) -> torch.Tensor:
        qf = self.q_net(q_t)
        return self.head(torch.cat([m_t, qf, m_t * qf], dim=-1)).squeeze(-1)

    @property
    def readout_flops(self) -> int:
        return int(2 * self.query_dim * self.mem_dim + 2 * (3 * self.mem_dim) * self.hidden_dim + 2 * self.hidden_dim)


class ResidualReadoutUpgradeSlot(nn.Module):
    """Zero-initialized residual readout slot over frozen initial d=6 ring state (0.0 initial disruption)."""

    def __init__(self, ring_dim: int = 6, query_dim: int = 6, hidden_dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Sequential(nn.Linear(query_dim, ring_dim), nn.GELU())
        self.net = nn.Sequential(
            nn.Linear(3 * ring_dim + query_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, r0: torch.Tensor, q_t: torch.Tensor) -> torch.Tensor:
        qp = self.q_proj(q_t)
        return self.net(torch.cat([r0, qp, r0 * qp, q_t], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# All 8 Matched Memory + Readout Modules
# ---------------------------------------------------------------------------


class CommutativeAccumulatorNet(nn.Module):
    """Arm 1: Permutation-invariant per-channel gated signed sum ``h_t = h_{t-1} + g_t * v_t``."""

    def __init__(self, cfg: P0ProtocolConfig, idle_dz: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.idle_dz = float(idle_dz)
        in_d = cfg.innov_dim + 1
        hid = 62  # 4,861 params / 58,492 B vs 4,841 params / 58,612 B for fixed_final_ortho_ring (-0.20% match)
        self.in1 = nn.Linear(in_d, hid)
        self.in2 = nn.Linear(in_d, hid)
        nn.init.constant_(self.in1.bias, 0.8)
        self.ln = nn.LayerNorm(hid)
        self.w_gate = nn.Linear(hid, cfg.mem_dim)
        self.w_val = nn.Linear(hid, cfg.mem_dim)
        nn.init.constant_(self.w_gate.bias, -1.35)
        self.mem_proj = nn.Linear(cfg.mem_dim, 16, bias=False)
        self.mem_up = nn.Linear(16, cfg.mem_dim, bias=False)
        nn.init.orthogonal_(self.mem_proj.weight)
        nn.init.orthogonal_(self.mem_up.weight)
        self.out_ln = nn.LayerNorm(cfg.mem_dim)
        self.readout = BilinearQueryMemoryReadout(cfg.mem_dim, cfg.innov_dim, cfg.readout_hidden_dim)

    def forward_with_flops(
        self,
        u_seq: torch.Tensor,
        *,
        hist_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        del hist_lengths  # Zero-padded frames have surp=0 <= idle_dz -> am=0 -> exact 0 contribution
        u_hist = u_seq[:, :-1]
        surp = torch.linalg.norm(u_hist, dim=-1, keepdim=True)
        am = (surp > self.idle_dz).to(u_seq.dtype)
        inp = torch.cat([u_hist, surp], dim=-1)
        feat = self.ln(F.silu(self.in1(inp)) * self.in2(inp))
        u_g = torch.sigmoid(self.w_gate(feat))
        dz = self.cfg.gate_deadzone
        g_hard = ((u_g - dz) / (1.0 - 2.0 * dz)).clamp(0.0, 1.0)
        g = (g_hard + 0.05 * (u_g - u_g.detach()) if self.training else g_hard) * am
        v = torch.tanh(self.w_val(feat))
        h_sum = (g * v).sum(dim=1)
        m_t = self.out_ln(h_sum + 0.25 * self.mem_up(self.mem_proj(h_sum)))
        hid = self.in1.out_features
        step_flops = 2 * 2 * (self.cfg.innov_dim + 1) * hid + 2 * 2 * hid * self.cfg.mem_dim + 3 * self.cfg.mem_dim
        return self.readout(m_t, u_seq[:, -1]), int(step_flops)


class EqualByteOrderedCacheNet(nn.Module):
    """Arm 2: Explicit ordered salience-gated FIFO ring buffer + query-keyed slot reader.

    Stores up to ``K_slots`` ordered ``(rel_slot_pos, u_vec)`` entries (evicting oldest FIFO when full)
    with total resident bytes (buffer + params + optimizer = 58,124 B) matched within 0.83% to
    ``fixed_final_ortho_ring`` (58,612 B).
    """

    def __init__(self, cfg: P0ProtocolConfig, idle_dz: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.idle_dz = float(idle_dz)
        self.k_slots = int(cfg.cache_slots)
        self.slot_dim = cfg.innov_dim + 1  # (rel_order_pos, u_0..u_5)
        self.register_buffer("_live_slot_buffer", torch.zeros(self.k_slots, self.slot_dim), persistent=False)

        d_attn = 28
        mlp_h = 42
        self.n_heads = 4
        self.q_attn = nn.Linear(cfg.innov_dim, d_attn)
        self.k_attn = nn.Linear(self.slot_dim, d_attn)
        self.slot_mlp = nn.Sequential(
            nn.Linear(self.slot_dim + cfg.innov_dim, mlp_h),
            nn.LayerNorm(mlp_h),
            nn.GELU(),
            nn.Linear(mlp_h, mlp_h),
            nn.GELU(),
            nn.Linear(mlp_h, cfg.mem_dim),
        )
        self.out_ln = nn.LayerNorm(cfg.mem_dim)
        self.readout = BilinearQueryMemoryReadout(cfg.mem_dim, cfg.innov_dim, cfg.readout_hidden_dim)

    @property
    def buffer_bytes(self) -> int:
        return int(self.k_slots * self.slot_dim * 4)

    def _extract_fifo_slots(self, u_hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized causal ordered FIFO buffer (oldest evicted when > K_slots salient pulses arrive)."""
        bsz, t_len, d_u = u_hist.shape
        active = torch.linalg.norm(u_hist, dim=-1) > self.idle_dz  # [B, T]
        k_eff = min(self.k_slots, t_len)
        t_idx = torch.arange(t_len, device=u_hist.device).unsqueeze(0).expand(bsz, -1)
        sort_key = torch.where(active, t_idx + t_len, t_idx)
        order = torch.argsort(sort_key, dim=1)[:, -k_eff:]  # [B, k_eff]
        valid_keff = torch.gather(active, 1, order)  # [B, k_eff]
        u_keff = torch.gather(u_hist, 1, order.unsqueeze(-1).expand(-1, -1, d_u))

        # Recency rank from newest retained event backwards (1.0 = newest, 1 - 1/K = 2nd newest, ...),
        # invariant to variable total event count when < K_slots pulses arrive!
        rev_ranks = (
            1.0 - (valid_keff.flip(1).to(u_hist.dtype).cumsum(dim=1).flip(1) - 1.0) / float(self.k_slots)
        ).clamp(0.0, 1.0)

        slots = u_hist.new_zeros(bsz, self.k_slots, self.slot_dim)
        valid = torch.zeros(bsz, self.k_slots, device=u_hist.device, dtype=torch.bool)
        v_mask = valid_keff.unsqueeze(-1).to(u_hist.dtype)
        slots[:, :k_eff, 0:1] = rev_ranks.unsqueeze(-1) * v_mask
        slots[:, :k_eff, 1 : 1 + d_u] = u_keff * v_mask
        valid[:, :k_eff] = valid_keff
        if bsz > 0:
            self._live_slot_buffer.copy_(slots[-1].detach())
        return slots, valid

    def forward_with_flops(
        self,
        u_seq: torch.Tensor,
        *,
        hist_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        bsz, t1, _ = u_seq.shape
        t_hist = (
            max(1, int(round(float(hist_lengths.float().mean().item()))))
            if hist_lengths is not None
            else max(1, t1 - 1)
        )
        slots, valid = self._extract_fifo_slots(u_seq[:, :-1])
        q_t = u_seq[:, -1]  # [B, d_u]

        # Multi-head query-keyed attention over ordered FIFO slots
        d_h = self.q_attn.out_features // self.n_heads
        q_proj = self.q_attn(q_t).view(bsz, self.n_heads, 1, d_h)
        k_proj = self.k_attn(slots).view(bsz, self.k_slots, self.n_heads, d_h).transpose(1, 2)
        scores = torch.matmul(q_proj, k_proj.transpose(-1, -2)).squeeze(2) / math.sqrt(float(d_h))  # [B, H, K]
        mask_h = valid.unsqueeze(1).expand(-1, self.n_heads, -1)
        any_valid = valid.any(dim=1, keepdim=True).unsqueeze(1)
        scores_masked = torch.where(mask_h, scores, torch.full_like(scores, -1.0e4))
        attn = torch.where(any_valid, torch.softmax(scores_masked, dim=-1), torch.zeros_like(scores))

        q_rep = q_t.unsqueeze(1).expand(-1, self.k_slots, -1)
        v_all = self.slot_mlp(torch.cat([slots, q_rep], dim=-1))  # [B, K, mem_dim]
        v_heads = v_all.view(bsz, self.k_slots, self.n_heads, self.cfg.mem_dim // self.n_heads).transpose(1, 2)
        pooled = torch.einsum("bhk,bhkd->bhd", attn, v_heads).reshape(bsz, self.cfg.mem_dim)
        m_t = self.out_ln(pooled)

        slot_flops = self.k_slots * (
            2 * self.slot_dim * 28
            + 2 * (self.slot_dim + self.cfg.innov_dim) * 42
            + 2 * 42 * 42
            + 2 * 42 * self.cfg.mem_dim
        )
        step_flops = int(2 * self.cfg.innov_dim + slot_flops // t_hist)
        return self.readout(m_t, q_t), step_flops


class MultiOrthoRingNet(nn.Module):
    """Multi-ring non-commutative cyclic-Givens network powering Arms 3, 4, 5, and 8."""

    def __init__(
        self,
        cfg: P0ProtocolConfig,
        idle_dz: float,
        *,
        initial_rings: int = 1,
        init_extra_nonzero: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.idle_dz = float(idle_dz)
        self.rings = nn.ModuleList()
        self.ring_projections = nn.ModuleList()
        self.ring_gates = nn.ModuleList()
        self.active_mask: List[bool] = []
        self.extra_readouts = nn.ModuleList()

        for idx in range(int(initial_rings)):
            self._append_ring(init_b_scale=1.0 if idx == 0 else (0.35 if init_extra_nonzero else 0.0))

        self.readout = BilinearQueryMemoryReadout(cfg.mem_dim, cfg.innov_dim, cfg.readout_hidden_dim)

    def _append_ring(self, *, init_b_scale: float, seed: Optional[int] = None) -> int:
        idx = len(self.rings)
        if seed is not None:
            torch.manual_seed(int(seed))
        ring = GrowableOrthogonalRing(
            latent_dim=self.cfg.innov_dim,
            state_dim=self.cfg.ring_dim,
            ring_idx=idx,
            hidden_dim=self.cfg.ring_hidden_dim,
            action_dim=self.cfg.action_dim,
            param_mode="cyclic_givens",
            write_leak=1.0,
            gate_init_bias=-1.35,
            deadzone=self.cfg.gate_deadzone,
            non_orthogonal=False,
            name=f"p0_ring_{idx}",
        )
        with torch.no_grad():
            ring.surp_in_scale.fill_(1.6)
            ring.in_gate.bias.fill_(0.8)
            # Cross-plane cyclic Givens: BOTH even (:half) and odd (half:) layers active at pi/2 scale!
            half = self.cfg.ring_dim // 2
            off = ring.freq_offset
            ring.base_rot[:half].fill_(0.5 * math.pi + 0.25 * off)
            ring.base_rot[half:].fill_(0.5 * math.pi - 0.20 * off)

        proj = nn.Linear(self.cfg.ring_dim, self.cfg.mem_dim, bias=False)
        with torch.no_grad():
            if idx == 0:
                nn.init.orthogonal_(proj.weight)
            elif init_b_scale == 0.0:
                proj.weight.zero_()
            else:
                nn.init.orthogonal_(proj.weight)
                proj.weight.mul_(float(init_b_scale))

        gate = nn.Linear(2 * self.cfg.innov_dim + self.cfg.ring_dim, 1)
        nn.init.zeros_(gate.weight)
        nn.init.constant_(gate.bias, 2.0)

        if idx:
            # Append on the parent device, including online insertion after .to(...).
            device = self.ring_projections[0].weight.device
            ring, proj, gate = ring.to(device), proj.to(device), gate.to(device)
        self.rings.append(ring)
        self.ring_projections.append(proj)
        self.ring_gates.append(gate)
        self.active_mask.append(True)
        return idx

    def grow_ring(self, *, seed: Optional[int] = None, init_b_scale: float = 0.0) -> int:
        return self._append_ring(init_b_scale=init_b_scale, seed=seed)

    def sleep_ring(self, idx: int) -> None:
        if idx <= 0:
            raise ValueError("Base ring 0 always stays awake")
        self.active_mask[int(idx)] = False

    def wake_ring(self, idx: int) -> None:
        self.active_mask[int(idx)] = True

    def add_readout_upgrade_slot(self, seed: int) -> int:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            slot = ResidualReadoutUpgradeSlot(self.cfg.ring_dim, self.cfg.innov_dim, hidden_dim=32)
        self.extra_readouts.append(slot.to(self.ring_projections[0].weight.device))
        return len(self.extra_readouts)

    @property
    def n_rings(self) -> int:
        return len(self.rings)

    @property
    def n_active_rings(self) -> int:
        return sum(1 for a in self.active_mask if a)

    @property
    def active_state_bytes(self) -> int:
        return int(self.n_active_rings * self.cfg.ring_dim * 4)

    def forward_with_flops(
        self,
        u_seq: torch.Tensor,
        *,
        override_mask: Optional[Sequence[bool]] = None,
        hist_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        bsz = u_seq.shape[0]
        u_hist = u_seq[:, :-1]
        q_t = u_seq[:, -1]
        mask = self.active_mask if override_mask is None else list(override_mask)

        t_eff = (
            max(1, int(round(float(hist_lengths.float().mean().item()))))
            if hist_lengths is not None
            else max(1, u_hist.shape[1])
        )
        u_packed, valid_packed, counts, max_m = _pack_active_frames(u_hist, self.idle_dz)

        m_t = u_seq.new_zeros(bsz, self.cfg.mem_dim)
        r0_out: Optional[torch.Tensor] = None
        total_step_flops = 0

        # Sleeping rings are GENUINELY skipped on the causal path -> real FLOP & wall-clock savings!
        for i, ring in enumerate(self.rings):
            if i >= len(mask) or not mask[i]:
                continue
            h_i, r_flops = _rollout_ring_on_packed(
                ring,
                u_packed,
                valid_packed,
                counts,
                max_m,
                bsz=bsz,
                t_steps=t_eff,
                d_in=u_hist.shape[2],
                device=u_hist.device,
                dtype=u_hist.dtype,
            )
            ro_i = ring.readout(h_i)
            if i == 0:
                r0_out = ro_i
                m_t = m_t + self.ring_projections[0](ro_i)
            else:
                alpha_i = torch.sigmoid(self.ring_gates[i](torch.cat([q_t, q_t, ro_i], dim=-1)))
                m_t = m_t + alpha_i * self.ring_projections[i](ro_i)
            total_step_flops += r_flops

        logits = self.readout(m_t, q_t)
        if len(self.extra_readouts) > 0 and r0_out is not None:
            for slot in self.extra_readouts:
                logits = logits + slot(r0_out, q_t)
        return logits, int(total_step_flops)

    @torch.no_grad()
    def max_orthogonality_error_fp64(self) -> float:
        return max(float(r.orthogonality_error()) for r in self.rings)


class MatchedGRUNet(nn.Module):
    """GRU with either the full history or the orthogonal arm's identical event clock."""

    def __init__(self, cfg: P0ProtocolConfig, idle_dz: Optional[float] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.idle_dz = idle_dz
        self.hidden_size = 28  # 4,813 total params vs 4,841 for fixed_final_ortho_ring (-0.58% match!)
        self.gru = nn.GRU(cfg.innov_dim + 1, self.hidden_size, num_layers=1, batch_first=True)
        with torch.no_grad():
            self.gru.bias_ih_l0[self.hidden_size : 2 * self.hidden_size].fill_(1.2)
            self.gru.bias_hh_l0[self.hidden_size : 2 * self.hidden_size].fill_(1.2)
        self.ro_ln = nn.LayerNorm(self.hidden_size)
        self.proj = nn.Linear(self.hidden_size, cfg.mem_dim, bias=True)
        nn.init.orthogonal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.readout = BilinearQueryMemoryReadout(cfg.mem_dim, cfg.innov_dim, cfg.readout_hidden_dim)

    def forward_with_flops(
        self,
        u_seq: torch.Tensor,
        *,
        hist_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        u_hist = u_seq[:, :-1]
        active_fraction = 1.0
        if self.idle_dz is not None:
            packed, _, counts, _ = _pack_active_frames(u_hist, self.idle_dz)
            active_fraction = float(counts.sum().item()) / max(
                1, u_hist.shape[0] * u_hist.shape[1] if hist_lengths is None else int(hist_lengths.sum().item())
            )
            u_hist = packed if packed is not None else u_hist.new_zeros(len(u_hist), 1, u_hist.size(-1))
            hist_lengths = counts
        surp = torch.linalg.norm(u_hist, dim=-1, keepdim=True)
        inp = torch.cat([u_hist, surp], dim=-1)
        out_seq, h_n = self.gru(inp)
        if hist_lengths is not None:
            idx = (hist_lengths - 1).clamp_min(0).view(-1, 1, 1).expand(-1, 1, self.hidden_size)
            h_last = out_seq.gather(1, idx).squeeze(1)
            h_last = torch.where(hist_lengths[:, None] > 0, h_last, torch.zeros_like(h_last))
        else:
            h_last = h_n.squeeze(0)
        m_t = self.proj(self.ro_ln(h_last))
        in_d = self.cfg.innov_dim + 1
        step_flops = int(6 * (in_d * self.hidden_size + self.hidden_size * self.hidden_size) + 10 * self.hidden_size)
        return self.readout(m_t, u_seq[:, -1]), int(round(step_flops * active_fraction))


class MatchedFreeRNNNet(nn.Module):
    """Arm 7: Unconstrained non-orthogonal event-clocked gated recurrence.

    Matches recurrent dimensions (``D = 24``), idle-frame surprise deadzone, content encoder,
    gate deadzone & initialization (``-1.35``), readout, and step-0 resident bytes (58,472 B vs 58,612 B
    = -0.24% match) to ``fixed_final_ortho_ring``, replacing ONLY ``SO(d)`` cyclic Givens with a free
    dense ``W_h`` initialized orthogonal without Cayley/Givens constraint (single-factor orthogonality test).
    """

    def __init__(self, cfg: P0ProtocolConfig, idle_dz: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.idle_dz = float(idle_dz)
        self.state_dim = int(cfg.max_rings * cfg.ring_dim)  # D = 24 matching 4 rings of d = 6
        in_d = cfg.innov_dim + 1
        hid = 9  # 4,827 params / 58,472 B vs 4,841 params / 58,612 B for fixed_final_ortho_ring (-0.24% match!)
        self.h0 = nn.Parameter(torch.randn(self.state_dim) / math.sqrt(float(self.state_dim)))
        self.in1 = nn.Linear(in_d, hid)
        self.in2 = nn.Linear(in_d, hid)
        nn.init.constant_(self.in1.bias, 0.8)
        self.ln = nn.LayerNorm(hid)
        self.wr_head = nn.Linear(hid + self.state_dim, self.state_dim)
        self.rot_head = nn.Linear(hid + self.state_dim, self.state_dim)
        self.cand_head = nn.Linear(hid + self.state_dim, self.state_dim)
        nn.init.constant_(self.wr_head.bias, -1.35)
        nn.init.constant_(self.rot_head.bias, -1.45)
        self.w_h = nn.Linear(self.state_dim, self.state_dim, bias=False)
        # Initialized orthogonal without Cayley/Givens SO(d) constraint!
        nn.init.orthogonal_(self.w_h.weight)
        self.ro_ln = nn.LayerNorm(self.state_dim)
        self.proj = nn.Linear(self.state_dim, cfg.mem_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.readout = BilinearQueryMemoryReadout(cfg.mem_dim, cfg.innov_dim, cfg.readout_hidden_dim)

    @torch.no_grad()
    def transition_orthogonality_error_fp64(self) -> float:
        w = self.w_h.weight.detach().double()
        eye = torch.eye(self.state_dim, dtype=torch.float64, device=w.device)
        return float((w.T @ w - eye).abs().max().item())

    def forward_with_flops(
        self,
        u_seq: torch.Tensor,
        *,
        hist_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        bsz, t1, _ = u_seq.shape
        u_hist = u_seq[:, :-1]
        t_eff = (
            max(1, int(round(float(hist_lengths.float().mean().item()))))
            if hist_lengths is not None
            else max(1, t1 - 1)
        )
        u_packed, valid_packed, counts, max_m = _pack_active_frames(u_hist, self.idle_dz)
        h = self.h0.unsqueeze(0).expand(bsz, -1)
        dz = self.cfg.gate_deadzone
        d_s = self.state_dim
        hid = self.in1.out_features

        if max_m > 0 and u_packed is not None and valid_packed is not None:
            surp = torch.linalg.norm(u_packed, dim=-1, keepdim=True)
            inp = torch.cat([u_packed, surp], dim=-1)
            feats = self.ln(F.silu(self.in1(inp)) * self.in2(inp))
            w_wr = torch.cat([self.wr_head.weight, self.rot_head.weight], dim=0)
            b_wr = torch.cat([self.wr_head.bias, self.rot_head.bias], dim=0)
            for m_step in range(max_m):
                vm = valid_packed[:, m_step]
                ft = feats[:, m_step]
                raw = F.linear(torch.cat([ft, h], dim=-1), w_wr, b_wr)
                u_w = torch.sigmoid(raw[:, :d_s])
                u_r = torch.sigmoid(raw[:, d_s:])
                w_hard = ((u_w - dz) / (1.0 - 2.0 * dz)).clamp(0.0, 1.0)
                r_hard = ((u_r - dz) / (1.0 - 2.0 * dz)).clamp(0.0, 1.0)
                w_t = w_hard + 0.05 * (u_w - u_w.detach()) if self.training else w_hard
                r_t = r_hard + 0.05 * (u_r - u_r.detach()) if self.training else r_hard
                h_rot = (1.0 - r_t) * h + r_t * self.w_h(h)
                c_t = torch.tanh(self.cand_head(torch.cat([ft, h_rot], dim=-1)))
                h_cand = (1.0 - w_t) * h_rot + w_t * c_t
                h = torch.where(vm, h_cand, h)

        m_t = self.proj(self.ro_ln(h))
        act_frac = float(counts.float().mean().item()) / float(max(t_eff, 1))
        base_f = 2 * self.cfg.innov_dim
        event_f = 4 * (self.cfg.innov_dim + 1) * hid + 6 * (hid + d_s) * d_s + 2 * d_s * d_s + 10 * d_s
        step_flops = int(round(base_f + act_frac * event_f))
        return self.readout(m_t, u_seq[:, -1]), step_flops


# ---------------------------------------------------------------------------
# Unified Online Learner Wrapper (Prequential Predict -> ContactServo -> OGD Update + Byte Audit)
# ---------------------------------------------------------------------------


def _collate_variable_u_batch(
    batch_items: Sequence[Tuple[np.ndarray, float]],
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Pad variable-length ``(delta_seq, target)`` items by inserting zero idle frames before ``q_T``."""
    bsz = len(batch_items)
    d_u = int(batch_items[0][0].shape[1])
    lens = [int(arr.shape[0]) for arr, _ in batch_items]
    t_max = max(lens)
    if min(lens) == t_max:
        u_b = torch.from_numpy(np.stack([arr for arr, _ in batch_items], axis=0))
        y_b = torch.tensor([yv for _, yv in batch_items], dtype=torch.float32)
        return u_b.to(device), y_b.to(device), None

    buf = np.zeros((bsz, t_max, d_u), dtype=np.float32)
    hist_lens = np.empty(bsz, dtype=np.int64)
    ys = np.empty(bsz, dtype=np.float32)
    for i, (arr, yv) in enumerate(batch_items):
        h_len = int(arr.shape[0]) - 1
        buf[i, :h_len] = arr[:-1]
        buf[i, t_max - 1] = arr[-1]
        hist_lens[i] = h_len
        ys[i] = float(yv)
    return tuple(torch.from_numpy(a).to(device) for a in (buf, ys, hist_lens))


@dataclass
class PrefixRegimeCheckpoint:
    """Task-ID-free causal snapshot of an active ring prefix ``Mask_k = [True]*k + [False]*(N-k)``."""

    n_active_rings: int
    pulse_cov_proto: np.ndarray           # float32[innov_dim, innov_dim] unsupervised active-pulse subspace
    readout_state: Dict[str, torch.Tensor]
    ring_proj_states: List[torch.Tensor]  # B_0..B_{k-1} weights at mastery of k-ring prefix
    ring_states: List[Dict[str, torch.Tensor]]
    gate_states: List[Dict[str, torch.Tensor]]
    saved_at: int
    fingerprint: str


class P0OnlineArmRunner:
    """Unified online interaction, OGD anchor protection, capacity growth/sleep, & byte/FLOP tracker."""

    def __init__(
        self,
        arm_name: str,
        cfg: P0ProtocolConfig,
        seed: int,
        idle_dz: float,
        frozen_source_ring: GrowableOrthogonalRing,
    ) -> None:
        if arm_name not in P0_ARM_NAMES:
            raise ValueError(f"Unknown P0 arm: {arm_name!r}")
        self.arm_name = str(arm_name)
        self.cfg = cfg
        self.seed = int(seed)
        self.idle_dz = float(idle_dz)
        # Identical replay draws up to any difference in available feedback.
        # Matched orthogonal arms start from the same first ring and readout.
        self._rng = np.random.default_rng(self.seed * 313 + 7)
        self._warm_rng = np.random.default_rng(self.seed * 313 + 11)
        self.device = torch.device(cfg.train_device)
        torch.manual_seed(self.seed * 131 + 3)

        self.is_dynamic_ortho = arm_name == "dynamic_noncomm_ortho_ring"
        self.is_readout_only = arm_name == "readout_upgrade_only"

        if arm_name == "commutative_accumulator":
            self.net: nn.Module = CommutativeAccumulatorNet(cfg, idle_dz)
            self._state_dim_active = cfg.mem_dim
        elif arm_name == "equal_byte_ordered_cache":
            self.net = EqualByteOrderedCacheNet(cfg, idle_dz)
            self._state_dim_active = 0  # accounted explicitly via buffer_bytes
        elif arm_name == "fixed_small_ortho_ring":
            self.net = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1)
            self._state_dim_active = cfg.ring_dim
        elif arm_name == "readout_upgrade_only":
            m_ro = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1)
            m_ro.rings[0].load_state_dict(copy.deepcopy(frozen_source_ring.state_dict()))
            m_ro.rings[0].requires_grad_(False)
            m_ro.ring_projections[0].requires_grad_(False)
            self._frozen_ring0_digest = self._ring_digest(m_ro.rings[0])
            self.net = m_ro
            self._state_dim_active = cfg.ring_dim
        elif arm_name == "fixed_final_ortho_ring":
            self.net = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1)
            for i in range(1, cfg.max_rings):
                self.net.grow_ring(seed=self.seed * 97 + i * 13, init_b_scale=.35)
            self._state_dim_active = cfg.max_rings * cfg.ring_dim
        elif arm_name in ("matched_gru", "event_gru"):
            self.net = MatchedGRUNet(cfg, idle_dz if arm_name == "event_gru" else None)
            self._state_dim_active = 28
        elif arm_name == "matched_free_rnn":
            self.net = MatchedFreeRNNNet(cfg, idle_dz)
            self._state_dim_active = cfg.max_rings * cfg.ring_dim
        elif arm_name == "dynamic_noncomm_ortho_ring":
            self.net = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1)
            self._state_dim_active = cfg.ring_dim
        else:
            raise AssertionError(arm_name)

        self.net.to(self.device)
        self.optimizer = self._make_optimizer()
        # OGD gradient memories (per-ring + readout for dynamic_noncomm_ortho_ring; fixed-layout for all other arms)
        self.ogd_memories: Dict[str, OrthogonalGradientMemory] = {}
        if self.is_dynamic_ortho:
            self.ogd_memories["ring_0"] = OrthogonalGradientMemory(cfg.ogd_max_rank)
            self.ogd_memories["readout"] = OrthogonalGradientMemory(cfg.ogd_max_rank)
        elif not self.is_readout_only:
            self.ogd_memories["main"] = OrthogonalGradientMemory(cfg.ogd_max_rank)
        else:
            self.ogd_memories["readout_base"] = OrthogonalGradientMemory(cfg.ogd_max_rank)

        # Bounded sliding replay buffer of (delta_seq_fp32, target_float32) — 100% counted in resident bytes!
        self.replay: deque[Tuple[np.ndarray, float]] = deque(maxlen=cfg.replay_capacity)
        self.recent_outcomes: deque[int] = deque(maxlen=48)
        self.outcome_history_long: deque[int] = deque(maxlen=192)
        self.recent_pulses: deque[np.ndarray] = deque(maxlen=32)

        # Autonomous mastery, OGD staging, & sleep/wake routing state
        self._mastered_current_stage = False
        self._episodes_since_structural_change = 0
        self._growth_events: List[Dict[str, Any]] = []
        self._sleep_wake_events: List[Dict[str, Any]] = []
        self._checkpoints: Dict[int, PrefixRegimeCheckpoint] = {}
        self._protected_ring_ids: set[int] = set()
        self._active_checkpoint_k: Optional[int] = None
        self._replay_size_bytes = 0
        self._mastery_update_count = 0
        self._total_updates = 0
        self._pending_restore: Optional[Dict[str, Any]] = None
        self._deferred_ticks = 0
        self._warmup_steps = 0

        # Resource accounting traces
        self.byte_trace: List[int] = []
        self.flop_trace: List[int] = []
        self.ms_trace: List[float] = []
        self.feedback_used: int = 0

    @staticmethod
    def _ring_digest(ring: nn.Module) -> str:
        h = hashlib.sha256()
        for k, v in sorted(ring.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _prefix_digest(self, k: int) -> str:
        assert isinstance(self.net, MultiOrthoRingNet)
        modules = [self.net.readout, *self.net.rings[:k], *self.net.ring_projections[:k],
                   *self.net.ring_gates[:k]]
        return hashlib.sha256("".join(self._ring_digest(m) for m in modules).encode()).hexdigest()

    def _make_optimizer(self) -> torch.optim.AdamW:
        trainable = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=self.cfg.online_lr, weight_decay=self.cfg.weight_decay)
        # Pre-materialize AdamW state tensors so step-0 resident byte accounting reflects true optimizer memory!
        for p in trainable:
            opt.state[p] = {
                "step": torch.tensor(0.0, dtype=torch.float32),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
        return opt

    def _extend_optimizer_with_new_params(self) -> None:
        """Register newly grown ring/readout parameters into existing AdamW without resetting prior momentum!"""
        existing = {id(p) for pg in self.optimizer.param_groups for p in pg["params"]}
        new_ps = [p for p in self.net.parameters() if p.requires_grad and id(p) not in existing]
        if not new_ps:
            return
        self.optimizer.add_param_group(
            {"params": new_ps, "lr": self.cfg.online_lr, "weight_decay": self.cfg.weight_decay}
        )
        for p in new_ps:
            self.optimizer.state[p] = {
                "step": torch.tensor(0.0, dtype=torch.float32),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }

    def resident_bytes_breakdown(self) -> Dict[str, int]:
        """Logical tensor/array storage including per-arm replay. Excludes interpreter/allocator overhead."""
        param_bytes = sum(p.numel() * p.element_size() for p in self.net.parameters())
        param_bytes += sum(b.numel() * b.element_size() for b in self.net.buffers())

        if isinstance(self.net, EqualByteOrderedCacheNet):
            # _live_slot_buffer is already included in net.buffers() above; expose active_state_bytes cleanly
            param_bytes -= self.net.buffer_bytes
            state_bytes = self.net.buffer_bytes
        elif isinstance(self.net, MultiOrthoRingNet):
            state_bytes = self.net.active_state_bytes
        else:
            state_bytes = int(self._state_dim_active * 4)

        opt_bytes = 0
        for st in self.optimizer.state.values():
            for val in st.values():
                if isinstance(val, torch.Tensor):
                    opt_bytes += int(val.numel() * val.element_size())

        candidate_bytes = 0
        candidate_bytes += sum(int(arr.nbytes) for arr in self.recent_pulses)
        if self.is_dynamic_ortho:
            for ck in self._checkpoints.values():
                candidate_bytes += int(ck.pulse_cov_proto.nbytes)
                candidate_bytes += sum(int(t.numel() * t.element_size()) for t in ck.readout_state.values())
                candidate_bytes += sum(int(t.numel() * t.element_size()) for t in ck.ring_proj_states)

                for state in ck.ring_states + ck.gate_states:
                    candidate_bytes += sum(t.numel() * t.element_size() for t in state.values())

        shared_replay_bytes = self._replay_size_bytes
        ogd_bytes = sum(int(m.storage_bytes) for m in self.ogd_memories.values())
        total = int(param_bytes + state_bytes + candidate_bytes + opt_bytes + ogd_bytes)
        return {
            "param_bytes": int(param_bytes),
            "active_state_bytes": int(state_bytes),
            "optimizer_bytes": int(opt_bytes),
            "candidate_buffer_bytes": int(candidate_bytes),
            "ogd_memory_bytes": int(ogd_bytes),
            "shared_replay_window_bytes": int(shared_replay_bytes),
            "non_replay_bytes": total,
            "total_resident_bytes": total + shared_replay_bytes,
        }

    def reset_stream_tracking(self) -> None:
        self.byte_trace.clear()
        self.flop_trace.clear()
        self.ms_trace.clear()

    @torch.no_grad()
    def predict_episode(self, ep: P0PhysicalEpisode, *, online: bool = True) -> Tuple[int, float, int]:
        """Causal pre-update side prediction ``(chosen_side, prob_pos, step_flops)``."""
        assert ep.delta_seq is not None, "Episode must be encoded by SharedFrozenJEPABackbone first"
        self.net.eval()
        if online and self._pending_restore is not None:
            event = self._pending_restore
            digest = self._prefix_digest(event["new_active_rings"])
            if (digest != event["snapshot_sha256"] or self._total_updates != event["updates_at_restore"]
                    or self.net.n_active_rings != event["new_active_rings"]):
                raise RuntimeError("Restored prefix changed before its first online prediction")
            event["first_prediction_sha256"] = digest
            self._pending_restore = None
        u_t = torch.from_numpy(ep.delta_seq[None, :, :]).to(self.device)
        logit_t, step_flops = self.net.forward_with_flops(u_t)  # type: ignore[operator]
        logit = float(logit_t[0].item())
        prob_pos = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        side = 1 if logit >= 0.0 else -1
        return side, prob_pos, int(step_flops)

    def _pulse_covariance(self) -> Optional[np.ndarray]:
        if len(self.recent_pulses) < 8:
            return None
        stacked = np.concatenate(list(self.recent_pulses), axis=0)
        if len(stacked) < 8:
            return None
        cov = (stacked.T @ stacked) / float(len(stacked))
        tr = float(np.trace(cov))
        return (cov / max(tr, 1.0e-6)).astype(np.float32)

    def _commit_ogd_anchor(self) -> None:
        """Record historical anchor gradient directions into OrthogonalGradientMemory."""
        if len(self.replay) < 32:
            return
        self.net.train()
        sample_items = list(self.replay)[-min(96, len(self.replay)) :]
        u_b, y_b, h_lens = _collate_variable_u_batch(sample_items, self.device)

        self.optimizer.zero_grad()
        logits, _ = self.net.forward_with_flops(u_b, hist_lengths=h_lens)  # type: ignore[operator]
        loss = F.binary_cross_entropy_with_logits(logits, y_b)
        loss.backward()

        if self.is_dynamic_ortho:
            assert isinstance(self.net, MultiOrthoRingNet)
            for r_idx in range(self.net.n_rings):
                if not self.net.active_mask[r_idx]:
                    continue
                key = f"ring_{r_idx}"
                if key not in self.ogd_memories:
                    self.ogd_memories[key] = OrthogonalGradientMemory(self.cfg.ogd_max_rank)
                entries = [
                    (f"r{r_idx}.{n}", p.grad.detach(), self.cfg.online_lr)
                    for n, p in list(self.net.rings[r_idx].named_parameters())
                    + [(f"proj.{pn}", pp) for pn, pp in self.net.ring_projections[r_idx].named_parameters()]
                    + [(f"gate.{pn}", pp) for pn, pp in self.net.ring_gates[r_idx].named_parameters()]
                    if p.requires_grad and p.grad is not None
                ]
                if entries:
                    self.ogd_memories[key].observe(entries)
                self._protected_ring_ids.add(r_idx)
            ro_entries = [
                (f"ro.{n}", p.grad.detach(), self.cfg.online_lr)
                for n, p in self.net.readout.named_parameters()
                if p.requires_grad and p.grad is not None
            ]
            if ro_entries:
                self.ogd_memories["readout"].observe(ro_entries)
        elif self.is_readout_only:
            assert isinstance(self.net, MultiOrthoRingNet)
            ro_entries = [
                (f"ro.{n}", p.grad.detach(), self.cfg.online_lr)
                for n, p in self.net.readout.named_parameters()
                if p.requires_grad and p.grad is not None
            ]
            if ro_entries:
                self.ogd_memories["readout_base"].observe(ro_entries)
        else:
            entries = [
                (n, p.grad.detach(), self.cfg.online_lr)
                for n, p in self.net.named_parameters()
                if p.requires_grad and p.grad is not None
            ]
            if entries:
                self.ogd_memories["main"].observe(entries)
        self.optimizer.zero_grad()

    @torch.no_grad()
    def _optimizer_step(self) -> None:
        """Project AdamW's proposed displacement, including moments and weight decay.

        An orthogonal raw gradient does not generally yield an orthogonal
        AdamW update. Use the gradient buffers as scratch space after step().
        The next training iteration zeroes them before computing new gradients.
        """
        protect = any(mem.rank for mem in self.ogd_memories.values())
        old = [(p, p.detach().clone()) for p in self.net.parameters() if protect and p.grad is not None]
        self.optimizer.step()
        self._total_updates += 1
        if old:
            for p, before in old:
                p.grad.copy_(p - before)
            self._apply_ogd_projection()
            for p, before in old:
                p.copy_(before + p.grad)

    def _apply_ogd_projection(self) -> None:
        """Project optimizer displacement buffers onto the protected tangent space."""
        if self.is_dynamic_ortho:
            assert isinstance(self.net, MultiOrthoRingNet)
            for r_idx in range(self.net.n_rings):
                if r_idx not in self._protected_ring_ids:
                    continue
                mem = self.ogd_memories.get(f"ring_{r_idx}")
                named_p = [
                    (f"r{r_idx}.{n}", p)
                    for n, p in list(self.net.rings[r_idx].named_parameters())
                    + [(f"proj.{pn}", pp) for pn, pp in self.net.ring_projections[r_idx].named_parameters()]
                    + [(f"gate.{pn}", pp) for pn, pp in self.net.ring_gates[r_idx].named_parameters()]
                    if p.requires_grad and p.grad is not None
                ]
                if mem is not None and mem.rank > 0 and named_p:
                    proj_g, _ = mem.project_preconditioned([(nm, p.grad, self.cfg.online_lr) for nm, p in named_p])
                    for nm, p in named_p:
                        # Protected mastered rings evolve only in the orthogonal complement at 0.15x slow rate
                        p.grad.copy_(0.15 * proj_g[nm])
            mem_ro = self.ogd_memories.get("readout")
            ro_p = [(f"ro.{n}", p) for n, p in self.net.readout.named_parameters() if p.requires_grad and p.grad is not None]
            if mem_ro is not None and mem_ro.rank > 0 and ro_p:
                proj_ro, _ = mem_ro.project_preconditioned([(nm, p.grad, self.cfg.online_lr) for nm, p in ro_p])
                for nm, p in ro_p:
                    p.grad.copy_(proj_ro[nm])
        elif self.is_readout_only:
            assert isinstance(self.net, MultiOrthoRingNet)
            mem_ro = self.ogd_memories.get("readout_base")
            ro_p = [(f"ro.{n}", p) for n, p in self.net.readout.named_parameters() if p.requires_grad and p.grad is not None]
            if mem_ro is not None and mem_ro.rank > 0 and ro_p:
                proj_ro, _ = mem_ro.project_preconditioned([(nm, p.grad, self.cfg.online_lr) for nm, p in ro_p])
                for nm, p in ro_p:
                    p.grad.copy_(proj_ro[nm])
        else:
            mem = self.ogd_memories.get("main")
            all_p = [(n, p) for n, p in self.net.named_parameters() if p.requires_grad and p.grad is not None]
            if mem is not None and mem.rank > 0 and all_p:
                proj_all, _ = mem.project_preconditioned([(nm, p.grad, self.cfg.online_lr) for nm, p in all_p])
                for nm, p in all_p:
                    p.grad.copy_(proj_all[nm])

    def _save_dynamic_checkpoint(self, episode_idx: int) -> None:
        if not self.is_dynamic_ortho:
            return
        assert isinstance(self.net, MultiOrthoRingNet)
        k = self.net.n_active_rings
        cov = self._pulse_covariance()
        if cov is None:
            return
        self._checkpoints[k] = PrefixRegimeCheckpoint(
            n_active_rings=k,
            pulse_cov_proto=cov.copy(),
            readout_state={nm: t.detach().clone() for nm, t in self.net.readout.state_dict().items()},
            ring_proj_states=[self.net.ring_projections[i].weight.detach().clone() for i in range(k)],
            ring_states=[copy.deepcopy(r.state_dict()) for r in self.net.rings[:k]],
            gate_states=[copy.deepcopy(g.state_dict()) for g in self.net.ring_gates[:k]],
            saved_at=int(episode_idx),
            fingerprint=self._prefix_digest(k),
        )

    @torch.no_grad()
    def _restore_prefix(self, ck: PrefixRegimeCheckpoint) -> None:
        """Restore all learned writes, rotations, gates, projections and the shared readout."""
        assert isinstance(self.net, MultiOrthoRingNet)
        self.net.readout.load_state_dict(ck.readout_state)
        for i in range(ck.n_active_rings):
            self.net.rings[i].load_state_dict(ck.ring_states[i])
            self.net.ring_gates[i].load_state_dict(ck.gate_states[i])
            self.net.ring_projections[i].weight.copy_(ck.ring_proj_states[i])


    @torch.no_grad()
    def _try_wake_or_sleep_existing_rings(self, episode_idx: int) -> bool:
        """Task-ID-free revisit detector: evaluates existing k-ring checkpoints before growing new rings."""
        if not self.is_dynamic_ortho or len(self._checkpoints) == 0 or len(self.replay) < 24:
            return False
        assert isinstance(self.net, MultiOrthoRingNet)
        cur_cov = self._pulse_covariance()
        recent_items = list(self.replay)[-32:]
        u_b, y_b, h_lens = _collate_variable_u_batch(recent_items, self.device)

        saved = copy.deepcopy(self.net.state_dict())
        cur_k = self.net.n_active_rings

        self.net.eval()
        cur_logits, _ = self.net.forward_with_flops(u_b, hist_lengths=h_lens)
        cur_acc = float((((cur_logits >= 0.0).float()) == y_b).float().mean().item())

        best_k: Optional[int] = None
        best_merit = -1.0
        for k, ck in sorted(self._checkpoints.items()):
            if k == cur_k and self._active_checkpoint_k == k:
                continue
            mask_k = [i < k for i in range(self.net.n_rings)]
            self._restore_prefix(ck)
            cand_logits, _ = self.net.forward_with_flops(u_b, override_mask=mask_k, hist_lengths=h_lens)
            acc_k = float((((cand_logits >= 0.0).float()) == y_b).float().mean().item())
            cov_dist = float(np.linalg.norm(cur_cov - ck.pulse_cov_proto)) if cur_cov is not None else 0.5
            # Prefer fewer active rings (sleeping unneeded rings!) when accuracy >= 0.78 & pulse subspace matches!
            merit = acc_k - 0.35 * cov_dist - 0.02 * float(k)
            # Equal accuracy is sufficient only when reducing active cost.
            required = cur_acc if k < cur_k else cur_acc + 0.04
            if acc_k >= max(0.78, required) and cov_dist <= 0.34 and merit > best_merit:
                best_merit = merit
                best_k = k

        # Always undo candidate scoring, including edits to unused suffixes.
        self.net.load_state_dict(saved)
        if best_k is not None:
            ck_sel = self._checkpoints[best_k]
            self._restore_prefix(ck_sel)
            for i in range(self.net.n_rings):
                if i < best_k:
                    if i > 0:
                        self.net.wake_ring(i)
                else:
                    self.net.sleep_ring(i)
            self._active_checkpoint_k = best_k
            self.optimizer = self._make_optimizer()
            for memory in self.ogd_memories.values():
                memory.clear(reset_layout=True)
            self._protected_ring_ids.clear()
            self._mastered_current_stage = False
            self._episodes_since_structural_change = 0
            self.recent_outcomes.clear()
            self.outcome_history_long.clear()
            self._sleep_wake_events.append(
                {
                    "episode_idx": int(episode_idx),
                    "prev_active_rings": int(cur_k),
                    "new_active_rings": int(best_k),
                    "total_rings": int(self.net.n_rings),
                    "action": ("sleep_to_prefix" if best_k < cur_k else
                               "wake_to_prefix" if best_k > cur_k else "restore_same_capacity"),
                    "snapshot_episode": ck_sel.saved_at,
                    "snapshot_age": episode_idx - ck_sel.saved_at,
                    "snapshot_sha256": ck_sel.fingerprint,
                    "updates_at_restore": self._total_updates,
                    "pre_switch_support_accuracy": cur_acc,
                    "restored_ring_sha256": [self._ring_digest(r) for r in self.net.rings[:best_k]],
                }
            )
            self._pending_restore = self._sleep_wake_events[-1]
            return True

        return False

    def _warmup_new_ring_projection(self, new_idx: int) -> None:
        """Two-stage Stage-1 projection warmup from B_{new_idx}=0 on existing stationary replay.

        Preserves exact 0.0 insertion disruption at growth step while moving B_{new_idx} off zero
        so dL / d theta_{ring_{new_idx}} = B_{new_idx}^T (...) is immediately non-zero on subsequent ticks.
        """
        if not isinstance(self.net, MultiOrthoRingNet) or len(self.replay) < 64:
            return
        proj_params = list(self.net.ring_projections[int(new_idx)].parameters()) + list(
            self.net.ring_gates[int(new_idx)].parameters()
        )
        saved_req = [p.requires_grad for p in self.net.parameters()]
        proj_ids = {id(p) for p in proj_params}
        for p in self.net.parameters():
            p.requires_grad_(id(p) in proj_ids)
        warm_opt = torch.optim.AdamW(proj_params, lr=self.cfg.online_lr * 2.5, weight_decay=self.cfg.weight_decay)
        items = list(self.replay)
        n_items = len(items)
        self.net.train()
        for _ in range(4):
            bsz = min(self.cfg.batch_size, n_items)
            sel = self._warm_rng.choice(n_items, size=bsz, replace=False)
            u_b, y_b, h_lens = _collate_variable_u_batch([items[int(i)] for i in sel], self.device)
            logits, _ = self.net.forward_with_flops(u_b, hist_lengths=h_lens)
            loss = F.binary_cross_entropy_with_logits(logits, y_b)
            warm_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj_params, self.cfg.grad_clip)
            warm_opt.step()
            self._warmup_steps += 1
        for p, req in zip(self.net.parameters(), saved_req):
            p.requires_grad_(req)
        self.net.eval()

    def _check_autonomous_capacity_trigger(self, episode_idx: int) -> None:
        """Causal support-error trigger for dynamic ring growth (Arm 8) or readout slot expansion (Arm 4)."""
        self._episodes_since_structural_change += 1
        if len(self.recent_outcomes) < 36:
            return
        rolling_acc = float(np.mean(self.recent_outcomes))

        # Stage 1: detect mastery on current capacity & stage OGD anchor + subset checkpoint
        if not self._mastered_current_stage and rolling_acc >= 0.80 and self._episodes_since_structural_change >= 48:
            self._commit_ogd_anchor()
            self._save_dynamic_checkpoint(episode_idx)
            self._mastered_current_stage = True
            self._mastery_update_count = self._total_updates
            return

        # Also refresh checkpoint periodically while accuracy remains high on current active ring set
        if self._mastered_current_stage and rolling_acc >= 0.85 and (self._episodes_since_structural_change % 48 == 0):
            self._save_dynamic_checkpoint(episode_idx)

        if self._episodes_since_structural_change < 64 or self._episodes_since_structural_change % 8:
            return

        # Stage 2: check whether unsupervised pulse subspace narrowed back to an earlier mastered regime (sleep extra rings!)
        if self.is_dynamic_ortho and isinstance(self.net, MultiOrthoRingNet) and self.net.n_active_rings > 1:
            cur_cov = self._pulse_covariance()
            if cur_cov is not None:
                for k_prev in sorted(self._checkpoints.keys()):
                    if k_prev < self.net.n_active_rings:
                        dist_prev = float(np.linalg.norm(cur_cov - self._checkpoints[k_prev].pulse_cov_proto))
                        dist_cur = (
                            float(np.linalg.norm(cur_cov - self._checkpoints[self.net.n_active_rings].pulse_cov_proto))
                            if self.net.n_active_rings in self._checkpoints
                            else 0.35
                        )
                        if dist_prev + 0.09 < dist_cur and self._try_wake_or_sleep_existing_rings(episode_idx):
                            return

        # Stage 3: post-mastery regime drop OR genuine post-maturity capacity plateau (< 0.78 after >= 520 episodes)
        recent_96 = list(self.outcome_history_long)[-96:]
        post_mastery_drop = (self._mastered_current_stage and rolling_acc < 0.75
                             and len(recent_96) == 96 and np.mean(recent_96) < .75
                             and self._total_updates > self._mastery_update_count)
        plateau_slope = 0.0
        if len(self.outcome_history_long) >= 192:
            hist_l = list(self.outcome_history_long)
            plateau_slope = float(np.mean(hist_l[-48:]) - np.mean(hist_l[:96]))
        sustained_capacity_plateau = (
            (not self._mastered_current_stage)
            and (self._episodes_since_structural_change >= 520)
            and (rolling_acc < 0.78)
            and (plateau_slope < 0.06)
        )
        if post_mastery_drop or sustained_capacity_plateau:
            if self.is_dynamic_ortho:
                assert isinstance(self.net, MultiOrthoRingNet)
                # First try waking/sleeping existing rings (zero-growth revisit!)
                if self._try_wake_or_sleep_existing_rings(episode_idx):
                    return
                if self.net.n_active_rings < self.cfg.max_rings:
                    # Recycle one dormant slot with a neutral projection only
                    # when no validated snapshot was competitive. This is
                    # capacity reuse, never counted as an old skill revisit.
                    recycle = self.net.n_active_rings < self.net.n_rings
                    if recycle:
                        new_idx = self.net.n_active_rings
                        with torch.no_grad():
                            self.net.ring_projections[new_idx].weight.zero_()
                        self.net.wake_ring(new_idx)
                        self._protected_ring_ids.discard(new_idx)
                        self.ogd_memories.pop(f"ring_{new_idx}", None)
                        self.optimizer = self._make_optimizer()
                    else:
                        new_idx = self.net.grow_ring(
                            seed=self.seed * 97 + self.net.n_rings * 13, init_b_scale=0.0,
                        )
                        self._extend_optimizer_with_new_params()
                    self._mastered_current_stage = False
                    self._active_checkpoint_k = None
                    self._episodes_since_structural_change = 0
                    self.recent_outcomes.clear()
                    self.outcome_history_long.clear()
                    # A loss spike does not establish a task change. Keep old
                    # evidence and spend four explicit projection-only updates.
                    if len(self.replay) >= 96:
                        self._warmup_new_ring_projection(new_idx)
                    self._growth_events.append(
                        {
                            "episode_idx": int(episode_idx),
                            "new_ring_idx": int(new_idx),
                            "operation": "recycle" if recycle else "allocate",
                            "n_rings_after": int(self.net.n_rings),
                            "trigger_rolling_acc": float(rolling_acc),
                            "trigger_kind": "post_mastery_drop" if post_mastery_drop else "stationary_plateau",
                        }
                    )
            elif self.is_readout_only:
                assert isinstance(self.net, MultiOrthoRingNet)
                if len(self.net.extra_readouts) < self.cfg.max_rings - 1:
                    slot_id = self.net.add_readout_upgrade_slot(self.seed * 103 + len(self.net.extra_readouts))
                    self._extend_optimizer_with_new_params()
                    self._mastered_current_stage = False
                    self._episodes_since_structural_change = 0
                    self.recent_outcomes.clear()
                    self.outcome_history_long.clear()
                    self._growth_events.append(
                        {
                            "episode_idx": int(episode_idx),
                            "new_readout_slot": int(slot_id),
                            "trigger_rolling_acc": float(rolling_acc),
                        }
                    )

    def observe_outcome_and_update(
        self,
        ep: P0PhysicalEpisode,
        outcome: ServoOutcome,
        *,
        episode_idx: int,
        allow_structural_triggers: bool = True,
    ) -> float:
        """Consume ONLY physical ContactServo binary ``(success, delivered)`` and run online update."""
        assert ep.delta_seq is not None
        t0 = time.perf_counter()
        # Mechanical nondelivery gives no information about the binary rule.
        informative = bool(outcome.success or outcome.delivered)
        if informative:
            self.recent_outcomes.append(int(outcome.success))
            self.outcome_history_long.append(int(outcome.success))

        # Record unsupervised active pulse vectors (zero label / zero oracle!)
        u_hist = ep.delta_seq[:-1]
        p_norms = np.linalg.norm(u_hist, axis=-1)
        active_u = u_hist[p_norms > self.idle_dz]
        if self.is_dynamic_ortho and len(active_u) > 0:
            self.recent_pulses.append(active_u.astype(np.float32))

        if informative:
            implied_side = outcome.chosen_side if outcome.success else -outcome.chosen_side
            target_01 = 1.0 if implied_side > 0 else 0.0
            if len(self.replay) == self.replay.maxlen:
                self._replay_size_bytes -= self.replay[0][0].nbytes + 4
            self.replay.append((ep.delta_seq.copy(), target_01))
            self._replay_size_bytes += ep.delta_seq.nbytes + 4
            self.feedback_used += 1

        if informative and allow_structural_triggers:
            self._check_autonomous_capacity_trigger(episode_idx)

        due = (episode_idx + 1) % self.cfg.update_every == 0 and len(self.replay) >= 96
        if due and self._pending_restore is not None:
            self._deferred_ticks += 1
        elif due:
            self.net.train()
            items = list(self.replay)
            n_items = len(items)
            # Maturity-scaled update ticks prevent early small-buffer overfitting identically across all 8 arms
            eff_updates = (
                1
                if n_items < 400
                else (max(2, self.cfg.updates_per_tick // 2) if n_items < 960 else self.cfg.updates_per_tick)
            )

            for _ in range(eff_updates):
                bsz = min(self.cfg.batch_size, n_items)
                sel = self._rng.choice(n_items, size=bsz, replace=False)
                u_b, y_b, h_lens = _collate_variable_u_batch([items[int(i)] for i in sel], self.device)

                logits, _ = self.net.forward_with_flops(u_b, hist_lengths=h_lens)  # type: ignore[operator]
                loss = F.binary_cross_entropy_with_logits(logits, y_b)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.net.parameters() if p.requires_grad],
                    self.cfg.grad_clip,
                )
                self._optimizer_step()
            self.net.eval()

        # Verify frozen ring invariant for readout_upgrade_only
        if self.is_readout_only:
            assert isinstance(self.net, MultiOrthoRingNet)
            if self._ring_digest(self.net.rings[0]) != self._frozen_ring0_digest:
                raise RuntimeError("readout_upgrade_only modified its frozen d=6 ring!")
            if self.net.n_rings != 1:
                raise RuntimeError("readout_upgrade_only grew a ring!")

        return (time.perf_counter() - t0) * 1000.0

    def record_step_resources(self, step_flops: int, total_ep_ms: float) -> None:
        b = self.resident_bytes_breakdown()["total_resident_bytes"]
        self.byte_trace.append(int(b))
        self.flop_trace.append(int(step_flops))
        self.ms_trace.append(float(total_ep_ms))

    def resource_summary(self) -> Dict[str, Any]:
        cur = self.resident_bytes_breakdown()
        n_rings = self.net.n_rings if isinstance(self.net, MultiOrthoRingNet) else 0
        n_active = self.net.n_active_rings if isinstance(self.net, MultiOrthoRingNet) else 0
        ortho_err = (
            self.net.max_orthogonality_error_fp64()
            if isinstance(self.net, MultiOrthoRingNet)
            else (
                self.net.transition_orthogonality_error_fp64()
                if isinstance(self.net, MatchedFreeRNNNet)
                else 0.0
            )
        )
        return {
            "total_params": int(sum(p.numel() for p in self.net.parameters())),
            "trainable_params": int(sum(p.numel() for p in self.net.parameters() if p.requires_grad)),
            "n_rings_final": int(n_rings),
            "n_active_rings_final": int(n_active),
            "stream_mean_resident_bytes": float(np.mean(self.byte_trace)) if self.byte_trace else float(cur["total_resident_bytes"]),
            "peak_resident_bytes": int(max(self.byte_trace)) if self.byte_trace else int(cur["total_resident_bytes"]),
            "final_bytes_breakdown": cur,
            "mean_step_flops": float(np.mean(self.flop_trace)) if self.flop_trace else 0.0,
            "mean_ms_per_episode": float(np.mean(self.ms_trace)) if self.ms_trace else 0.0,
            "feedback_episodes_used": int(self.feedback_used),
            "ogd_total_rank": int(sum(m.rank for m in self.ogd_memories.values())),
            "orthogonality_error_fp64": float(ortho_err),
            "optimizer_updates": self._total_updates,
            "projection_warmup_steps": self._warmup_steps,
            "skipped_update_ticks_at_restore": self._deferred_ticks,
            "growth_events": list(self._growth_events),
            "sleep_wake_events": list(self._sleep_wake_events),
        }


# ---------------------------------------------------------------------------
# Source frozen d=6 ring trainer (for readout_upgrade_only Arm 4) & Structural Proofs
# ---------------------------------------------------------------------------


def train_initial_frozen_source_ring(
    cfg: P0ProtocolConfig,
    seed: int,
    idle_dz: float,
    source_latch_episodes: Sequence[P0PhysicalEpisode],
) -> Tuple[GrowableOrthogonalRing, float]:
    """Train initial nominal d=6 source ring on 1-write source latch episodes (phi_0, phi_1)."""
    torch.manual_seed(int(seed) + 503)
    rng_loc = np.random.default_rng(int(seed) + 509)
    helper = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1).to(cfg.train_device)
    opt = torch.optim.AdamW(helper.parameters(), lr=cfg.online_lr, weight_decay=cfg.weight_decay)

    items_all = [
        (ep.delta_seq, 1.0 if ep.target_side > 0 else 0.0)
        for ep in source_latch_episodes
        if ep.delta_seq is not None
    ]
    u_all, y_all, h_all = _collate_variable_u_batch(items_all, cfg.train_device)
    n_tot = len(items_all)

    helper.train()
    for _ in range(cfg.source_latch_steps):
        sel = rng_loc.choice(n_tot, size=min(64, n_tot), replace=False)
        idx_t = torch.from_numpy(sel).long()
        h_sub = h_all[idx_t] if h_all is not None else None
        logits, _ = helper.forward_with_flops(u_all[idx_t], hist_lengths=h_sub)
        loss = F.binary_cross_entropy_with_logits(logits, y_all[idx_t])
        opt.zero_grad()
        loss.backward()
        opt.step()

    helper.eval()
    with torch.no_grad():
        logits_ev, _ = helper.forward_with_flops(u_all, hist_lengths=h_all)
        src_acc = float((((logits_ev >= 0.0).float()) == y_all).float().mean().item())
    frozen_ring = copy.deepcopy(helper.rings[0]).eval().requires_grad_(False)
    return frozen_ring, src_acc


def verify_structural_ring_invariants(cfg: P0ProtocolConfig, idle_dz: float, seed: int) -> Dict[str, Any]:
    """Verify fp64 SO(d) orthogonality, fast-vs-step equivalence, zero idle drift across L=16..96,
    non-commutativity of cross-plane cyclic Givens, and 0.0 disruption on grow_ring().
    """
    torch.manual_seed(int(seed) + 911)
    net = MultiOrthoRingNet(cfg, idle_dz, initial_rings=1)
    net.eval()
    ring0 = net.rings[0]

    # 1. Exact SO(d) orthogonality in float64
    ortho_fp64 = float(ring0.orthogonality_error())

    # 2. Cross-plane non-commutativity: ||Q_a Q_b - Q_b Q_a||_inf > 0.1
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 19)
    ua = torch.randn(1, cfg.innov_dim, generator=gen) * 2.5
    ub = torch.randn(1, cfg.innov_dim, generator=gen) * 2.5
    qa = ring0.compute_rotation_matrix(ua, ua, dtype=torch.float64)[0]
    qb = ring0.compute_rotation_matrix(ub, ub, dtype=torch.float64)[0]
    commutator_norm = float((qa @ qb - qb @ qa).abs().max().item())

    # 3. Fast vectorized rollout vs step-by-step GrowableOrthogonalRing.step equivalence
    u_test = torch.randn(4, 18, cfg.innov_dim, generator=gen) * 1.4
    with torch.no_grad():
        h_fast, _ = fast_growable_ring_rollout(ring0, u_test, idle_dz)
        h_ref = ring0.init_state(4)
        surp = torch.linalg.norm(u_test, dim=-1, keepdim=True)
        for t in range(18):
            hn, _ = ring0.step(h_ref, u_test[:, t], u_test[:, t])
            h_ref = torch.where(surp[:, t] > idle_dz, hn, h_ref)
        fast_step_max_diff = float((h_fast - h_ref).abs().max().item())

    # 4. Exact 0.0 idle-frame phase drift across L=16 -> L=96 quiet frames inside deadzone
    u_pulse = torch.randn(2, 6, cfg.innov_dim, generator=gen) * 2.2
    u_quiet16 = torch.randn(2, 16, cfg.innov_dim, generator=gen) * (0.08 * idle_dz)
    u_quiet96 = torch.randn(2, 96, cfg.innov_dim, generator=gen) * (0.08 * idle_dz)
    with torch.no_grad():
        h_l16, _ = fast_growable_ring_rollout(ring0, torch.cat([u_pulse, u_quiet16], dim=1), idle_dz)
        h_l96, _ = fast_growable_ring_rollout(ring0, torch.cat([u_pulse, u_quiet96], dim=1), idle_dz)
        idle_drift_16_vs_96 = float((h_l16 - h_l96).abs().max().item())

    # 5. Exact 0.0 action/logit disruption upon grow_ring(init_b_scale=0.0)
    u_full = torch.randn(4, 20, cfg.innov_dim, generator=gen) * 1.8
    with torch.no_grad():
        before_logits, _ = net.forward_with_flops(u_full)
        net.grow_ring(seed=int(seed) + 77, init_b_scale=0.0)
        after_logits, _ = net.forward_with_flops(u_full)
        grow_disruption = float((before_logits - after_logits).abs().max().item())

    # 6. Exact permutation invariance of CommutativeAccumulatorNet vs non-commutativity of MultiOrthoRingNet
    comm_net = CommutativeAccumulatorNet(cfg, idle_dz).eval()
    perm = torch.randperm(19, generator=gen)
    u_perm = torch.cat([u_full[:, :-1][:, perm], u_full[:, -1:]], dim=1)
    with torch.no_grad():
        c_orig, _ = comm_net.forward_with_flops(u_full)
        c_perm, _ = comm_net.forward_with_flops(u_perm)
        comm_perm_diff = float((c_orig - c_perm).abs().max().item())
        r_orig, _ = net.forward_with_flops(u_full)
        r_perm, _ = net.forward_with_flops(u_perm)
        ring_perm_diff = float((r_orig - r_perm).abs().max().item())

    passed = (
        ortho_fp64 < 1.0e-13
        and commutator_norm > 0.10
        and fast_step_max_diff < 1.0e-5
        and idle_drift_16_vs_96 == 0.0
        and grow_disruption == 0.0
        and comm_perm_diff < 1.0e-5
        and ring_perm_diff > 1.0e-2
    )
    return {
        "ortho_err_fp64": ortho_fp64,
        "commutator_linf_norm": commutator_norm,
        "fast_vs_step_max_diff": fast_step_max_diff,
        "idle_drift_L16_vs_L96": idle_drift_16_vs_96,
        "grow_ring_zero_disruption_diff": grow_disruption,
        "commutative_perm_max_diff": comm_perm_diff,
        "ortho_ring_perm_max_diff": ring_perm_diff,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# End-to-End Single-Seed P0 Runner Across Suites T1, T2, and T3
# ---------------------------------------------------------------------------


def _precompute_branch_outcomes(
    env: PushCubeV4Env,
    geometry: PushGeometry,
    episodes: Sequence[P0PhysicalEpisode],
) -> List[Dict[int, ServoOutcome]]:
    """Execute both discrete ContactServo options (-1, +1) in real MuJoCo 3.3.7 for shared stream episodes."""
    table: List[Dict[int, ServoOutcome]] = []
    for ep in episodes:
        table.append(
            {
                -1: execute_contact_servo(env, geometry, ep, -1),
                1: execute_contact_servo(env, geometry, ep, 1),
            }
        )
    return table


def public_rule_diagnostic(observations: np.ndarray) -> int:
    """Known-rule upper bound using the full public history and its final address.

    This diagnostic knows the field layout and penultimate-write rule. It is
    excluded from the learned comparison and never supplies a training target.
    """
    keys = observations[:-1, 24:26]
    query = observations[-1, 24:26]
    scale = np.linalg.norm(keys, axis=1) * np.linalg.norm(query)
    writes = observations[:-1, 23][(keys @ query) > .9999 * scale]
    return (1 if writes[-2] > 0 else -1) if len(writes) >= 2 else 0


def _eval_arm_on_episodes_live_mujoco(
    env: PushCubeV4Env,
    geometry: PushGeometry,
    arm: P0OnlineArmRunner,
    episodes: Sequence[P0PhysicalEpisode],
    *,
    verify_against_branch_table: Optional[Sequence[Dict[int, ServoOutcome]]] = None,
) -> Dict[str, Any]:
    """Run live per-arm closed-loop MuJoCo ContactServo evaluation (with bilateral pair scoring if paired)."""
    successes: List[int] = []
    decision_accs: List[int] = []
    delivered_flags: List[int] = []
    by_pair: Dict[int, List[bool]] = {}
    flops_list: List[int] = []
    ms_list: List[float] = []

    for idx, ep in enumerate(episodes):
        t0 = time.perf_counter()
        chosen_side, _, step_flops = arm.predict_episode(ep, online=False)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        outcome = execute_contact_servo(env, geometry, ep, chosen_side)
        if verify_against_branch_table is not None and idx < len(verify_against_branch_table):
            ref = verify_against_branch_table[idx][chosen_side]
            if ref.actions_sha256 != outcome.actions_sha256 or ref.success != outcome.success:
                raise RuntimeError("ContactServo branch determinism invariant failed!")
        tot_ms = infer_ms + outcome.servo_ms
        successes.append(1 if outcome.success else 0)
        decision_accs.append(1 if chosen_side == ep.target_side else 0)
        delivered_flags.append(1 if outcome.delivered else 0)
        flops_list.append(step_flops)
        ms_list.append(tot_ms)
        if ep.pair_id >= 0:
            by_pair.setdefault(ep.pair_id, []).append(bool(outcome.success))

    out: Dict[str, Any] = {
        "n_episodes": len(episodes),
        "marginal_mujoco_success": float(np.mean(successes)) if successes else 0.0,
        "decision_accuracy": float(np.mean(decision_accs)) if decision_accs else 0.0,
        "physical_delivery_rate": float(np.mean(delivered_flags)) if delivered_flags else 0.0,
        "known_rule_decision_accuracy": float(np.mean([
            public_rule_diagnostic(e.prefix_obs) == e.target_side for e in episodes
        ])),
        "mean_step_flops": float(np.mean(flops_list)) if flops_list else 0.0,
        "mean_eval_ms_per_episode": float(np.mean(ms_list)) if ms_list else 0.0,
    }
    out["outcome_bits"] = {
        "success": "".join(map(str, successes)),
        "delivery": "".join(map(str, delivered_flags)),
        "correct_decision": "".join(map(str, decision_accs)),
        "pair_ids": [int(ep.pair_id) for ep in episodes],
    }
    if isinstance(arm.net, MultiOrthoRingNet) and arm.net.n_rings > 1:
        # A post-training intervention: all live episodes retain their own
        # real observations. Only score the branch decision, without refit.
        original = arm.net.active_mask.copy()
        try:
            arm.net.active_mask = [i == 0 for i in range(arm.net.n_rings)]
            correct = [int(arm.predict_episode(ep, online=False)[0] == ep.target_side) for ep in episodes]
        finally:
            arm.net.active_mask = original
        out["base_ring_only"] = {
            "decision_accuracy": float(np.mean(correct)),
            "fraction_changed": float(np.mean(np.asarray(correct) != decision_accs)),
            "correct_decision_bits": "".join(map(str, correct)),
        }
    if by_pair:
        pair_ok = [1 if (len(v) == 2 and v[0] and v[1]) else 0 for v in by_pair.values()]
        out["n_pairs"] = len(by_pair)
        out["bilateral_pair_mujoco_success"] = float(np.mean(pair_ok))
    return out


def run_single_seed_p0(
    seed: int,
    cfg: Optional[P0ProtocolConfig] = None,
    *,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Execute complete Route A Stage P0 evaluation (Shared JEPA + Anti-Shortcut + T1 + T2 + T3) for one seed."""
    torch.set_num_threads(1)
    c = cfg or P0ProtocolConfig()
    seed = int(seed)
    t_seed_start = time.perf_counter()

    env_cfg = PushCubeV4Config(
        obs_protocol="full_state",
        mode="memory_v4",
        shift_name="nominal",
        substeps=c.substeps,
        max_steps=c.max_push_steps,
        goal_radius=c.goal_radius,
    )
    env = PushCubeV4Env(env_cfg)
    rng = np.random.default_rng(seed * 1009 + 31)
    phi_0, phi_1, phi_2, phi_3 = seed_key_angles(seed)
    all_keys = (phi_0, phi_1, phi_2, phi_3)

    # 1. Calibrate ContactServo PushGeometry from nominal demonstrations
    source_demos = generate_source_demonstrations(env, rng, cfg=c, n_demos=32)
    geometry = PushGeometry.calibrate(source_demos)

    # 2. Train ONE Shared Frozen 27-D JEPA Backbone (E + J + 3D OfficialSADLLoss + innovation whitening)
    unlabeled_src = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="jepa_pretrain",
            split="train",
            phase_name="ambient_full_circle",
            active_key_angles=(0.0,),
            all_forbidden_key_angles=(0.0,),
            delay=14,
            event_window=16,
            rule_mode="ambient_unlabeled",
        )
        for _ in range(c.source_jepa_episodes)
    ]
    probe_src = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="jepa_probe",
            split="eval",
            phase_name="ambient_full_circle_probe",
            active_key_angles=(0.0,),
            all_forbidden_key_angles=(0.0,),
            delay=14,
            event_window=16,
            rule_mode="ambient_unlabeled",
        )
        for _ in range(28)
    ]
    backbone = SharedFrozenJEPABackbone(c, seed=seed).to(c.train_device)
    jepa_health = backbone.fit_unlabeled_source(unlabeled_src, probe_src)
    backbone_sha_before = backbone.fingerprint()
    idle_dz = float(backbone.idle_dz.item())

    # Verify structural SO(d) & zero-drift invariants
    structural_invariants = verify_structural_ring_invariants(c, idle_dz, seed)
    if not structural_invariants["passed"]:
        raise RuntimeError(f"Structural ring invariant failed on seed {seed}: {structural_invariants}")

    # Train initial frozen d=6 source 1-write latch ring (used ONLY by Arm 4 readout_upgrade_only)
    source_latch_eps = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="source_latch",
            split="train",
            phase_name="source_1write_latch",
            active_key_angles=(phi_0, phi_1),
            all_forbidden_key_angles=all_keys,
            delay=int(rng.integers(14, 20)),
            rule_mode="single_latch",
        )
        for _ in range(c.source_latch_episodes)
    ]
    backbone.encode_episodes_inplace(source_latch_eps)
    frozen_source_ring, frozen_src_latch_acc = train_initial_frozen_source_ring(c, seed, idle_dz, source_latch_eps)

    # Verify oracle ContactServo closed-loop solvability on PushCubeV4Env
    oracle_servo_checks = [execute_contact_servo(env, geometry, ep, ep.target_side) for ep in source_latch_eps[:24]]
    oracle_servo_success = float(np.mean([1 if o.success else 0 for o in oracle_servo_checks]))

    # =========================================================================
    # SUITE T1: paired_order_overwrite (同集合、不同顺序、重复覆盖)
    # =========================================================================
    t1_keys = (phi_0, phi_1)
    t1_train = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="T1",
            split="train",
            phase_name="t1_online_train",
            active_key_angles=t1_keys,
            all_forbidden_key_angles=all_keys,
            delay=int(rng.integers(14, 21)),
            event_window=16,
            rule_mode="penultimate",
            zerosum_only=False,
        )
        for _ in range(c.t1_online_episodes)
    ]
    t1_eval = generate_paired_counterexamples(
        env,
        rng,
        cfg=c,
        suite="T1",
        phase_name="t1_paired_eval",
        active_key_angles=t1_keys,
        all_forbidden_key_angles=all_keys,
        delay=16,
        n_pairs=c.t1_eval_pairs,
    )
    t1_antishortcut = audit_p0_antishortcut_suite(t1_train, t1_eval, max_shortcut_acc=c.max_shortcut_acc)
    backbone.encode_episodes_inplace(t1_train)
    backbone.encode_episodes_inplace(t1_eval)
    t1_train_branches = _precompute_branch_outcomes(env, geometry, t1_train)
    t1_verify_branches = _precompute_branch_outcomes(env, geometry, t1_eval[:6])

    t1_results: Dict[str, Any] = {}
    for arm_name in P0_ARM_NAMES:
        if progress is not None:
            progress(f"P0 {seed} T1 {arm_name} at {time.perf_counter()-t_seed_start:.1f}s")
        arm = P0OnlineArmRunner(arm_name, c, seed=seed + 1000, idle_dz=idle_dz, frozen_source_ring=frozen_source_ring)
        online_succ: List[int] = []
        for ep_idx, ep in enumerate(t1_train):
            t0 = time.perf_counter()
            side, _, s_flops = arm.predict_episode(ep)
            pred_ms = (time.perf_counter() - t0) * 1000.0
            outcome = t1_train_branches[ep_idx][side]
            upd_ms = arm.observe_outcome_and_update(ep, outcome, episode_idx=ep_idx, allow_structural_triggers=True)
            arm.record_step_resources(s_flops, pred_ms + outcome.servo_ms + upd_ms)
            online_succ.append(1 if outcome.success else 0)
        ev_res = _eval_arm_on_episodes_live_mujoco(
            env, geometry, arm, t1_eval, verify_against_branch_table=t1_verify_branches
        )
        t1_results[arm_name] = {
            **ev_res,
            "online_success_bits": "".join(map(str, online_succ)),
            "online_stream_mean_success": float(np.mean(online_succ)),
            "online_tail_100_success": float(np.mean(online_succ[-100:])),
            "resources": arm.resource_summary(),
        }

    # Verify T1 paired counterexample failure of commutative_accumulator (~0% bilateral, <= 0.55 marginal;
    # note raw neutral_body=False nonlinear JEPA latents have ~0.02 body-pulse cross-curvature at logit~0)
    commutative_failed = (
        t1_results["commutative_accumulator"]["bilateral_pair_mujoco_success"] > 0.10
        or t1_results["commutative_accumulator"]["marginal_mujoco_success"] > c.max_shortcut_acc
    )
    # Keep failed seeds in the development panel. Such a run fails the
    # anti-shortcut gate even if its other endpoints are favorable.
    t1_antishortcut["accumulator_gate_passed"] = not commutative_failed
    t1_antishortcut["passed"] = t1_antishortcut["passed"] and not commutative_failed

    # =========================================================================
    # SUITE T2: unseen_addr_multikey_delay (未见地址、多键组合、随机延迟 L=16..96)
    # =========================================================================
    t2_src_keys = (phi_0, phi_1)
    t2_unseen_keys = (phi_2, phi_3)
    t2_src_train = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="T2",
            split="train",
            phase_name="t2_source_phi01",
            active_key_angles=t2_src_keys,
            all_forbidden_key_angles=all_keys,
            delay=int(rng.integers(16, 25)),
            event_window=16,
            rule_mode="penultimate",
        )
        for _ in range(c.t2_source_episodes)
    ]
    t2_tgt_train = [
        generate_physical_episode(
            env,
            rng,
            cfg=c,
            suite="T2",
            split="train",
            phase_name="t2_target_unseen_phi23",
            active_key_angles=t2_unseen_keys,
            all_forbidden_key_angles=all_keys,
            delay=int(rng.integers(16, 25)),
            event_window=16,
            rule_mode="penultimate",
        )
        for _ in range(c.t2_target_episodes)
    ]
    t2_eval_by_delay: Dict[int, List[P0PhysicalEpisode]] = {}
    t2_antishortcut_by_delay: Dict[str, Any] = {}
    for d_idx, L in enumerate(T2_DELAYS):
        eps_L = generate_paired_counterexamples(
            env,
            rng,
            cfg=c,
            suite="T2",
            phase_name=f"t2_eval_L{L}",
            active_key_angles=t2_unseen_keys,
            all_forbidden_key_angles=all_keys,
            delay=L,
            n_pairs=c.t2_eval_pairs_per_delay,
            pair_id_offset=d_idx * 1000,
        )
        t2_eval_by_delay[L] = eps_L
        t2_antishortcut_by_delay[f"L{L}"] = audit_p0_antishortcut_suite(
            t2_tgt_train, eps_L, max_shortcut_acc=c.max_shortcut_acc
        )
        backbone.encode_episodes_inplace(eps_L)

    backbone.encode_episodes_inplace(t2_src_train)
    backbone.encode_episodes_inplace(t2_tgt_train)
    t2_src_branches = _precompute_branch_outcomes(env, geometry, t2_src_train)
    t2_tgt_branches = _precompute_branch_outcomes(env, geometry, t2_tgt_train)

    t2_results: Dict[str, Any] = {}
    for arm_name in P0_ARM_NAMES:
        if progress is not None:
            progress(f"P0 {seed} T2 {arm_name} at {time.perf_counter()-t_seed_start:.1f}s")
        arm = P0OnlineArmRunner(arm_name, c, seed=seed + 2000, idle_dz=idle_dz, frozen_source_ring=frozen_source_ring)
        ep_counter = 0
        for i_s, ep in enumerate(t2_src_train):
            t0 = time.perf_counter()
            side, _, s_flops = arm.predict_episode(ep)
            pred_ms = (time.perf_counter() - t0) * 1000.0
            outcome = t2_src_branches[i_s][side]
            upd_ms = arm.observe_outcome_and_update(
                ep, outcome, episode_idx=ep_counter, allow_structural_triggers=True
            )
            arm.record_step_resources(s_flops, pred_ms + outcome.servo_ms + upd_ms)
            ep_counter += 1

        tgt_online_succ: List[int] = []
        for i_t, ep in enumerate(t2_tgt_train):
            t0 = time.perf_counter()
            side, _, s_flops = arm.predict_episode(ep)
            pred_ms = (time.perf_counter() - t0) * 1000.0
            outcome = t2_tgt_branches[i_t][side]
            upd_ms = arm.observe_outcome_and_update(
                ep, outcome, episode_idx=ep_counter, allow_structural_triggers=True
            )
            arm.record_step_resources(s_flops, pred_ms + outcome.servo_ms + upd_ms)
            tgt_online_succ.append(1 if outcome.success else 0)
            ep_counter += 1

        per_delay: Dict[str, Any] = {}
        for L in T2_DELAYS:
            per_delay[f"L{L}"] = _eval_arm_on_episodes_live_mujoco(env, geometry, arm, t2_eval_by_delay[L])
        s16 = per_delay["L16"]["marginal_mujoco_success"]
        s96 = per_delay["L96"]["marginal_mujoco_success"]
        mean_all_L = float(np.mean([per_delay[f"L{L}"]["marginal_mujoco_success"] for L in T2_DELAYS]))
        mean_bilat_all_L = float(np.mean([per_delay[f"L{L}"]["bilateral_pair_mujoco_success"] for L in T2_DELAYS]))
        t2_results[arm_name] = {
            "per_delay": per_delay,
            "target_success_bits": "".join(map(str, tgt_online_succ)),
            "mean_delay_mujoco_success": mean_all_L,
            "mean_delay_bilateral_success": mean_bilat_all_L,
            "delay_drop_L16_minus_L96": float(s16 - s96),
            "target_online_mean_success": float(np.mean(tgt_online_succ)),
            "resources": arm.resource_summary(),
        }

    # =========================================================================
    # SUITE T3: progressive_capacity_revisit (S1 -> S2 -> S3 -> S4 -> S1_rev -> S2_rev)
    # =========================================================================
    t3_phase_keys: Dict[str, Tuple[float, ...]] = {
        "S1": (phi_0,),
        "S2": (phi_0, phi_1),
        "S3": (phi_0, phi_1, phi_2),
        "S4": (phi_0, phi_1, phi_2, phi_3),
        "S1_revisit": (phi_0,),
        "S2_revisit": (phi_0, phi_1),
    }
    t3_stream_by_phase: Dict[str, List[P0PhysicalEpisode]] = {}
    t3_eval_by_phase: Dict[str, List[P0PhysicalEpisode]] = {}
    t3_branches_by_phase: Dict[str, List[Dict[int, ServoOutcome]]] = {}

    for ph in T3_PHASES:
        k_ph = t3_phase_keys[ph]
        ev_w = max(14, 4 * len(k_ph) + 6)
        ph_stream = [
            generate_physical_episode(
                env,
                rng,
                cfg=c,
                suite="T3",
                split="train",
                phase_name=ph,
                active_key_angles=k_ph,
                all_forbidden_key_angles=all_keys,
                delay=int(rng.integers(14, 21)),
                event_window=ev_w,
                rule_mode="penultimate",
            )
            for _ in range(c.t3_episodes_per_phase)
        ]
        ph_eval = generate_paired_counterexamples(
            env,
            rng,
            cfg=c,
            suite="T3",
            phase_name=f"{ph}_eval",
            active_key_angles=k_ph,
            all_forbidden_key_angles=all_keys,
            delay=16,
            n_pairs=c.t3_eval_episodes_per_phase // 2,
            pair_id_offset=T3_PHASES.index(ph) * 1000,
        )
        backbone.encode_episodes_inplace(ph_stream)
        backbone.encode_episodes_inplace(ph_eval)
        t3_stream_by_phase[ph] = ph_stream
        t3_eval_by_phase[ph] = ph_eval
        t3_branches_by_phase[ph] = _precompute_branch_outcomes(env, geometry, ph_stream)

    # Audit T3 anti-shortcut & cross-phase revisit deduplication (exact_overlap == 0 everywhere!)
    t3_all_train = [e for ph in T3_PHASES for e in t3_stream_by_phase[ph]]
    t3_all_eval = [e for ph in T3_PHASES for e in t3_eval_by_phase[ph]]
    t3_antishortcut = audit_p0_antishortcut_suite(
        t3_stream_by_phase["S4"], t3_eval_by_phase["S4"], max_shortcut_acc=c.max_shortcut_acc
    )
    s1_hashes = {episode_content_hash(e) for e in t3_stream_by_phase["S1"] + t3_eval_by_phase["S1"]}
    s1_rev_overlap = sum(
        1 for e in t3_stream_by_phase["S1_revisit"] + t3_eval_by_phase["S1_revisit"] if episode_content_hash(e) in s1_hashes
    )
    s2_hashes = {episode_content_hash(e) for e in t3_stream_by_phase["S2"] + t3_eval_by_phase["S2"]}
    s2_rev_overlap = sum(
        1 for e in t3_stream_by_phase["S2_revisit"] + t3_eval_by_phase["S2_revisit"] if episode_content_hash(e) in s2_hashes
    )
    t3_train_keys = {episode_content_hash(x) for x in t3_all_train}
    t3_train_eval_overlap = sum(episode_content_hash(e) in t3_train_keys for e in t3_all_eval)
    assert s1_rev_overlap == 0 and s2_rev_overlap == 0 and t3_train_eval_overlap == 0

    t3_results: Dict[str, Any] = {}
    for arm_name in P0_ARM_NAMES:
        if progress is not None:
            progress(f"P0 {seed} T3 {arm_name} at {time.perf_counter()-t_seed_start:.1f}s")
        arm = P0OnlineArmRunner(arm_name, c, seed=seed + 3000, idle_dz=idle_dz, frozen_source_ring=frozen_source_ring)
        global_ep = 0
        phase_metrics: Dict[str, Any] = {}

        for ph in T3_PHASES:
            # No feedback on evaluation episodes. In particular, any router
            # changes inside the subsequent 32 online trials are not zero-shot.
            entry = (_eval_arm_on_episodes_live_mujoco(env, geometry, arm, t3_eval_by_phase[ph])
                     if ph.endswith("_revisit") else None)
            ph_online_succ: List[int] = []
            ph_active_rings: List[int] = []
            ph_bytes: List[int] = []
            ph_flops: List[int] = []
            for i_p, ep in enumerate(t3_stream_by_phase[ph]):
                # On revisit phases, evaluate pre-feedback adaptation & wake/sleep across the task-ID-free stream
                t0 = time.perf_counter()
                side, _, s_flops = arm.predict_episode(ep)
                pred_ms = (time.perf_counter() - t0) * 1000.0
                outcome = t3_branches_by_phase[ph][i_p][side]
                upd_ms = arm.observe_outcome_and_update(
                    ep, outcome, episode_idx=global_ep, allow_structural_triggers=True
                )
                arm.record_step_resources(s_flops, pred_ms + outcome.servo_ms + upd_ms)
                ph_online_succ.append(1 if outcome.success else 0)
                ph_bytes.append(arm.byte_trace[-1])
                ph_flops.append(s_flops)
                if isinstance(arm.net, MultiOrthoRingNet):
                    ph_active_rings.append(arm.net.n_active_rings)
                else:
                    ph_active_rings.append(0)
                global_ep += 1

            ev_ph = _eval_arm_on_episodes_live_mujoco(env, geometry, arm, t3_eval_by_phase[ph])
            phase_metrics[ph] = {
                **ev_ph,
                "entry_no_feedback": entry,
                "online_success_bits": "".join(map(str, ph_online_succ)),
                "online_prequential_success": float(np.mean(ph_online_succ)),
                "online_first_32_success": float(np.mean(ph_online_succ[:32])),
                "online_last_120_success": float(np.mean(ph_online_succ[-120:])),
                "phase_mean_resident_bytes": float(np.mean(ph_bytes)),
                "phase_mean_step_flops": float(np.mean(ph_flops)),
                "phase_mean_active_rings": float(np.mean(ph_active_rings)),
            }

        # Raw UNTRUNCATED forgetting: old_task_drop = end_of_initial_phase_eval - revisit_eval (signed, never clamped!)
        s1_drop_eval = float(
            phase_metrics["S1"]["marginal_mujoco_success"] - phase_metrics["S1_revisit"]["marginal_mujoco_success"]
        )
        s2_drop_eval = float(
            phase_metrics["S2"]["marginal_mujoco_success"] - phase_metrics["S2_revisit"]["marginal_mujoco_success"]
        )
        # This early online drop includes learning and is distinct from entry_no_feedback.
        s1_drop_early = float(
            phase_metrics["S1"]["online_last_120_success"] - phase_metrics["S1_revisit"]["online_first_32_success"]
        )
        s2_drop_early = float(
            phase_metrics["S2"]["online_last_120_success"] - phase_metrics["S2_revisit"]["online_first_32_success"]
        )
        mean_old_task_drop = 0.5 * (s1_drop_eval + s2_drop_eval)
        mean_early_revisit_drop = 0.5 * (s1_drop_early + s2_drop_early)

        t3_results[arm_name] = {
            "phases": phase_metrics,
            "pre_feedback_old_task_drop": float(np.mean([
                phase_metrics[p]["marginal_mujoco_success"]
                - phase_metrics[p + "_revisit"]["entry_no_feedback"]["marginal_mujoco_success"]
                for p in ("S1", "S2")
            ])),
            "s3_s4_high_capacity_mean_success": 0.5
            * (phase_metrics["S3"]["marginal_mujoco_success"] + phase_metrics["S4"]["marginal_mujoco_success"]),
            "revisit_mean_success": 0.5
            * (
                phase_metrics["S1_revisit"]["marginal_mujoco_success"]
                + phase_metrics["S2_revisit"]["marginal_mujoco_success"]
            ),
            "revisit_early32_mean_success": 0.5
            * (
                phase_metrics["S1_revisit"]["online_first_32_success"]
                + phase_metrics["S2_revisit"]["online_first_32_success"]
            ),
            "s1_old_task_drop_raw": s1_drop_eval,
            "s2_old_task_drop_raw": s2_drop_eval,
            "old_task_drop_raw": mean_old_task_drop,
            "early_revisit_old_task_drop_raw": mean_early_revisit_drop,
            "all_6phases_eval_mean_success": float(
                np.mean([phase_metrics[ph]["marginal_mujoco_success"] for ph in T3_PHASES])
            ),
            "all_6phases_online_mean_success": float(
                np.mean([phase_metrics[ph]["online_prequential_success"] for ph in T3_PHASES])
            ),
            "resources": arm.resource_summary(),
        }

    # Verify frozen JEPA backbone bit-exact immutability after all 8 arms ran across T1, T2, T3!
    if backbone.fingerprint() != backbone_sha_before:
        raise RuntimeError("Shared frozen JEPA backbone weights/buffers mutated during arm execution!")

    all_gates_passed = (
        bool(structural_invariants["passed"])
        and bool(t1_antishortcut["passed"])
        and all(bool(v["passed"]) for v in t2_antishortcut_by_delay.values())
        and bool(t3_antishortcut["passed"])
        and oracle_servo_success >= 0.90
    )

    return {
        "seed": seed,
        "elapsed_seconds": float(time.perf_counter() - t_seed_start),
        "key_angles_rad": [float(a) for a in all_keys],
        "geometry": {
            "stand_off": float(geometry.stand_off),
            "lateral": float(geometry.lateral),
            "delivery_radius": float(geometry.delivery_radius),
            "nominal_decay": float(geometry.nominal.decay),
            "nominal_gain": float(geometry.nominal.gain),
        },
        "oracle_contact_servo_success": oracle_servo_success,
        "frozen_source_1write_latch_acc": float(frozen_src_latch_acc),
        "jepa_backbone_health": jepa_health,
        "backbone_immutable_verified": True,
        "structural_invariants": structural_invariants,
        "antishortcut_gates": {
            "T1": t1_antishortcut,
            "T2_by_delay": t2_antishortcut_by_delay,
            "T3_S4": t3_antishortcut,
            "T3_s1_revisit_overlap": int(s1_rev_overlap),
            "T3_s2_revisit_overlap": int(s2_rev_overlap),
            "T3_train_eval_overlap": int(t3_train_eval_overlap),
            "all_passed": bool(all_gates_passed),
        },
        "suites": {
            "T1_paired_order_overwrite": t1_results,
            "T2_unseen_addr_multikey_delay": t2_results,
            "T3_progressive_capacity_revisit": t3_results,
        },
    }


# ---------------------------------------------------------------------------
# Exact Paired Sign-Flip (2^N), Holm-Bonferroni, & 20,000-Draw Paired Bootstrap
# ---------------------------------------------------------------------------


def exact_paired_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip p-value enumerating all ``2^N`` sign configurations (exact at N=16)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return 1.0
    obs = abs(float(d.mean()))
    if obs <= 1.0e-15:
        return 1.0
    if n <= 20:
        # Exact enumeration over all 2^N configurations (2^16 = 65,536 -> < 1 ms vectorized!)
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0  # [2^N, N]
        perm_means = np.abs((signs @ d) / float(n))
        return float(np.mean(perm_means >= obs - 1.0e-12))
    rng = np.random.default_rng(20261228)
    signs = rng.choice([-1.0, 1.0], size=(100000, n))
    perm_means = np.abs((signs @ d) / float(n))
    return float((np.sum(perm_means >= obs - 1.0e-12) + 1) / 100001.0)


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_draws: int = 20000,
    alpha: float = 0.05,
    seed: int = 20261228,
) -> Tuple[float, float]:
    """20,000-draw percentile bootstrap 95% CI over seed-level paired observations."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n <= 1:
        v = float(arr[0]) if n == 1 else 0.0
        return v, v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_draws), n))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, 0.5 * alpha))
    hi = float(np.quantile(means, 1.0 - 0.5 * alpha))
    return lo, hi


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        adj = min(1.0, p_raw * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def aggregate_p0_results(
    seed_records: Sequence[Dict[str, Any]],
    cfg: P0ProtocolConfig,
    *,
    split_name: str,
) -> Dict[str, Any]:
    """Aggregate per-seed metrics, exact 2^N sign-flip tests, Holm-Bonferroni, and 20,000-draw CIs."""
    seeds = [int(r["seed"]) for r in seed_records]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected distinct seed records")

    def _summarize_vec(vals: Sequence[float], boot_offset: int = 0) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        ci_lo, ci_hi = paired_bootstrap_ci(arr, n_draws=20000, seed=20261228 + boot_offset)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "ci95_low": ci_lo if len(seeds) > 1 else None,
            "ci95_high": ci_hi if len(seeds) > 1 else None,
            "per_seed": [float(x) for x in arr.tolist()],
        }

    arms_summary: Dict[str, Any] = {}
    arms = tuple(name for name in P0_ARM_NAMES if name in seed_records[0]["suites"]["T1_paired_order_overwrite"])
    if not set(P0_ARM_NAMES[:-1]).issubset(arms) or any(
        set(suite) != set(arms) for r in seed_records for suite in r["suites"].values()
    ):
        raise ValueError("Inconsistent P0 comparison arms")
    for a_idx, arm in enumerate(arms):
        t1_s = [r["suites"]["T1_paired_order_overwrite"][arm] for r in seed_records]
        t2_s = [r["suites"]["T2_unseen_addr_multikey_delay"][arm] for r in seed_records]
        t3_s = [r["suites"]["T3_progressive_capacity_revisit"][arm] for r in seed_records]

        arms_summary[arm] = {
            "T1": {
                "marginal_mujoco_success": _summarize_vec([x["marginal_mujoco_success"] for x in t1_s], a_idx * 100 + 1),
                "bilateral_pair_mujoco_success": _summarize_vec(
                    [x["bilateral_pair_mujoco_success"] for x in t1_s], a_idx * 100 + 2
                ),
                "decision_accuracy": _summarize_vec([x["decision_accuracy"] for x in t1_s], a_idx * 100 + 3),
                "stream_mean_resident_bytes": _summarize_vec(
                    [x["resources"]["stream_mean_resident_bytes"] for x in t1_s], a_idx * 100 + 4
                ),
                "peak_resident_bytes": _summarize_vec(
                    [float(x["resources"]["peak_resident_bytes"]) for x in t1_s], a_idx * 100 + 5
                ),
                "mean_step_flops": _summarize_vec([x["resources"]["mean_step_flops"] for x in t1_s], a_idx * 100 + 6),
                "mean_ms_per_episode": _summarize_vec(
                    [x["resources"]["mean_ms_per_episode"] for x in t1_s], a_idx * 100 + 7
                ),
            },
            "T2": {
                "mean_delay_mujoco_success": _summarize_vec(
                    [x["mean_delay_mujoco_success"] for x in t2_s], a_idx * 100 + 10
                ),
                "mean_delay_bilateral_success": _summarize_vec(
                    [x["mean_delay_bilateral_success"] for x in t2_s], a_idx * 100 + 11
                ),
                "delay_drop_L16_minus_L96": _summarize_vec(
                    [x["delay_drop_L16_minus_L96"] for x in t2_s], a_idx * 100 + 12
                ),
                "by_delay_marginal_success": {
                    f"L{L}": _summarize_vec(
                        [x["per_delay"][f"L{L}"]["marginal_mujoco_success"] for x in t2_s], a_idx * 100 + 13 + i_l
                    )
                    for i_l, L in enumerate(T2_DELAYS)
                },
                "by_delay_bilateral_success": {
                    f"L{L}": _summarize_vec(
                        [x["per_delay"][f"L{L}"]["bilateral_pair_mujoco_success"] for x in t2_s], a_idx * 100 + 20 + i_l
                    )
                    for i_l, L in enumerate(T2_DELAYS)
                },
                "stream_mean_resident_bytes": _summarize_vec(
                    [x["resources"]["stream_mean_resident_bytes"] for x in t2_s], a_idx * 100 + 25
                ),
                "mean_step_flops": _summarize_vec([x["resources"]["mean_step_flops"] for x in t2_s], a_idx * 100 + 26),
                "mean_ms_per_episode": _summarize_vec(
                    [x["resources"]["mean_ms_per_episode"] for x in t2_s], a_idx * 100 + 27
                ),
            },
            "T3": {
                "all_6phases_eval_mean_success": _summarize_vec(
                    [x["all_6phases_eval_mean_success"] for x in t3_s], a_idx * 100 + 30
                ),
                "all_6phases_online_mean_success": _summarize_vec(
                    [x["all_6phases_online_mean_success"] for x in t3_s], a_idx * 100 + 31
                ),
                "s3_s4_high_capacity_mean_success": _summarize_vec(
                    [x["s3_s4_high_capacity_mean_success"] for x in t3_s], a_idx * 100 + 32
                ),
                "revisit_mean_success": _summarize_vec([x["revisit_mean_success"] for x in t3_s], a_idx * 100 + 33),
                "revisit_early32_mean_success": _summarize_vec(
                    [x["revisit_early32_mean_success"] for x in t3_s], a_idx * 100 + 34
                ),
                "old_task_drop_raw": _summarize_vec([x["old_task_drop_raw"] for x in t3_s], a_idx * 100 + 35),
                "early_revisit_old_task_drop_raw": _summarize_vec(
                    [x["early_revisit_old_task_drop_raw"] for x in t3_s], a_idx * 100 + 36
                ),
                "by_phase_eval_success": {
                    ph: _summarize_vec(
                        [x["phases"][ph]["marginal_mujoco_success"] for x in t3_s], a_idx * 100 + 40 + i_p
                    )
                    for i_p, ph in enumerate(T3_PHASES)
                },
                "by_phase_online_success": {
                    ph: _summarize_vec(
                        [x["phases"][ph]["online_prequential_success"] for x in t3_s], a_idx * 100 + 50 + i_p
                    )
                    for i_p, ph in enumerate(T3_PHASES)
                },
                "stream_mean_resident_bytes": _summarize_vec(
                    [x["resources"]["stream_mean_resident_bytes"] for x in t3_s], a_idx * 100 + 60
                ),
                "peak_resident_bytes": _summarize_vec(
                    [float(x["resources"]["peak_resident_bytes"]) for x in t3_s], a_idx * 100 + 61
                ),
                "mean_step_flops": _summarize_vec([x["resources"]["mean_step_flops"] for x in t3_s], a_idx * 100 + 62),
                "mean_ms_per_episode": _summarize_vec(
                    [x["resources"]["mean_ms_per_episode"] for x in t3_s], a_idx * 100 + 63
                ),
                "n_rings_final": _summarize_vec(
                    [float(x["resources"]["n_rings_final"]) for x in t3_s], a_idx * 100 + 64
                ),
                "n_active_rings_final": _summarize_vec(
                    [float(x["resources"]["n_active_rings_final"]) for x in t3_s], a_idx * 100 + 65
                ),
                "orthogonality_error_fp64": _summarize_vec(
                    [x["resources"]["orthogonality_error_fp64"] for x in t3_s], a_idx * 100 + 66
                ),
            },
        }

    # Pre-registered paired comparison family: dynamic_noncomm_ortho_ring vs all 7 baselines across primary endpoints
    ref_arm = "dynamic_noncomm_ortho_ring"
    comparators = [a for a in arms if a != ref_arm]
    endpoint_specs = [
        ("T1_bilateral_pair_success", lambda r, a: r["suites"]["T1_paired_order_overwrite"][a]["bilateral_pair_mujoco_success"], "higher_better"),
        ("T2_L96_marginal_success", lambda r, a: r["suites"]["T2_unseen_addr_multikey_delay"][a]["per_delay"]["L96"]["marginal_mujoco_success"], "higher_better"),
        ("T2_mean_delay_success", lambda r, a: r["suites"]["T2_unseen_addr_multikey_delay"][a]["mean_delay_mujoco_success"], "higher_better"),
        ("T3_all6_eval_mean_success", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["all_6phases_eval_mean_success"], "higher_better"),
        ("T3_S4_high_cap_success", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["phases"]["S4"]["marginal_mujoco_success"], "higher_better"),
        ("T3_revisit_mean_success", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["revisit_mean_success"], "higher_better"),
        ("T3_old_task_drop_raw", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["old_task_drop_raw"], "lower_better"),
        ("T3_stream_mean_resident_bytes", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["resources"]["stream_mean_resident_bytes"], "lower_better"),
        ("T3_mean_step_flops", lambda r, a: r["suites"]["T3_progressive_capacity_revisit"][a]["resources"]["mean_step_flops"], "lower_better"),
    ]

    comparisons: List[Dict[str, Any]] = []
    raw_pvals: List[float] = []
    for c_idx, (ep_name, getter, direction) in enumerate(endpoint_specs):
        ref_vals = np.array([float(getter(r, ref_arm)) for r in seed_records], dtype=np.float64)
        for b_idx, base_arm in enumerate(comparators):
            base_vals = np.array([float(getter(r, base_arm)) for r in seed_records], dtype=np.float64)
            # diff > 0 means ref_arm minus base_arm
            diffs = ref_vals - base_vals
            p_raw = exact_paired_sign_flip_pvalue(diffs)
            ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_draws=20000, seed=20269000 + c_idx * 31 + b_idx)
            favorable = float(diffs.mean()) > 0.0 if direction == "higher_better" else float(diffs.mean()) < 0.0
            raw_pvals.append(p_raw)
            comparisons.append(
                {
                    "endpoint": ep_name,
                    "direction": direction,
                    "reference_arm": ref_arm,
                    "baseline_arm": base_arm,
                    "ref_mean": float(ref_vals.mean()),
                    "baseline_mean": float(base_vals.mean()),
                    "mean_diff_ref_minus_base": float(diffs.mean()),
                    "ci95_diff_low": ci_lo,
                    "ci95_diff_high": ci_hi,
                    "p_sign_flip_exact": p_raw,
                    "favorable_to_reference": bool(favorable),
                    "per_seed_diff": [float(x) for x in diffs.tolist()],
                }
            )

    if len(seeds) == 1:
        comparisons.clear()
        raw_pvals.clear()
    adj_pvals = holm_bonferroni(raw_pvals)
    for row, p_holm in zip(comparisons, adj_pvals):
        row["p_holm_bonferroni"] = float(p_holm)
        row["significant_holm_0_05"] = bool(p_holm < 0.05)

    # Global anti-shortcut gate summary across all seeds
    t1_max_probes = [r["antishortcut_gates"]["T1"]["max_probe_acc"] for r in seed_records]
    t2_max_probes = [
        max(v["max_probe_acc"] for v in r["antishortcut_gates"]["T2_by_delay"].values()) for r in seed_records
    ]
    t3_max_probes = [r["antishortcut_gates"]["T3_S4"]["max_probe_acc"] for r in seed_records]
    seeds_passing_all_gates = sum(1 for r in seed_records if r["antishortcut_gates"]["all_passed"])

    return {
        "study": "MQR-JEPA v4 Route A Stage P0 Memory & Capacity Stress-Test",
        "split": split_name,
        "n_seeds": len(seeds),
        "descriptive_only": len(seeds) == 1,
        "seeds": seeds,
        "protocol_config": asdict(cfg),
        "gate_audit_summary": {
            "seeds_passing_all_gates": int(seeds_passing_all_gates),
            "total_seeds": len(seeds),
            "pass_rate": float(seeds_passing_all_gates / max(1, len(seeds))),
            "max_probe_threshold": float(cfg.max_shortcut_acc),
            "t1_worst_seed_probe_acc": float(max(t1_max_probes)) if t1_max_probes else 0.0,
            "t2_worst_seed_probe_acc": float(max(t2_max_probes)) if t2_max_probes else 0.0,
            "t3_worst_seed_probe_acc": float(max(t3_max_probes)) if t3_max_probes else 0.0,
            "mean_oracle_contact_servo_success": float(
                np.mean([r["oracle_contact_servo_success"] for r in seed_records])
            ),
            "all_backbones_immutable": all(bool(r["backbone_immutable_verified"]) for r in seed_records),
            "all_structural_invariants_passed": all(
                bool(r["structural_invariants"]["passed"]) for r in seed_records
            ),
        },
        "arms_summary": arms_summary,
        "paired_hypothesis_tests": comparisons,
        "per_seed_records": list(seed_records),
    }


__all__ = [
    "CONFIRM_SEEDS",
    "DEV_SEEDS",
    "P0OnlineArmRunner",
    "P0PhysicalEpisode",
    "P0ProtocolConfig",
    "P0_ARM_NAMES",
    "ServoOutcome",
    "SharedFrozenJEPABackbone",
    "T2_DELAYS",
    "T3_PHASES",
    "aggregate_p0_results",
    "audit_p0_antishortcut_suite",
    "exact_paired_sign_flip_pvalue",
    "execute_contact_servo",
    "holm_bonferroni",
    "paired_bootstrap_ci",
    "run_single_seed_p0",
    "verify_structural_ring_invariants",
]

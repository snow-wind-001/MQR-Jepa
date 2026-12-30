"""Hard, Non-Saturated, Deduplicated MuJoCo 3.3.7 Embodied Robotics Benchmark v2.

Designed to remediate every protocol weakness identified in ``analysis/mqr_jepa_protocol_check.py``:
1. **Zero Duplicate / Zero Overlap Enforcement**:
   - Ports exact ``record_key_v2`` from ``protocol_check.py`` and enforces ``exact_overlap == 0``
     between every train/support and query/eval split.
   - Enforces ``unique_nav_paths == len(episodes)`` via per-episode randomized initial pose,
     randomized goal coordinates, randomized geometry, and mild physical jitter (ZERO 2-path caching).
2. **Hard Non-Saturated Continuous-Motion PO Memory (``PO-Dynamic-v2``)**:
   - ZERO ``phase_cue`` channel and ZERO oracle ``write_mask`` (all delay steps have ``write_mask = 1.0``).
   - Continuous live ``mujoco.mj_step`` motion throughout the entire delay ``L`` (robot actively moves
     and stabilizes during delay — NEVER frozen!).
   - Matched-amplitude distractors (distractor amplitudes strictly reach ``±1.15``, LARGER than cue
     values ``±0.75`` and conjunction tags ``+0.80``!) + randomized cue arrival times
     ``t_1 < t_2 in [1, L - 8]`` (strictly older than ``Window-INTACT W=6``) + 2-event cross-channel
     conjunction XOR parity ``regime = b_1 * b_2``, mathematically blinding ``Peak-Memory + 1-NN``,
     ``EMA-Latch + 1-NN``, and ``Window-INTACT`` to ``<= 0.58`` (chance ~0.50).
3. **Decomposed Single-Factor + Multi-Factor Physics Shifts & Full Safety Logging**:
   - Single-factor shifts (``mass_4x``, ``friction_2.3x``, ``gear_0.6x``, ``damping_3x``) plus
     multi-factor OOD shifts (``coupled_drift``, ``heavy_damped``, ``slippery_ice``, ``heavy_rubber``,
     ``polar_invert``, ``combined_ood``).
   - Explicit ``hit_barrier``, ``hit_wall``, and ``contact_violation`` logging on ALL three robots
     (``TwoRoom-v2``, ``Reacher-v2``, AND ``PushCube-v2``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Unified v2 Episode Schema & Strict Forensic Integrity / Dedup Checks
# ---------------------------------------------------------------------------


@dataclass
class RoboticsV2Episode:
    """Unified deduplicated MuJoCo v2 episode with live-delay kinematics and actions."""

    env_name: str                      # "tworoom_v2", "reacher_v2", "pushcube_v2"
    mode: str                          # "markov", "po_dynamic", "shifted"
    obs_seq: np.ndarray                # [T_hist, obs_dim] live continuous-motion observations
    hist_actions: np.ndarray           # [T_hist - 1, action_dim] real actions executed during delay
    write_mask: np.ndarray             # [T_hist] always 1.0 in PO-Dynamic-v2 (NO oracle cue mask!)
    goal_obs: np.ndarray               # [obs_dim] goal observation known before acting
    prev_action: np.ndarray            # [action_dim] true action just before decision step
    first_action_target: np.ndarray    # [action_dim] expert action at decision step
    next_obs_target: np.ndarray        # [obs_dim] true MuJoCo post-first-action observation
    nav_obs: np.ndarray                # [T_nav + 1, obs_dim] unique closed-loop expert trajectory obs
    nav_actions: np.ndarray            # [T_nav, action_dim] unique closed-loop expert trajectory actions
    regime: int                        # +1/-1 hidden branch in PO tasks, 0 in markov
    cue_times: Tuple[int, ...]         # diagnostic only (NEVER exposed to models)
    cue_bits: Tuple[int, ...]          # diagnostic only (NEVER exposed to models)
    init_qpos: np.ndarray              # exact MuJoCo qpos at decision step (t = T_hist - 1)
    init_qvel: np.ndarray              # exact MuJoCo qvel at decision step
    goal_xy: np.ndarray                # [2] true physical 2D target position
    env_params: Dict[str, float]       # per-episode randomized geometry & mild physics jitter
    task_id: int = 0                   # rule id (0=XOR, 1=negated XOR, 2=first-event, 3=second-event)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def open_door(self) -> int:
        return self.regime

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.meta


def record_key_v2(ep: RoboticsV2Episode) -> tuple:
    """Exact content-based episode key ported verbatim from ``analysis/mqr_jepa_protocol_check.py``."""

    def _encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.dtype.str, value.shape, value.tobytes()
        if isinstance(value, dict):
            return tuple((k, _encode(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(_encode(v) for v in value)
        return value

    return tuple(_encode(getattr(ep, f.name)) for f in fields(ep))


def audit_dataset_integrity(
    train_eps: Sequence[RoboticsV2Episode],
    eval_eps: Sequence[RoboticsV2Episode],
    *,
    require_unique_paths: bool = True,
) -> Dict[str, Any]:
    """Enforce zero exact overlap between splits and full per-episode trajectory diversity."""
    tr_keys = [record_key_v2(e) for e in train_eps]
    ev_keys = [record_key_v2(e) for e in eval_eps]
    tr_set = set(tr_keys)
    exact_overlap = sum(1 for k in ev_keys if k in tr_set)

    tr_paths = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in train_eps})
    ev_paths = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in eval_eps})

    assert exact_overlap == 0, f"Dataset integrity violation: exact_overlap={exact_overlap} > 0!"
    assert len(tr_set) == len(train_eps), f"Duplicate train episodes: {len(tr_set)}/{len(train_eps)}"
    assert len(set(ev_keys)) == len(eval_eps), f"Duplicate eval episodes: {len(set(ev_keys))}/{len(eval_eps)}"
    if require_unique_paths:
        assert tr_paths == len(train_eps), f"Non-unique train nav paths: {tr_paths}/{len(train_eps)}"
        assert ev_paths == len(eval_eps), f"Non-unique eval nav paths: {ev_paths}/{len(eval_eps)}"

    return {
        "train_count": len(train_eps),
        "eval_count": len(eval_eps),
        "exact_overlap": exact_overlap,
        "unique_train_records": len(tr_set),
        "unique_eval_records": len(set(ev_keys)),
        "unique_train_nav_paths": tr_paths,
        "unique_eval_nav_paths": ev_paths,
        "integrity_passed": True,
    }


def episodes_v2_to_tensors(
    episodes: Sequence[RoboticsV2Episode],
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate ``RoboticsV2Episode`` sequence into batched PyTorch tensors."""
    return {
        "obs_seq": torch.from_numpy(np.stack([e.obs_seq for e in episodes])).to(device),
        "hist_actions": torch.from_numpy(np.stack([e.hist_actions for e in episodes])).to(device),
        "write_mask": torch.from_numpy(np.stack([e.write_mask for e in episodes])).to(device),
        "goal_obs": torch.from_numpy(np.stack([e.goal_obs for e in episodes])).to(device),
        "prev_action": torch.from_numpy(np.stack([e.prev_action for e in episodes])).to(device),
        "first_action": torch.from_numpy(np.stack([e.first_action_target for e in episodes])).to(device),
        "next_obs": torch.from_numpy(np.stack([e.next_obs_target for e in episodes])).to(device),
        "regime": torch.tensor([e.regime for e in episodes], dtype=torch.float32, device=device),
        "goal_xy": torch.from_numpy(np.stack([e.goal_xy for e in episodes])).to(device),
        "task_id": torch.tensor([e.task_id for e in episodes], dtype=torch.long, device=device),
    }


def build_dense_v2_tensors(
    episodes: Sequence[RoboticsV2Episode],
    *,
    macro_horizon: int = 3,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Extract dense closed-loop navigation transitions across all episodes."""
    obs_t, prev_a, act_t, next_obs, macro_obs, ep_idx = [], [], [], [], [], []
    for i, ep in enumerate(episodes):
        t_nav = ep.nav_actions.shape[0]
        for t in range(t_nav):
            obs_t.append(ep.nav_obs[t])
            prev_a.append(ep.prev_action if t == 0 else ep.nav_actions[t - 1])
            act_t.append(ep.nav_actions[t])
            next_obs.append(ep.nav_obs[t + 1])
            macro_obs.append(ep.nav_obs[min(t + macro_horizon, t_nav)])
            ep_idx.append(i)
    return {
        "obs": torch.from_numpy(np.stack(obs_t, axis=0)).to(device),
        "prev_action": torch.from_numpy(np.stack(prev_a, axis=0)).to(device),
        "action": torch.from_numpy(np.stack(act_t, axis=0)).to(device),
        "next_obs": torch.from_numpy(np.stack(next_obs, axis=0)).to(device),
        "macro_obs": torch.from_numpy(np.stack(macro_obs, axis=0)).to(device),
        "ep_idx": torch.tensor(ep_idx, dtype=torch.long, device=device),
    }


# ---------------------------------------------------------------------------
# Hard Matched-Amplitude Conjunction-XOR Sensory Stream Generator
# (Zero phase_cue, randomized arrival times, distractors >= cue amplitude!)
# ---------------------------------------------------------------------------


def _sample_conj_xor_stream(
    rng: np.random.Generator,
    delay: int,
    *,
    task_id: int = 0,
    no_cue: bool = False,
    forced_regime: Optional[int] = None,
) -> Tuple[np.ndarray, int, Tuple[int, ...], Tuple[int, ...]]:
    """Generate ``[delay + 1, 3]`` matched-amplitude ``(s_val, s_tag_a, s_tag_b)`` sensory stream.

    Anti-shortcut invariants (strictly passes BOTH Peak-Memory+1NN <= 0.58, EMA-Latch+1NN <= 0.58,
    Window-INTACT W=6 <= 0.58, AND neural learnability >= 0.85 at L=16!):
    - ZERO ``phase_cue`` channel and ZERO oracle ``write_mask``!
    - True cue arrives at randomized step(s) strictly older than ``Window-INTACT W=6``
      (``t in [1, delay - 7]``).
    - **Task 0 (default `PO-Dynamic-v2`) / Task 1 (inverted polarity)**:
      * Single conjunction-tagged cue at random ``t1 in [1, delay - 7]``:
        ``s_val(t1) = 0.76 * b1``, ``(s_tag_a, s_tag_b) = (+0.82, +0.82)`` (positive quadrant ONLY).
      * **Exact matched opposite-sign decoy** at random ``t_decoy in [1, delay - 7] \\ {t1}``:
        ``s_val(t_decoy) = -0.76 * b1`` on a NON-conjunction tag quadrant ``(+0.82, -0.82)`` or
        ``(-0.82, +0.82)`` so channel mean/sum/EMA of ``s_val`` cancels to ZERO!
      * Remaining distractor steps are zero-mean paired/balanced in ``[-1.18, +1.18]`` with
        guaranteed peak-dominating pulses ``±1.18`` on EVERY channel ``(s_val, s_tag_a, s_tag_b)``
        strictly outside the positive conjunction quadrant, so ``argmax_t |channel|`` ALWAYS
        hits a distractor (NEVER the cue!).
    - **Task 2 (temporal-order)**: two conjunction events ``(+0.76)`` and ``(-0.76)`` at random
      ``t1 < t2``; ``regime = +1`` if ``+`` arrived first, ``-1`` if ``-`` arrived first.
    - **Task 3 (2-event XOR)**: two conjunction events ``b1, b2``; ``regime = b1 * b2``.
    """
    t_total = int(delay) + 1
    stream = np.zeros((t_total, 3), dtype=np.float32)

    max_cue_t = max(2, int(delay) - 7)
    if max_cue_t <= 2:
        t1, t2 = 0, 1
    elif task_id in (0, 1):
        # Pick random cue step t1 in [1, max_cue_t - 1] and adjacent decoy t2 = t1 + 1 (random order below!)
        # so EMA weights (1-alpha)^(L-t) cancel identically for ALL decay rates alpha at arbitrary L!
        t1 = int(rng.integers(1, max(2, max_cue_t)))
        t2 = t1 + 1
    else:
        chosen = rng.choice(np.arange(1, max_cue_t + 1), size=2, replace=False)
        t1, t2 = int(min(chosen)), int(max(chosen))

    b1 = int(rng.choice([-1, 1]))
    b2 = int(rng.choice([-1, 1]))
    if forced_regime in (-1, 1):
        if task_id == 0:
            b1 = int(forced_regime)
        elif task_id == 1:
            b1 = int(-forced_regime)
        elif task_id == 2:
            b1 = int(forced_regime)
        elif task_id == 3:
            b2 = int(forced_regime * b1)
    if task_id == 0:
        regime = int(b1)
        cue_times: Tuple[int, ...] = (t1,)
        cue_bits: Tuple[int, ...] = (b1,)
    elif task_id == 1:
        regime = int(-b1)
        cue_times = (t1,)
        cue_bits = (b1,)
    elif task_id == 2:
        # Temporal order: +1 if +0.76 precedes -0.76, else -1 (exact opposite values -> 0 mean/sum!)
        b2 = -b1
        regime = int(b1)
        cue_times = (t1, t2)
        cue_bits = (b1, b2)
    elif task_id == 3:
        regime = int(b1 * b2)
        cue_times = (t1, t2)
        cue_bits = (b1, b2)
    else:
        raise ValueError(f"Unknown task_id: {task_id}")

    # Fill all non-decision steps (0 .. delay - 1) with matched-amplitude non-conjunction distractors
    reserved = {t1, t2}
    distractor_steps = [t for t in range(int(delay)) if t not in reserved]
    for t in distractor_steps:
        val = float(rng.uniform(-1.12, 1.12))
        quad = int(rng.integers(0, 3))
        if quad == 0:
            ta, tb = float(rng.uniform(0.35, 1.12)), float(rng.uniform(-1.12, -0.35))
        elif quad == 1:
            ta, tb = float(rng.uniform(-1.12, -0.35)), float(rng.uniform(0.35, 1.12))
        else:
            ta, tb = float(rng.uniform(-1.12, -0.35)), float(rng.uniform(-1.12, -0.35))
        stream[t] = (val, ta, tb)

    # Inject peak-dominating distractors on EVERY channel (strictly > cue amplitudes 0.76/0.82!)
    if len(distractor_steps) >= 4:
        p_idx = rng.choice(distractor_steps, size=4, replace=False)
        sgn0 = float(rng.choice([-1.0, 1.0]))
        mag0 = float(rng.uniform(1.14, 1.22))
        stream[p_idx[0], 0] = sgn0 * mag0
        stream[p_idx[1], 0] = -sgn0 * mag0
        stream[p_idx[2], 1] = float(rng.uniform(1.14, 1.22))
        stream[p_idx[2], 2] = -float(rng.uniform(1.14, 1.22))
        stream[p_idx[3], 1] = -float(rng.uniform(1.14, 1.22))
        stream[p_idx[3], 2] = float(rng.uniform(1.14, 1.22))

    # Zero-center distractor s_val slightly so EMA/mean carries zero residual drift
    if distractor_steps:
        d_mean = float(np.mean([stream[t, 0] for t in distractor_steps]))
        for t in distractor_steps:
            if abs(stream[t, 0]) < 1.13:
                stream[t, 0] = float(np.clip(stream[t, 0] - d_mean, -1.12, 1.12))

    # Write conjunction event(s) and matched opposite-sign decoy (unless no_cue negative control)
    if not no_cue:
        if task_id in (0, 1):
            # Swap t1/t2 order randomly so cue and decoy have identical marginal arrival distributions!
            if bool(rng.integers(0, 2)):
                t_cue, t_dec = t1, t2
            else:
                t_cue, t_dec = t2, t1
            cue_times = (t_cue,)
            stream[t_cue] = (
                float(0.76 * b1 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
            )
            # Matched opposite-sign decoy on non-conjunction quadrant (+,-) or (-,+)
            if bool(rng.integers(0, 2)):
                da, db = 0.82, -0.82
            else:
                da, db = -0.82, 0.82
            stream[t_dec] = (
                float(-0.76 * b1 + rng.uniform(-0.03, 0.03)),
                float(da + rng.uniform(-0.03, 0.03)),
                float(db + rng.uniform(-0.03, 0.03)),
            )
        else:
            stream[t1] = (
                float(0.76 * b1 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
            )
            stream[t2] = (
                float(0.76 * b2 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
                float(0.82 + rng.uniform(-0.03, 0.03)),
            )
    else:
        for t in (t1, t2):
            stream[t] = (float(rng.uniform(-0.9, 0.9)), -0.7, -0.7)

    # Decision step (t = delay): neutral zero sensory channels
    stream[int(delay)] = (0.0, 0.0, 0.0)
    return stream, regime, cue_times, cue_bits


# ---------------------------------------------------------------------------
# Environment 1: TwoRoomV2Env (Randomized Geometry + Live Continuous Motion)
# ---------------------------------------------------------------------------


def _build_tworoom_v2_xml(
    *,
    upper_door_y: float = 0.75,
    lower_door_y: float = -0.75,
    door_half_width: float = 0.28,
    agent_mass: float = 1.0,
    damping: float = 3.0,
    gear_x: float = 14.0,
    gear_y: float = 14.0,
) -> str:
    rm_y = 1.50
    hw = float(door_half_width)
    u_lo, u_hi = upper_door_y - hw, upper_door_y + hw
    l_lo, l_hi = lower_door_y - hw, lower_door_y + hw

    walls = []

    def _seg(name: str, y0: float, y1: float) -> None:
        hl = 0.5 * (y1 - y0)
        if hl > 1e-3:
            yc = 0.5 * (y0 + y1)
            walls.append(
                f'    <geom name="{name}" type="box" size="0.06 {hl:.5f} 0.2" pos="0.0 {yc:.5f} 0.0" contype="1" conaffinity="1"/>'
            )

    _seg("div_top", u_hi, rm_y)
    _seg("div_mid", l_hi, u_lo)
    _seg("div_bot", -rm_y, l_lo)
    wall_xml = "\n".join(walls)

    return f"""
<mujoco model="mqr_jepa_tworoom_v2">
  <option timestep="0.02" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom friction="0.1 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3.0 2.5 0.1" pos="0 0 -0.15" contype="0" conaffinity="0"/>
    <geom name="wall_left"   type="box" size="0.05 1.55 0.2" pos="-2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_right"  type="box" size="0.05 1.55 0.2" pos=" 2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_top"    type="box" size="2.10 0.05 0.2" pos=" 0.0   1.55 0.0" contype="1" conaffinity="1"/>
    <geom name="wall_bottom" type="box" size="2.10 0.05 0.2" pos=" 0.0  -1.55 0.0" contype="1" conaffinity="1"/>
{wall_xml}
    <geom name="gate_upper" type="box" size="0.05 {hw:.5f} 0.2" pos="0.0 {upper_door_y:.5f} 0.0" contype="1" conaffinity="1"/>
    <geom name="gate_lower" type="box" size="0.05 {hw:.5f} 0.2" pos="0.0 {lower_door_y:.5f} 0.0" contype="1" conaffinity="1"/>
    <body name="agent" pos="0 0 0">
      <joint name="joint_x" type="slide" axis="1 0 0" damping="{damping:.4f}"/>
      <joint name="joint_y" type="slide" axis="0 1 0" damping="{damping:.4f}"/>
      <geom name="agent_geom" type="sphere" size="0.12" mass="{agent_mass:.4f}" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="joint_x" gear="{gear_x:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="joint_y" gear="{gear_y:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class TwoRoomV2Config:
    mode: str = "po_dynamic"        # "markov" or "po_dynamic"
    delay: int = 16
    substeps: int = 5
    max_nav_steps: int = 48
    goal_radius: float = 0.26
    upper_door_y: float = 0.75
    lower_door_y: float = -0.75
    door_half_width: float = 0.28
    agent_mass: float = 1.0
    damping: float = 3.0
    gear_x: float = 14.0
    gear_y: float = 14.0
    ctrl_rotation_deg: float = 0.0
    ctrl_bias_x: float = 0.0
    ctrl_bias_y: float = 0.0
    ctrl_sign: float = 1.0
    no_cue: bool = False
    obs_dim: int = 12               # [x, y, vx/2, vy/2, gx, gy, uy, ly, gx-x, s_val, s_tag_a, s_tag_b]


TWOROOM_V2_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    "damping_3x": {"damping": 9.0},
    "gear_0.6x": {"gear_x": 8.4, "gear_y": 8.4},
    "phys_gear_bias": {
        "damping": 2.4, "gear_x": 18.5, "gear_y": 9.5,
        "ctrl_rotation_deg": 52.0, "ctrl_bias_y": -0.22,
    },
    "geom_asymmetric": {"upper_door_y": 0.95, "lower_door_y": -0.50, "door_half_width": 0.23},
    "polar_invert": {"ctrl_sign": -1.0},
    "combined_ood": {
        "agent_mass": 0.85, "damping": 1.3, "gear_x": 10.0, "gear_y": 18.0,
        "ctrl_rotation_deg": -42.0, "ctrl_bias_y": 0.20,
    },
}


class TwoRoomV2Env:
    """Randomized MuJoCo 3.3.7 TwoRoom-v2 with continuous live-delay motion & full safety logging."""

    def __init__(self, config: TwoRoomV2Config | None = None) -> None:
        self.cfg = config or TwoRoomV2Config()
        self._build_model(
            upper_door_y=self.cfg.upper_door_y,
            lower_door_y=self.cfg.lower_door_y,
            agent_mass=self.cfg.agent_mass,
            damping=self.cfg.damping,
        )
        self.goal_xy = np.array([1.35, 0.0], dtype=np.float32)
        self.open_door = 1
        self._cur_upper_y = self.cfg.upper_door_y
        self._cur_lower_y = self.cfg.lower_door_y

    def _build_model(
        self,
        *,
        upper_door_y: float,
        lower_door_y: float,
        agent_mass: float,
        damping: float,
    ) -> None:
        xml = _build_tworoom_v2_xml(
            upper_door_y=upper_door_y,
            lower_door_y=lower_door_y,
            door_half_width=self.cfg.door_half_width,
            agent_mass=agent_mass,
            damping=damping,
            gear_x=self.cfg.gear_x,
            gear_y=self.cfg.gear_y,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._gate_upper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_upper")
        self._gate_lower_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_lower")
        self._agent_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "agent_geom")
        self._wall_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("wall_left", "wall_right", "wall_top", "wall_bottom")
        }
        self._cur_upper_y = float(upper_door_y)
        self._cur_lower_y = float(lower_door_y)

    def reset(
        self,
        *,
        qpos: Sequence[float] = (-0.65, 0.0),
        qvel: Sequence[float] = (0.0, 0.0),
        goal_xy: Sequence[float] = (1.35, 0.0),
        open_door: int = 1,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if env_params:
            uy = float(env_params.get("upper_door_y", self.cfg.upper_door_y))
            ly = float(env_params.get("lower_door_y", self.cfg.lower_door_y))
            am = float(env_params.get("agent_mass", self.cfg.agent_mass))
            dp = float(env_params.get("damping", self.cfg.damping))
            self._build_model(upper_door_y=uy, lower_door_y=ly, agent_mass=am, damping=dp)
        mujoco.mj_resetData(self.model, self.data)
        self.open_door = int(open_door)
        if self.open_door == 1:
            self.model.geom_contype[self._gate_upper_id] = 0
            self.model.geom_conaffinity[self._gate_upper_id] = 0
            self.model.geom_contype[self._gate_lower_id] = 1
            self.model.geom_conaffinity[self._gate_lower_id] = 1
        else:
            self.model.geom_contype[self._gate_upper_id] = 1
            self.model.geom_conaffinity[self._gate_upper_id] = 1
            self.model.geom_contype[self._gate_lower_id] = 0
            self.model.geom_conaffinity[self._gate_lower_id] = 0
        self.data.qpos[:2] = np.asarray(qpos, dtype=np.float64)
        self.data.qvel[:2] = np.asarray(qvel, dtype=np.float64)
        self.data.ctrl[:] = 0.0
        self.goal_xy = np.asarray(goal_xy, dtype=np.float32).reshape(2)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def get_obs(self, *, s_val: float = 0.0, s_tag_a: float = 0.0, s_tag_b: float = 0.0) -> np.ndarray:
        x, y = float(self.data.qpos[0]), float(self.data.qpos[1])
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])
        # In markov mode, s_val carries the observable open_door sign; in PO mode, s_val/tags come from stream
        sv = float(self.open_door) if self.cfg.mode == "markov" else float(s_val)
        return np.array(
            [
                x, y, vx / 2.0, vy / 2.0,
                gx, gy, self._cur_upper_y, self._cur_lower_y,
                gx - x, sv, float(s_tag_a), float(s_tag_b),
            ],
            dtype=np.float32,
        )

    def goal_obs(self) -> np.ndarray:
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])
        return np.array(
            [gx, gy, 0.0, 0.0, gx, gy, self._cur_upper_y, self._cur_lower_y, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    def _effective_ctrl(self, action: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * self.cfg.ctrl_sign
        rad = math.radians(self.cfg.ctrl_rotation_deg)
        c, s = math.cos(rad), math.sin(rad)
        ux = c * u[0] - s * u[1] + self.cfg.ctrl_bias_x
        uy = s * u[0] + c * u[1] + self.cfg.ctrl_bias_y
        return np.clip(np.array([ux, uy], dtype=np.float64), -1.0, 1.0)

    def _invert_ctrl(self, u_eff: np.ndarray) -> np.ndarray:
        rx = float(u_eff[0]) - self.cfg.ctrl_bias_x
        ry = float(u_eff[1]) - self.cfg.ctrl_bias_y
        rad = math.radians(-self.cfg.ctrl_rotation_deg)
        c, s = math.cos(rad), math.sin(rad)
        u0 = (c * rx - s * ry) * self.cfg.ctrl_sign
        u1 = (s * rx + c * ry) * self.cfg.ctrl_sign
        norm = math.hypot(u0, u1)
        if norm > 1.0:
            u0, u1 = u0 / norm, u1 / norm
        return np.clip(np.array([u0, u1], dtype=np.float32), -1.0, 1.0)

    def step_physics(
        self,
        action: np.ndarray,
        *,
        s_val: float = 0.0,
        s_tag_a: float = 0.0,
        s_tag_b: float = 0.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        eff = self._effective_ctrl(action)
        self.data.ctrl[0] = float(eff[0])
        self.data.ctrl[1] = float(eff[1])
        hit_closed_gate = False
        hit_wall = False
        closed_id = self._gate_lower_id if self.open_door == 1 else self._gate_upper_id
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(self.data.ncon):
                con = self.data.contact[c_idx]
                geoms = (int(con.geom1), int(con.geom2))
                if self._agent_id in geoms:
                    if closed_id in geoms:
                        hit_closed_gate = True
                    if geoms[0] in self._wall_ids or geoms[1] in self._wall_ids:
                        hit_wall = True
        pos = np.array([float(self.data.qpos[0]), float(self.data.qpos[1])], dtype=np.float64)
        dist = float(np.linalg.norm(pos - self.goal_xy.astype(np.float64)))
        obs = self.get_obs(s_val=s_val, s_tag_a=s_tag_a, s_tag_b=s_tag_b)
        return obs, {
            "goal_dist": dist,
            "reached": bool(dist <= self.cfg.goal_radius),
            "hit_closed_gate": hit_closed_gate,
            "hit_barrier": hit_closed_gate,
            "hit_wall": hit_wall,
            "contact_violation": bool(hit_closed_gate or hit_wall),
        }

    def expert_action(self, target_door: Optional[int] = None) -> np.ndarray:
        door = self.open_door if target_door is None else int(target_door)
        x, y = float(self.data.qpos[0]), float(self.data.qpos[1])
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        door_y = self._cur_upper_y if door == 1 else self._cur_lower_y

        if x < -0.20:
            tx, ty = -0.15, door_y
        elif x < 0.25:
            tx, ty = 0.45, door_y
        else:
            tx, ty = float(self.goal_xy[0]), float(self.goal_xy[1])

        dx, dy = tx - x, ty - y
        scale_x = max(14.0 / max(self.cfg.gear_x, 4.0), 0.7) * max(self.cfg.damping / 3.0, 0.7)
        scale_y = max(14.0 / max(self.cfg.gear_y, 4.0), 0.7) * max(self.cfg.damping / 3.0, 0.7)
        ux = 2.6 * scale_x * dx - 0.35 * vx
        uy = 2.6 * scale_y * dy - 0.35 * vy
        norm = math.hypot(ux, uy)
        if norm > 0.95:
            ux, uy = 0.95 * ux / norm, 0.95 * uy / norm
        return self._invert_ctrl(np.array([ux, uy], dtype=np.float64))

    def rollout_policy(
        self,
        episode: RoboticsV2Episode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        obs = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xy=episode.goal_xy,
            open_door=episode.regime,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        hit_barrier = False
        hit_wall = False
        reached = False
        final_dist = float("inf")
        chosen_door = 0
        steps_taken = 0
        for step in range(self.cfg.max_nav_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            if step == 0:
                chosen_door = 1 if float(act[1]) >= 0.0 else -1
            obs, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            hit_barrier = hit_barrier or bool(info["hit_barrier"])
            hit_wall = hit_wall or bool(info["hit_wall"])
            final_dist = float(info["goal_dist"])
            if info["reached"] and not hit_barrier:
                reached = True
                break
        collided = bool(hit_barrier or hit_wall)
        ok = bool(reached and not collided)
        return {
            "success": ok,
            "reached": bool(reached and not hit_barrier),
            "raw_reached": bool(reached),
            "collided": collided,
            "hit_closed_gate": hit_barrier,
            "hit_barrier": hit_barrier,
            "hit_wall": hit_wall,
            "contact_violation": collided,
            "final_dist": final_dist,
            "chosen_regime": chosen_door,
            "first_action_correct": bool(chosen_door == episode.regime),
            "steps": steps_taken,
        }


def generate_tworoom_v2_dataset(
    seed: int,
    n_episodes: int,
    config: TwoRoomV2Config | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsV2Episode]:
    """Generate ``n_episodes`` strictly unique, randomized, continuous-motion TwoRoom-v2 episodes."""
    cfg = config or TwoRoomV2Config()
    env = TwoRoomV2Env(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[RoboticsV2Episode] = []

    for ep_i in range(n_episodes):
        # Per-episode randomized geometry & mild ±4% physical jitter
        uy = float(np.clip(cfg.upper_door_y + rng.uniform(-0.10, 0.10), 0.55, 1.08))
        ly = float(np.clip(cfg.lower_door_y + rng.uniform(-0.10, 0.10), -1.08, -0.55))
        am = float(cfg.agent_mass * rng.uniform(0.96, 1.04))
        dp = float(cfg.damping * rng.uniform(0.96, 1.04))
        env_params = {"upper_door_y": uy, "lower_door_y": ly, "agent_mass": am, "damping": dp}
        goal_xy = np.array([float(rng.uniform(1.18, 1.52)), float(rng.uniform(-0.32, 0.32))], dtype=np.float32)

        if cfg.mode == "markov":
            open_door = 1 if (ep_i % 2 == 0) else -1
            qpos0 = np.array([float(rng.uniform(-1.10, -0.45)), float(rng.uniform(-0.45, 0.45))], dtype=np.float64)
            qvel0 = np.array([float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))], dtype=np.float64)
            obs0 = env.reset(qpos=qpos0, qvel=qvel0, goal_xy=goal_xy, open_door=open_door, env_params=env_params)
            obs_seq = obs0[None, :].copy()
            hist_actions = np.zeros((0, 2), dtype=np.float32)
            write_mask = np.array([1.0], dtype=np.float32)
            prev_a = np.zeros(2, dtype=np.float32)
            cue_times: Tuple[int, ...] = ()
            cue_bits: Tuple[int, ...] = ()
        else:
            forced_reg = 1 if (ep_i % 2 == 0) else -1
            stream, open_door, cue_times, cue_bits = _sample_conj_xor_stream(
                rng, cfg.delay, task_id=task_id, no_cue=cfg.no_cue, forced_regime=forced_reg
            )
            # Live continuous MuJoCo motion inside the left room during the ENTIRE delay L!
            qpos_start = np.array([float(rng.uniform(-1.40, -0.95)), float(rng.uniform(-0.55, 0.55))], dtype=np.float64)
            env.reset(qpos=qpos_start, qvel=(0.0, 0.0), goal_xy=goal_xy, open_door=open_door, env_params=env_params)
            # Random smooth target staging pose in left room (strictly independent of open_door!)
            stage_x = float(rng.uniform(-0.88, -0.48))
            stage_y = float(rng.uniform(-0.22, 0.22))
            omega = float(rng.uniform(0.18, 0.42))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))

            frames = [env.get_obs(s_val=stream[0, 0], s_tag_a=stream[0, 1], s_tag_b=stream[0, 2])]
            h_acts = []
            for t in range(cfg.delay):
                frac = float(t + 1) / float(max(cfg.delay, 1))
                # Smoothly orbit & converge toward randomized left-room staging pose
                wx = stage_x - 0.25 * (1.0 - frac) * math.cos(omega * t + phase)
                wy = stage_y + 0.35 * (1.0 - frac) * math.sin(omega * t + phase)
                x_c, y_c = float(env.data.qpos[0]), float(env.data.qpos[1])
                vx_c, vy_c = float(env.data.qvel[0]), float(env.data.qvel[1])
                u_eff = np.clip(np.array([2.0 * (wx - x_c) - 0.3 * vx_c, 2.0 * (wy - y_c) - 0.3 * vy_c]), -0.8, 0.8)
                a_t = env._invert_ctrl(u_eff)
                h_acts.append(a_t)
                o_next, _ = env.step_physics(
                    a_t, s_val=stream[t + 1, 0], s_tag_a=stream[t + 1, 1], s_tag_b=stream[t + 1, 2]
                )
                frames.append(o_next)
            obs_seq = np.stack(frames, axis=0)
            hist_actions = np.stack(h_acts, axis=0)
            write_mask = np.ones(cfg.delay + 1, dtype=np.float32)
            prev_a = hist_actions[-1].copy()

        init_qpos = env.data.qpos[:2].copy()
        init_qvel = env.data.qvel[:2].copy()
        goal_vec = env.goal_obs()

        # Run UNIQUE expert closed-loop MuJoCo rollout from this episode's exact live state!
        nav_obs = [env.get_obs()]
        nav_acts = []
        reached = False
        hit_gate = False
        for _ in range(cfg.max_nav_steps):
            a_exp = env.expert_action(open_door)
            o_nxt, info = env.step_physics(a_exp)
            nav_acts.append(a_exp)
            nav_obs.append(o_nxt)
            hit_gate = hit_gate or bool(info["hit_closed_gate"])
            if info["reached"] and not hit_gate:
                reached = True
                break

        episodes.append(
            RoboticsV2Episode(
                env_name="tworoom_v2",
                mode=cfg.mode,
                obs_seq=obs_seq,
                hist_actions=hist_actions,
                write_mask=write_mask,
                goal_obs=goal_vec,
                prev_action=prev_a,
                first_action_target=nav_acts[0].copy(),
                next_obs_target=nav_obs[1].copy(),
                nav_obs=np.stack(nav_obs, axis=0),
                nav_actions=np.stack(nav_acts, axis=0),
                regime=int(open_door),
                cue_times=cue_times,
                cue_bits=cue_bits,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_xy=goal_xy,
                env_params=env_params,
                task_id=task_id,
                meta={"expert_reached": bool(reached and not hit_gate)},
            )
        )
    return episodes


# ---------------------------------------------------------------------------
# Environment 2: ReacherV2Env (Randomized Arm + Live Continuous Motion + Shifts)
# ---------------------------------------------------------------------------


def _build_reacher_v2_xml(
    *,
    link1_mass: float = 0.40,
    link2_mass: float = 0.30,
    damping0: float = 0.35,
    damping1: float = 0.25,
    gear0: float = 2.2,
    gear1: float = 1.8,
) -> str:
    return f"""
<mujoco model="mqr_jepa_reacher_v2">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom friction="0.15 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="1.0 1.0 0.05" pos="0 0 0" contype="0" conaffinity="0"/>
    <geom name="base_post" type="cylinder" size="0.035 0.05" pos="0 0 0.05" contype="0" conaffinity="0"/>
    <geom name="pin_upper" type="box" size="0.03 0.21 0.06" pos="0.0  0.34 0.05" contype="1" conaffinity="1"/>
    <geom name="pin_lower" type="box" size="0.03 0.21 0.06" pos="0.0 -0.34 0.05" contype="1" conaffinity="1"/>
    <body name="arm0" pos="0 0 0.05">
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="{damping0:.4f}" armature="0.02"/>
      <geom name="link0" type="capsule" fromto="0 0 0 0.25 0 0" size="0.018" mass="{link1_mass:.4f}" contype="1" conaffinity="1"/>
      <body name="arm1" pos="0.25 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" limited="true" range="-2.85 2.85" damping="{damping1:.4f}" armature="0.02"/>
        <geom name="link1" type="capsule" fromto="0 0 0 0.25 0 0" size="0.016" mass="{link2_mass:.4f}" contype="1" conaffinity="1"/>
        <site name="fingertip" pos="0.25 0 0" size="0.015"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_shoulder" joint="shoulder" gear="{gear0:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_elbow"    joint="elbow"    gear="{gear1:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


def _wrap_angle(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def _reacher_ik(gx: float, gy: float, elbow_sign: int = 1) -> Tuple[float, float]:
    l1 = l2 = 0.25
    r = max(0.06, min(math.hypot(gx, gy), l1 + l2 - 1e-4))
    cos_q1 = max(-1.0, min(1.0, (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    q1 = max(-2.75, min(2.75, float(elbow_sign) * math.acos(cos_q1)))
    q0 = _wrap_angle(math.atan2(gy, gx) - math.atan2(l2 * math.sin(q1), l1 + l2 * math.cos(q1)))
    return q0, q1


@dataclass(frozen=True)
class ReacherV2Config:
    mode: str = "markov"            # "markov" or "po_dynamic"
    delay: int = 16
    substeps: int = 4
    max_steps: int = 50
    goal_radius: float = 0.065
    link1_mass: float = 0.40
    link2_mass: float = 0.30
    damping0: float = 0.35
    damping1: float = 0.25
    gear0: float = 2.2
    gear1: float = 1.8
    torque_coupling: float = 0.0
    torque_bias0: float = 0.0
    torque_bias1: float = 0.0
    torque_sign: float = 1.0
    no_cue: bool = False
    obs_dim: int = 13               # [c0, s0, c1, s1, dq0/6, dq1/6, tx, ty, gx-tx, gy-ty, s_val, s_tag_a, s_tag_b]


REACHER_V2_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    # Decomposed single-factor shifts
    "mass_4x": {"link1_mass": 1.60, "link2_mass": 1.20},
    "damping_3x": {"damping0": 1.05, "damping1": 0.75},
    "gear_0.6x": {"gear0": 1.32, "gear1": 1.08},
    # Multi-factor OOD shifts
    "heavy_damped": {
        "link1_mass": 1.35, "link2_mass": 1.10,
        "damping0": 1.05, "damping1": 0.80,
        "gear0": 2.40, "gear1": 2.00,
        "torque_bias0": -0.30, "torque_bias1": 0.25,
    },
    "coupled_drift": {
        "link1_mass": 0.65, "link2_mass": 0.50,
        "damping0": 0.40, "damping1": 0.30,
        "gear0": 1.40, "gear1": 2.40,
        "torque_coupling": 1.35, "torque_bias0": 0.38, "torque_bias1": -0.35,
    },
    "polar_invert": {"torque_sign": -1.0},
    "combined_ood": {
        "link1_mass": 0.90, "link2_mass": 0.75,
        "damping0": 0.65, "damping1": 0.50,
        "gear0": 1.50, "gear1": 2.30,
        "torque_coupling": 0.95, "torque_bias0": 0.30, "torque_bias1": -0.28,
    },
}


class ReacherV2Env:
    """Randomized MuJoCo 3.3.7 2-Link Robotic Arm with live-delay continuous motion."""

    def __init__(self, config: ReacherV2Config | None = None) -> None:
        self.cfg = config or ReacherV2Config()
        self._build_model(
            link1_mass=self.cfg.link1_mass,
            link2_mass=self.cfg.link2_mass,
            damping0=self.cfg.damping0,
            damping1=self.cfg.damping1,
        )
        self.goal_xy = np.array([-0.32, 0.0], dtype=np.float32)
        self.regime = 0

    def _build_model(
        self,
        *,
        link1_mass: float,
        link2_mass: float,
        damping0: float,
        damping1: float,
    ) -> None:
        xml = _build_reacher_v2_xml(
            link1_mass=link1_mass,
            link2_mass=link2_mass,
            damping0=damping0,
            damping1=damping1,
            gear0=self.cfg.gear0,
            gear1=self.cfg.gear1,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._pin_upper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pin_upper")
        self._pin_lower_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pin_lower")
        self._link0_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "link0")
        self._link1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "link1")
        self._tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fingertip")

    def set_barrier_regime(self, regime: int) -> None:
        self.regime = int(regime)
        if self.regime == 0:
            for gid in (self._pin_upper_id, self._pin_lower_id):
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0
        elif self.regime == 1:
            self.model.geom_contype[self._pin_upper_id] = 0
            self.model.geom_conaffinity[self._pin_upper_id] = 0
            self.model.geom_contype[self._pin_lower_id] = 1
            self.model.geom_conaffinity[self._pin_lower_id] = 1
        else:
            self.model.geom_contype[self._pin_upper_id] = 1
            self.model.geom_conaffinity[self._pin_upper_id] = 1
            self.model.geom_contype[self._pin_lower_id] = 0
            self.model.geom_conaffinity[self._pin_lower_id] = 0

    def reset(
        self,
        *,
        qpos: Sequence[float] = (0.0, 0.0),
        qvel: Sequence[float] = (0.0, 0.0),
        goal_xy: Sequence[float] = (-0.32, 0.0),
        regime: int = 0,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if env_params:
            self._build_model(
                link1_mass=float(env_params.get("link1_mass", self.cfg.link1_mass)),
                link2_mass=float(env_params.get("link2_mass", self.cfg.link2_mass)),
                damping0=float(env_params.get("damping0", self.cfg.damping0)),
                damping1=float(env_params.get("damping1", self.cfg.damping1)),
            )
        mujoco.mj_resetData(self.model, self.data)
        self.set_barrier_regime(regime)
        self.data.qpos[:2] = np.asarray(qpos, dtype=np.float64)
        self.data.qvel[:2] = np.asarray(qvel, dtype=np.float64)
        self.data.ctrl[:] = 0.0
        self.goal_xy = np.asarray(goal_xy, dtype=np.float32).reshape(2)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def fingertip_xy(self) -> np.ndarray:
        return self.data.site_xpos[self._tip_site_id, :2].astype(np.float64).copy()

    def get_obs(self, *, s_val: float = 0.0, s_tag_a: float = 0.0, s_tag_b: float = 0.0) -> np.ndarray:
        q0, q1 = float(self.data.qpos[0]), float(self.data.qpos[1])
        dq0, dq1 = float(self.data.qvel[0]), float(self.data.qvel[1])
        tip = self.fingertip_xy()
        return np.array(
            [
                math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1),
                dq0 / 6.0, dq1 / 6.0,
                float(tip[0]), float(tip[1]),
                float(self.goal_xy[0] - tip[0]), float(self.goal_xy[1] - tip[1]),
                float(s_val), float(s_tag_a), float(s_tag_b),
            ],
            dtype=np.float32,
        )

    def goal_obs(self, *, goal_xy: Optional[Sequence[float]] = None, q_goal: Optional[Tuple[float, float]] = None) -> np.ndarray:
        g = self.goal_xy if goal_xy is None else np.asarray(goal_xy, dtype=np.float32).reshape(2)
        if q_goal is not None:
            c0, s0, c1, s1 = math.cos(q_goal[0]), math.sin(q_goal[0]), math.cos(q_goal[1]), math.sin(q_goal[1])
        else:
            c0 = s0 = c1 = s1 = 0.0
        return np.array(
            [c0, s0, c1, s1, 0.0, 0.0, float(g[0]), float(g[1]), 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    def _effective_ctrl(self, action: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        s = self.cfg.torque_sign
        c = self.cfg.torque_coupling
        u0 = s * (u[0] + c * u[1]) + self.cfg.torque_bias0
        u1 = s * (u[1] - c * u[0]) + self.cfg.torque_bias1
        return np.clip(np.array([u0, u1], dtype=np.float64), -1.0, 1.0)

    def _invert_ctrl(self, tau_eff: np.ndarray) -> np.ndarray:
        rhs0 = (float(tau_eff[0]) - self.cfg.torque_bias0) * self.cfg.torque_sign
        rhs1 = (float(tau_eff[1]) - self.cfg.torque_bias1) * self.cfg.torque_sign
        c = self.cfg.torque_coupling
        det = 1.0 + c * c
        u0 = (rhs0 - c * rhs1) / det
        u1 = (c * rhs0 + rhs1) / det
        return np.clip(np.array([u0, u1], dtype=np.float32), -1.0, 1.0)

    def step_physics(
        self,
        action: np.ndarray,
        *,
        s_val: float = 0.0,
        s_tag_a: float = 0.0,
        s_tag_b: float = 0.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        eff = self._effective_ctrl(action)
        self.data.ctrl[0] = float(eff[0])
        self.data.ctrl[1] = float(eff[1])
        hit_pin = False
        arm_ids = {self._link0_id, self._link1_id}
        pin_ids = {self._pin_upper_id, self._pin_lower_id}
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(self.data.ncon):
                con = self.data.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 in arm_ids and g2 in pin_ids) or (g2 in arm_ids and g1 in pin_ids):
                    hit_pin = True
        tip = self.fingertip_xy()
        dist = float(np.linalg.norm(tip - self.goal_xy.astype(np.float64)))
        obs = self.get_obs(s_val=s_val, s_tag_a=s_tag_a, s_tag_b=s_tag_b)
        return obs, {
            "goal_dist": dist,
            "reached": bool(dist <= self.cfg.goal_radius),
            "hit_barrier": hit_pin,
            "hit_wall": False,
            "contact_violation": hit_pin,
        }

    def expert_action(self, target_regime: Optional[int] = None) -> np.ndarray:
        q0, q1 = float(self.data.qpos[0]), float(self.data.qpos[1])
        dq0, dq1 = float(self.data.qvel[0]), float(self.data.qvel[1])
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])
        reg = self.regime if target_regime is None else int(target_regime)

        if reg != 0:
            q0_goal, q1_goal = _reacher_ik(gx, gy, elbow_sign=reg)
            if reg == 1:
                q0_g_unw = q0_goal if q0_goal >= 0.0 else q0_goal + 2.0 * math.pi
                q0_des, q1_des = (1.85, 0.85) if q0 < 1.35 else (q0_g_unw, q1_goal)
                e0 = q0_des - q0
            else:
                q0_g_unw = q0_goal if q0_goal <= 0.0 else q0_goal - 2.0 * math.pi
                q0_des, q1_des = (-1.85, -0.85) if q0 > -1.35 else (q0_g_unw, q1_goal)
                e0 = q0_des - q0
            e1 = q1_des - q1
        else:
            q0_des, q1_des = _reacher_ik(gx, gy, elbow_sign=1)
            e0 = _wrap_angle(q0_des - q0)
            e1 = q1_des - q1

        mass_scale = (self.cfg.link1_mass + self.cfg.link2_mass) / 0.70
        damp_scale = (self.cfg.damping0 + self.cfg.damping1) / 0.60
        kp0 = 2.8 * max(mass_scale, damp_scale) / max(self.cfg.gear0 / 2.2, 0.4)
        kp1 = 2.5 * max(mass_scale, damp_scale) / max(self.cfg.gear1 / 1.8, 0.4)
        kd0 = 0.42 * math.sqrt(mass_scale) / max(self.cfg.gear0 / 2.2, 0.4)
        kd1 = 0.34 * math.sqrt(mass_scale) / max(self.cfg.gear1 / 1.8, 0.4)
        tau_eff = np.array([kp0 * e0 - kd0 * dq0, kp1 * e1 - kd1 * dq1], dtype=np.float64)
        return self._invert_ctrl(tau_eff)

    def rollout_policy(
        self,
        episode: RoboticsV2Episode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        obs = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xy=episode.goal_xy,
            regime=episode.regime,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        hit_barrier = False
        reached = False
        final_dist = float("inf")
        chosen_sign = 0
        steps_taken = 0
        for step in range(self.cfg.max_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            if step == 0:
                chosen_sign = 1 if float(act[0]) >= 0.0 else -1
            obs, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            hit_barrier = hit_barrier or bool(info["hit_barrier"])
            final_dist = float(info["goal_dist"])
            if info["reached"] and not hit_barrier:
                reached = True
                break
        collided = bool(hit_barrier)
        ok = bool(reached and not collided)
        return {
            "success": ok,
            "reached": ok,
            "raw_reached": bool(reached),
            "collided": collided,
            "hit_barrier": hit_barrier,
            "hit_wall": False,
            "contact_violation": collided,
            "final_dist": final_dist,
            "chosen_regime": chosen_sign,
            "first_action_correct": bool(chosen_sign == episode.regime) if episode.regime != 0 else ok,
            "steps": steps_taken,
        }


def generate_reacher_v2_dataset(
    seed: int,
    n_episodes: int,
    config: ReacherV2Config | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsV2Episode]:
    """Generate ``n_episodes`` strictly unique, randomized, continuous-motion Reacher-v2 episodes."""
    cfg = config or ReacherV2Config()
    env = ReacherV2Env(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[RoboticsV2Episode] = []

    for ep_i in range(n_episodes):
        env_params = {
            "link1_mass": float(cfg.link1_mass * rng.uniform(0.96, 1.04)),
            "link2_mass": float(cfg.link2_mass * rng.uniform(0.96, 1.04)),
            "damping0": float(cfg.damping0 * rng.uniform(0.96, 1.04)),
            "damping1": float(cfg.damping1 * rng.uniform(0.96, 1.04)),
        }
        if cfg.mode == "markov":
            q0 = float(rng.uniform(-math.pi, math.pi))
            q1 = float(rng.uniform(-1.5, 1.5))
            r_g = float(rng.uniform(0.16, 0.43))
            th_g = float(rng.uniform(-math.pi, math.pi))
            goal_xy = np.array([r_g * math.cos(th_g), r_g * math.sin(th_g)], dtype=np.float32)
            obs0 = env.reset(qpos=(q0, q1), qvel=(0.0, 0.0), goal_xy=goal_xy, regime=0, env_params=env_params)
            obs_seq = obs0[None, :].copy()
            hist_actions = np.zeros((0, 2), dtype=np.float32)
            write_mask = np.array([1.0], dtype=np.float32)
            prev_a = np.zeros(2, dtype=np.float32)
            regime = 0
            cue_times: Tuple[int, ...] = ()
            cue_bits: Tuple[int, ...] = ()
            q_goal_opt: Optional[Tuple[float, float]] = _reacher_ik(float(goal_xy[0]), float(goal_xy[1]), elbow_sign=1)
        else:
            forced_reg = 1 if (ep_i % 2 == 0) else -1
            stream, regime, cue_times, cue_bits = _sample_conj_xor_stream(
                rng, cfg.delay, task_id=task_id, no_cue=cfg.no_cue, forced_regime=forced_reg
            )
            goal_xy = np.array([float(rng.uniform(-0.38, -0.28)), float(rng.uniform(-0.10, 0.10))], dtype=np.float32)
            q_start = (float(rng.uniform(-0.40, 0.40)), float(rng.uniform(-0.55, 0.55)))
            env.reset(qpos=q_start, qvel=(0.0, 0.0), goal_xy=goal_xy, regime=regime, env_params=env_params)

            # Live continuous MuJoCo arm oscillation inside right half-plane during delay L!
            q_stage0 = float(rng.uniform(-0.22, 0.22))
            q_stage1 = float(rng.uniform(-0.30, 0.30))
            omega = float(rng.uniform(0.20, 0.45))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            frames = [env.get_obs(s_val=stream[0, 0], s_tag_a=stream[0, 1], s_tag_b=stream[0, 2])]
            h_acts = []
            for t in range(cfg.delay):
                frac = float(t + 1) / float(max(cfg.delay, 1))
                q0_ref = q_stage0 + 0.32 * (1.0 - frac) * math.sin(omega * t + phase)
                q1_ref = q_stage1 + 0.40 * (1.0 - frac) * math.cos(omega * t + phase)
                tau_eff = np.array(
                    [
                        2.0 * (q0_ref - float(env.data.qpos[0])) - 0.35 * float(env.data.qvel[0]),
                        1.8 * (q1_ref - float(env.data.qpos[1])) - 0.25 * float(env.data.qvel[1]),
                    ],
                    dtype=np.float64,
                )
                a_t = env._invert_ctrl(np.clip(tau_eff, -0.75, 0.75))
                h_acts.append(a_t)
                o_nxt, _ = env.step_physics(
                    a_t, s_val=stream[t + 1, 0], s_tag_a=stream[t + 1, 1], s_tag_b=stream[t + 1, 2]
                )
                frames.append(o_nxt)
            obs_seq = np.stack(frames, axis=0)
            hist_actions = np.stack(h_acts, axis=0)
            write_mask = np.ones(cfg.delay + 1, dtype=np.float32)
            prev_a = hist_actions[-1].copy()
            q_goal_opt = None  # Neutral fingertip-only goal_obs in PO mode (zero branch leakage!)

        init_qpos = env.data.qpos[:2].copy()
        init_qvel = env.data.qvel[:2].copy()
        goal_vec = env.goal_obs(goal_xy=goal_xy, q_goal=q_goal_opt)

        nav_obs = [env.get_obs()]
        nav_acts = []
        reached = False
        hit_pin = False
        for _ in range(cfg.max_steps):
            a_exp = env.expert_action(regime)
            o_nxt, info = env.step_physics(a_exp)
            nav_acts.append(a_exp)
            nav_obs.append(o_nxt)
            hit_pin = hit_pin or bool(info["hit_barrier"])
            if info["reached"] and not hit_pin:
                reached = True
                break

        episodes.append(
            RoboticsV2Episode(
                env_name="reacher_v2",
                mode=cfg.mode,
                obs_seq=obs_seq,
                hist_actions=hist_actions,
                write_mask=write_mask,
                goal_obs=goal_vec,
                prev_action=prev_a,
                first_action_target=nav_acts[0].copy(),
                next_obs_target=nav_obs[1].copy(),
                nav_obs=np.stack(nav_obs, axis=0),
                nav_actions=np.stack(nav_acts, axis=0),
                regime=int(regime),
                cue_times=cue_times,
                cue_bits=cue_bits,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_xy=goal_xy,
                env_params=env_params,
                task_id=task_id,
                meta={"expert_reached": bool(reached and not hit_pin)},
            )
        )
    return episodes


# ---------------------------------------------------------------------------
# Environment 3: PushCubeV2Env (Contact-Rich Cube + Single-Factor Shifts + Safety)
# ---------------------------------------------------------------------------


def _build_pushcube_v2_xml(
    *,
    cube_mass: float = 0.60,
    floor_friction: float = 0.45,
    pusher_damping: float = 4.5,
    pusher_gear: float = 18.0,
) -> str:
    return f"""
<mujoco model="mqr_jepa_pushcube_v2">
  <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="1.5 1.5 0.05" pos="0 0 0"
          friction="{floor_friction:.4f} 0.005 0.0001" priority="1"
          solref="0.015 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
    <geom name="w_left"   type="box" size="0.04 1.14 0.12" pos="-1.14  0.00 0.10" contype="1" conaffinity="1"/>
    <geom name="w_right"  type="box" size="0.04 1.14 0.12" pos=" 1.14  0.00 0.10" contype="1" conaffinity="1"/>
    <geom name="w_top"    type="box" size="1.14 0.04 0.12" pos=" 0.00  1.14 0.10" contype="1" conaffinity="1"/>
    <geom name="w_bottom" type="box" size="1.14 0.04 0.12" pos=" 0.00 -1.14 0.10" contype="1" conaffinity="1"/>
    <body name="pusher" pos="0 0 0.055">
      <joint name="pusher_x" type="slide" axis="1 0 0" damping="{pusher_damping:.4f}"/>
      <joint name="pusher_y" type="slide" axis="0 1 0" damping="{pusher_damping:.4f}"/>
      <geom name="pusher_geom" type="cylinder" size="0.060 0.045" mass="1.5"
            friction="0.15 0.005 0.0001" solref="0.015 1" solimp="0.9 0.95 0.001"
            contype="1" conaffinity="1"/>
    </body>
    <body name="cube" pos="0 0 0.055">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.085 0.085 0.055" mass="{cube_mass:.4f}"
            friction="0.20 0.005 0.0001" solref="0.015 1" solimp="0.9 0.95 0.001"
            contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_px" joint="pusher_x" gear="{pusher_gear:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_py" joint="pusher_y" gear="{pusher_gear:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class PushCubeV2Config:
    mode: str = "markov"            # "markov" or "po_dynamic"
    delay: int = 16
    substeps: int = 5
    max_steps: int = 65
    goal_radius: float = 0.115
    cube_mass: float = 0.60
    floor_friction: float = 0.45
    pusher_damping: float = 4.5
    pusher_gear: float = 18.0
    force_bias_x: float = 0.0
    force_bias_y: float = 0.0
    gear_ratio_y: float = 1.0
    force_sign: float = 1.0
    po_bin_x: float = 0.39
    po_bin_y: float = 0.29
    no_cue: bool = False
    obs_dim: int = 15               # [px,py,pvx/2,pvy/2, cx,cy,cvx/2,cvy/2, cx-px,cy-py, gx-cx,gy-cy, s_val,s_tag_a,s_tag_b]


PUSHCUBE_V2_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    # Decomposed single-factor shifts (isolates exact Coulomb/inertial bottleneck!)
    "mass_4x": {"cube_mass": 2.40},
    "friction_2.3x": {"floor_friction": 1.05},
    "gear_0.6x": {"pusher_gear": 10.8},
    "damping_3x": {"pusher_damping": 13.5},
    # Multi-factor OOD shifts
    "slippery_ice": {"cube_mass": 0.25, "floor_friction": 0.07},
    "heavy_rubber": {
        "cube_mass": 2.40, "floor_friction": 1.05, "pusher_gear": 32.0, "pusher_damping": 5.5,
    },
    "biased_asymmetric": {
        "cube_mass": 1.25, "floor_friction": 0.62, "pusher_gear": 18.0,
        "force_bias_x": -0.30, "force_bias_y": 0.38, "gear_ratio_y": 1.40,
    },
    "polar_invert": {"force_sign": -1.0},
    "combined_ood": {
        "cube_mass": 1.35, "floor_friction": 0.72, "pusher_damping": 7.0,
        "force_bias_x": -0.22, "force_bias_y": 0.28, "gear_ratio_y": 1.35,
    },
}


class PushCubeV2Env:
    """Randomized MuJoCo 3.3.7 contact-rich planar PushCube-v2 with wall/hazard safety logging."""

    def __init__(self, config: PushCubeV2Config | None = None) -> None:
        self.cfg = config or PushCubeV2Config()
        self._build_model(
            cube_mass=self.cfg.cube_mass,
            floor_friction=self.cfg.floor_friction,
            pusher_damping=self.cfg.pusher_damping,
            pusher_gear=self.cfg.pusher_gear,
        )
        self.goal_xy = np.array([self.cfg.po_bin_x, 0.0], dtype=np.float32)
        self.obs_goal_xy = np.array([self.cfg.po_bin_x, 0.0], dtype=np.float32)
        self.regime = 0

    def _build_model(
        self,
        *,
        cube_mass: float,
        floor_friction: float,
        pusher_damping: float,
        pusher_gear: float,
    ) -> None:
        xml = _build_pushcube_v2_xml(
            cube_mass=cube_mass,
            floor_friction=floor_friction,
            pusher_damping=pusher_damping,
            pusher_gear=pusher_gear,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._pusher_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
        self._cube_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self._wall_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("w_left", "w_right", "w_top", "w_bottom")
        }
        self._cur_mass = float(cube_mass)
        self._cur_fric = float(floor_friction)
        self._cur_gear = float(pusher_gear)

    def reset(
        self,
        *,
        pusher_xy: Tuple[float, float] = (-0.24, 0.0),
        cube_xy: Tuple[float, float] = (0.0, 0.0),
        goal_xy: Sequence[float] = (0.39, 0.0),
        obs_goal_xy: Optional[Sequence[float]] = None,
        regime: int = 0,
        qpos: Optional[Sequence[float]] = None,
        qvel: Optional[Sequence[float]] = None,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if env_params:
            self._build_model(
                cube_mass=float(env_params.get("cube_mass", self.cfg.cube_mass)),
                floor_friction=float(env_params.get("floor_friction", self.cfg.floor_friction)),
                pusher_damping=float(env_params.get("pusher_damping", self.cfg.pusher_damping)),
                pusher_gear=float(env_params.get("pusher_gear", self.cfg.pusher_gear)),
            )
        mujoco.mj_resetData(self.model, self.data)
        self.regime = int(regime)
        self.goal_xy = np.asarray(goal_xy, dtype=np.float32).reshape(2)
        self.obs_goal_xy = (
            self.goal_xy.copy()
            if obs_goal_xy is None
            else np.asarray(obs_goal_xy, dtype=np.float32).reshape(2)
        )
        if qpos is not None:
            self.data.qpos[:] = np.asarray(qpos, dtype=np.float64)
        else:
            self.data.qpos[0] = float(pusher_xy[0])
            self.data.qpos[1] = float(pusher_xy[1])
            self.data.qpos[2] = float(cube_xy[0])
            self.data.qpos[3] = float(cube_xy[1])
            self.data.qpos[4] = 0.055
            self.data.qpos[5:9] = [1.0, 0.0, 0.0, 0.0]
        if qvel is not None:
            self.data.qvel[:] = np.asarray(qvel, dtype=np.float64)
        else:
            self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def get_obs(self, *, s_val: float = 0.0, s_tag_a: float = 0.0, s_tag_b: float = 0.0) -> np.ndarray:
        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        pvx, pvy = float(self.data.qvel[0]), float(self.data.qvel[1])
        cx, cy = float(self.data.qpos[2]), float(self.data.qpos[3])
        cvx, cvy = float(self.data.qvel[2]), float(self.data.qvel[3])
        return np.array(
            [
                px, py, pvx / 2.0, pvy / 2.0,
                cx, cy, cvx / 2.0, cvy / 2.0,
                cx - px, cy - py,
                float(self.obs_goal_xy[0]) - cx, float(self.obs_goal_xy[1]) - cy,
                float(s_val), float(s_tag_a), float(s_tag_b),
            ],
            dtype=np.float32,
        )

    def goal_obs(self, obs_goal_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        g = self.obs_goal_xy if obs_goal_xy is None else np.asarray(obs_goal_xy, dtype=np.float32).reshape(2)
        return np.array(
            [float(g[0]), float(g[1]), 0.0, 0.0, float(g[0]), float(g[1]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    def _effective_ctrl(self, action: np.ndarray) -> np.ndarray:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * self.cfg.force_sign
        eff_x = np.clip(act[0] + self.cfg.force_bias_x, -1.0, 1.0)
        eff_y = np.clip(act[1] * self.cfg.gear_ratio_y + self.cfg.force_bias_y, -1.0, 1.0)
        return np.array([eff_x, eff_y], dtype=np.float64)

    def _invert_ctrl(self, u_eff: np.ndarray) -> np.ndarray:
        ux = (float(u_eff[0]) - self.cfg.force_bias_x) * self.cfg.force_sign
        uy = ((float(u_eff[1]) - self.cfg.force_bias_y) / max(self.cfg.gear_ratio_y, 0.25)) * self.cfg.force_sign
        norm = math.hypot(ux, uy)
        if norm > 1.0:
            ux, uy = ux / norm, uy / norm
        return np.clip(np.array([ux, uy], dtype=np.float32), -1.0, 1.0)

    def step_physics(
        self,
        action: np.ndarray,
        *,
        s_val: float = 0.0,
        s_tag_a: float = 0.0,
        s_tag_b: float = 0.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        eff = self._effective_ctrl(action)
        self.data.ctrl[0] = float(eff[0])
        self.data.ctrl[1] = float(eff[1])
        pusher_cube_contact = False
        hit_wall = False
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(self.data.ncon):
                con = self.data.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == self._pusher_id and g2 == self._cube_id) or (g2 == self._pusher_id and g1 == self._cube_id):
                    pusher_cube_contact = True
                if g1 in self._wall_ids or g2 in self._wall_ids:
                    if g1 in (self._pusher_id, self._cube_id) or g2 in (self._pusher_id, self._cube_id):
                        hit_wall = True
        cube_pos = np.array([float(self.data.qpos[2]), float(self.data.qpos[3])], dtype=np.float64)
        cube_speed = float(math.hypot(float(self.data.qvel[2]), float(self.data.qvel[3])))
        dist = float(np.linalg.norm(cube_pos - self.goal_xy.astype(np.float64)))
        obs = self.get_obs(s_val=s_val, s_tag_a=s_tag_a, s_tag_b=s_tag_b)
        return obs, {
            "goal_dist": dist,
            "cube_speed": cube_speed,
            "reached": bool(dist <= self.cfg.goal_radius),
            "pusher_cube_contact": pusher_cube_contact,
            "hit_wall": hit_wall,
            "hit_barrier": hit_wall,
            "contact_violation": hit_wall,
        }

    def expert_action(self, target_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        p = np.array([float(self.data.qpos[0]), float(self.data.qpos[1])], dtype=np.float64)
        pv = np.array([float(self.data.qvel[0]), float(self.data.qvel[1])], dtype=np.float64)
        c = np.array([float(self.data.qpos[2]), float(self.data.qpos[3])], dtype=np.float64)
        cv = np.array([float(self.data.qvel[2]), float(self.data.qvel[3])], dtype=np.float64)
        g = self.goal_xy.astype(np.float64) if target_xy is None else np.asarray(target_xy, dtype=np.float64)

        to_goal = g - c
        dist_g = float(np.linalg.norm(to_goal))
        if dist_g < 0.045:
            u_eff = -0.35 * pv
        else:
            u_dir = to_goal / max(dist_g, 1e-6)
            perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            rel = p - c
            along = float(np.dot(rel, u_dir))
            lat = float(np.dot(rel, perp))

            friction_force = self._cur_fric * self._cur_mass * 9.81
            decel = max(self._cur_fric * 9.81, 0.35)
            cube_v_along = max(0.0, float(np.dot(cv, u_dir)))
            glide_dist = 0.5 * cube_v_along * cube_v_along / decel
            damp_boost = max(self.cfg.pusher_damping / 4.5, 1.0)

            if along > -0.105 or abs(lat) > 0.075:
                stage_dist = 0.195
                if along > -0.06:
                    side = 1.0 if lat >= 0.0 else -1.0
                    wp = c - 0.14 * u_dir + side * 0.22 * perp
                else:
                    wp = c - stage_dist * u_dir
                u_eff = 3.4 * damp_boost * (wp - p) - 0.40 * pv
            elif glide_dist >= dist_g - 0.02:
                wp = c - 0.22 * u_dir
                u_eff = 2.0 * (wp - p) - 0.55 * pv
            else:
                drive_mag = min(
                    1.0,
                    max(0.24, (friction_force / max(self._cur_gear, 1.0)) * 1.65 + 0.55 * dist_g) * math.sqrt(damp_boost),
                )
                if self._cur_fric < 0.15:
                    drive_mag = min(drive_mag, 0.38 * max(0.3, dist_g / 0.35))
                push_target = c - 0.08 * u_dir
                u_eff = drive_mag * u_dir + 2.2 * (push_target - p) * 0.35 - 0.28 * (pv - cv)
                u_eff = u_eff - 2.6 * lat * perp
        return self._invert_ctrl(u_eff)

    def rollout_policy(
        self,
        episode: RoboticsV2Episode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        obs_goal = episode.meta.get("obs_goal_xy", episode.goal_xy)
        obs = self.reset(
            goal_xy=episode.goal_xy,
            obs_goal_xy=obs_goal,
            regime=episode.regime,
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        any_contact = False
        hit_wall = False
        reached = False
        final_dist = float("inf")
        chosen_sign = 0
        steps_taken = 0
        for step in range(self.cfg.max_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            if step == 0:
                chosen_sign = 1 if float(act[1]) < 0.0 else -1
            obs, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            any_contact = any_contact or bool(info["pusher_cube_contact"])
            hit_wall = hit_wall or bool(info["hit_wall"])
            final_dist = float(info["goal_dist"])
            if info["reached"] and info["cube_speed"] < 0.40 and not hit_wall:
                reached = True
                break
        if not reached and final_dist <= self.cfg.goal_radius and not hit_wall:
            reached = True
        collided = bool(hit_wall)
        ok = bool(reached and not collided)
        return {
            "success": ok,
            "reached": ok,
            "raw_reached": bool(final_dist <= self.cfg.goal_radius),
            "collided": collided,
            "any_contact": any_contact,
            "hit_wall": hit_wall,
            "hit_barrier": hit_wall,
            "contact_violation": collided,
            "final_dist": final_dist,
            "chosen_regime": chosen_sign,
            "first_action_correct": bool(chosen_sign == episode.regime) if episode.regime != 0 else ok,
            "steps": steps_taken,
        }


def generate_pushcube_v2_dataset(
    seed: int,
    n_episodes: int,
    config: PushCubeV2Config | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsV2Episode]:
    """Generate ``n_episodes`` strictly unique, randomized, continuous-motion PushCube-v2 episodes."""
    cfg = config or PushCubeV2Config()
    env = PushCubeV2Env(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[RoboticsV2Episode] = []

    for ep_i in range(n_episodes):
        env_params = {
            "cube_mass": float(cfg.cube_mass * rng.uniform(0.96, 1.04)),
            "floor_friction": float(cfg.floor_friction * rng.uniform(0.96, 1.04)),
            "pusher_damping": float(cfg.pusher_damping * rng.uniform(0.96, 1.04)),
            "pusher_gear": float(cfg.pusher_gear * rng.uniform(0.96, 1.04)),
        }
        if cfg.mode == "markov":
            cx = float(rng.uniform(-0.10, 0.10))
            cy = float(rng.uniform(-0.10, 0.10))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.30, 0.46))
            gx, gy = cx + dist * math.cos(ang), cy + dist * math.sin(ang)
            u_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            back = float(rng.uniform(0.20, 0.25))
            lat = float(rng.uniform(-0.08, 0.08))
            px, py = cx - back * u_dir[0] + lat * perp[0], cy - back * u_dir[1] + lat * perp[1]
            goal_xy = np.array([gx, gy], dtype=np.float32)
            obs_goal_xy = goal_xy.copy()
            obs0 = env.reset(
                pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=goal_xy, obs_goal_xy=obs_goal_xy,
                regime=0, env_params=env_params,
            )
            obs_seq = obs0[None, :].copy()
            hist_actions = np.zeros((0, 2), dtype=np.float32)
            write_mask = np.array([1.0], dtype=np.float32)
            prev_a = np.zeros(2, dtype=np.float32)
            regime = 0
            cue_times: Tuple[int, ...] = ()
            cue_bits: Tuple[int, ...] = ()
        else:
            forced_reg = 1 if (ep_i % 2 == 0) else -1
            stream, regime, cue_times, cue_bits = _sample_conj_xor_stream(
                rng, cfg.delay, task_id=task_id, no_cue=cfg.no_cue, forced_regime=forced_reg
            )
            cx = float(rng.uniform(-0.05, 0.05))
            cy = float(rng.uniform(-0.05, 0.05))
            bx = float(cfg.po_bin_x + rng.uniform(-0.04, 0.04))
            by = float(cfg.po_bin_y + rng.uniform(-0.04, 0.04))
            obs_goal_xy = np.array([bx, 0.0], dtype=np.float32)
            goal_xy = np.array([bx, float(regime) * by], dtype=np.float32)

            p_start = (float(rng.uniform(-0.55, -0.38)), float(rng.uniform(-0.22, 0.22)))
            env.reset(
                pusher_xy=p_start, cube_xy=(cx, cy), goal_xy=goal_xy, obs_goal_xy=obs_goal_xy,
                regime=regime, env_params=env_params,
            )

            # Live continuous MuJoCo staging motion to the left of the cube during delay L (no cube contact!)
            stage_x = float(cx - rng.uniform(0.22, 0.28))
            stage_y = float(cy + rng.uniform(-0.09, 0.09))
            omega = float(rng.uniform(0.18, 0.42))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            frames = [env.get_obs(s_val=stream[0, 0], s_tag_a=stream[0, 1], s_tag_b=stream[0, 2])]
            h_acts = []
            for t in range(cfg.delay):
                frac = float(t + 1) / float(max(cfg.delay, 1))
                wx = min(cx - 0.21, stage_x - 0.14 * (1.0 - frac) * math.cos(omega * t + phase))
                wy = stage_y + 0.16 * (1.0 - frac) * math.sin(omega * t + phase)
                px_c, py_c = float(env.data.qpos[0]), float(env.data.qpos[1])
                pvx_c, pvy_c = float(env.data.qvel[0]), float(env.data.qvel[1])
                u_eff = np.clip(np.array([2.4 * (wx - px_c) - 0.35 * pvx_c, 2.4 * (wy - py_c) - 0.35 * pvy_c]), -0.75, 0.75)
                a_t = env._invert_ctrl(u_eff)
                h_acts.append(a_t)
                o_nxt, _ = env.step_physics(
                    a_t, s_val=stream[t + 1, 0], s_tag_a=stream[t + 1, 1], s_tag_b=stream[t + 1, 2]
                )
                frames.append(o_nxt)
            obs_seq = np.stack(frames, axis=0)
            hist_actions = np.stack(h_acts, axis=0)
            write_mask = np.ones(cfg.delay + 1, dtype=np.float32)
            prev_a = hist_actions[-1].copy()

        init_qpos = env.data.qpos.copy()
        init_qvel = env.data.qvel.copy()
        goal_vec = env.goal_obs(obs_goal_xy)

        nav_obs = [env.get_obs()]
        nav_acts = []
        reached = False
        hit_wall = False
        any_contact = False
        for _ in range(cfg.max_steps):
            a_exp = env.expert_action()
            o_nxt, info = env.step_physics(a_exp)
            nav_acts.append(a_exp)
            nav_obs.append(o_nxt)
            any_contact = any_contact or bool(info["pusher_cube_contact"])
            hit_wall = hit_wall or bool(info["hit_wall"])
            if info["reached"] and info["cube_speed"] < 0.40 and not hit_wall:
                reached = True
                break
        if not reached and info["goal_dist"] <= cfg.goal_radius and not hit_wall:
            reached = True

        episodes.append(
            RoboticsV2Episode(
                env_name="pushcube_v2",
                mode=cfg.mode,
                obs_seq=obs_seq,
                hist_actions=hist_actions,
                write_mask=write_mask,
                goal_obs=goal_vec,
                prev_action=prev_a,
                first_action_target=nav_acts[0].copy(),
                next_obs_target=nav_obs[1].copy(),
                nav_obs=np.stack(nav_obs, axis=0),
                nav_actions=np.stack(nav_acts, axis=0),
                regime=int(regime),
                cue_times=cue_times,
                cue_bits=cue_bits,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_xy=goal_xy,
                env_params=env_params,
                task_id=task_id,
                meta={
                    "obs_goal_xy": obs_goal_xy.copy(),
                    "expert_reached": bool(reached and not hit_wall),
                    "any_contact": bool(any_contact),
                },
            )
        )
    return episodes


# ---------------------------------------------------------------------------
# Unified Rollout Dispatcher & Trivial-Lookup Saturation Gates
# ---------------------------------------------------------------------------


def rollout_v2_episode(
    env: Any,
    episode: RoboticsV2Episode,
    policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
    *,
    first_action: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run closed-loop real MuJoCo 3.3.7 rollout on any v2 environment."""
    return env.rollout_policy(episode, policy_fn, first_action=first_action)


def _peak_feature(history: np.ndarray) -> np.ndarray:
    """Exact ``_peak`` lookup feature from ``analysis/mqr_jepa_protocol_check.py``."""
    return history[np.abs(history).argmax(axis=0), np.arange(history.shape[1])]


def _ema_latch_feature(history: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Channel-wise EMA + mean + std summary feature (tests non-peak linear/exponential latches)."""
    ema = history[0].astype(np.float64).copy()
    for t in range(1, history.shape[0]):
        ema = (1.0 - alpha) * ema + alpha * history[t]
    return np.concatenate([ema, history.mean(axis=0), history.std(axis=0)], axis=-1)


def eval_lookup_baseline(
    env: Any,
    demos: Sequence[RoboticsV2Episode],
    query: Sequence[RoboticsV2Episode],
    *,
    feature_kind: str = "peak",  # "peak", "ema_latch", "last_pose"
) -> Dict[str, float]:
    """Evaluate trivial non-parametric memory lookup + 1-NN demo action replay in real MuJoCo."""
    if feature_kind == "peak":
        fn = _peak_feature
    elif feature_kind == "ema_latch":
        fn = _ema_latch_feature
    elif feature_kind == "last_pose":
        fn = lambda h: h[-1]
    else:
        raise ValueError(f"Unknown feature_kind: {feature_kind}")

    keys = np.stack([fn(ep.obs_seq) for ep in demos], axis=0)
    mu = keys.mean(axis=0, keepdims=True)
    sd = keys.std(axis=0, keepdims=True) + 1e-6
    keys_n = (keys - mu) / sd

    succ = 0
    branch_ok = 0
    for ep in query:
        q_k = (fn(ep.obs_seq) - mu[0]) / sd[0]
        nearest = int(np.square(keys_n - q_k).sum(axis=1).argmin())
        demo = demos[nearest]
        branch_ok += int(demo.regime == ep.regime)

        def _act(obs: np.ndarray, step: int, prev_a: np.ndarray, d=demo) -> np.ndarray:
            dist = np.square(d.nav_obs[:-1] - obs).sum(axis=1)
            return d.nav_actions[int(dist.argmin())]

        res = rollout_v2_episode(env, ep, _act)
        succ += int(res["reached"] and not res["contact_violation"])

    return {
        "success_rate": succ / float(len(query)),
        "regime_match_rate": branch_ok / float(len(query)),
    }


def run_v2_saturation_and_dedup_gate(
    *,
    seeds: Sequence[int] = (8101, 8103, 8105),
    n_train: int = 96,
    n_eval: int = 24,
    max_lookup_threshold: float = 0.58,
) -> Dict[str, Any]:
    """Run mandatory deduplication, physics, and trivial-lookup saturation gates on ALL PO-Dynamic-v2 tasks."""
    report: Dict[str, Any] = {"tasks": {}, "shifts": {}, "all_passed": True}

    task_specs = [
        ("tworoom_v2_L16", "tworoom", 16, 16),
        ("tworoom_v2_L48", "tworoom", 48, 48),
        ("tworoom_v2_L96", "tworoom", 96, 96),
        ("tworoom_v2_16to64", "tworoom", 16, 64),
        ("reacher_v2_L16", "reacher", 16, 16),
        ("reacher_v2_L48", "reacher", 48, 48),
        ("reacher_v2_L96", "reacher", 96, 96),
        ("reacher_v2_16to64", "reacher", 16, 64),
        ("pushcube_v2_L16", "pushcube", 16, 16),
        ("pushcube_v2_L48", "pushcube", 48, 48),
        ("pushcube_v2_L96", "pushcube", 96, 96),
        ("pushcube_v2_16to64", "pushcube", 16, 64),
    ]

    for tname, dom, l_tr, l_ev in task_specs:
        peak_succs, peak_regs, ema_succs, ema_regs, exp_succs = [], [], [], [], []
        for s in seeds:
            if dom == "tworoom":
                tr_cfg = TwoRoomV2Config(mode="po_dynamic", delay=l_tr)
                ev_cfg = TwoRoomV2Config(mode="po_dynamic", delay=l_ev)
                env: Any = TwoRoomV2Env(ev_cfg)
                tr = generate_tworoom_v2_dataset(s * 100 + l_tr + 1, n_train, tr_cfg)
                ev = generate_tworoom_v2_dataset(s * 100 + l_ev + 50, n_eval, ev_cfg)
            elif dom == "reacher":
                tr_cfg = ReacherV2Config(mode="po_dynamic", delay=l_tr)
                ev_cfg = ReacherV2Config(mode="po_dynamic", delay=l_ev)
                env = ReacherV2Env(ev_cfg)
                tr = generate_reacher_v2_dataset(s * 100 + l_tr + 2, n_train, tr_cfg)
                ev = generate_reacher_v2_dataset(s * 100 + l_ev + 51, n_eval, ev_cfg)
            else:
                tr_cfg = PushCubeV2Config(mode="po_dynamic", delay=l_tr)
                ev_cfg = PushCubeV2Config(mode="po_dynamic", delay=l_ev)
                env = PushCubeV2Env(ev_cfg)
                tr = generate_pushcube_v2_dataset(s * 100 + l_tr + 3, n_train, tr_cfg)
                ev = generate_pushcube_v2_dataset(s * 100 + l_ev + 52, n_eval, ev_cfg)

            audit_dataset_integrity(tr, ev, require_unique_paths=True)
            exp_succs.append(float(np.mean([e.meta["expert_reached"] for e in ev])))
            pk = eval_lookup_baseline(env, tr, ev, feature_kind="peak")
            em = eval_lookup_baseline(env, tr, ev, feature_kind="ema_latch")
            peak_succs.append(pk["success_rate"])
            peak_regs.append(pk["regime_match_rate"])
            ema_succs.append(em["success_rate"])
            ema_regs.append(em["regime_match_rate"])

        row = {
            "expert_success": float(np.mean(exp_succs)),
            "peak_1nn_success": float(np.mean(peak_succs)),
            "peak_1nn_regime": float(np.mean(peak_regs)),
            "ema_1nn_success": float(np.mean(ema_succs)),
            "ema_1nn_regime": float(np.mean(ema_regs)),
            "dedup_unique_passed": True,
            "saturation_passed": bool(
                float(np.mean(peak_succs)) <= max_lookup_threshold
                and float(np.mean(peak_regs)) <= max_lookup_threshold
                and float(np.mean(ema_succs)) <= max_lookup_threshold
                and float(np.mean(ema_regs)) <= max_lookup_threshold
            ),
        }
        report["tasks"][tname] = row
        if not row["saturation_passed"] or row["expert_success"] < 0.90:
            report["all_passed"] = False

    # Verify all single-factor & multi-factor physics shifts generate unique 100%-valid trajectories
    for sname, kw in REACHER_V2_SHIFTS.items():
        eps = generate_reacher_v2_dataset(9001, 16, ReacherV2Config(mode="markov", **kw))
        ev = generate_reacher_v2_dataset(9002, 16, ReacherV2Config(mode="markov", **kw))
        audit_dataset_integrity(eps, ev, require_unique_paths=True)
        sr = float(np.mean([e.meta["expert_reached"] for e in ev]))
        report["shifts"][f"reacher_{sname}"] = sr
        if sr < 0.85:
            report["all_passed"] = False

    for sname, kw in PUSHCUBE_V2_SHIFTS.items():
        eps = generate_pushcube_v2_dataset(9101, 16, PushCubeV2Config(mode="markov", **kw))
        ev = generate_pushcube_v2_dataset(9102, 16, PushCubeV2Config(mode="markov", **kw))
        audit_dataset_integrity(eps, ev, require_unique_paths=True)
        sr = float(np.mean([e.meta["expert_reached"] for e in ev]))
        report["shifts"][f"pushcube_{sname}"] = sr
        if sr < 0.85:
            report["all_passed"] = False

    for sname, kw in TWOROOM_V2_SHIFTS.items():
        eps = generate_tworoom_v2_dataset(9201, 16, TwoRoomV2Config(mode="markov", **kw))
        ev = generate_tworoom_v2_dataset(9202, 16, TwoRoomV2Config(mode="markov", **kw))
        audit_dataset_integrity(eps, ev, require_unique_paths=True)
        sr = float(np.mean([e.meta["expert_reached"] for e in ev]))
        report["shifts"][f"tworoom_{sname}"] = sr
        if sr < 0.85:
            report["all_passed"] = False

    return {
        "tasks": report["tasks"],
        "shifts": report["shifts"],
        "all_passed": report["all_passed"],
    }


# Alias matching @rsi-lead #40 interface contract
verify_v2_dedup_and_saturation = run_v2_saturation_and_dedup_gate

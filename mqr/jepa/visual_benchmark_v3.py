"""Real MuJoCo 3.3.7 Offscreen RGB ``64x64x3`` Occluded Manipulation Benchmark v3.

Requires headless EGL rendering set BEFORE ``import mujoco``:
    ``LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 MUJOCO_GL=egl``

Implements 3 real-physics, real-pixel embodied visual occlusion benchmarks with strict
anti-shortcut invariance (``Pixel Peak+1NN <= 0.55`` AND ``Pixel EMA+1NN <= 0.55``),
strict content deduplication (``exact_overlap == 0`` & ``unique_paths == 100%``), and
strictly robot-internal proprioception (ZERO privileged cube/goal/regime positions!):

1. ``Visual-PushCube-Occluded`` (``domain="pushcube_rgb"``, ``proprio_dim=4``, ``action_dim=2``):
   Angled overhead ``64x64x3`` RGB camera over a contact-rich planar pusher + free-sliding rigid
   cube. During ``t < t_vis`` (``t_vis=4``), high-contrast 3D target pads & gate beacon display a
   balanced conjunction cue + adjacent random-order opposite-sign decoy (or temporal-order cue
   for ``task_id=2``). At ``t = t_vis``, a **real opaque physical MuJoCo occluder curtain** slides
   across the cue zone while the robot executes live ``mujoco.mj_step`` motion for ``L = 16, 48``
   occluded steps before pushing the cube to the remembered Left/Right goal bin!
2. ``Visual-Arm3D-Reach-Occluded`` (``domain="arm3d_reach_rgb"``, ``proprio_dim=17``, ``action_dim=4``):
   Real 4-DoF articulated 3D arm with angled ``64x64x3`` RGB camera, physical tabletop barrier, and
   real sliding opaque occluder curtain hiding the cue strip across ``L = 16, 48`` live-motion steps.
3. ``Visual-Arm3D-PickPlace-Occluded`` (``domain="arm3d_pickplace_rgb"``, ``proprio_dim=17``, ``action_dim=5``):
   Real 4-DoF 3D arm + 2-finger parallel-jaw gripper observing the cube, candidate pads, and
   physical occluder curtain in ``64x64x3`` RGB — remembers the occluded target pad across ``L``
   live-motion steps, then **physically grasps, lifts (``>= 0.04m`` above table with bilateral
   finger contacts!), transports, and places the cube** onto the remembered Left/Right target pad!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .mujoco_arm3d import (
    ARM3D_BASE_Y,
    ARM3D_BASE_Z,
    ARM3D_CUBE_HALF,
    ARM3D_L1,
    ARM3D_L2,
    ARM3D_L3,
    ARM3D_SHIFTS,
    arm3d_analytical_ik,
)


# ---------------------------------------------------------------------------
# Color Palette & Balanced Anti-Shortcut Visual Cue Schedule
# ---------------------------------------------------------------------------

RGBA_NEUTRAL = np.array([0.42, 0.45, 0.50, 1.0], dtype=np.float64)
RGBA_GOLD = np.array([1.00, 0.84, 0.05, 1.0], dtype=np.float64)
RGBA_BLUE = np.array([0.10, 0.30, 0.96, 1.0], dtype=np.float64)
RGBA_CYAN = np.array([0.04, 0.96, 0.96, 1.0], dtype=np.float64)
RGBA_MAGENTA = np.array([0.96, 0.08, 0.82, 1.0], dtype=np.float64)

_DISTRACTOR_PALETTE = (
    np.array([0.98, 0.82, 0.06, 1.0], dtype=np.float64),
    np.array([0.10, 0.32, 0.96, 1.0], dtype=np.float64),
    np.array([0.05, 0.95, 0.95, 1.0], dtype=np.float64),
    np.array([0.95, 0.10, 0.80, 1.0], dtype=np.float64),
    np.array([0.96, 0.25, 0.15, 1.0], dtype=np.float64),
    np.array([0.20, 0.92, 0.28, 1.0], dtype=np.float64),
)


def _sample_visual_cue_schedule(
    rng: np.random.Generator,
    t_vis: int,
    delay: int,
    *,
    task_id: int = 0,
    forced_regime: Optional[int] = None,
) -> Tuple[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]]:
    """Build per-frame ``(pad_l_rgba, pad_r_rgba, lamp_rgba, curtain_pos, dist_bar_rgba)``.

    Anti-shortcut mathematical invariance across all frames ``t = 0 .. t_vis + delay - 1``:
    - During ``t < t_vis`` (``curtain_pos = 0.0``, indicator strip completely unoccluded):
      * ``task_id == 0`` (visual conjunction + adjacent opposite-sign decoy in random 50/50 order):
        Every pixel on ``pad_left``, ``pad_right``, and ``gate_lamp`` sees the **exact same
        color multiset** (``{GOLD, BLUE}`` and ``{CYAN, MAGENTA}``) on adjacent frames ``{1, 2}``
        in 50/50 random order for BOTH ``regime=+1`` and ``regime=-1``!
        => Per-pixel temporal Peak, Mean, Std, and EMA are mathematically balanced (~0.50 chance)!
      * ``task_id == 2`` (non-commutative visual temporal order):
        ``pad_left`` flashes GOLD at ``t=1`` and ``pad_right`` at ``t=2`` (``regime=+1``) or vice
        versa (``regime=-1``) -> defeats even permutation-invariant bag-of-frames CNN lookup!
    - During ``t >= t_vis`` (``curtain_pos = 1.0``):
      Real opaque physical MuJoCo curtain slides across the indicator strip while ``dist_bar``
      flashes high-contrast random distractor colors (100% independent of ``regime``).
    """
    regime = int(forced_regime) if forced_regime in (-1, 1) else int(rng.choice([-1, 1]))
    total_t = int(t_vis) + int(delay)
    schedule: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []

    cue_first = bool(rng.integers(0, 2) == 0)
    t_cue = 1 if cue_first else 2
    t_dec = 2 if cue_first else 1

    # Random neutral/bright distractor colors for curtain light bar (independent of regime!)
    bar_colors = [_DISTRACTOR_PALETTE[int(rng.integers(0, len(_DISTRACTOR_PALETTE)))] for _ in range(total_t)]

    for t in range(total_t):
        if t < t_vis:
            curtain_q = 0.0
            bar_c = RGBA_NEUTRAL
            if task_id == 0:
                if t == t_cue:
                    lamp_c = RGBA_CYAN
                    pad_l = RGBA_GOLD if regime > 0 else RGBA_BLUE
                    pad_r = RGBA_BLUE if regime > 0 else RGBA_GOLD
                elif t == t_dec:
                    lamp_c = RGBA_MAGENTA
                    pad_l = RGBA_BLUE if regime > 0 else RGBA_GOLD
                    pad_r = RGBA_GOLD if regime > 0 else RGBA_BLUE
                else:
                    lamp_c = RGBA_NEUTRAL
                    pad_l = RGBA_NEUTRAL
                    pad_r = RGBA_NEUTRAL
            elif task_id == 2:
                lamp_c = RGBA_NEUTRAL
                if t == 1:
                    pad_l = RGBA_GOLD if regime > 0 else RGBA_BLUE
                    pad_r = RGBA_BLUE if regime > 0 else RGBA_GOLD
                elif t == 2:
                    pad_l = RGBA_BLUE if regime > 0 else RGBA_GOLD
                    pad_r = RGBA_GOLD if regime > 0 else RGBA_BLUE
                else:
                    pad_l = RGBA_NEUTRAL
                    pad_r = RGBA_NEUTRAL
            else:
                raise ValueError(f"Unsupported visual task_id: {task_id}")
        else:
            curtain_q = 1.0
            lamp_c = RGBA_NEUTRAL
            pad_l = RGBA_NEUTRAL
            pad_r = RGBA_NEUTRAL
            bar_c = bar_colors[t]

        schedule.append((pad_l, pad_r, lamp_c, curtain_q, bar_c))

    return regime, schedule


# ---------------------------------------------------------------------------
# Unified Visual Episode Schema & Forensic Deduplication / Integrity Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisualBenchmarkV3Config:
    """Configuration for MuJoCo 3.3.7 ``64x64x3`` real-RGB occluded manipulation tasks."""

    domain: str = "pushcube_rgb"  # "pushcube_rgb", "arm3d_reach_rgb", "arm3d_pickplace_rgb"
    delay: int = 16               # occluded live-motion delay steps L (e.g. 16, 48)
    t_vis: int = 4                # initial viewing window frames before physical curtain closes
    task_id: int = 0              # 0 = visual conjunction + decoy, 2 = temporal order
    width: int = 64
    height: int = 64
    shift_name: str = "nominal"
    max_steps: Optional[int] = None

    @property
    def action_dim(self) -> int:
        if self.domain == "pushcube_rgb":
            return 2
        if self.domain == "arm3d_reach_rgb":
            return 4
        if self.domain == "arm3d_pickplace_rgb":
            return 5
        raise ValueError(f"Unknown visual domain: {self.domain}")

    @property
    def proprio_dim(self) -> int:
        if self.domain == "pushcube_rgb":
            return 4   # [px, py, pvx/2, pvy/2] (NO cube/goal coords!)
        return 17      # [sin(q0..3), cos(q0..3), qv0..3/4, fl, fr, ee_xyz] (NO cube/goal coords!)

    @property
    def effective_max_steps(self) -> int:
        if self.max_steps is not None:
            return int(self.max_steps)
        if self.domain == "pushcube_rgb":
            return 65
        if self.domain == "arm3d_reach_rgb":
            return 45
        return 75


@dataclass
class VisualEpisode:
    """Unified real-RGB ``uint8[T, 64, 64, 3]`` + robot-only proprioception episode."""

    env_name: str                      # "visual_pushcube_occluded", ...
    domain: str                        # "pushcube_rgb", "arm3d_reach_rgb", "arm3d_pickplace_rgb"
    rgb_seq: np.ndarray                # uint8[T_hist, H, W, 3] viewing + occluded live motion
    proprio_seq: np.ndarray            # float32[T_hist, proprio_dim] robot-only proprioception
    hist_actions: np.ndarray           # float32[T_hist - 1, action_dim] live actions during delay
    goal_rgb: np.ndarray               # uint8[H, W, 3] neutral occluded goal reference (ZERO leakage!)
    nav_rgb: np.ndarray                # uint8[T_nav + 1, H, W, 3] closed-loop manipulation frames
    nav_proprio: np.ndarray            # float32[T_nav + 1, proprio_dim]
    nav_actions: np.ndarray            # float32[T_nav, action_dim]
    prev_action: np.ndarray            # float32[action_dim]
    first_action_target: np.ndarray    # float32[action_dim]
    regime: int                        # +1 Left target vs -1 Right target
    init_qpos: np.ndarray              # exact MuJoCo qpos at decision step (t = T_hist - 1)
    init_qvel: np.ndarray              # exact MuJoCo qvel at decision step
    goal_xyz: np.ndarray               # float32[3] diagnostic ground-truth target (NEVER fed to model)
    env_params: Dict[str, float]       # per-episode randomized geometry & mild physics jitter
    task_id: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


def record_key_visual(ep: VisualEpisode) -> tuple:
    """Exact content-based episode deduplication key."""

    def _enc(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return v.dtype.str, v.shape, v.tobytes()
        if isinstance(v, dict):
            return tuple((k, _enc(val)) for k, val in sorted(v.items()))
        if isinstance(v, (list, tuple)):
            return tuple(_enc(x) for x in v)
        return v

    return tuple(_enc(getattr(ep, f.name)) for f in fields(ep))


def audit_visual_integrity(
    train_eps: Sequence[VisualEpisode],
    eval_eps: Sequence[VisualEpisode],
    *,
    require_unique_paths: bool = True,
    min_rgb_std: float = 15.0,
) -> Dict[str, Any]:
    """Assert zero overlap, 100% unique visual/action paths, and genuine RGB diversity (``std > 15``)."""
    tr_keys = [record_key_visual(e) for e in train_eps]
    ev_keys = [record_key_visual(e) for e in eval_eps]
    tr_set = set(tr_keys)
    exact_overlap = sum(1 for k in ev_keys if k in tr_set)

    tr_paths = len({(e.nav_proprio.tobytes(), e.nav_actions.tobytes()) for e in train_eps})
    ev_paths = len({(e.nav_proprio.tobytes(), e.nav_actions.tobytes()) for e in eval_eps})

    all_eps = list(train_eps) + list(eval_eps)
    rgb_stds = [float(e.rgb_seq.astype(np.float32).std()) for e in all_eps]
    min_std = min(rgb_stds) if rgb_stds else 0.0
    mean_std = float(np.mean(rgb_stds)) if rgb_stds else 0.0

    for e in all_eps:
        assert e.rgb_seq.dtype == np.uint8 and e.rgb_seq.ndim == 4 and e.rgb_seq.shape[-1] == 3
        assert e.goal_rgb.dtype == np.uint8 and e.goal_rgb.ndim == 3 and e.goal_rgb.shape[-1] == 3
        assert np.isfinite(e.proprio_seq).all() and np.isfinite(e.nav_proprio).all()
        assert np.isfinite(e.nav_actions).all()

    assert exact_overlap == 0, f"Visual integrity violation: exact_overlap={exact_overlap} > 0!"
    assert len(tr_set) == len(train_eps), f"Duplicate train episodes: {len(tr_set)}/{len(train_eps)}"
    assert len(set(ev_keys)) == len(eval_eps), f"Duplicate eval episodes: {len(set(ev_keys))}/{len(eval_eps)}"
    assert min_std > min_rgb_std, f"Blank/low-contrast RGB detected: min_std={min_std:.2f} <= {min_rgb_std}"
    if require_unique_paths:
        assert tr_paths == len(train_eps), f"Non-unique train visual paths: {tr_paths}/{len(train_eps)}"
        assert ev_paths == len(eval_eps), f"Non-unique eval visual paths: {ev_paths}/{len(eval_eps)}"

    return {
        "train_count": len(train_eps),
        "eval_count": len(eval_eps),
        "exact_overlap": exact_overlap,
        "unique_train_paths": tr_paths,
        "unique_eval_paths": ev_paths,
        "min_rgb_std": min_std,
        "mean_rgb_std": mean_std,
        "integrity_passed": True,
    }


# ---------------------------------------------------------------------------
# Visual Env 1: VisualPushCubeOccludedEnv (Real MuJoCo 64x64 + Physical Curtain)
# ---------------------------------------------------------------------------


def _build_visual_pushcube_xml(
    *,
    cube_mass: float = 0.60,
    floor_friction: float = 0.45,
    pusher_damping: float = 4.5,
    pusher_gear: float = 18.0,
) -> str:
    return f"""
<mujoco model="mqr_jepa_visual_pushcube_v3">
  <option timestep="0.01" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual>
    <headlight diffuse="0.78 0.78 0.78" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.80 0.82 0.86" rgb2="0.64 0.68 0.74"
             width="256" height="256" mark="edge" markrgb="0.45 0.48 0.54"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="6 6" specular="0.1" shininess="0.15"/>
  </asset>
  <worldbody>
    <light name="overhead" pos="0.0 -0.2 1.8" dir="0 0.1 -1" diffuse="0.88 0.88 0.88"/>
    <camera name="cam_main" pos="0.00 -1.05 1.35" xyaxes="1.0 0.0 0.0 0.0 0.78 0.63" fovy="48"/>

    <geom name="floor" type="plane" size="1.5 1.5 0.05" pos="0 0 0" material="floor_mat"
          friction="{floor_friction:.4f} 0.005 0.0001" priority="1"
          solref="0.015 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
    <geom name="w_left"   type="box" size="0.03 0.92 0.09" pos="-0.92  0.00 0.07" rgba="0.24 0.27 0.32 1" contype="1" conaffinity="1"/>
    <geom name="w_right"  type="box" size="0.03 0.92 0.09" pos=" 0.92  0.00 0.07" rgba="0.24 0.27 0.32 1" contype="1" conaffinity="1"/>
    <geom name="w_top"    type="box" size="0.92 0.03 0.09" pos=" 0.00  0.92 0.07" rgba="0.24 0.27 0.32 1" contype="1" conaffinity="1"/>
    <geom name="w_bottom" type="box" size="0.92 0.03 0.09" pos=" 0.00 -0.92 0.07" rgba="0.24 0.27 0.32 1" contype="1" conaffinity="1"/>

    <!-- Candidate goal pads (neutral floor rings always visible for spatial grounding) -->
    <geom name="bin_left_ring"  type="cylinder" size="0.13 0.004" pos="-0.36 0.30 0.004" rgba="0.52 0.54 0.58 1" contype="0" conaffinity="0"/>
    <geom name="bin_right_ring" type="cylinder" size="0.13 0.004" pos=" 0.36 0.30 0.004" rgba="0.52 0.54 0.58 1" contype="0" conaffinity="0"/>

    <!-- High-contrast 3D cue indicator beacons separated by >=10px (zero 4x4 pooling bleed!) -->
    <geom name="cue_pad_left"  type="box" size="0.12 0.08 0.08" pos="-0.52 0.62 0.08" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>
    <geom name="cue_gate_lamp" type="box" size="0.12 0.08 0.08" pos=" 0.00 0.62 0.08" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>
    <geom name="cue_pad_right" type="box" size="0.12 0.08 0.08" pos=" 0.52 0.62 0.08" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>

    <!-- Real physical opaque occluder curtain enclosing top, front & sides of cue strip (0px leak when closed!) -->
    <body name="curtain_body" pos="0.0 0.62 0.20">
      <joint name="j_curtain" type="slide" axis="0 -1 0" range="-0.10 0.80"/>
      <geom name="curtain_plate" type="box" size="0.78 0.18 0.115" pos="0.0 0.65 -0.085"
            rgba="0.18 0.20 0.24 1.0" contype="0" conaffinity="0"/>
      <geom name="distractor_bar" type="box" size="0.68 0.11 0.030" pos="0.0 0.65 0.035"
            rgba="0.42 0.45 0.50 1.0" contype="0" conaffinity="0"/>
    </body>

    <body name="pusher" pos="0 0 0.055">
      <joint name="pusher_x" type="slide" axis="1 0 0" damping="{pusher_damping:.4f}"/>
      <joint name="pusher_y" type="slide" axis="0 1 0" damping="{pusher_damping:.4f}"/>
      <geom name="pusher_geom" type="cylinder" size="0.065 0.048" mass="1.5"
            rgba="0.92 0.26 0.18 1.0" friction="0.12 0.005 0.0001"
            solref="0.015 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
    </body>
    <body name="cube" pos="0 0 0.055">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.090 0.090 0.055" mass="{cube_mass:.4f}"
            rgba="0.14 0.80 0.34 1.0" friction="0.20 0.005 0.0001"
            solref="0.015 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_px" joint="pusher_x" gear="{pusher_gear:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_py" joint="pusher_y" gear="{pusher_gear:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class VisualPushCubeOccludedEnv:
    """Real MuJoCo 3.3.7 ``64x64x3`` RGB occluded planar cube manipulation environment."""

    def __init__(self, config: VisualBenchmarkV3Config | None = None) -> None:
        self.cfg = config or VisualBenchmarkV3Config(domain="pushcube_rgb")
        self._renderer: Optional[mujoco.Renderer] = None
        self.goal_xyz = np.array([-0.36, 0.30, 0.055], dtype=np.float32)
        self.regime = 1
        self._curtain_closed = True
        self._build_model(cube_mass=0.60, floor_friction=0.45, pusher_damping=4.5, pusher_gear=18.0)

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def __del__(self) -> None:
        self._close_renderer()

    def _build_model(self, *, cube_mass: float, floor_friction: float, pusher_damping: float, pusher_gear: float) -> None:
        self._close_renderer()
        xml = _build_visual_pushcube_xml(
            cube_mass=cube_mass, floor_friction=floor_friction,
            pusher_damping=pusher_damping, pusher_gear=pusher_gear,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.j_curtain_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_curtain")])
        self.j_px_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x")])
        self.j_py_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_y")])
        self.j_px_v = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x")])
        self.j_py_v = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_y")])
        self.cube_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])
        self.gid_pad_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_pad_left")
        self.gid_pad_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_pad_right")
        self.gid_lamp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_gate_lamp")
        self.gid_bar = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "distractor_bar")
        self.gid_cube = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.gid_pusher = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
        self.gid_floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._base_cube_mass = float(self.model.body_mass[self.cube_body_id])
        self._base_cube_inertia = self.model.body_inertia[self.cube_body_id].copy()
        self.wall_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, w) for w in ("w_left", "w_right", "w_top", "w_bottom")
        }

    def set_visual_state(
        self,
        *,
        pad_l_rgba: np.ndarray,
        pad_r_rgba: np.ndarray,
        lamp_rgba: np.ndarray,
        curtain_closed: float,
        bar_rgba: np.ndarray,
    ) -> None:
        """Update real physical curtain joint position & indicator beacon colors before rendering."""
        self.model.geom_rgba[self.gid_pad_l] = pad_l_rgba
        self.model.geom_rgba[self.gid_pad_r] = pad_r_rgba
        self.model.geom_rgba[self.gid_lamp] = lamp_rgba
        self.model.geom_rgba[self.gid_bar] = bar_rgba
        # Curtain joint slides along -Y: q=0.0 => parked off-screen (+0.65m behind rim); q=0.65 => directly over cue strip!
        self._curtain_closed = bool(curtain_closed > 0.5)
        self.data.qpos[self.j_curtain_q] = 0.65 * float(curtain_closed)
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        *,
        pusher_xy: Sequence[float] = (0.0, -0.25),
        cube_xy: Sequence[float] = (0.0, -0.02),
        goal_xyz: Optional[Sequence[float]] = None,
        regime: int = 1,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        ep = env_params or {}
        self.regime = int(regime)
        if goal_xyz is not None:
            self.goal_xyz = np.asarray(goal_xyz, dtype=np.float32).reshape(3)
        else:
            self.goal_xyz = np.array([-0.36 if regime > 0 else 0.36, 0.30, 0.055], dtype=np.float32)

        # Mutate per-episode physics in-place (keeps EGL Renderer alive -> 30x faster!)
        c_mass = float(ep.get("cube_mass", 0.60))
        m_ratio = c_mass / max(self._base_cube_mass, 1e-6)
        self.model.body_mass[self.cube_body_id] = c_mass
        self.model.body_inertia[self.cube_body_id] = self._base_cube_inertia * m_ratio
        self.model.geom_friction[self.gid_floor, 0] = float(ep.get("floor_friction", 0.45))
        p_damp = float(ep.get("pusher_damping", 4.5))
        self.model.dof_damping[self.j_px_v] = p_damp
        self.model.dof_damping[self.j_py_v] = p_damp
        p_gear = float(ep.get("pusher_gear", 18.0))
        self.model.actuator_gear[0, 0] = p_gear
        self.model.actuator_gear[1, 0] = p_gear
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setConst(self.model, self.data)
        if qpos is not None:
            self.data.qpos[: len(qpos)] = np.asarray(qpos, dtype=np.float64)
            if qvel is not None:
                self.data.qvel[: len(qvel)] = np.asarray(qvel, dtype=np.float64)
        else:
            self.data.qpos[self.j_px_q] = float(pusher_xy[0])
            self.data.qpos[self.j_py_q] = float(pusher_xy[1])
            self.data.qpos[self.cube_q : self.cube_q + 3] = [float(cube_xy[0]), float(cube_xy[1]), 0.055]
            self.data.qpos[self.cube_q + 3 : self.cube_q + 7] = [1.0, 0.0, 0.0, 0.0]

        self.set_visual_state(
            pad_l_rgba=RGBA_NEUTRAL,
            pad_r_rgba=RGBA_NEUTRAL,
            lamp_rgba=RGBA_NEUTRAL,
            curtain_closed=1.0,
            bar_rgba=RGBA_NEUTRAL,
        )
        return self.get_proprio()

    def get_proprio(self) -> np.ndarray:
        """Strictly pusher proprioception ``[px, py, pvx/2, pvy/2]`` (ZERO cube/goal state!)."""
        return np.array(
            [
                float(self.data.qpos[self.j_px_q]),
                float(self.data.qpos[self.j_py_q]),
                float(self.data.qvel[self.j_px_v]) / 2.0,
                float(self.data.qvel[self.j_py_v]) / 2.0,
            ],
            dtype=np.float32,
        )

    def render_rgb(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        w = int(width or self.cfg.width)
        h = int(height or self.cfg.height)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._renderer.update_scene(self.data, camera="cam_main")
        return self._renderer.render().copy()

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        self.data.ctrl[0] = a[0]
        self.data.ctrl[1] = a[1]
        curtain_q_hold = float(self.data.qpos[self.j_curtain_q])
        hit_wall = False
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
            self.data.qpos[self.j_curtain_q] = curtain_q_hold
            for ci in range(int(self.data.ncon)):
                c = self.data.contact[ci]
                if (int(c.geom1) in self.wall_ids or int(c.geom2) in self.wall_ids) and (
                    int(c.geom1) in (self.gid_cube, self.gid_pusher) or int(c.geom2) in (self.gid_cube, self.gid_pusher)
                ):
                    hit_wall = True
        cxy = self.data.qpos[self.cube_q : self.cube_q + 2].astype(np.float32)
        dist = float(np.linalg.norm(cxy - self.goal_xyz[:2]))
        reached = bool(dist <= 0.125 and not hit_wall)
        return self.get_proprio(), {
            "goal_dist": dist,
            "reached": reached,
            "lifted": False,
            "hit_wall": hit_wall,
            "hit_barrier": False,
            "contact_violation": hit_wall,
        }

    def expert_action(self) -> np.ndarray:
        px = float(self.data.qpos[self.j_px_q])
        py = float(self.data.qpos[self.j_py_q])
        pvx = float(self.data.qvel[self.j_px_v])
        pvy = float(self.data.qvel[self.j_py_v])
        cxy = self.data.qpos[self.cube_q : self.cube_q + 2]
        p = np.array([px, py], dtype=np.float64)
        v = np.array([pvx, pvy], dtype=np.float64)
        to_g = self.goal_xyz[:2].astype(np.float64) - cxy
        dist = float(np.linalg.norm(to_g))
        dir_g = to_g / max(dist, 1e-5)
        behind = cxy - dir_g * 0.175
        rel = p - cxy
        along = float(np.dot(rel, dir_g))
        perp = float(np.linalg.norm(rel - along * dir_g))
        if along > -0.04 or perp > 0.055:
            # Swing cleanly behind cube along push axis
            side = np.array([-dir_g[1], dir_g[0]])
            s_sign = 1.0 if float(np.dot(rel, side)) >= 0.0 else -1.0
            wp = (cxy - dir_g * 0.16 + s_sign * side * 0.22) if along > -0.02 else behind
            des = 4.2 * (wp - p) - 0.65 * v
        else:
            wp = cxy + dir_g * min(0.14, dist + 0.04)
            des = 4.4 * (wp - p) - 0.70 * v
        return np.clip(des, -1.0, 1.0).astype(np.float32)

    def rollout_visual_policy(
        self,
        episode: VisualEpisode,
        policy_fn: Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray],
        *,
        render_steps: bool = True,
    ) -> Dict[str, Any]:
        """Run live closed-loop real-RGB rollout with physical curtain closed."""
        prop = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xyz=episode.goal_xyz,
            regime=episode.regime,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        reached = False
        coll = False
        final_dist = 999.0
        steps_taken = 0
        blank_rgb = np.zeros((self.cfg.height, self.cfg.width, 3), dtype=np.uint8)
        for step in range(self.cfg.effective_max_steps):
            rgb = self.render_rgb() if render_steps else blank_rgb
            act = np.asarray(policy_fn(rgb, prop, step, prev_a), dtype=np.float32)
            prop, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            coll = coll or bool(info["contact_violation"])
            final_dist = float(info["goal_dist"])
            if info["reached"] and not coll:
                reached = True
                break
        ok = bool(reached and not coll)
        return {
            "success": ok,
            "reached": ok,
            "lifted": False,
            "collided": bool(coll),
            "contact_violation": bool(coll),
            "final_dist": float(final_dist),
            "steps": int(steps_taken),
        }


# ---------------------------------------------------------------------------
# Visual Envs 2 & 3: VisualArm3D (Reach-Occluded & PickPlace-Occluded, 64x64)
# ---------------------------------------------------------------------------


def _build_visual_arm3d_xml(
    *,
    has_cube: bool,
    has_barrier: bool,
    cube_mass: float = 0.08,
    table_friction: float = 0.55,
    grip_friction: float = 1.80,
) -> str:
    barrier_xml = ""
    if has_barrier:
        barrier_xml = """
    <geom name="barrier_geom" type="box" size="0.018 0.11 0.032" pos="0.0 0.05 0.032"
          rgba="0.82 0.24 0.20 1.0" contype="1" conaffinity="1"/>"""

    cube_xml = ""
    if has_cube:
        ch = ARM3D_CUBE_HALF
        cube_xml = f"""
    <body name="cube" pos="0.0 0.04 {ch:.4f}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{ch:.4f} {ch:.4f} {ch:.4f}" mass="{cube_mass:.4f}"
            rgba="0.16 0.80 0.36 1.0" condim="4"
            friction="{table_friction:.4f} 0.02 0.002"
            solref="0.014 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
    </body>"""

    return f"""
<mujoco model="mqr_jepa_visual_arm3d_v3">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" iterations="40"/>
  <visual>
    <headlight diffuse="0.76 0.76 0.76" ambient="0.36 0.36 0.36" specular="0.16 0.16 0.16"/>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="0.82 0.84 0.88" rgb2="0.68 0.71 0.76"
             width="256" height="256" mark="edge" markrgb="0.45 0.48 0.55"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" specular="0.12" shininess="0.18"/>
  </asset>
  <worldbody>
    <light name="top_light" pos="0.10 0.15 1.25" dir="-0.05 -0.10 -1.0" diffuse="0.88 0.88 0.88"/>
    <camera name="cam_main" pos="0.00 -0.52 0.56" xyaxes="1.0 0.0 0.0 0.0 0.74 0.67" fovy="52"/>

    <geom name="table_geom" type="box" size="0.65 0.65 0.025" pos="0 0 -0.025"
          material="table_mat" condim="4" friction="{table_friction:.4f} 0.01 0.001" priority="1"
          solref="0.010 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>

    <!-- Symmetric neutral Left/Right candidate pads visible on tabletop -->
    <geom name="pad_ring_left"  type="cylinder" size="0.052 0.003" pos="-0.15 0.06 0.003" rgba="0.50 0.52 0.56 1" contype="0" conaffinity="0"/>
    <geom name="pad_ring_right" type="cylinder" size="0.052 0.003" pos=" 0.15 0.06 0.003" rgba="0.50 0.52 0.56 1" contype="0" conaffinity="0"/>

    <!-- High-contrast 3D visual indicator wall behind workspace (occluded by physical sliding curtain at t >= t_vis!) -->
    <geom name="cue_pad_left"  type="box" size="0.075 0.035 0.055" pos="-0.17 0.25 0.065" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>
    <geom name="cue_gate_lamp" type="box" size="0.065 0.035 0.055" pos=" 0.00 0.25 0.065" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>
    <geom name="cue_pad_right" type="box" size="0.075 0.035 0.055" pos=" 0.17 0.25 0.065" rgba="0.42 0.45 0.50 1" contype="0" conaffinity="0"/>

    <!-- Real opaque physical sliding occluder curtain (q=0 off-screen, q=0.345 encloses all 3 cues with 0px leak!) -->
    <body name="curtain_body" pos="0.0 0.205 0.44">
      <joint name="j_curtain" type="slide" axis="0 0 -1" range="-0.10 0.45"/>
      <geom name="curtain_plate" type="box" size="0.38 0.030 0.115" pos="0 0 0"
            rgba="0.16 0.18 0.22 1.0" contype="0" conaffinity="0"/>
      <geom name="distractor_bar" type="box" size="0.32 0.020 0.068" pos="0 -0.022 0.0"
            rgba="0.42 0.45 0.50 1.0" contype="0" conaffinity="0"/>
    </body>

    {barrier_xml}
    {cube_xml}

    <body name="pedestal" pos="0.0 {ARM3D_BASE_Y:.4f} 0.0">
      <geom name="base_col" type="cylinder" size="0.048 0.070" pos="0 0 0.070"
            rgba="0.24 0.27 0.34 1.0" contype="0" conaffinity="0"/>
      <body name="yaw_body" pos="0 0 {ARM3D_BASE_Z:.4f}">
        <joint name="j_yaw" type="hinge" axis="0 0 1" range="-1.45 1.45" damping="2.2" armature="0.04"/>
        <geom name="shoulder_hub" type="sphere" size="0.036" pos="0 0 0" rgba="0.20 0.38 0.72 1.0" mass="0.30" contype="0" conaffinity="0"/>
        <body name="upper_arm" pos="0 0 0">
          <joint name="j_shoulder" type="hinge" axis="-1 0 0" range="-0.45 1.85" damping="2.5" armature="0.04"/>
          <geom name="upper_link_geom" type="capsule" fromto="0 0 0 0 0 {ARM3D_L1:.4f}" size="0.024"
                rgba="0.22 0.45 0.84 1.0" mass="0.35" contype="1" conaffinity="1"/>
          <body name="forearm" pos="0 0 {ARM3D_L1:.4f}">
            <joint name="j_elbow" type="hinge" axis="-1 0 0" range="-0.35 2.45" damping="2.0" armature="0.04"/>
            <geom name="elbow_hub" type="sphere" size="0.028" pos="0 0 0" rgba="0.92 0.46 0.14 1.0" mass="0.15" contype="0" conaffinity="0"/>
            <geom name="forearm_link_geom" type="capsule" fromto="0 0 0 0 0 {ARM3D_L2:.4f}" size="0.020"
                  rgba="0.92 0.46 0.14 1.0" mass="0.25" contype="1" conaffinity="1"/>
            <body name="wrist" pos="0 0 {ARM3D_L2:.4f}">
              <joint name="j_wrist" type="hinge" axis="-1 0 0" range="-2.50 2.50" damping="1.4" armature="0.03"/>
              <geom name="wrist_hub" type="sphere" size="0.022" pos="0 0 0" rgba="0.22 0.24 0.28 1.0" mass="0.10" contype="0" conaffinity="0"/>
              <geom name="palm_geom" type="box" size="0.056 0.015 0.010" pos="0 0 0.028" rgba="0.22 0.24 0.28 1.0" mass="0.12" contype="0" conaffinity="0"/>
              <site name="ee_site" pos="0 0 {ARM3D_L3:.4f}" size="0.012" rgba="0.95 0.20 0.55 1.0"/>
              <body name="finger_l" pos="0.014 0 0.078">
                <joint name="j_finger_l" type="slide" axis="1 0 0" range="0.0 0.044" damping="6.0" armature="0.02"/>
                <geom name="finger_l_geom" type="box" size="0.008 0.014 0.030" pos="0 0 0"
                      rgba="0.14 0.15 0.18 1.0" mass="0.08" condim="4"
                      friction="{grip_friction:.4f} 0.04 0.006" priority="2"
                      solref="0.014 1" solimp="0.96 0.99 0.001" contype="1" conaffinity="1"/>
              </body>
              <body name="finger_r" pos="-0.014 0 0.078">
                <joint name="j_finger_r" type="slide" axis="-1 0 0" range="0.0 0.044" damping="6.0" armature="0.02"/>
                <geom name="finger_r_geom" type="box" size="0.008 0.014 0.030" pos="0 0 0"
                      rgba="0.14 0.15 0.18 1.0" mass="0.08" condim="4"
                      friction="{grip_friction:.4f} 0.04 0.006" priority="2"
                      solref="0.014 1" solimp="0.96 0.99 0.001" contype="1" conaffinity="1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_yaw"      joint="j_yaw"      gear="16.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_shoulder" joint="j_shoulder" gear="24.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_elbow"    joint="j_elbow"    gear="18.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_wrist"    joint="j_wrist"    gear="10.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_finger_l" joint="j_finger_l" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_finger_r" joint="j_finger_r" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class VisualArm3DOccludedEnv:
    """Real MuJoCo 3.3.7 ``64x64x3`` RGB occluded 3D Arm (Reach & PickPlace with physical curtain)."""

    def __init__(self, config: VisualBenchmarkV3Config | None = None) -> None:
        self.cfg = config or VisualBenchmarkV3Config(domain="arm3d_reach_rgb")
        self.is_pick = self.cfg.domain == "arm3d_pickplace_rgb"
        self.has_cube = self.is_pick
        self.has_barrier = not self.is_pick
        self._renderer: Optional[mujoco.Renderer] = None
        self.goal_xyz = np.array([-0.15, 0.06, ARM3D_CUBE_HALF if self.is_pick else 0.09], dtype=np.float32)
        self.regime = 1
        self._ep_lifted = False
        self._ep_grasped = False
        self._ep_max_cube_z = 0.0
        self._expert_stage = 0
        self._build_model(cube_mass=0.08, table_friction=0.55, grip_friction=1.80)

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def __del__(self) -> None:
        self._close_renderer()

    def _build_model(self, *, cube_mass: float, table_friction: float, grip_friction: float) -> None:
        self._close_renderer()
        xml = _build_visual_arm3d_xml(
            has_cube=self.has_cube, has_barrier=self.has_barrier,
            cube_mass=cube_mass, table_friction=table_friction, grip_friction=grip_friction,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
        self.finger_l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_l_geom")
        self.finger_r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_r_geom")
        self.arm_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("upper_link_geom", "forearm_link_geom", "finger_l_geom", "finger_r_geom")
        }
        self.cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom") if self.has_cube else -1
        self.barrier_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "barrier_geom") if self.has_barrier else -1
        self.gid_pad_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_pad_left")
        self.gid_pad_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_pad_right")
        self.gid_lamp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cue_gate_lamp")
        self.gid_bar = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "distractor_bar")
        self.j_curtain_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_curtain")])
        self.j_yaw_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")])
        self.j_fl_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l")])
        self.j_fr_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_r")])
        self.j_yaw_v = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")])
        self.cube_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]) if self.has_cube else -1
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube") if self.has_cube else -1
        self._base_cube_mass = float(self.model.body_mass[self.cube_body_id]) if self.has_cube else 0.08
        self._base_cube_inertia = self.model.body_inertia[self.cube_body_id].copy() if self.has_cube else np.ones(3)

    def set_visual_state(
        self,
        *,
        pad_l_rgba: np.ndarray,
        pad_r_rgba: np.ndarray,
        lamp_rgba: np.ndarray,
        curtain_closed: float,
        bar_rgba: np.ndarray,
    ) -> None:
        self.model.geom_rgba[self.gid_pad_l] = pad_l_rgba
        self.model.geom_rgba[self.gid_pad_r] = pad_r_rgba
        self.model.geom_rgba[self.gid_lamp] = lamp_rgba
        self.model.geom_rgba[self.gid_bar] = bar_rgba
        # Curtain drops down along -Z from z=0.42 -> z=0.075 covering all 3 cue boxes!
        self.data.qpos[self.j_curtain_q] = 0.345 * float(curtain_closed)
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        *,
        arm_qpos: Optional[Sequence[float]] = None,
        cube_xy: Sequence[float] = (0.0, 0.04),
        goal_xyz: Optional[Sequence[float]] = None,
        regime: int = 1,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        ep = env_params or {}
        self.regime = int(regime)
        if goal_xyz is not None:
            self.goal_xyz = np.asarray(goal_xyz, dtype=np.float32).reshape(3)
        else:
            self.goal_xyz = np.array([-0.15 if regime > 0 else 0.15, 0.06, ARM3D_CUBE_HALF if self.is_pick else 0.09], dtype=np.float32)

        sh = ARM3D_SHIFTS.get(self.cfg.shift_name, {})
        c_mass = float(ep.get("cube_mass", sh.get("cube_mass", 0.08)))
        t_fric = float(ep.get("table_friction", sh.get("table_friction", 0.55)))
        g_fric = float(ep.get("grip_friction", sh.get("grip_friction", 1.80)))
        self.model.geom_friction[self.table_geom_id, 0] = t_fric
        self.model.geom_friction[self.finger_l_id, 0] = g_fric
        self.model.geom_friction[self.finger_r_id, 0] = g_fric
        if self.has_cube and self.cube_body_id >= 0:
            m_ratio = c_mass / max(self._base_cube_mass, 1e-6)
            self.model.body_mass[self.cube_body_id] = c_mass
            self.model.body_inertia[self.cube_body_id] = self._base_cube_inertia * m_ratio
            self.model.geom_friction[self.cube_geom_id, 0] = t_fric
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setConst(self.model, self.data)
        if qpos is not None:
            self.data.qpos[: len(qpos)] = np.asarray(qpos, dtype=np.float64)
            if qvel is not None:
                self.data.qvel[: len(qvel)] = np.asarray(qvel, dtype=np.float64)
        else:
            q0 = arm3d_analytical_ik((0.0, 0.03, 0.15)) if arm_qpos is None else np.asarray(arm_qpos, dtype=np.float64)
            self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4] = q0
            f0 = 0.038 if self.is_pick else 0.002
            self.data.qpos[self.j_fl_q] = f0
            self.data.qpos[self.j_fr_q] = f0
            if self.has_cube:
                self.data.qpos[self.cube_q : self.cube_q + 3] = [float(cube_xy[0]), float(cube_xy[1]), ARM3D_CUBE_HALF]
                self.data.qpos[self.cube_q + 3 : self.cube_q + 7] = [1.0, 0.0, 0.0, 0.0]

        self.set_visual_state(
            pad_l_rgba=RGBA_NEUTRAL, pad_r_rgba=RGBA_NEUTRAL, lamp_rgba=RGBA_NEUTRAL,
            curtain_closed=1.0, bar_rgba=RGBA_NEUTRAL,
        )
        self._ep_lifted = False
        self._ep_grasped = False
        self._ep_max_cube_z = float(self.cube_xyz()[2]) if self.has_cube else 0.0
        self._expert_stage = 0
        return self.get_proprio()

    def ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].astype(np.float32).copy()

    def cube_xyz(self) -> np.ndarray:
        if not self.has_cube:
            return np.zeros(3, dtype=np.float32)
        return self.data.qpos[self.cube_q : self.cube_q + 3].astype(np.float32).copy()

    def get_proprio(self) -> np.ndarray:
        """Strictly robot-internal proprioception ``[17]`` (ZERO cube/goal/regime state!)."""
        q = self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4]
        qv = self.data.qvel[self.j_yaw_v : self.j_yaw_v + 4]
        fl = float(self.data.qpos[self.j_fl_q]) / 0.044
        fr = float(self.data.qpos[self.j_fr_q]) / 0.044
        ee = self.ee_xyz()
        return np.concatenate([np.sin(q), np.cos(q), qv / 4.0, [fl, fr], ee.astype(np.float64)], axis=0).astype(np.float32)

    def render_rgb(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        w = int(width or self.cfg.width)
        h = int(height or self.cfg.height)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._renderer.update_scene(self.data, camera="cam_main")
        return self._renderer.render().copy()

    def _inspect_contacts(self) -> Dict[str, Any]:
        hit_barrier = False
        hit_table = False
        fl_c = fr_c = False
        g_force = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = (g1, g2)
            if self.has_barrier and self.barrier_geom_id in pair and (g1 in self.arm_geom_ids or g2 in self.arm_geom_ids):
                hit_barrier = True
            if self.table_geom_id in pair:
                other = g2 if g1 == self.table_geom_id else g1
                if other in self.arm_geom_ids and other not in (self.finger_l_id, self.finger_r_id):
                    hit_table = True
            if self.has_cube and self.cube_geom_id in pair:
                other = g2 if g1 == self.cube_geom_id else g1
                if other in (self.finger_l_id, self.finger_r_id):
                    mujoco.mj_contactForce(self.model, self.data, ci, cf)
                    fn = float(abs(cf[0]))
                    if fn > 0.05:
                        g_force += fn
                        if other == self.finger_l_id:
                            fl_c = True
                        else:
                            fr_c = True
        return {"hit_barrier": hit_barrier, "hit_table": hit_table, "bilateral_grasp": bool(fl_c and fr_c), "grip_force": g_force}

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        self.data.ctrl[:4] = a[:4]
        u_grip = -float(a[4]) if (self.is_pick and len(a) >= 5) else -0.35
        self.data.ctrl[4] = u_grip
        self.data.ctrl[5] = u_grip
        curtain_hold = float(self.data.qpos[self.j_curtain_q])

        hit_barrier = hit_table = bilateral = False
        for _ in range(6):
            mujoco.mj_step(self.model, self.data)
            self.data.qpos[self.j_curtain_q] = curtain_hold
            ci = self._inspect_contacts()
            hit_barrier = hit_barrier or ci["hit_barrier"]
            hit_table = hit_table or ci["hit_table"]
            bilateral = bilateral or ci["bilateral_grasp"]

        ee = self.ee_xyz()
        c = self.cube_xyz()
        if self.has_cube:
            cz = float(c[2])
            self._ep_max_cube_z = max(self._ep_max_cube_z, cz)
            if bilateral:
                self._ep_grasped = True
            if cz >= ARM3D_CUBE_HALF + 0.040 and (bilateral or self._ep_grasped):
                self._ep_lifted = True

        if not self.is_pick:
            dist = float(np.linalg.norm(ee - self.goal_xyz))
            reached = bool(dist <= 0.055 and not hit_barrier)
            coll = bool(hit_barrier or hit_table)
        else:
            xy_dist = float(np.linalg.norm(c[:2] - self.goal_xyz[:2]))
            z_on_table = abs(float(c[2]) - ARM3D_CUBE_HALF) <= 0.032
            dist = float(np.linalg.norm(c - self.goal_xyz))
            off_tbl = bool(abs(c[0]) > 0.50 or abs(c[1]) > 0.50 or c[2] < -0.02)
            reached = bool(self._ep_lifted and xy_dist <= 0.060 and z_on_table and not off_tbl)
            coll = bool(off_tbl or hit_table)

        return self.get_proprio(), {
            "goal_dist": dist,
            "reached": reached,
            "lifted": bool(self._ep_lifted),
            "grasped": bool(self._ep_grasped),
            "max_cube_z": float(self._ep_max_cube_z),
            "hit_barrier": bool(hit_barrier),
            "hit_table": bool(hit_table),
            "contact_violation": bool(coll),
        }

    def _pd_to_xyz(self, target_xyz: Sequence[float], *, kp_scale: float = 1.1) -> np.ndarray:
        q_des = arm3d_analytical_ik(target_xyz)
        q_cur = self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4]
        qv_cur = self.data.qvel[self.j_yaw_v : self.j_yaw_v + 4]
        q_bias = self.data.qfrc_bias[self.j_yaw_v : self.j_yaw_v + 4]
        kp = np.array([22.0, 32.0, 24.0, 14.0], dtype=np.float64) * kp_scale
        kd = np.array([3.2, 4.5, 3.4, 2.0], dtype=np.float64)
        tau = kp * (q_des - q_cur) - kd * qv_cur + q_bias
        gears = np.array([16.0, 24.0, 18.0, 10.0], dtype=np.float64)
        return np.clip(tau / gears, -1.0, 1.0).astype(np.float32)

    def expert_action(self) -> np.ndarray:
        ee = self.ee_xyz()
        if not self.is_pick:
            # Reach cleanly over central barrier (height 0.064) to remembered Left/Right target!
            clear_z = 0.145
            if abs(ee[0]) < 0.09 and float(ee[2]) < clear_z - 0.015 and float(np.linalg.norm(ee[:2] - self.goal_xyz[:2])) > 0.06:
                wp = np.array([0.5 * (ee[0] + self.goal_xyz[0]), 0.5 * (ee[1] + self.goal_xyz[1]), clear_z], dtype=np.float64)
            else:
                wp = self.goal_xyz.astype(np.float64)
            return self._pd_to_xyz(wp, kp_scale=1.15)

        c = self.cube_xyz()
        c_xy = c[:2]
        g_xy = self.goal_xyz[:2]
        hover_z = ARM3D_CUBE_HALF + 0.095
        grasp_z = ARM3D_CUBE_HALF + 0.002
        ee_to_c_xy = float(np.linalg.norm(ee[:2] - c_xy))
        c_to_g_xy = float(np.linalg.norm(c_xy - g_xy))

        if self._expert_stage == 0:
            wp = np.array([float(c_xy[0]), float(c_xy[1]), 0.095], dtype=np.float64)
            a_grip = -0.85
            if ee_to_c_xy < 0.026 and abs(float(ee[2]) - 0.095) < 0.035:
                self._expert_stage = 1
        elif self._expert_stage == 1:
            wp = np.array([float(c_xy[0]), float(c_xy[1]), grasp_z], dtype=np.float64)
            a_grip = -0.75
            if ee_to_c_xy < 0.022 and float(ee[2]) <= grasp_z + 0.014:
                self._expert_stage = 2
        elif self._expert_stage == 2:
            wp = np.array([float(c_xy[0]), float(c_xy[1]), grasp_z], dtype=np.float64)
            a_grip = 1.0
            ci = self._inspect_contacts()
            if ci["bilateral_grasp"] and ci["grip_force"] > 0.5:
                self._expert_stage = 3
        elif self._expert_stage == 3:
            wp = np.array([float(c_xy[0]), float(c_xy[1]), hover_z], dtype=np.float64)
            a_grip = 1.0
            if float(c[2]) >= ARM3D_CUBE_HALF + 0.055:
                self._expert_stage = 4
            elif float(ee[2]) > 0.085 and float(c[2]) < ARM3D_CUBE_HALF + 0.010:
                self._expert_stage = 0
        elif self._expert_stage == 4:
            wp = np.array([float(g_xy[0]), float(g_xy[1]), hover_z], dtype=np.float64)
            a_grip = 1.0
            if c_to_g_xy < 0.032:
                self._expert_stage = 5
            elif float(c[2]) < ARM3D_CUBE_HALF + 0.012 and c_to_g_xy > 0.05:
                self._expert_stage = 0
        else:
            wp = np.array([float(g_xy[0]), float(g_xy[1]), ARM3D_CUBE_HALF + 0.008], dtype=np.float64)
            a_grip = -0.80 if float(c[2]) <= ARM3D_CUBE_HALF + 0.024 else 1.0

        a_arm = self._pd_to_xyz(wp, kp_scale=1.15)
        return np.concatenate([a_arm, np.array([a_grip], dtype=np.float32)], axis=0)

    def rollout_visual_policy(
        self,
        episode: VisualEpisode,
        policy_fn: Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray],
        *,
        render_steps: bool = True,
    ) -> Dict[str, Any]:
        """Run live closed-loop real-RGB 3D arm rollout with physical curtain closed."""
        prop = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xyz=episode.goal_xyz,
            regime=episode.regime,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        reached = lifted = grasped = coll = False
        final_dist = 999.0
        max_cz = 0.0
        steps_taken = 0
        blank_rgb = np.zeros((self.cfg.height, self.cfg.width, 3), dtype=np.uint8)
        for step in range(self.cfg.effective_max_steps):
            rgb = self.render_rgb() if render_steps else blank_rgb
            act = np.asarray(policy_fn(rgb, prop, step, prev_a), dtype=np.float32)
            prop, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            coll = coll or bool(info["contact_violation"])
            lifted = lifted or bool(info["lifted"])
            grasped = grasped or bool(info["grasped"])
            max_cz = max(max_cz, float(info["max_cube_z"]))
            final_dist = float(info["goal_dist"])
            if info["reached"] and not coll:
                reached = True
                break
        ok = bool(reached and not coll)
        return {
            "success": ok,
            "reached": ok,
            "lifted": bool(lifted),
            "grasped": bool(grasped),
            "max_cube_z": float(max_cz),
            "collided": bool(coll),
            "contact_violation": bool(coll),
            "final_dist": float(final_dist),
            "steps": int(steps_taken),
        }


# ---------------------------------------------------------------------------
# Factory, Dataset Generator, Unified Rollout & Pixel Saturation Gates
# ---------------------------------------------------------------------------


def make_visual_v3_env(config: VisualBenchmarkV3Config) -> VisualPushCubeOccludedEnv | VisualArm3DOccludedEnv:
    if config.domain == "pushcube_rgb":
        return VisualPushCubeOccludedEnv(config)
    if config.domain in ("arm3d_reach_rgb", "arm3d_pickplace_rgb"):
        return VisualArm3DOccludedEnv(config)
    raise ValueError(f"Unknown visual domain: {config.domain}")


def rollout_visual_episode(
    env: VisualPushCubeOccludedEnv | VisualArm3DOccludedEnv,
    episode: VisualEpisode,
    policy_fn: Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray],
    *,
    render_steps: bool = True,
) -> Dict[str, Any]:
    """Unified closed-loop real-RGB rollout dispatcher."""
    return env.rollout_visual_policy(episode, policy_fn, render_steps=render_steps)


def generate_visual_v3_dataset(
    seed: int,
    n_episodes: int,
    config: VisualBenchmarkV3Config | None = None,
) -> List[VisualEpisode]:
    """Generate ``n_episodes`` unique, real-RGB ``64x64x3`` occluded manipulation episodes."""
    cfg = config or VisualBenchmarkV3Config()
    env = make_visual_v3_env(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[VisualEpisode] = []
    t_hist = int(cfg.t_vis) + int(cfg.delay)

    # Render one neutral occluded reference goal frame (strictly regime-independent!)
    env.reset(regime=1)
    neutral_goal_rgb = env.render_rgb()

    for ep_i in range(int(n_episodes)):
        forced_reg = 1 if (ep_i % 2 == 0) else -1
        regime, schedule = _sample_visual_cue_schedule(
            rng, cfg.t_vis, cfg.delay, task_id=cfg.task_id, forced_regime=forced_reg
        )

        if isinstance(env, VisualPushCubeOccludedEnv):
            env_params = {
                "cube_mass": float(0.60 * rng.uniform(0.96, 1.04)),
                "floor_friction": float(0.45 * rng.uniform(0.96, 1.04)),
                "pusher_damping": float(4.5 * rng.uniform(0.96, 1.04)),
                "pusher_gear": float(18.0 * rng.uniform(0.97, 1.03)),
            }
            cx = float(rng.uniform(-0.05, 0.05))
            cy = float(rng.uniform(-0.04, 0.04))
            px0 = float(rng.uniform(-0.12, 0.12))
            py0 = float(rng.uniform(-0.32, -0.24))
            gx = (-0.36 if regime > 0 else 0.36) + float(rng.uniform(-0.025, 0.025))
            gy = 0.30 + float(rng.uniform(-0.025, 0.025))
            goal_xyz = np.array([gx, gy, 0.055], dtype=np.float32)
            env.reset(pusher_xy=(px0, py0), cube_xy=(cx, cy), goal_xyz=goal_xyz, regime=regime, env_params=env_params)

            # Live continuous regime-independent patrol behind cube during viewing + occluded delay!
            omega = float(rng.uniform(0.22, 0.45))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            p_stage_x = float(rng.uniform(-0.06, 0.06))
            p_stage_y = float(rng.uniform(-0.30, -0.25))

            rgb_frames, prop_frames, hist_acts = [], [], []
            for t in range(t_hist):
                pl, pr, lp, cq, bar = schedule[t]
                env.set_visual_state(pad_l_rgba=pl, pad_r_rgba=pr, lamp_rgba=lp, curtain_closed=cq, bar_rgba=bar)
                rgb_frames.append(env.render_rgb())
                prop_frames.append(env.get_proprio())
                if t < t_hist - 1:
                    frac = float(t + 1) / float(max(t_hist - 1, 1))
                    rx = p_stage_x + 0.14 * (1.0 - 0.5 * frac) * math.sin(omega * t + phase)
                    ry = p_stage_y + 0.06 * (1.0 - 0.5 * frac) * math.cos(omega * t + phase)
                    pr_cur = env.get_proprio()
                    a_t = np.clip(
                        np.array([3.2 * (rx - pr_cur[0]) - 0.6 * pr_cur[2], 3.2 * (ry - pr_cur[1]) - 0.6 * pr_cur[3]]),
                        -0.65, 0.65,
                    ).astype(np.float32)
                    hist_acts.append(a_t)
                    env.step_physics(a_t)
            env_name = "visual_pushcube_occluded"
        else:
            sh = ARM3D_SHIFTS.get(cfg.shift_name, {})
            env_params = {
                "cube_mass": float(sh.get("cube_mass", 0.08) * rng.uniform(0.96, 1.04)),
                "table_friction": float(sh.get("table_friction", 0.55) * rng.uniform(0.96, 1.04)),
                "grip_friction": float(sh.get("grip_friction", 1.80) * rng.uniform(0.96, 1.04)),
            }
            cx = float(rng.uniform(-0.035, 0.035))
            cy = float(rng.uniform(0.015, 0.075))
            gx = (-0.15 if regime > 0 else 0.15) + float(rng.uniform(-0.018, 0.018))
            gy = 0.06 + float(rng.uniform(-0.025, 0.025))
            gz = ARM3D_CUBE_HALF if env.is_pick else float(rng.uniform(0.075, 0.135))
            goal_xyz = np.array([gx, gy, gz], dtype=np.float32)
            s_xyz = (float(rng.uniform(-0.05, 0.05)), float(rng.uniform(0.00, 0.07)), float(rng.uniform(0.145, 0.175)))
            env.reset(arm_qpos=arm3d_analytical_ik(s_xyz), cube_xy=(cx, cy), goal_xyz=goal_xyz, regime=regime, env_params=env_params)

            # Live continuous regime-independent arm patrol above workspace during viewing + occluded delay!
            omega = float(rng.uniform(0.22, 0.45))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            sx0 = float(rng.uniform(-0.03, 0.03))
            sy0 = float(rng.uniform(0.01, 0.06))
            sz0 = float(rng.uniform(0.145, 0.170))

            rgb_frames, prop_frames, hist_acts = [], [], []
            for t in range(t_hist):
                pl, pr, lp, cq, bar = schedule[t]
                env.set_visual_state(pad_l_rgba=pl, pad_r_rgba=pr, lamp_rgba=lp, curtain_closed=cq, bar_rgba=bar)
                rgb_frames.append(env.render_rgb())
                prop_frames.append(env.get_proprio())
                if t < t_hist - 1:
                    frac = float(t + 1) / float(max(t_hist - 1, 1))
                    tx = sx0 + 0.045 * (1.0 - 0.4 * frac) * math.sin(omega * t + phase)
                    ty = sy0 + 0.030 * (1.0 - 0.4 * frac) * math.cos(omega * t + phase)
                    tz = sz0 + 0.018 * math.sin(0.7 * omega * t + phase)
                    a_arm = env._pd_to_xyz((tx, ty, tz), kp_scale=0.90)
                    a_t = np.concatenate([a_arm, np.array([-0.80], dtype=np.float32)]) if env.is_pick else a_arm
                    hist_acts.append(a_t)
                    env.step_physics(a_t)
            env_name = "visual_arm3d_pickplace_occluded" if env.is_pick else "visual_arm3d_reach_occluded"

        # Lock closed-curtain neutral visual state & exact MuJoCo decision state
        env.set_visual_state(
            pad_l_rgba=RGBA_NEUTRAL, pad_r_rgba=RGBA_NEUTRAL, lamp_rgba=RGBA_NEUTRAL,
            curtain_closed=1.0, bar_rgba=RGBA_NEUTRAL,
        )
        init_qpos = env.data.qpos.copy()
        init_qvel = env.data.qvel.copy()
        prev_a = hist_acts[-1].copy()

        nav_rgb = [env.render_rgb()]
        nav_prop = [env.get_proprio()]
        nav_acts: List[np.ndarray] = []
        reached = lifted = coll = False
        max_cz = 0.0
        for _ in range(cfg.effective_max_steps):
            a_exp = env.expert_action()
            p_nxt, info = env.step_physics(a_exp)
            nav_acts.append(a_exp.astype(np.float32))
            nav_rgb.append(env.render_rgb())
            nav_prop.append(p_nxt)
            lifted = lifted or bool(info.get("lifted", False))
            coll = coll or bool(info["contact_violation"])
            max_cz = max(max_cz, float(info.get("max_cube_z", 0.0)))
            if info["reached"] and not coll:
                reached = True
                break

        episodes.append(
            VisualEpisode(
                env_name=env_name,
                domain=cfg.domain,
                rgb_seq=np.stack(rgb_frames, axis=0),
                proprio_seq=np.stack(prop_frames, axis=0),
                hist_actions=np.stack(hist_acts, axis=0),
                goal_rgb=neutral_goal_rgb.copy(),
                nav_rgb=np.stack(nav_rgb, axis=0),
                nav_proprio=np.stack(nav_prop, axis=0),
                nav_actions=np.stack(nav_acts, axis=0),
                prev_action=prev_a,
                first_action_target=nav_acts[0].copy(),
                regime=int(regime),
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_xyz=goal_xyz,
                env_params=env_params,
                task_id=cfg.task_id,
                meta={
                    "expert_reached": bool(reached and not coll),
                    "expert_lifted": bool(lifted),
                    "expert_max_cube_z": float(max_cz),
                },
            )
        )

    env._close_renderer()
    return episodes


def _pixel_peak_feature(rgb_seq: np.ndarray) -> np.ndarray:
    """Downsampled ``16x16x3`` per-pixel temporal peak ``max_t I(t)`` + ``min_t I(t)``."""
    # Average-pool 64x64 -> 16x16 for tractable 1-NN without losing spatial beacons!
    t, h, w, c = rgb_seq.shape
    ds = rgb_seq.reshape(t, h // 4, 4, w // 4, 4, c).mean(axis=(2, 4)).astype(np.float32) / 255.0
    return np.concatenate([ds.max(axis=0).reshape(-1), ds.min(axis=0).reshape(-1)], axis=0)


def _pixel_ema_feature(rgb_seq: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Downsampled ``16x16x3`` per-pixel temporal EMA + mean + std."""
    t, h, w, c = rgb_seq.shape
    ds = rgb_seq.reshape(t, h // 4, 4, w // 4, 4, c).mean(axis=(2, 4)).astype(np.float64) / 255.0
    ema = ds[0].copy()
    for i in range(1, t):
        ema = (1.0 - alpha) * ema + alpha * ds[i]
    return np.concatenate([ema.reshape(-1), ds.mean(axis=0).reshape(-1), ds.std(axis=0).reshape(-1)], axis=0).astype(np.float32)


def eval_pixel_lookup_baseline(
    env: VisualPushCubeOccludedEnv | VisualArm3DOccludedEnv,
    demos: Sequence[VisualEpisode],
    query: Sequence[VisualEpisode],
    *,
    feature_kind: str = "peak",  # "peak" or "ema_latch"
    run_closed_loop: bool = True,
) -> Dict[str, float]:
    """Evaluate trivial ``Pixel Peak+1NN`` or ``Pixel EMA+1NN`` on real ``64x64x3`` RGB videos."""
    fn = _pixel_peak_feature if feature_kind == "peak" else _pixel_ema_feature
    keys = np.stack([fn(ep.rgb_seq) for ep in demos], axis=0)
    mu = keys.mean(axis=0, keepdims=True)
    sd = keys.std(axis=0, keepdims=True) + 1e-6
    keys_n = (keys - mu) / sd

    branch_ok = 0
    succ = 0
    for ep in query:
        qk = (fn(ep.rgb_seq) - mu[0]) / sd[0]
        nearest = int(np.square(keys_n - qk).sum(axis=1).argmin())
        demo = demos[nearest]
        branch_ok += int(demo.regime == ep.regime)
        if run_closed_loop:
            def _act(rgb: np.ndarray, prop: np.ndarray, step: int, pa: np.ndarray, d=demo) -> np.ndarray:
                dist = np.square(d.nav_proprio[:-1] - prop).sum(axis=1)
                return d.nav_actions[int(dist.argmin())]

            res = rollout_visual_episode(env, ep, _act, render_steps=False)
            succ += int(res["success"])

    return {
        "regime_match_rate": branch_ok / float(len(query)),
        "success_rate": (succ / float(len(query))) if run_closed_loop else (branch_ok / float(len(query))),
    }


def verify_visual_v3_saturation_gate(
    *,
    seeds: Sequence[int] = (9101, 9103),
    n_train: int = 32,
    n_eval: int = 16,
    max_lookup_threshold: float = 0.55,
) -> Dict[str, Any]:
    """Mandatory Wave 1 gate: dedup, RGB diversity (`std > 15`), expert `>= 0.90`, and Pixel Peak/EMA `<= 0.55`."""
    specs = [
        ("pushcube_rgb_L16", VisualBenchmarkV3Config(domain="pushcube_rgb", delay=16)),
        ("pushcube_rgb_L48", VisualBenchmarkV3Config(domain="pushcube_rgb", delay=48)),
        ("arm3d_reach_rgb_L16", VisualBenchmarkV3Config(domain="arm3d_reach_rgb", delay=16)),
        ("arm3d_pickplace_rgb_L16", VisualBenchmarkV3Config(domain="arm3d_pickplace_rgb", delay=16)),
    ]
    report: Dict[str, Any] = {"tasks": {}, "all_passed": True}
    for s_idx, (name, cfg) in enumerate(specs):
        exp_list, lift_list, std_list = [], [], []
        pk_reg, pk_succ, em_reg, em_succ = [], [], [], []
        env = make_visual_v3_env(cfg)
        for sd in seeds:
            tr = generate_visual_v3_dataset(sd * 1000 + s_idx * 10 + 1, n_train, cfg)
            ev = generate_visual_v3_dataset(sd * 1000 + s_idx * 10 + 2, n_eval, cfg)
            integ = audit_visual_integrity(tr, ev, require_unique_paths=True)
            std_list.append(float(integ["min_rgb_std"]))
            exp_list.extend(float(e.meta["expert_reached"]) for e in tr + ev)
            lift_list.extend(float(e.meta["expert_lifted"]) for e in tr + ev)
            pk = eval_pixel_lookup_baseline(env, tr, ev, feature_kind="peak", run_closed_loop=True)
            em = eval_pixel_lookup_baseline(env, tr, ev, feature_kind="ema_latch", run_closed_loop=True)
            pk_reg.append(float(pk["regime_match_rate"]))
            pk_succ.append(float(pk["success_rate"]))
            em_reg.append(float(em["regime_match_rate"]))
            em_succ.append(float(em["success_rate"]))
        env._close_renderer()

        exp_m = float(np.mean(exp_list))
        p_s, p_r = float(np.mean(pk_succ)), float(np.mean(pk_reg))
        e_s, e_r = float(np.mean(em_succ)), float(np.mean(em_reg))
        min_std = float(min(std_list))
        ok = (
            exp_m >= 0.90
            and min_std > 15.0
            and p_s <= max_lookup_threshold
            and p_r <= max_lookup_threshold
            and e_s <= max_lookup_threshold
            and e_r <= max_lookup_threshold
        )
        if cfg.domain == "arm3d_pickplace_rgb":
            ok = ok and (float(np.mean(lift_list)) >= 0.90)
        report["tasks"][name] = {
            "expert_success": exp_m,
            "expert_lifted": float(np.mean(lift_list)),
            "min_rgb_std": min_std,
            "pixel_peak_1nn_success": p_s,
            "pixel_peak_1nn_regime": p_r,
            "pixel_ema_1nn_success": e_s,
            "pixel_ema_1nn_regime": e_r,
            "passed": ok,
        }
        report["all_passed"] = bool(report["all_passed"] and ok)
    return report


__all__ = [
    "VisualArm3DOccludedEnv",
    "VisualBenchmarkV3Config",
    "VisualEpisode",
    "VisualPushCubeOccludedEnv",
    "audit_visual_integrity",
    "eval_pixel_lookup_baseline",
    "generate_visual_v3_dataset",
    "make_visual_v3_env",
    "record_key_visual",
    "rollout_visual_episode",
    "verify_visual_v3_saturation_gate",
]

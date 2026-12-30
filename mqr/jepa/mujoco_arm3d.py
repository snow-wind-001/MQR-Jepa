"""Real MuJoCo 3.3.7 3D Articulated 4-DoF Robotic Arm + 2-Finger Parallel-Jaw Gripper Suite.

Implements 3 canonical 3D embodied manipulation tasks with real gravity (``g = -9.81 m/s^2``),
real multi-contact grasping/lifting, real tabletop obstacle collisions, fully randomized per-episode
initial poses and targets (zero trajectory caching), strict content deduplication, and headless
``64x64x3`` RGB rendering (via ``MUJOCO_GL=egl``):

1. ``Arm3D-Reach`` (``task="reach"``, ``action_dim=4``):
   4-DoF revolute arm (base yaw, shoulder pitch, elbow pitch, wrist pitch) reaches randomized 3D
   targets while clearing a randomized tabletop obstacle barrier (explicit ``hit_barrier`` logging).
2. ``Arm3D-Push`` (``task="push"``, ``action_dim=4``):
   3D articulated arm pushes a free-sliding 3D rigid cube across the tabletop to a randomized target
   pad under contact-dynamics shifts (``nominal``, ``mass_4x``, ``friction_2.5x``, ``slippery_ice``,
   ``heavy_rubber``, ``actuator_drift``).
3. ``Arm3D-PickPlace`` (``task="pick_place"``, ``action_dim=5``):
   4-DoF arm + 2-finger parallel-jaw gripper approaches a randomized 3D cube, establishes verified
   bilateral finger-cube contacts, **physically lifts the cube against gravity**
   (``z_cube_bottom >= 0.04m`` above table surface), transports it, and places it on a randomized
   3D target pad, with shifts (``nominal``, ``heavy_cube_3x``, ``slippery_grip``, ``actuator_drift``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Arm3D Kinematic Constants & Closed-Form 4-DoF Analytical IK
# ---------------------------------------------------------------------------

ARM3D_BASE_Y = -0.34
ARM3D_BASE_Z = 0.14
ARM3D_L1 = 0.30   # shoulder -> elbow
ARM3D_L2 = 0.28   # elbow -> wrist
ARM3D_L3 = 0.105  # wrist -> ee pinch site (straight down when q_sh + q_el + q_wr = pi)
ARM3D_CUBE_HALF = 0.022


def arm3d_analytical_ik(
    target_xyz: Sequence[float],
    *,
    pitch_total: float = math.pi,
) -> np.ndarray:
    """Exact closed-form 4-DoF elbow-up IK ``(x, y, z) -> [q_yaw, q_sh, q_el, q_wr]`` (radians).

    With ``pitch_total = pi``, the gripper points straight downward (``-Z``) perpendicular to the table.
    """
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    dx = tx
    dy = ty - ARM3D_BASE_Y
    q_yaw = math.atan2(-dx, max(dy, 1e-4))
    r_ee = math.hypot(dx, dy)

    # Wrist position offset back along gripper axis
    r_w = r_ee - ARM3D_L3 * math.sin(pitch_total)
    z_w = tz - ARM3D_L3 * math.cos(pitch_total)

    dr = max(0.06, r_w)
    dz = z_w - ARM3D_BASE_Z
    d = math.hypot(dr, dz)
    max_d = ARM3D_L1 + ARM3D_L2 - 0.012
    min_d = abs(ARM3D_L1 - ARM3D_L2) + 0.02
    if d > max_d:
        scale = max_d / d
        dr *= scale
        dz *= scale
        d = max_d
    elif d < min_d:
        scale = min_d / max(d, 1e-6)
        dr *= scale
        dz *= scale
        d = min_d

    cos_el = (d * d - ARM3D_L1 * ARM3D_L1 - ARM3D_L2 * ARM3D_L2) / (2.0 * ARM3D_L1 * ARM3D_L2)
    cos_el = max(-0.995, min(0.995, cos_el))
    q_el = math.acos(cos_el)  # positive => elbow-up above tabletop
    alpha = math.atan2(dr, dz)
    beta = math.atan2(ARM3D_L2 * math.sin(q_el), ARM3D_L1 + ARM3D_L2 * math.cos(q_el))
    q_sh = alpha - beta
    q_wr = pitch_total - q_sh - q_el

    return np.array(
        [
            float(np.clip(q_yaw, -1.35, 1.35)),
            float(np.clip(q_sh, -0.35, 1.75)),
            float(np.clip(q_el, -0.25, 2.35)),
            float(np.clip(q_wr, -2.35, 2.35)),
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# MuJoCo 3.3.7 XML Builder (4-DoF Arm + 2-Finger Parallel-Jaw Gripper + Scene)
# ---------------------------------------------------------------------------


def _build_arm3d_xml(
    *,
    has_cube: bool = True,
    is_push: bool = False,
    has_barrier: bool = False,
    barrier_x: float = 0.0,
    barrier_y: float = 0.05,
    barrier_h: float = 0.075,
    cube_mass: float = 0.08,
    table_friction: float = 0.55,
    grip_friction: float = 1.80,
    joint_damping: float = 1.0,
    motor_gear_scale: float = 1.0,
    goal_xyz: Tuple[float, float, float] = (0.14, 0.06, 0.022),
) -> str:
    d_yaw = 2.2 * joint_damping
    d_sh = 2.5 * joint_damping
    d_el = 2.0 * joint_damping
    d_wr = 1.4 * joint_damping
    g_yaw = 16.0 * motor_gear_scale
    g_sh = 24.0 * motor_gear_scale
    g_el = 18.0 * motor_gear_scale
    g_wr = 10.0 * motor_gear_scale

    barrier_xml = ""
    if has_barrier:
        hz = 0.5 * barrier_h
        barrier_xml = f"""
    <geom name="barrier_geom" type="box" size="0.022 0.14 {hz:.4f}" pos="{barrier_x:.4f} {barrier_y:.4f} {hz:.4f}"
          rgba="0.82 0.22 0.20 1.0" contype="1" conaffinity="1"/>"""

    cube_xml = ""
    if has_cube:
        ch = ARM3D_CUBE_HALF
        cxy = 0.034 if is_push else ch
        cube_xml = f"""
    <body name="cube" pos="0.0 0.05 {ch:.4f}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{cxy:.4f} {cxy:.4f} {ch:.4f}" mass="{cube_mass:.4f}"
            rgba="0.16 0.78 0.36 1.0" condim="4"
            friction="{table_friction:.4f} 0.02 0.002"
            solref="0.014 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
    </body>"""
    eff_grip_fric = 0.12 if is_push else grip_friction
    finger_con = 0 if is_push else 1
    pusher_bumper_xml = (
        f'<geom name="push_tip_geom" type="cylinder" size="0.018 0.010" pos="0 0 {ARM3D_L3:.4f}" '
        f'rgba="0.14 0.15 0.18 1.0" mass="0.06" condim="3" friction="0.08 0.005 0.0001" '
        f'priority="2" solref="0.016 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>'
        if is_push
        else ""
    )

    gx, gy, gz = goal_xyz
    goal_z_vis = max(0.004, gz) if not has_cube else 0.003
    goal_geom = (
        f'<geom name="goal_marker" type="sphere" size="0.024" pos="{gx:.4f} {gy:.4f} {goal_z_vis:.4f}" '
        f'rgba="0.95 0.76 0.12 0.9" contype="0" conaffinity="0"/>'
        if not has_cube
        else f'<geom name="goal_pad" type="cylinder" size="0.048 0.003" pos="{gx:.4f} {gy:.4f} 0.003" '
        f'rgba="0.95 0.76 0.12 1.0" contype="0" conaffinity="0"/>'
    )

    return f"""
<mujoco model="mqr_jepa_arm3d_v3">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" iterations="40"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.34 0.34 0.34" specular="0.18 0.18 0.18"/>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="0.82 0.84 0.88" rgb2="0.68 0.71 0.76"
             width="256" height="256" mark="edge" markrgb="0.45 0.48 0.55"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" specular="0.15" shininess="0.2"/>
  </asset>
  <worldbody>
    <light name="top_light" pos="0.15 0.10 1.20" dir="-0.1 -0.1 -1.0" diffuse="0.85 0.85 0.85"/>
    <camera name="cam_main" pos="0.44 0.44 0.42" xyaxes="-0.72 0.69 0.0 -0.44 -0.45 0.77" fovy="46"/>
    <camera name="cam_front" pos="0.00 0.58 0.38" xyaxes="-1.0 0.0 0.0 0.0 -0.58 0.81" fovy="46"/>
    <camera name="cam_top" pos="0.00 0.04 0.78" xyaxes="1.0 0.0 0.0 0.0 1.0 0.0" fovy="46"/>

    <geom name="table_geom" type="box" size="0.65 0.65 0.025" pos="0 0 -0.025"
          material="table_mat" condim="4"
          friction="{table_friction:.4f} 0.01 0.001" priority="1"
          solref="0.010 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
    {goal_geom}
    {barrier_xml}
    {cube_xml}

    <body name="pedestal" pos="0.0 {ARM3D_BASE_Y:.4f} 0.0">
      <geom name="base_col" type="cylinder" size="0.048 0.070" pos="0 0 0.070"
            rgba="0.24 0.27 0.34 1.0" contype="0" conaffinity="0"/>
      <body name="yaw_body" pos="0 0 {ARM3D_BASE_Z:.4f}">
        <joint name="j_yaw" type="hinge" axis="0 0 1" range="-1.45 1.45" damping="{d_yaw:.4f}" armature="0.04"/>
        <geom name="shoulder_hub" type="sphere" size="0.036" pos="0 0 0"
              rgba="0.20 0.38 0.72 1.0" mass="0.30" contype="0" conaffinity="0"/>
        <body name="upper_arm" pos="0 0 0">
          <joint name="j_shoulder" type="hinge" axis="-1 0 0" range="-0.45 1.85" damping="{d_sh:.4f}" armature="0.04"/>
          <geom name="upper_link_geom" type="capsule" fromto="0 0 0 0 0 {ARM3D_L1:.4f}" size="0.024"
                rgba="0.22 0.45 0.84 1.0" mass="0.35" contype="1" conaffinity="1"/>
          <body name="forearm" pos="0 0 {ARM3D_L1:.4f}">
            <joint name="j_elbow" type="hinge" axis="-1 0 0" range="-0.35 2.45" damping="{d_el:.4f}" armature="0.04"/>
            <geom name="elbow_hub" type="sphere" size="0.028" pos="0 0 0"
                  rgba="0.92 0.46 0.14 1.0" mass="0.15" contype="0" conaffinity="0"/>
            <geom name="forearm_link_geom" type="capsule" fromto="0 0 0 0 0 {ARM3D_L2:.4f}" size="0.020"
                  rgba="0.92 0.46 0.14 1.0" mass="0.25" contype="1" conaffinity="1"/>
            <body name="wrist" pos="0 0 {ARM3D_L2:.4f}">
              <joint name="j_wrist" type="hinge" axis="-1 0 0" range="-2.50 2.50" damping="{d_wr:.4f}" armature="0.03"/>
              <geom name="wrist_hub" type="sphere" size="0.022" pos="0 0 0"
                    rgba="0.22 0.24 0.28 1.0" mass="0.10" contype="0" conaffinity="0"/>
              <geom name="palm_geom" type="box" size="0.056 0.015 0.010" pos="0 0 0.028"
                    rgba="0.22 0.24 0.28 1.0" mass="0.12" contype="0" conaffinity="0"/>
              <site name="ee_site" pos="0 0 {ARM3D_L3:.4f}" size="0.012" rgba="0.95 0.20 0.55 1.0"/>
              {pusher_bumper_xml}
              <body name="finger_l" pos="0.014 0 0.078">
                <joint name="j_finger_l" type="slide" axis="1 0 0" range="0.0 0.044" damping="6.0" armature="0.02"/>
                <geom name="finger_l_geom" type="box" size="0.008 0.014 0.030" pos="0 0 0"
                      rgba="0.14 0.15 0.18 1.0" mass="0.08" condim="4"
                      friction="{eff_grip_fric:.4f} 0.04 0.006" priority="2"
                      solref="0.014 1" solimp="0.96 0.99 0.001" contype="{finger_con}" conaffinity="{finger_con}"/>
              </body>
              <body name="finger_r" pos="-0.014 0 0.078">
                <joint name="j_finger_r" type="slide" axis="-1 0 0" range="0.0 0.044" damping="6.0" armature="0.02"/>
                <geom name="finger_r_geom" type="box" size="0.008 0.014 0.030" pos="0 0 0"
                      rgba="0.14 0.15 0.18 1.0" mass="0.08" condim="4"
                      friction="{eff_grip_fric:.4f} 0.04 0.006" priority="2"
                      solref="0.014 1" solimp="0.96 0.99 0.001" contype="{finger_con}" conaffinity="{finger_con}"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_yaw"      joint="j_yaw"      gear="{g_yaw:.4f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_shoulder" joint="j_shoulder" gear="{g_sh:.4f}"  ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_elbow"    joint="j_elbow"    gear="{g_el:.4f}"  ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_wrist"    joint="j_wrist"    gear="{g_wr:.4f}"  ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_finger_l" joint="j_finger_l" gear="14.0"        ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_finger_r" joint="j_finger_r" gear="14.0"        ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Configuration, Physics Shifts & Deduplicated Episode Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm3DConfig:
    """Configuration for real MuJoCo 3.3.7 3D articulated 4-DoF arm + 2-finger gripper."""

    task: str = "reach"              # "reach", "push", "pick_place"
    substeps: int = 6                # 6 * 0.005s = 0.03s per control step
    max_steps: int = 75
    goal_radius: float = 0.055
    lift_clearance: float = 0.040    # cube bottom >= 0.040m above table surface (z_cube >= 0.062m)
    cube_mass: float = 0.08
    table_friction: float = 0.55
    grip_friction: float = 1.80
    joint_damping: float = 1.0
    motor_gear_scale: float = 1.0
    # Actuator dynamics shifts (applied to 4-DoF arm command before MuJoCo motors)
    ctrl_gain_scale: float = 1.0
    ctrl_bias_yaw: float = 0.0
    ctrl_bias_sh: float = 0.0
    ctrl_cross_yaw_sh: float = 0.0
    ctrl_sign: float = 1.0
    render_width: int = 64
    render_height: int = 64
    camera_name: str = "cam_main"

    @property
    def action_dim(self) -> int:
        return 5 if self.task == "pick_place" else 4

    @property
    def proprio_dim(self) -> int:
        # [sin(q0..3), cos(q0..3), qv0..3/4, fl/0.044, fr/0.044, ee_xyz] = 17
        return 17

    @property
    def obs_dim(self) -> int:
        # [proprio(17), cube_xyz(3), cube_vel(3), ee_to_cube(3), goal_xyz(3), err_to_goal(3)] = 32
        return 32


ARM3D_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    # Arm3D-Push contact & inertial shifts
    "mass_4x": {"cube_mass": 0.32},
    "friction_2.5x": {"table_friction": 1.38},
    "slippery_ice": {"cube_mass": 0.04, "table_friction": 0.08},
    "heavy_rubber": {
        "cube_mass": 0.32,
        "table_friction": 1.38,
        "motor_gear_scale": 1.35,
        "joint_damping": 1.25,
    },
    # Arm3D-PickPlace grasping & payload shifts
    "heavy_cube_3x": {"cube_mass": 0.24, "motor_gear_scale": 1.10},
    "slippery_grip": {"grip_friction": 0.52},
    # Cross-task actuator shift
    "actuator_drift": {
        "ctrl_gain_scale": 0.78,
        "ctrl_bias_yaw": 0.14,
        "ctrl_bias_sh": -0.10,
        "ctrl_cross_yaw_sh": 0.22,
    },
}


@dataclass
class Arm3DEpisode:
    """Deduplicated 3D articulated arm episode compatible with v2/v3 world models & adapters."""

    env_name: str                      # "arm3d_reach", "arm3d_push", "arm3d_pick_place"
    task: str                          # "reach", "push", "pick_place"
    obs_seq: np.ndarray                # [1, obs_dim] (markov initial obs)
    hist_actions: np.ndarray           # [0, action_dim]
    write_mask: np.ndarray             # [1]
    goal_obs: np.ndarray               # [obs_dim]
    prev_action: np.ndarray            # [action_dim]
    first_action_target: np.ndarray    # [action_dim]
    next_obs_target: np.ndarray        # [obs_dim]
    nav_obs: np.ndarray                # [T_nav + 1, obs_dim]
    nav_proprio: np.ndarray            # [T_nav + 1, proprio_dim]
    nav_actions: np.ndarray            # [T_nav, action_dim]
    init_qpos: np.ndarray              # full MuJoCo qpos at step 0
    init_qvel: np.ndarray              # full MuJoCo qvel at step 0
    goal_xyz: np.ndarray               # [3] target 3D coordinates
    cube_init_xyz: np.ndarray          # [3] initial cube position (zeros for reach)
    env_params: Dict[str, float]       # per-episode randomized barrier/physics jitter
    regime: int = 0
    task_id: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


def record_key_arm3d(ep: Arm3DEpisode) -> tuple:
    """Exact content-based deduplication key matching ``record_key_v2``."""

    def _enc(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return v.dtype.str, v.shape, v.tobytes()
        if isinstance(v, dict):
            return tuple((k, _enc(val)) for k, val in sorted(v.items()))
        if isinstance(v, (list, tuple)):
            return tuple(_enc(x) for x in v)
        return v

    return tuple(_enc(getattr(ep, f.name)) for f in fields(ep))


def audit_arm3d_integrity(
    train_eps: Sequence[Arm3DEpisode],
    eval_eps: Sequence[Arm3DEpisode],
    *,
    require_unique_paths: bool = True,
) -> Dict[str, Any]:
    """Assert zero exact overlap between splits and 100% unique trajectories."""
    tr_keys = [record_key_arm3d(e) for e in train_eps]
    ev_keys = [record_key_arm3d(e) for e in eval_eps]
    tr_set = set(tr_keys)
    exact_overlap = sum(1 for k in ev_keys if k in tr_set)
    tr_paths = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in train_eps})
    ev_paths = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in eval_eps})

    assert exact_overlap == 0, f"Arm3D integrity violation: exact_overlap={exact_overlap} > 0!"
    assert len(tr_set) == len(train_eps), f"Duplicate train episodes: {len(tr_set)}/{len(train_eps)}"
    assert len(set(ev_keys)) == len(eval_eps), f"Duplicate eval episodes: {len(set(ev_keys))}/{len(eval_eps)}"
    if require_unique_paths:
        assert tr_paths == len(train_eps), f"Non-unique train paths: {tr_paths}/{len(train_eps)}"
        assert ev_paths == len(eval_eps), f"Non-unique eval paths: {ev_paths}/{len(eval_eps)}"

    return {
        "train_count": len(train_eps),
        "eval_count": len(eval_eps),
        "exact_overlap": exact_overlap,
        "unique_train_nav_paths": tr_paths,
        "unique_eval_nav_paths": ev_paths,
        "integrity_passed": True,
    }


# ---------------------------------------------------------------------------
# Arm3DEnv: Real MuJoCo 3.3.7 Simulation, Contacts, Lift Detection & Rendering
# ---------------------------------------------------------------------------


class Arm3DEnv:
    """Real MuJoCo 3.3.7 4-DoF articulated arm + 2-finger parallel-jaw gripper environment."""

    def __init__(self, config: Arm3DConfig | None = None) -> None:
        self.cfg = config or Arm3DConfig()
        if self.cfg.task not in ("reach", "push", "pick_place"):
            raise ValueError(f"Unknown Arm3D task: {self.cfg.task}")
        self.has_cube = self.cfg.task in ("push", "pick_place")
        self.has_barrier = self.cfg.task == "reach"
        self.goal_xyz = np.array([0.14, 0.06, 0.09 if self.cfg.task == "reach" else ARM3D_CUBE_HALF], dtype=np.float32)
        self._renderer: Optional[mujoco.Renderer] = None
        self._renderer_dims: Tuple[int, int] = (0, 0)
        self._build_model(
            barrier_x=0.0,
            barrier_y=0.05,
            barrier_h=0.075,
            cube_mass=self.cfg.cube_mass,
            table_friction=self.cfg.table_friction,
            grip_friction=self.cfg.grip_friction,
            joint_damping=self.cfg.joint_damping,
            motor_gear_scale=self.cfg.motor_gear_scale,
            goal_xyz=tuple(float(v) for v in self.goal_xyz),
        )
        self._ep_lifted = False
        self._ep_grasped = False
        self._ep_max_cube_z = 0.0
        self._expert_stage = 0

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._renderer_dims = (0, 0)

    def __del__(self) -> None:
        self._close_renderer()

    def _build_model(
        self,
        *,
        barrier_x: float,
        barrier_y: float,
        barrier_h: float,
        cube_mass: float,
        table_friction: float,
        grip_friction: float,
        joint_damping: float,
        motor_gear_scale: float,
        goal_xyz: Tuple[float, float, float],
    ) -> None:
        self._close_renderer()
        xml = _build_arm3d_xml(
            has_cube=self.has_cube,
            is_push=(self.cfg.task == "push"),
            has_barrier=self.has_barrier,
            barrier_x=barrier_x,
            barrier_y=barrier_y,
            barrier_h=barrier_h,
            cube_mass=cube_mass,
            table_friction=table_friction,
            grip_friction=grip_friction,
            joint_damping=joint_damping,
            motor_gear_scale=motor_gear_scale,
            goal_xyz=goal_xyz,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
        self.finger_l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_l_geom")
        self.finger_r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_r_geom")
        self.arm_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("upper_link_geom", "forearm_link_geom", "palm_geom", "finger_l_geom", "finger_r_geom")
        }
        self.cube_geom_id = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom") if self.has_cube else -1
        )
        self.barrier_geom_id = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "barrier_geom") if self.has_barrier else -1
        )
        self.goal_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_pad" if self.has_cube else "goal_marker"
        )
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube") if self.has_cube else -1
        self._base_cube_mass = float(self.model.body_mass[self.cube_body_id]) if self.has_cube else 0.08
        self._base_cube_inertia = self.model.body_inertia[self.cube_body_id].copy() if self.has_cube else np.ones(3)
        self._base_arm_damping = np.array([2.2, 2.5, 2.0, 1.4], dtype=np.float64)
        self._base_arm_gears = np.array([16.0, 24.0, 18.0, 10.0], dtype=np.float64)

        self.j_yaw_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")])
        self.j_fl_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l")])
        self.j_fr_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_r")])
        self.j_yaw_v = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")])
        self.cube_q = (
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])
            if self.has_cube
            else -1
        )
        self.cube_v = (
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])
            if self.has_cube
            else -1
        )
        self._barrier_x = float(barrier_x)
        self._barrier_y = float(barrier_y)
        self._barrier_h = float(barrier_h)

    def reset(
        self,
        *,
        arm_qpos: Optional[Sequence[float]] = None,
        finger_open: float = 0.036,
        cube_xy: Optional[Sequence[float]] = None,
        goal_xyz: Optional[Sequence[float]] = None,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
        env_params: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        ep_p = env_params or {}
        if goal_xyz is not None:
            self.goal_xyz = np.asarray(goal_xyz, dtype=np.float32).reshape(3)
        # Mutate per-episode physics & goal/barrier geometry in-place (keeps EGL Renderer alive -> 10x faster!)
        bx = float(ep_p.get("barrier_x", 0.0))
        by = float(ep_p.get("barrier_y", 0.05))
        bh = float(ep_p.get("barrier_h", 0.075))
        self._barrier_x, self._barrier_y, self._barrier_h = bx, by, bh
        if self.has_barrier and self.barrier_geom_id >= 0:
            self.model.geom_pos[self.barrier_geom_id] = [bx, by, 0.5 * bh]
            self.model.geom_size[self.barrier_geom_id] = [0.022, 0.14, 0.5 * bh]
        if self.goal_geom_id >= 0:
            gz_vis = max(0.004, float(self.goal_xyz[2])) if not self.has_cube else 0.003
            self.model.geom_pos[self.goal_geom_id] = [float(self.goal_xyz[0]), float(self.goal_xyz[1]), gz_vis]

        t_fric = float(ep_p.get("table_friction", self.cfg.table_friction))
        g_fric = 0.12 if self.cfg.task == "push" else float(ep_p.get("grip_friction", self.cfg.grip_friction))
        self.model.geom_friction[self.table_geom_id, 0] = t_fric
        self.model.geom_friction[self.finger_l_id, 0] = g_fric
        self.model.geom_friction[self.finger_r_id, 0] = g_fric
        if self.has_cube and self.cube_body_id >= 0:
            c_mass = float(ep_p.get("cube_mass", self.cfg.cube_mass))
            m_ratio = c_mass / max(self._base_cube_mass, 1e-6)
            self.model.body_mass[self.cube_body_id] = c_mass
            self.model.body_inertia[self.cube_body_id] = self._base_cube_inertia * m_ratio
            self.model.geom_friction[self.cube_geom_id, 0] = t_fric
        j_damp = float(ep_p.get("joint_damping", self.cfg.joint_damping))
        self.model.dof_damping[self.j_yaw_v : self.j_yaw_v + 4] = self._base_arm_damping * j_damp
        g_scale = float(ep_p.get("motor_gear_scale", self.cfg.motor_gear_scale))
        self.model.actuator_gear[:4, 0] = self._base_arm_gears * g_scale
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setConst(self.model, self.data)

        if qpos is not None:
            self.data.qpos[: len(qpos)] = np.asarray(qpos, dtype=np.float64)
            if qvel is not None:
                self.data.qvel[: len(qvel)] = np.asarray(qvel, dtype=np.float64)
        else:
            if arm_qpos is None:
                arm_qpos = arm3d_analytical_ik((-0.12, 0.04, 0.14))
            self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4] = np.asarray(arm_qpos, dtype=np.float64)
            f_val = 0.002 if self.cfg.task != "pick_place" else float(finger_open)
            self.data.qpos[self.j_fl_q] = f_val
            self.data.qpos[self.j_fr_q] = f_val
            if self.has_cube:
                cxy = cube_xy if cube_xy is not None else (0.0, 0.05)
                self.data.qpos[self.cube_q : self.cube_q + 3] = [float(cxy[0]), float(cxy[1]), ARM3D_CUBE_HALF]
                self.data.qpos[self.cube_q + 3 : self.cube_q + 7] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(self.model, self.data)
        self._ep_lifted = False
        self._ep_grasped = False
        self._ep_max_cube_z = float(self.cube_xyz()[2]) if self.has_cube else 0.0
        self._expert_stage = 0
        return self.get_obs()

    def ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].astype(np.float32).copy()

    def cube_xyz(self) -> np.ndarray:
        if not self.has_cube:
            return np.zeros(3, dtype=np.float32)
        return self.data.qpos[self.cube_q : self.cube_q + 3].astype(np.float32).copy()

    def cube_vel(self) -> np.ndarray:
        if not self.has_cube:
            return np.zeros(3, dtype=np.float32)
        return self.data.qvel[self.cube_v : self.cube_v + 3].astype(np.float32).copy()

    def get_proprio(self) -> np.ndarray:
        """Strictly robot-internal proprioception ``[17]`` (ZERO privileged cube/goal/barrier state!)."""
        q = self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4]
        qv = self.data.qvel[self.j_yaw_v : self.j_yaw_v + 4]
        fl = float(self.data.qpos[self.j_fl_q]) / 0.044
        fr = float(self.data.qpos[self.j_fr_q]) / 0.044
        ee = self.ee_xyz()
        return np.concatenate(
            [
                np.sin(q),
                np.cos(q),
                qv / 4.0,
                np.array([fl, fr], dtype=np.float64),
                ee.astype(np.float64),
            ],
            axis=0,
        ).astype(np.float32)

    def get_obs(self) -> np.ndarray:
        """Full state observation ``[32]`` for non-visual 3D control & dynamics adaptation."""
        prop = self.get_proprio()
        ee = prop[14:17]
        c_xyz = self.cube_xyz()
        c_vel = self.cube_vel() / 2.0
        ee_to_c = (c_xyz - ee) if self.has_cube else np.zeros(3, dtype=np.float32)
        err_goal = (self.goal_xyz - c_xyz) if self.has_cube else (self.goal_xyz - ee)
        return np.concatenate([prop, c_xyz, c_vel, ee_to_c, self.goal_xyz, err_goal], axis=0).astype(np.float32)

    def goal_obs(self, goal_xyz: Optional[np.ndarray] = None) -> np.ndarray:
        g = np.asarray(goal_xyz if goal_xyz is not None else self.goal_xyz, dtype=np.float32).reshape(3)
        q_g = arm3d_analytical_ik(g)
        f_g = 0.014 if self.cfg.task == "pick_place" else 0.002
        prop_g = np.concatenate(
            [np.sin(q_g), np.cos(q_g), np.zeros(4), np.array([f_g / 0.044, f_g / 0.044]), g],
            axis=0,
        ).astype(np.float32)
        c_xyz = g if self.has_cube else np.zeros(3, dtype=np.float32)
        return np.concatenate(
            [prop_g, c_xyz, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), g, np.zeros(3, dtype=np.float32)],
            axis=0,
        ).astype(np.float32)

    def _transform_arm_ctrl(self, a_arm: np.ndarray) -> np.ndarray:
        """Apply physical actuator shift (gain, sign, cross-coupling, bias) to 4-DoF arm ctrl."""
        c = self.cfg
        u = np.asarray(a_arm, dtype=np.float64).copy()
        if abs(c.ctrl_cross_yaw_sh) > 1e-8:
            u0 = u[0] + c.ctrl_cross_yaw_sh * u[1]
            u1 = u[1] - c.ctrl_cross_yaw_sh * u[0]
            u[0], u[1] = u0, u1
        u = c.ctrl_sign * c.ctrl_gain_scale * u
        u[0] += c.ctrl_bias_yaw
        u[1] += c.ctrl_bias_sh
        return np.clip(u, -1.0, 1.0)

    def _invert_arm_ctrl(self, u_eff: np.ndarray) -> np.ndarray:
        """Exact analytical inverse of ``_transform_arm_ctrl`` for expert demonstrations on shifted robots."""
        c = self.cfg
        u = np.asarray(u_eff, dtype=np.float64).copy()
        u[0] -= c.ctrl_bias_yaw
        u[1] -= c.ctrl_bias_sh
        u = u / (c.ctrl_sign * max(abs(c.ctrl_gain_scale), 1e-4))
        if abs(c.ctrl_cross_yaw_sh) > 1e-8:
            k = float(c.ctrl_cross_yaw_sh)
            det = 1.0 + k * k
            a0 = (u[0] - k * u[1]) / det
            a1 = (k * u[0] + u[1]) / det
            u[0], u[1] = a0, a1
        return np.clip(u, -1.0, 1.0).astype(np.float32)

    def _inspect_contacts(self) -> Dict[str, Any]:
        """Inspect active MuJoCo contacts & contact forces for real grasp/lift/collision verification."""
        hit_barrier = False
        hit_table = False
        fl_cube = False
        fr_cube = False
        grip_normal_force = 0.0
        cf = np.zeros(6, dtype=np.float64)

        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = (g1, g2)
            if self.has_barrier and self.barrier_geom_id in pair:
                if g1 in self.arm_geom_ids or g2 in self.arm_geom_ids or (self.has_cube and self.cube_geom_id in pair):
                    hit_barrier = True
            if self.table_geom_id in pair:
                other = g2 if g1 == self.table_geom_id else g1
                # Arm links / palm slamming table is a table collision (fingers brushing during push/pick allowed)
                if other in self.arm_geom_ids and other not in (self.finger_l_id, self.finger_r_id):
                    hit_table = True
            if self.has_cube and self.cube_geom_id in pair:
                other = g2 if g1 == self.cube_geom_id else g1
                if other == self.finger_l_id or other == self.finger_r_id:
                    mujoco.mj_contactForce(self.model, self.data, ci, cf)
                    fn = float(abs(cf[0]))
                    if fn > 0.05:
                        grip_normal_force += fn
                        if other == self.finger_l_id:
                            fl_cube = True
                        else:
                            fr_cube = True

        return {
            "hit_barrier": hit_barrier,
            "hit_table": hit_table,
            "left_finger_contact": fl_cube,
            "right_finger_contact": fr_cube,
            "bilateral_grasp": bool(fl_cube and fr_cube),
            "grip_normal_force": float(grip_normal_force),
        }

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute one continuous control step via real MuJoCo RK4 physics."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        u_arm = self._transform_arm_ctrl(a[:4])
        if self.cfg.task == "pick_place" and len(a) >= 5:
            # a[4] > 0 => CLOSE fingers (negative slide force pushes finger inward toward 0!)
            u_grip = -float(a[4])
        else:
            # Keep fingers gently closed as a compact push/reach probe
            u_grip = -0.35

        self.data.ctrl[:4] = u_arm
        self.data.ctrl[4] = u_grip
        self.data.ctrl[5] = u_grip

        hit_barrier = False
        hit_table = False
        bilateral_grasp = False
        max_grip_force = 0.0

        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
            cinfo = self._inspect_contacts()
            hit_barrier = hit_barrier or cinfo["hit_barrier"]
            hit_table = hit_table or cinfo["hit_table"]
            bilateral_grasp = bilateral_grasp or cinfo["bilateral_grasp"]
            max_grip_force = max(max_grip_force, cinfo["grip_normal_force"])

        ee = self.ee_xyz()
        c_xyz = self.cube_xyz()
        if self.has_cube:
            cz = float(c_xyz[2])
            self._ep_max_cube_z = max(self._ep_max_cube_z, cz)
            if bilateral_grasp:
                self._ep_grasped = True
            if cz >= ARM3D_CUBE_HALF + self.cfg.lift_clearance and (bilateral_grasp or self._ep_grasped):
                self._ep_lifted = True

        if self.cfg.task == "reach":
            goal_dist = float(np.linalg.norm(ee - self.goal_xyz))
            reached = goal_dist <= self.cfg.goal_radius and not hit_barrier
            contact_violation = bool(hit_barrier or hit_table)
        elif self.cfg.task == "push":
            goal_dist = float(np.linalg.norm(c_xyz[:2] - self.goal_xyz[:2]))
            cube_off_table = bool(abs(c_xyz[0]) > 0.50 or abs(c_xyz[1]) > 0.50 or c_xyz[2] < -0.02)
            reached = goal_dist <= self.cfg.goal_radius and not cube_off_table
            contact_violation = bool(cube_off_table or hit_table)
        else:
            # pick_place: MUST have physically lifted cube >= 0.04m with finger contacts AND placed at goal!
            xy_dist = float(np.linalg.norm(c_xyz[:2] - self.goal_xyz[:2]))
            z_on_table = abs(float(c_xyz[2]) - ARM3D_CUBE_HALF) <= 0.032
            goal_dist = float(np.linalg.norm(c_xyz - self.goal_xyz))
            cube_off_table = bool(abs(c_xyz[0]) > 0.50 or abs(c_xyz[1]) > 0.50 or c_xyz[2] < -0.02)
            reached = bool(self._ep_lifted and xy_dist <= self.cfg.goal_radius and z_on_table and not cube_off_table)
            contact_violation = bool(cube_off_table or hit_table)

        return self.get_obs(), {
            "goal_dist": goal_dist,
            "reached": reached,
            "lifted": bool(self._ep_lifted),
            "grasped": bool(self._ep_grasped),
            "bilateral_grasp_now": bool(bilateral_grasp),
            "grip_normal_force": float(max_grip_force),
            "max_cube_z": float(self._ep_max_cube_z),
            "hit_barrier": bool(hit_barrier),
            "hit_table": bool(hit_table),
            "contact_violation": bool(contact_violation),
        }

    def render_rgb(self, width: Optional[int] = None, height: Optional[int] = None, *, camera: Optional[str] = None) -> np.ndarray:
        """Render a real MuJoCo offscreen ``uint8[H, W, 3]`` RGB frame."""
        w = int(width or self.cfg.render_width)
        h = int(height or self.cfg.render_height)
        cam = str(camera or self.cfg.camera_name)
        if self._renderer is None or self._renderer_dims != (h, w):
            self._close_renderer()
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._renderer_dims = (h, w)
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def _pd_to_target_xyz(
        self,
        target_xyz: Sequence[float],
        *,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
    ) -> np.ndarray:
        """Gravity-compensated 4-DoF joint-space PD torque controller -> normalized ``a_arm in [-1, 1]``."""
        q_des = arm3d_analytical_ik(target_xyz)
        q_cur = self.data.qpos[self.j_yaw_q : self.j_yaw_q + 4]
        qv_cur = self.data.qvel[self.j_yaw_v : self.j_yaw_v + 4]
        q_bias = self.data.qfrc_bias[self.j_yaw_v : self.j_yaw_v + 4]

        kp = np.array([22.0, 32.0, 24.0, 14.0], dtype=np.float64) * kp_scale
        kd = np.array([3.2, 4.5, 3.4, 2.0], dtype=np.float64) * kd_scale
        tau_des = kp * (q_des - q_cur) - kd * qv_cur + q_bias
        gears = np.array([16.0, 24.0, 18.0, 10.0], dtype=np.float64) * self.cfg.motor_gear_scale
        u_eff = np.clip(tau_des / gears, -1.0, 1.0)
        return self._invert_arm_ctrl(u_eff)

    def expert_action(self) -> np.ndarray:
        """Deterministic closed-loop physics-aware expert for all 3 3D tasks & all shifts."""
        ee = self.ee_xyz()
        if self.cfg.task == "reach":
            # If on opposite X side of barrier, arc cleanly over barrier before descending to goal!
            same_side = (ee[0] - self._barrier_x) * (self.goal_xyz[0] - self._barrier_x) > 0.0
            clear_z = self._barrier_h + 0.085
            if (not same_side) and abs(ee[0] - self._barrier_x) < 0.14 and ee[2] < clear_z - 0.015:
                wp = np.array([0.5 * (ee[0] + self.goal_xyz[0]), 0.5 * (ee[1] + self.goal_xyz[1]), clear_z], dtype=np.float64)
            elif (not same_side) and float(np.linalg.norm(ee[:2] - self.goal_xyz[:2])) > 0.06:
                wp = np.array([float(self.goal_xyz[0]), float(self.goal_xyz[1]), max(float(self.goal_xyz[2]), clear_z)], dtype=np.float64)
            else:
                wp = self.goal_xyz.astype(np.float64)
            return self._pd_to_target_xyz(wp)

        c = self.cube_xyz()
        if self.cfg.task == "push":
            c_vel = self.cube_vel()[:2]
            to_g = self.goal_xyz[:2] - c[:2]
            dist = float(np.linalg.norm(to_g))
            dir_g = to_g / max(dist, 1e-5)
            # Behind-cube contact staging point along the cube->goal push axis
            behind_xy = c[:2] - dir_g * 0.074
            ee_rel = ee[:2] - c[:2]
            along = float(np.dot(ee_rel, dir_g))
            perp = float(np.linalg.norm(ee_rel - along * dir_g))
            heavy_load = (self.cfg.cube_mass / 0.08) * (self.cfg.table_friction / 0.55)
            if along > -0.020:
                wp = np.array([float(behind_xy[0]), float(behind_xy[1]), 0.088], dtype=np.float64)
                kp_s = 1.5
            elif perp > 0.035:
                wp = np.array([float(behind_xy[0]), float(behind_xy[1]), 0.016], dtype=np.float64)
                kp_s = 1.6
            else:
                if self.cfg.table_friction < 0.15:
                    lead = max(0.008, min(0.028, dist * 0.45))
                    wp_xy = c[:2] + dir_g * lead - 0.10 * c_vel
                    kp_s = 0.85
                else:
                    lead = min(0.10, max(0.045, dist + 0.035)) if heavy_load > 1.8 else min(0.075, max(0.032, dist + 0.022))
                    wp_xy = c[:2] + dir_g * lead
                    kp_s = min(2.8, 1.45 * (heavy_load ** 0.28))
                wp = np.array([float(wp_xy[0]), float(wp_xy[1]), 0.014], dtype=np.float64)
            return self._pd_to_target_xyz(wp, kp_scale=kp_s, kd_scale=1.15)

        # pick_place: 5-stage physical grasp -> lift -> transport -> lower -> release!
        c_xy = c[:2]
        g_xy = self.goal_xyz[:2]
        hover_z = ARM3D_CUBE_HALF + self.cfg.lift_clearance + 0.055  # ~0.117m (plenty of lift margin!)
        grasp_z = ARM3D_CUBE_HALF + 0.002
        ee_to_c_xy = float(np.linalg.norm(ee[:2] - c_xy))
        c_to_g_xy = float(np.linalg.norm(c_xy - g_xy))

        if self._expert_stage == 0:
            # Stage 0: hover open directly above cube
            wp = np.array([float(c_xy[0]), float(c_xy[1]), 0.095], dtype=np.float64)
            a_grip = -0.85  # open wide
            if ee_to_c_xy < 0.026 and abs(float(ee[2]) - 0.095) < 0.035:
                self._expert_stage = 1
        elif self._expert_stage == 1:
            # Stage 1: descend straight onto cube with fingers open
            wp = np.array([float(c_xy[0]), float(c_xy[1]), grasp_z], dtype=np.float64)
            a_grip = -0.75
            if ee_to_c_xy < 0.022 and float(ee[2]) <= grasp_z + 0.014:
                self._expert_stage = 2
        elif self._expert_stage == 2:
            # Stage 2: clamp fingers firmly until bilateral grasp force established
            wp = np.array([float(c_xy[0]), float(c_xy[1]), grasp_z], dtype=np.float64)
            a_grip = 1.0
            cinfo = self._inspect_contacts()
            if cinfo["bilateral_grasp"] and cinfo["grip_normal_force"] > 0.5:
                self._expert_stage = 3
        elif self._expert_stage == 3:
            # Stage 3: physically lift straight UP to clear lift_clearance + margin!
            wp = np.array([float(c_xy[0]), float(c_xy[1]), hover_z], dtype=np.float64)
            a_grip = 1.0
            if float(c[2]) >= ARM3D_CUBE_HALF + self.cfg.lift_clearance + 0.015:
                self._expert_stage = 4
            elif float(ee[2]) > 0.085 and float(c[2]) < ARM3D_CUBE_HALF + 0.010:
                # Re-grasp cleanly if cube slipped
                self._expert_stage = 0
        elif self._expert_stage == 4:
            # Stage 4: transport lifted cube over target pad
            wp = np.array([float(g_xy[0]), float(g_xy[1]), hover_z], dtype=np.float64)
            a_grip = 1.0
            if c_to_g_xy < 0.032:
                self._expert_stage = 5
            elif float(c[2]) < ARM3D_CUBE_HALF + 0.012 and c_to_g_xy > 0.05:
                self._expert_stage = 0
        else:
            # Stage 5: lower cube onto target pad and release!
            wp = np.array([float(g_xy[0]), float(g_xy[1]), ARM3D_CUBE_HALF + 0.008], dtype=np.float64)
            a_grip = -0.80 if float(c[2]) <= ARM3D_CUBE_HALF + 0.024 else 1.0

        kp_s = 1.35 if self.cfg.cube_mass > 0.15 else 1.10
        a_arm = self._pd_to_target_xyz(wp, kp_scale=kp_s)
        return np.concatenate([a_arm, np.array([a_grip], dtype=np.float32)], axis=0)

    def rollout_policy(
        self,
        episode: Arm3DEpisode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run one live closed-loop real-MuJoCo 3D rollout."""
        obs = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xyz=episode.goal_xyz,
            env_params=episode.env_params,
        )
        prev_a = episode.prev_action.copy()
        reached = False
        lifted = False
        grasped = False
        hit_barrier = False
        hit_table = False
        contact_violation = False
        final_dist = 999.0
        max_cube_z = 0.0
        steps_taken = 0

        for step in range(self.cfg.max_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            obs, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            hit_barrier = hit_barrier or bool(info["hit_barrier"])
            hit_table = hit_table or bool(info["hit_table"])
            contact_violation = contact_violation or bool(info["contact_violation"])
            lifted = lifted or bool(info["lifted"])
            grasped = grasped or bool(info["grasped"])
            max_cube_z = max(max_cube_z, float(info["max_cube_z"]))
            final_dist = float(info["goal_dist"])
            if info["reached"] and not contact_violation:
                reached = True
                break

        ok = bool(reached and not contact_violation)
        return {
            "success": ok,
            "reached": ok,
            "raw_reached": bool(reached),
            "lifted": bool(lifted),
            "grasped": bool(grasped),
            "max_cube_z": float(max_cube_z),
            "collided": bool(contact_violation),
            "hit_barrier": bool(hit_barrier),
            "hit_table": bool(hit_table),
            "contact_violation": bool(contact_violation),
            "final_dist": float(final_dist),
            "steps": int(steps_taken),
            "first_action_correct": ok,
        }


# ---------------------------------------------------------------------------
# Deterministic Randomized Dataset Generator (Zero Trajectory Caching!)
# ---------------------------------------------------------------------------


def generate_arm3d_dataset(
    seed: int,
    n_episodes: int,
    config: Arm3DConfig | None = None,
) -> List[Arm3DEpisode]:
    """Generate ``n_episodes`` strictly unique, fully randomized 3D articulated arm episodes."""
    cfg = config or Arm3DConfig()
    env = Arm3DEnv(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[Arm3DEpisode] = []

    for ep_i in range(int(n_episodes)):
        env_params: Dict[str, float] = {
            "cube_mass": float(cfg.cube_mass * rng.uniform(0.96, 1.04)),
            "table_friction": float(cfg.table_friction * rng.uniform(0.96, 1.04)),
            "grip_friction": float(cfg.grip_friction * rng.uniform(0.96, 1.04)),
            "joint_damping": float(cfg.joint_damping * rng.uniform(0.96, 1.04)),
            "motor_gear_scale": float(cfg.motor_gear_scale * rng.uniform(0.97, 1.03)),
        }

        if cfg.task == "reach":
            bx = float(rng.uniform(-0.025, 0.025))
            by = float(rng.uniform(0.02, 0.08))
            bh = float(rng.uniform(0.065, 0.085))
            env_params.update({"barrier_x": bx, "barrier_y": by, "barrier_h": bh})
            side = 1.0 if (ep_i % 2 == 0) else -1.0
            start_xyz = np.array(
                [side * float(rng.uniform(0.11, 0.20)), float(rng.uniform(-0.02, 0.14)), float(rng.uniform(0.08, 0.16))],
                dtype=np.float32,
            )
            goal_xyz = np.array(
                [-side * float(rng.uniform(0.11, 0.21)), float(rng.uniform(-0.02, 0.16)), float(rng.uniform(0.07, 0.17))],
                dtype=np.float32,
            )
            cube_init = np.zeros(3, dtype=np.float32)
            q_init = arm3d_analytical_ik(start_xyz)
            obs0 = env.reset(arm_qpos=q_init, goal_xyz=goal_xyz, env_params=env_params)
        elif cfg.task == "push":
            cx = float(rng.uniform(-0.10, 0.10))
            cy = float(rng.uniform(0.00, 0.08))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.11, 0.16))
            gx = float(np.clip(cx + dist * math.cos(ang), -0.22, 0.22))
            gy = float(np.clip(cy + dist * math.sin(ang), -0.05, 0.20))
            # Start arm slightly behind cube along push axis
            dir_x, dir_y = gx - cx, gy - cy
            dn = max(math.hypot(dir_x, dir_y), 1e-4)
            sx = float(np.clip(cx - 0.082 * dir_x / dn + rng.uniform(-0.015, 0.015), -0.24, 0.24))
            sy = float(np.clip(cy - 0.082 * dir_y / dn + rng.uniform(-0.015, 0.015), -0.07, 0.22))
            q_init = arm3d_analytical_ik((sx, sy, 0.028))
            goal_xyz = np.array([gx, gy, ARM3D_CUBE_HALF], dtype=np.float32)
            cube_init = np.array([cx, cy, ARM3D_CUBE_HALF], dtype=np.float32)
            obs0 = env.reset(arm_qpos=q_init, cube_xy=(cx, cy), goal_xyz=goal_xyz, env_params=env_params)
        else:
            # pick_place: randomized cube & well-separated randomized target pad!
            side = 1.0 if (ep_i % 2 == 0) else -1.0
            cx = side * float(rng.uniform(0.06, 0.15))
            cy = float(rng.uniform(-0.02, 0.11))
            gx = -side * float(rng.uniform(0.07, 0.16))
            gy = float(rng.uniform(-0.02, 0.12))
            start_xyz = np.array(
                [cx + float(rng.uniform(-0.04, 0.04)), cy + float(rng.uniform(-0.04, 0.04)), float(rng.uniform(0.13, 0.17))],
                dtype=np.float32,
            )
            q_init = arm3d_analytical_ik(start_xyz)
            goal_xyz = np.array([gx, gy, ARM3D_CUBE_HALF], dtype=np.float32)
            cube_init = np.array([cx, cy, ARM3D_CUBE_HALF], dtype=np.float32)
            obs0 = env.reset(arm_qpos=q_init, finger_open=0.038, cube_xy=(cx, cy), goal_xyz=goal_xyz, env_params=env_params)

        init_qpos = env.data.qpos.copy()
        init_qvel = env.data.qvel.copy()
        goal_vec = env.goal_obs(goal_xyz)
        prev_a = np.zeros(cfg.action_dim, dtype=np.float32)

        nav_obs = [obs0.copy()]
        nav_prop = [env.get_proprio()]
        nav_acts: List[np.ndarray] = []
        reached = False
        lifted = False
        grasped = False
        coll = False
        max_cz = 0.0

        for _ in range(cfg.max_steps):
            a_exp = env.expert_action()
            o_nxt, info = env.step_physics(a_exp)
            nav_acts.append(a_exp.astype(np.float32))
            nav_obs.append(o_nxt.copy())
            nav_prop.append(env.get_proprio())
            lifted = lifted or bool(info["lifted"])
            grasped = grasped or bool(info["grasped"])
            coll = coll or bool(info["contact_violation"])
            max_cz = max(max_cz, float(info["max_cube_z"]))
            if info["reached"] and not coll:
                reached = True
                break

        episodes.append(
            Arm3DEpisode(
                env_name=f"arm3d_{cfg.task}",
                task=cfg.task,
                obs_seq=obs0[None, :].copy(),
                hist_actions=np.zeros((0, cfg.action_dim), dtype=np.float32),
                write_mask=np.array([1.0], dtype=np.float32),
                goal_obs=goal_vec,
                prev_action=prev_a,
                first_action_target=nav_acts[0].copy(),
                next_obs_target=nav_obs[1].copy(),
                nav_obs=np.stack(nav_obs, axis=0),
                nav_proprio=np.stack(nav_prop, axis=0),
                nav_actions=np.stack(nav_acts, axis=0),
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                goal_xyz=goal_xyz,
                cube_init_xyz=cube_init,
                env_params=env_params,
                meta={
                    "expert_reached": bool(reached and not coll),
                    "expert_lifted": bool(lifted),
                    "expert_grasped": bool(grasped),
                    "expert_max_cube_z": float(max_cz),
                },
            )
        )
    return episodes


__all__ = [
    "ARM3D_CUBE_HALF",
    "ARM3D_SHIFTS",
    "Arm3DConfig",
    "Arm3DEpisode",
    "Arm3DEnv",
    "arm3d_analytical_ik",
    "audit_arm3d_integrity",
    "generate_arm3d_dataset",
    "record_key_arm3d",
]

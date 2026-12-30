"""Parameterized MuJoCo 3.3.7 Shifted-Physics & Unseen-Rule Transfer Environments.

Extends ``mqr.jepa.mujoco_tworoom`` with physically verified MuJoCo 3.3.7 shift regimes:
- **Geometry Shifts**: wide doorways (``y = ±0.92``), asymmetric doorways (``y = +0.85 / -0.55``),
  and shifted right-room goals (``(1.40, +0.45)``, ``(1.40, -0.45)``) constructed via dynamically
  generated MuJoCo XML dividing walls and dynamic latch collision bitmasks.
- **Dynamics Shifts**: perturbed agent mass, slide-joint damping (slippery ``1.2`` vs viscous ``5.5``),
  anisotropic actuator gears (±35%), native MuJoCo fixed-tendon actuation rotation / cross-coupling,
  and external lateral force bias applied via ``data.qfrc_applied``.
- **Delay-Extrapolation Transfer**: configurable delays ``L in {8, 16, 32, 64, 128, 256}`` under
  silent or continuous distractor writes.
- **Unseen Target Rules**: source tasks ``{0: A, 1: B}`` plus unseen target rules
  ``{2: C reverse, 3: D XOR, 4: E7 7-write collision, 5: F 3-cue parity}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

from .mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    TwoRoomEpisode,
)


@dataclass(frozen=True)
class ShiftedTwoRoomConfig(TwoRoomConfig):
    """Parameterized physics, geometry, and task configuration extending ``TwoRoomConfig``."""

    upper_door_y: Optional[float] = None
    lower_door_y: Optional[float] = None
    door_half_width: float = 0.30
    room_half_y: float = 1.50
    agent_mass: float = 1.0
    damping: float = 3.0
    gear_x: float = 14.0
    gear_y: float = 14.0
    ctrl_rotation_deg: float = 0.0
    ctrl_bias_x: float = 0.0
    ctrl_bias_y: float = 0.0
    shift_name: str = "source_base"

    @property
    def effective_upper_door_y(self) -> float:
        return float(self.door_y if self.upper_door_y is None else self.upper_door_y)

    @property
    def effective_lower_door_y(self) -> float:
        return float(-self.door_y if self.lower_door_y is None else self.lower_door_y)

    def door_center_y(self, door: int) -> float:
        if door not in (-1, 1):
            raise ValueError("door must be +1 (upper) or -1 (lower)")
        return self.effective_upper_door_y if door == 1 else self.effective_lower_door_y

    def with_overrides(self, **kwargs) -> "ShiftedTwoRoomConfig":
        """Return a new config with selected fields overridden."""
        base = {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}
        base.update(kwargs)
        return ShiftedTwoRoomConfig(**base)


PRESET_SHIFTS: Dict[str, ShiftedTwoRoomConfig] = {
    "source_base": ShiftedTwoRoomConfig(
        shift_name="source_base",
        door_y=0.75,
        upper_door_y=0.75,
        lower_door_y=-0.75,
        door_half_width=0.30,
        goal_x=1.35,
        goal_y=0.0,
        agent_mass=1.0,
        damping=3.0,
        gear_x=14.0,
        gear_y=14.0,
        ctrl_rotation_deg=0.0,
        max_nav_steps=45,
    ),
    "geom_wide": ShiftedTwoRoomConfig(
        shift_name="geom_wide",
        door_y=0.95,
        upper_door_y=0.95,
        lower_door_y=-0.95,
        door_half_width=0.22,
        goal_x=1.40,
        goal_y=0.55,
        agent_mass=1.0,
        damping=3.0,
        gear_x=14.0,
        gear_y=14.0,
        ctrl_rotation_deg=0.0,
        max_nav_steps=52,
    ),
    "geom_asymmetric": ShiftedTwoRoomConfig(
        shift_name="geom_asymmetric",
        door_y=0.75,
        upper_door_y=0.90,
        lower_door_y=-0.50,
        door_half_width=0.22,
        goal_x=1.40,
        goal_y=-0.55,
        agent_mass=1.0,
        damping=3.0,
        gear_x=14.0,
        gear_y=14.0,
        ctrl_rotation_deg=0.0,
        max_nav_steps=52,
    ),
    "phys_slippery": ShiftedTwoRoomConfig(
        shift_name="phys_slippery",
        door_y=0.75,
        upper_door_y=0.75,
        lower_door_y=-0.75,
        door_half_width=0.30,
        goal_x=1.35,
        goal_y=0.0,
        agent_mass=0.80,
        damping=1.2,
        gear_x=18.9,
        gear_y=18.9,
        ctrl_rotation_deg=0.0,
        max_nav_steps=42,
    ),
    "phys_viscous": ShiftedTwoRoomConfig(
        shift_name="phys_viscous",
        door_y=0.75,
        upper_door_y=0.75,
        lower_door_y=-0.75,
        door_half_width=0.30,
        goal_x=1.35,
        goal_y=0.0,
        agent_mass=1.35,
        damping=5.5,
        gear_x=9.1,
        gear_y=9.1,
        ctrl_rotation_deg=0.0,
        max_nav_steps=32,
    ),
    "phys_gear_bias": ShiftedTwoRoomConfig(
        shift_name="phys_gear_bias",
        door_y=0.75,
        upper_door_y=0.75,
        lower_door_y=-0.75,
        door_half_width=0.30,
        goal_x=1.35,
        goal_y=0.0,
        agent_mass=1.0,
        damping=2.5,
        gear_x=18.9,
        gear_y=9.1,
        ctrl_rotation_deg=58.0,
        ctrl_bias_x=0.0,
        ctrl_bias_y=-3.2,
        max_nav_steps=44,
    ),
    "combined_shift": ShiftedTwoRoomConfig(
        shift_name="combined_shift",
        door_y=0.75,
        upper_door_y=0.90,
        lower_door_y=-0.55,
        door_half_width=0.28,
        goal_x=1.40,
        goal_y=0.45,
        agent_mass=0.85,
        damping=1.2,
        gear_x=9.5,
        gear_y=18.5,
        ctrl_rotation_deg=-45.0,
        ctrl_bias_x=0.0,
        ctrl_bias_y=2.4,
        max_nav_steps=44,
    ),
}


def resolve_shifted_config(
    cfg: Union[ShiftedTwoRoomConfig, TwoRoomConfig, str, None],
) -> ShiftedTwoRoomConfig:
    """Normalize a preset name, ``TwoRoomConfig``, or ``ShiftedTwoRoomConfig``."""
    if cfg is None:
        return PRESET_SHIFTS["source_base"]
    if isinstance(cfg, str):
        if cfg not in PRESET_SHIFTS:
            raise ValueError(f"Unknown shift preset '{cfg}'. Available: {sorted(PRESET_SHIFTS)}")
        return PRESET_SHIFTS[cfg]
    if isinstance(cfg, ShiftedTwoRoomConfig):
        return cfg
    if isinstance(cfg, TwoRoomConfig):
        return ShiftedTwoRoomConfig(
            delay=cfg.delay,
            distractor_mode=cfg.distractor_mode,
            distractor_scale=cfg.distractor_scale,
            n_cue_steps=cfg.n_cue_steps,
            substeps=cfg.substeps,
            max_nav_steps=cfg.max_nav_steps,
            goal_radius=cfg.goal_radius,
            decision_x=cfg.decision_x,
            decision_y=cfg.decision_y,
            goal_x=cfg.goal_x,
            goal_y=cfg.goal_y,
            door_y=cfg.door_y,
            full_observable=cfg.full_observable,
            no_cue=cfg.no_cue,
            obs_dim=cfg.obs_dim,
            upper_door_y=cfg.door_y,
            lower_door_y=-cfg.door_y,
            shift_name="from_base_config",
        )
    raise TypeError(f"Unsupported config type: {type(cfg)}")


def build_shifted_tworoom_xml(cfg: ShiftedTwoRoomConfig) -> str:
    """Dynamically construct a valid MuJoCo 3.3.7 XML model for ``cfg``.

    Enforces geometric wall separation so both doorways are physically passable when open
    and completely sealed without seams when the dynamic collision gate is enabled.
    """
    u_y = cfg.effective_upper_door_y
    l_y = cfg.effective_lower_door_y
    hw = float(cfg.door_half_width)
    rm_y = float(cfg.room_half_y)

    if hw < 0.18:
        raise ValueError(f"door_half_width={hw} too narrow for agent sphere radius 0.12")
    u_lo, u_hi = u_y - hw, u_y + hw
    l_lo, l_hi = l_y - hw, l_y + hw
    if not (-rm_y <= l_lo < l_hi < u_lo < u_hi <= rm_y):
        raise ValueError(
            f"Invalid doorway intervals lower=[{l_lo:.3f}, {l_hi:.3f}], "
            f"upper=[{u_lo:.3f}, {u_hi:.3f}] inside room [-{rm_y:.3f}, {rm_y:.3f}]"
        )
    if cfg.agent_mass <= 0.0 or cfg.damping < 0.0 or cfg.gear_x <= 0.0 or cfg.gear_y <= 0.0:
        raise ValueError("Mass and actuator gears must be positive, damping non-negative")

    wall_lines: List[str] = []

    def _add_div_seg(name: str, y0: float, y1: float) -> None:
        half_len = 0.5 * (y1 - y0)
        if half_len > 1e-4:
            center = 0.5 * (y0 + y1)
            wall_lines.append(
                f'    <geom name="{name}" type="box" size="0.06 {half_len:.6f} 0.2" '
                f'pos="0.0 {center:.6f} 0.0" contype="1" conaffinity="1"/>'
            )

    _add_div_seg("div_top", u_hi, rm_y)
    _add_div_seg("div_mid", l_hi, u_lo)
    _add_div_seg("div_bottom", -rm_y, l_lo)
    div_xml = "\n".join(wall_lines)

    # Gate geoms overlap wall edge slightly (+0.005) to guarantee zero collision seam.
    gate_hw = hw + 0.005

    rot_rad = math.radians(float(cfg.ctrl_rotation_deg))
    if abs(rot_rad) < 1e-9:
        tendon_xml = ""
        actuator_xml = (
            f'    <motor name="act_x" joint="joint_x" gear="{cfg.gear_x:.6f}" ctrllimited="true" ctrlrange="-1 1"/>\n'
            f'    <motor name="act_y" joint="joint_y" gear="{cfg.gear_y:.6f}" ctrllimited="true" ctrlrange="-1 1"/>'
        )
    else:
        c = math.cos(rot_rad)
        s = math.sin(rot_rad)
        # Native MuJoCo fixed-tendon coupling: action 0 drives (cos*x + sin*y), action 1 drives (-sin*x + cos*y).
        tendon_xml = f"""
  <tendon>
    <fixed name="tendon_x">
      <joint joint="joint_x" coef="{c:.8f}"/>
      <joint joint="joint_y" coef="{s:.8f}"/>
    </fixed>
    <fixed name="tendon_y">
      <joint joint="joint_x" coef="{-s:.8f}"/>
      <joint joint="joint_y" coef="{c:.8f}"/>
    </fixed>
  </tendon>"""
        actuator_xml = (
            f'    <motor name="act_x" tendon="tendon_x" gear="{cfg.gear_x:.6f}" ctrllimited="true" ctrlrange="-1 1"/>\n'
            f'    <motor name="act_y" tendon="tendon_y" gear="{cfg.gear_y:.6f}" ctrllimited="true" ctrlrange="-1 1"/>'
        )

    outer_y_half = rm_y + 0.05
    return f"""
<mujoco model="mqr_jepa_tworoom_{cfg.shift_name}">
  <option timestep="0.02" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom friction="0.1 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3.0 2.5 0.1" pos="0 0 -0.15" contype="0" conaffinity="0"/>

    <geom name="wall_left"   type="box" size="0.05 {outer_y_half:.6f} 0.2" pos="-2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_right"  type="box" size="0.05 {outer_y_half:.6f} 0.2" pos=" 2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_top"    type="box" size="2.10 0.05 0.2" pos=" 0.0  {outer_y_half:.6f} 0.0" contype="1" conaffinity="1"/>
    <geom name="wall_bottom" type="box" size="2.10 0.05 0.2" pos=" 0.0 {-outer_y_half:.6f} 0.0" contype="1" conaffinity="1"/>

{div_xml}

    <geom name="gate_upper" type="box" size="0.05 {gate_hw:.6f} 0.2" pos="0.0 {u_y:.6f} 0.0" contype="1" conaffinity="1"/>
    <geom name="gate_lower" type="box" size="0.05 {gate_hw:.6f} 0.2" pos="0.0 {l_y:.6f} 0.0" contype="1" conaffinity="1"/>

    <site name="goal_site" pos="{cfg.goal_x:.6f} {cfg.goal_y:.6f} 0.0" size="0.22"/>

    <body name="agent" pos="0 0 0">
      <joint name="joint_x" type="slide" axis="1 0 0" damping="{cfg.damping:.6f}"/>
      <joint name="joint_y" type="slide" axis="0 1 0" damping="{cfg.damping:.6f}"/>
      <geom name="agent_geom" type="sphere" size="0.12" mass="{cfg.agent_mass:.6f}" contype="1" conaffinity="1"/>
    </body>
  </worldbody>{tendon_xml}
  <actuator>
{actuator_xml}
  </actuator>
</mujoco>
"""


class ShiftedMuJoCoTwoRoomEnv(MuJoCoTwoRoomEnv):
    """MuJoCo 3.3.7 shifted-physics TwoRoom environment compatible with ``MuJoCoTwoRoomEnv``."""

    def __init__(self, config: Union[ShiftedTwoRoomConfig, TwoRoomConfig, str, None] = None) -> None:
        self.cfg: ShiftedTwoRoomConfig = resolve_shifted_config(config)
        self.xml: str = build_shifted_tworoom_xml(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self._gate_upper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_upper")
        self._gate_lower_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_lower")
        self._agent_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "agent_geom")
        self.open_door = 1

        # Precompute exact inverse actuation matrix M^{-1} where f_world = M @ ctrl + bias.
        rot_rad = math.radians(float(self.cfg.ctrl_rotation_deg))
        c, s = math.cos(rot_rad), math.sin(rot_rad)
        self._act_matrix = np.array(
            [
                [self.cfg.gear_x * c, -self.cfg.gear_y * s],
                [self.cfg.gear_x * s, self.cfg.gear_y * c],
            ],
            dtype=np.float64,
        )
        self._act_matrix_inv = np.linalg.inv(self._act_matrix)

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, float | bool]]:
        """Apply continuous 2D action in [-1, 1]^2 and advance real MuJoCo physics ``substeps`` times."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[0] = float(act[0])
        self.data.ctrl[1] = float(act[1])
        hit_closed_gate = False
        closed_id = self._gate_lower_id if self.open_door == 1 else self._gate_upper_id
        has_bias = (abs(self.cfg.ctrl_bias_x) > 1e-12) or (abs(self.cfg.ctrl_bias_y) > 1e-12)
        for _ in range(self.cfg.substeps):
            if has_bias:
                self.data.qfrc_applied[0] = float(self.cfg.ctrl_bias_x)
                self.data.qfrc_applied[1] = float(self.cfg.ctrl_bias_y)
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(self.data.ncon):
                con = self.data.contact[c_idx]
                geoms = (int(con.geom1), int(con.geom2))
                if self._agent_geom_id in geoms and closed_id in geoms:
                    hit_closed_gate = True
        pos = np.array([float(self.data.qpos[0]), float(self.data.qpos[1])], dtype=np.float64)
        dist = float(np.linalg.norm(pos - np.array([self.cfg.goal_x, self.cfg.goal_y])))
        obs = self.get_obs()
        return obs, {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "goal_dist": dist,
            "reached": bool(dist <= self.cfg.goal_radius),
            "hit_closed_gate": hit_closed_gate,
        }

    def expert_waypoint_action(self, target_door: int) -> np.ndarray:
        """Physics-compensated closed-loop target-world expert steering through ``target_door``."""
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        door_y = self.cfg.door_center_y(target_door)

        if x < -0.22:
            # Align cleanly vertically before approaching the central wall, especially under wide/asymmetric shifts.
            if abs(y - door_y) > 0.14:
                tx, ty = max(x, -0.45), door_y
            else:
                tx, ty = -0.15, door_y
        elif x < 0.26:
            tx, ty = 0.48, door_y
        else:
            tx, ty = self.cfg.goal_x, self.cfg.goal_y

        dx, dy = tx - x, ty - y
        # Desired world-space PD force scaled for the target world's mass & damping so
        # slippery worlds damp oscillations while viscous worlds push briskly.
        kp = 24.0 * max(0.7, self.cfg.damping / 3.0) + 8.0 * self.cfg.agent_mass
        kd = max(2.0, 5.8 * math.sqrt(self.cfg.agent_mass) - 0.5 * self.cfg.damping)
        fx_des = kp * dx - kd * vx - self.cfg.ctrl_bias_x
        fy_des = kp * dy - kd * vy - self.cfg.ctrl_bias_y

        # Invert the native MuJoCo tendon/gear matrix to obtain normalized motor controls.
        u = self._act_matrix_inv @ np.array([fx_des, fy_des], dtype=np.float64)
        max_abs = max(abs(u[0]), abs(u[1]))
        if max_abs > 1.0:
            u = u / max_abs
        return u.astype(np.float32)

    def verify_door_physics(self) -> Dict[str, object]:
        """Confirm via real ``mujoco.mj_step`` rollouts that open doorways pass and closed doorways block."""
        results: Dict[str, object] = {"shift_name": self.cfg.shift_name}
        all_ok = True
        for open_door, tag in ((+1, "upper"), (-1, "lower")):
            good = self.rollout_expert(open_door=open_door, chosen_door=open_door)
            bad = self.rollout_expert(open_door=open_door, chosen_door=-open_door)
            open_ok = bool(good["reached"]) and (not bool(good["hit_closed_gate"])) and float(good["obs"][-1, 0]) > 0.5
            closed_ok = (not bool(bad["reached"])) and bool(bad["hit_closed_gate"]) and float(bad["obs"][-1, 0]) < 0.0
            results[f"{tag}_open_reached"] = open_ok
            results[f"{tag}_open_steps"] = int(good["steps"])
            results[f"{tag}_closed_blocked"] = closed_ok
            results[f"{tag}_closed_final_x"] = float(bad["obs"][-1, 0])
            all_ok = all_ok and open_ok and closed_ok
        results["passed"] = all_ok
        return results

    def verify_physics(self) -> Dict[str, object]:
        """Alias for ``verify_door_physics`` matching the shared MuJoCo robotics protocol."""
        return self.verify_door_physics()


def _shifted_task_open_door(cue_seq: Sequence[int], task_id: int) -> int:
    """Map an early cue sequence to the physically open doorway (+1 upper, -1 lower).

    - Task 0 (A): follow cue 0 (``cue_seq[0]``)
    - Task 1 (B): canonicalized shared rule (``cue_seq[0]``)
    - Task 2 (C): polarity reversal (``-cue_seq[0]``)
    - Task 3 (D): cross-cue XOR composition (``cue_seq[0] * cue_seq[1]``)
    - Task 4 (E7): 7-write collision (``cue_seq[0]`` after 6 subsequent writes in ch 0)
    - Task 5 (F): 3-cue parity (``cue_seq[0] * cue_seq[1] * cue_seq[2]``)
    """
    if task_id in (0, 1):
        return int(cue_seq[0])
    if task_id == 2:
        return int(-cue_seq[0])
    if task_id == 3:
        return int(cue_seq[0] * cue_seq[1])
    if task_id == 4:
        return int(cue_seq[0])
    if task_id == 5:
        return int(cue_seq[0] * cue_seq[1] * cue_seq[2])
    raise ValueError(f"Unknown task_id: {task_id}")


def generate_shifted_quartet_dataset(
    seed: int,
    n_quartets: int,
    cfg: Union[ShiftedTwoRoomConfig, TwoRoomConfig, str, None] = None,
    *,
    task_id: int = 0,
) -> List[TwoRoomEpisode]:
    """Generate ``4 * n_quartets`` paired shifted-physics MuJoCo TwoRoom episodes.

    Maintains the exact bit-identical quartet invariant: all 4 episodes inside every quartet
    share the EXACT same decision-time observation ``obs_seq[-1]``, ``goal_obs``,
    ``prev_action``, and delay distractor sequence (unless ``full_observable=True``).
    """
    scfg = resolve_shifted_config(cfg)
    env = ShiftedMuJoCoTwoRoomEnv(scfg)
    rng = np.random.default_rng(int(seed))

    expert_cache = {
        +1: env.rollout_expert(+1),
        -1: env.rollout_expert(-1),
    }
    if not (expert_cache[+1]["reached"] and not expert_cache[+1]["hit_closed_gate"]):
        raise RuntimeError(f"Shift '{scfg.shift_name}' failed physics reach check on upper door")
    if not (expert_cache[-1]["reached"] and not expert_cache[-1]["hit_closed_gate"]):
        raise RuntimeError(f"Shift '{scfg.shift_name}' failed physics reach check on lower door")

    cells = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    episodes: List[TwoRoomEpisode] = []
    goal_vec = env.goal_obs()
    prev_a = np.zeros(2, dtype=np.float32)

    for q_idx in range(n_quartets):
        if scfg.distractor_mode == "continuous":
            distractors = rng.uniform(
                -scfg.distractor_scale, scfg.distractor_scale, size=(scfg.delay, 2)
            ).astype(np.float32)
        elif scfg.distractor_mode == "silent":
            distractors = np.zeros((scfg.delay, 2), dtype=np.float32)
        else:
            raise ValueError(f"Unknown distractor_mode: {scfg.distractor_mode}")

        mid_cues = tuple(int(rng.choice([-1, 1])) for _ in range(5))
        # Balanced 3rd cue for Task F (3-cue parity) alternating per quartet so every dataset is 50/50.
        aux_cue = 1 if (q_idx % 2 == 0) else -1
        if rng.random() < 0.5 and n_quartets == 1:
            aux_cue = -aux_cue

        for s_rel, s_irr in cells:
            if task_id == 4:
                cue_seq: Tuple[int, ...] = (s_rel, *mid_cues, s_irr)
                n_cue_frames = 7
            elif task_id == 5:
                cue_seq = (s_rel, s_irr, aux_cue)
                n_cue_frames = 3
            else:
                cue_seq = (s_rel, s_irr)
                n_cue_frames = scfg.n_cue_steps

            open_door = _shifted_task_open_door(cue_seq, task_id)
            env.reset(open_door=open_door)

            frames: List[np.ndarray] = []
            masks: List[float] = []

            for t_c in range(n_cue_frames):
                if scfg.no_cue:
                    c0, c1 = 0.0, 0.0
                elif task_id == 4:
                    c0, c1 = float(cue_seq[t_c]), 0.0
                elif task_id == 5:
                    if t_c == 0:
                        c0, c1 = float(s_rel), 0.0
                    elif t_c == 1:
                        c0, c1 = 0.0, float(s_irr)
                    else:
                        c0, c1 = float(aux_cue), 0.0
                else:
                    if t_c == 0:
                        c0, c1 = float(s_rel), 0.0
                    elif t_c == 1:
                        c0, c1 = 0.0, float(s_irr)
                    else:
                        c0, c1 = 0.0, 0.0
                frames.append(env.get_obs(cue_rel=c0, cue_irr=c1, phase_cue=1.0))
                masks.append(1.0)

            for t_d in range(scfg.delay):
                d0, d1 = float(distractors[t_d, 0]), float(distractors[t_d, 1])
                frames.append(env.get_obs(cue_rel=d0, cue_irr=d1, phase_cue=0.0))
                masks.append(1.0 if scfg.distractor_mode == "continuous" else 0.0)

            dec_obs = env.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0)
            frames.append(dec_obs)
            masks.append(0.0)

            exp_traj = expert_cache[open_door]
            first_act = exp_traj["actions"][0].copy()
            next_obs = exp_traj["obs"][1].copy()

            episodes.append(
                TwoRoomEpisode(
                    obs_seq=np.stack(frames, axis=0),
                    write_mask=np.asarray(masks, dtype=np.float32),
                    goal_obs=goal_vec.copy(),
                    prev_action=prev_a.copy(),
                    open_door=open_door,
                    relevant_cue=s_rel,
                    irrelevant_cue=s_irr,
                    cue_sequence=cue_seq,
                    task_id=task_id,
                    first_action_target=first_act,
                    next_obs_target=next_obs,
                    nav_obs=exp_traj["obs"].copy(),
                    nav_actions=exp_traj["actions"].copy(),
                )
            )
    return episodes


def verify_shifted_quartets(
    episodes: Sequence[TwoRoomEpisode],
    cfg: Union[ShiftedTwoRoomConfig, TwoRoomConfig, str, None] = None,
    *,
    full_observable: bool = False,
) -> Dict[str, object]:
    """Verify both shifted-world MuJoCo door physics and bit-identical quartet invariants."""
    if len(episodes) == 0 or len(episodes) % 4 != 0:
        raise ValueError("episodes must be a non-empty multiple of 4")
    scfg = resolve_shifted_config(cfg)
    env = ShiftedMuJoCoTwoRoomEnv(scfg)
    phys = env.verify_door_physics()
    if not phys["passed"]:
        raise AssertionError(f"Physics verification failed for shift '{scfg.shift_name}': {phys}")

    for start in range(0, len(episodes), 4):
        q = episodes[start : start + 4]
        ref_dec = q[0].obs_seq[-1]
        ref_goal = q[0].goal_obs
        ref_prev = q[0].prev_action
        for ep in q[1:]:
            if not full_observable and not np.array_equal(ep.obs_seq[-1], ref_dec):
                raise AssertionError("Decision-time observations must be bit-identical within quartet")
            if not np.array_equal(ep.goal_obs, ref_goal):
                raise AssertionError("Goal observations must be bit-identical within quartet")
            if not np.array_equal(ep.prev_action, ref_prev):
                raise AssertionError("Previous actions must be bit-identical within quartet")

    return {
        "n_episodes": len(episodes),
        "n_quartets": len(episodes) // 4,
        "seq_len": int(episodes[0].obs_seq.shape[0]),
        "physics_verified": True,
        "physics": phys,
    }


def verify_all_preset_shifts() -> Dict[str, Dict[str, object]]:
    """Verify real MuJoCo open-pass and closed-block physics across every preset in ``PRESET_SHIFTS``."""
    out: Dict[str, Dict[str, object]] = {}
    for name, cfg in PRESET_SHIFTS.items():
        out[name] = ShiftedMuJoCoTwoRoomEnv(cfg).verify_door_physics()
    return out

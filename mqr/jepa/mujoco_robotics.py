"""Multi-Task MuJoCo 3.3.7 Embodied Robotic Control Suite for MQR x JEPA.

Mirrors INTACT-JEPA's canonical physical control domains using real ``mujoco.MjModel`` /
``mujoco.mj_step`` joint, torque, and contact physics across three environments:

1. ``MuJoCoReacherEnv``:
   Real 2-link articulated planar robotic arm (hinge shoulder + hinge elbow, torque motors,
   fingertip site) with:
   - Standard Markovian multi-goal reaching (arbitrary 2D workspace targets).
   - Partially-Observable / Non-Markovian ``PO-Reacher``: early cue specifies which symmetric
     physical barrier pin (upper vs lower workspace) is retracted, followed by ``L`` steps of
     silent or continuous sensory distractors with bit-identical decision-time state.
   - Shifted-Physics dynamics presets (heavy payload, low-damping slippery, asymmetric/coupled
     actuator gain + external torque bias) for few-shot transfer.

2. ``MuJoCoPushCubeEnv``:
   Real contact-rich planar robotic manipulation under gravity (``g = -9.81``): an actuated
   2-DoF cylindrical robot pusher physically collides with and pushes a free-body rigid cube
   experiencing real Coulomb floor friction (``mu * m * g``) into a 2D goal zone, with:
   - Standard Markovian multi-goal pushing.
   - Partially-Observable ``PO-PushCube``: early cue specifies which symmetric target bin
     (upper vs lower) is active, erased over delay ``L`` with continuous distractors.
   - Shifted-Physics contact presets (slippery ice puck, heavy rubber block, biased pusher).

3. ``MuJoCoTwoRoomEnv`` adapter:
   Wraps ``mqr.jepa.mujoco_tworoom.MuJoCoTwoRoomEnv`` (and optionally ``ShiftedMuJoCoTwoRoomEnv``
   from ``mqr.jepa.mujoco_transfer``) into the unified ``RoboticsEpisode`` interface.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from .mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    TwoRoomEpisode,
    generate_tworoom_quartet_dataset,
)


# ---------------------------------------------------------------------------
# Unified Robotics Episode & Tensor Collation
# ---------------------------------------------------------------------------


@dataclass
class RoboticsEpisode:
    """Unified episode container across Reacher, PushCube, and TwoRoom domains."""

    env_name: str                      # "reacher", "pushcube", "tworoom"
    mode: str                          # "markov", "po", "shifted"
    obs_seq: np.ndarray                # [T_hist, obs_dim] observations up to & including decision step
    write_mask: np.ndarray             # [T_hist] 1.0 on active cue/distractor writes, else 0.0
    goal_obs: np.ndarray               # [obs_dim] goal observation known BEFORE acting
    prev_action: np.ndarray            # [action_dim] previous action before decision step
    first_action_target: np.ndarray    # [action_dim] expert action at decision step
    next_obs_target: np.ndarray        # [obs_dim] true MuJoCo post-first-action observation
    nav_obs: np.ndarray                # [T_nav + 1, obs_dim] full expert closed-loop rollout obs
    nav_actions: np.ndarray            # [T_nav, action_dim] full expert closed-loop rollout actions
    regime: int                        # +1/-1 hidden branch in PO mode (or open_door), 0 in markov
    relevant_cue: int                  # -1/+1 in PO mode, 0 in markov
    irrelevant_cue: int                # -1/+1 in PO mode, 0 in markov
    init_qpos: np.ndarray              # exact MuJoCo qpos at decision/start step
    init_qvel: np.ndarray              # exact MuJoCo qvel at decision/start step
    goal_xy: np.ndarray                # [2] true physical 2D target position (for physics scoring)
    task_id: int = 0                   # rule/task index (0=A, 2=C reverse, 3=D XOR, etc.)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def open_door(self) -> int:
        """Duck-type alias for ``regime`` matching ``TwoRoomEpisode.open_door``."""
        return self.regime

    @property
    def metadata(self) -> Dict[str, Any]:
        """Duck-type alias for ``meta`` matching swarm robotics protocol."""
        return self.meta


def episodes_to_robotics_tensors(
    episodes: Sequence[RoboticsEpisode],
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate ``RoboticsEpisode`` sequences into batched PyTorch tensors."""
    return {
        "obs_seq": torch.from_numpy(np.stack([e.obs_seq for e in episodes])).to(device),
        "write_mask": torch.from_numpy(np.stack([e.write_mask for e in episodes])).to(device),
        "goal_obs": torch.from_numpy(np.stack([e.goal_obs for e in episodes])).to(device),
        "prev_action": torch.from_numpy(np.stack([e.prev_action for e in episodes])).to(device),
        "first_action": torch.from_numpy(np.stack([e.first_action_target for e in episodes])).to(device),
        "next_obs": torch.from_numpy(np.stack([e.next_obs_target for e in episodes])).to(device),
        "regime": torch.tensor([e.regime for e in episodes], dtype=torch.float32, device=device),
        "open_door": torch.tensor([e.regime for e in episodes], dtype=torch.float32, device=device),
        "goal_xy": torch.from_numpy(np.stack([e.goal_xy for e in episodes])).to(device),
        "task_id": torch.tensor([e.task_id for e in episodes], dtype=torch.long, device=device),
    }


def build_dense_trajectory_tensors(
    episodes: Sequence[RoboticsEpisode],
    *,
    macro_horizon: int = 4,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Extract dense closed-loop transitions ``(obs_t, prev_a_t, a_t, obs_{t+1}, obs_{t+k}, ep_idx)``.

    Used for fair training of ALL world models (MQR-INTACT, INTACT, MemJEPA, LeWM, JEPA-TTT)
    so both the direct actor and forward predictor learn full multi-step closed-loop physics.
    """
    obs_t, prev_a, act_t, next_obs, macro_obs, ep_idx = [], [], [], [], [], []
    for i, ep in enumerate(episodes):
        t_nav = ep.nav_actions.shape[0]
        act_dim = ep.nav_actions.shape[1]
        for t in range(t_nav):
            obs_t.append(ep.nav_obs[t])
            prev_a.append(ep.prev_action if t == 0 else ep.nav_actions[t - 1])
            act_t.append(ep.nav_actions[t])
            next_obs.append(ep.nav_obs[t + 1])
            k_idx = min(t + macro_horizon, t_nav)
            macro_obs.append(ep.nav_obs[k_idx])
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
# Environment 1: Real MuJoCo 2-Link Articulated Reacher
# ---------------------------------------------------------------------------


def _build_reacher_xml(
    *,
    link1_mass: float = 0.40,
    link2_mass: float = 0.30,
    damping0: float = 0.35,
    damping1: float = 0.25,
    gear0: float = 2.2,
    gear1: float = 1.8,
) -> str:
    return f"""
<mujoco model="mqr_jepa_reacher">
  <compiler angle="radian"/>
  <option timestep="0.01" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom friction="0.15 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="1.0 1.0 0.05" pos="0 0 0" contype="0" conaffinity="0"/>
    <geom name="base_post" type="cylinder" size="0.035 0.05" pos="0 0 0.05" contype="0" conaffinity="0"/>

    <!-- Retractable physical workspace barriers for PO-Reacher obstacle-avoidance mode (compiled active, toggled per episode) -->
    <geom name="pin_upper" type="box" size="0.03 0.21 0.06" pos="0.0  0.34 0.05" contype="1" conaffinity="1"/>
    <geom name="pin_lower" type="box" size="0.03 0.21 0.06" pos="0.0 -0.34 0.05" contype="1" conaffinity="1"/>

    <site name="target_site" pos="-0.34 0.0 0.05" size="0.04"/>

    <!-- 2-Link Articulated Robotic Arm -->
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


@dataclass(frozen=True)
class ReacherConfig:
    """Configuration for the MuJoCo 2-Link Robotic Reacher environment."""

    mode: str = "markov"               # "markov" or "po"
    delay: int = 32                    # PO delay length L
    distractor_mode: str = "continuous"  # "silent" or "continuous"
    distractor_scale: float = 0.65
    n_cue_steps: int = 2
    substeps: int = 4                  # 4 * 0.01s = 0.04s per control step
    max_steps: int = 45
    goal_radius: float = 0.065
    # Physical parameters (modifiable for shifted-physics transfer)
    link1_mass: float = 0.40
    link2_mass: float = 0.30
    damping0: float = 0.35
    damping1: float = 0.25
    gear0: float = 2.2
    gear1: float = 1.8
    # Optional actuator calibration drift / cross-coupling (0 = nominal)
    torque_coupling: float = 0.0       # ctrl_eff = [u0 + c*u1 + b0, u1 - c*u0 + b1]
    torque_bias0: float = 0.0
    torque_bias1: float = 0.0
    torque_sign: float = 1.0           # +1 nominal, -1 inverted polarity shift
    # PO control flags
    full_observable: bool = False
    no_cue: bool = False
    po_goal_x: float = -0.34
    po_goal_y: float = 0.0
    obs_dim: int = 14                  # [c0, s0, c1, s1, dq0/6, dq1/6, tx, ty, gx, gy, c_rel, c_irr, phase, reg_full]


REACHER_PHYSICS_SHIFTS: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    "heavy_damped": {
        "link1_mass": 1.35,
        "link2_mass": 1.10,
        "damping0": 1.05,
        "damping1": 0.80,
        "gear0": 2.40,
        "gear1": 2.00,
        "torque_bias0": -0.30,
        "torque_bias1": 0.25,
    },
    "slippery_fast": {
        "link1_mass": 0.18,
        "link2_mass": 0.14,
        "damping0": 0.04,
        "damping1": 0.03,
        "gear0": 3.8,
        "gear1": 3.2,
    },
    "coupled_drift": {
        "link1_mass": 0.65,
        "link2_mass": 0.50,
        "damping0": 0.40,
        "damping1": 0.30,
        "gear0": 1.40,
        "gear1": 2.40,
        "torque_coupling": 1.35,
        "torque_bias0": 0.38,
        "torque_bias1": -0.35,
    },
    "inverted_polarity": {
        "torque_sign": -1.0,
    },
}


def _wrap_angle(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def _reacher_ik(gx: float, gy: float, elbow_sign: int = 1) -> Tuple[float, float]:
    """Exact analytical 2-link IK for link lengths L1=L2=0.25."""
    l1 = l2 = 0.25
    r = math.hypot(gx, gy)
    r = max(0.06, min(r, l1 + l2 - 1e-4))
    cos_q1 = max(-1.0, min(1.0, (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    q1 = float(elbow_sign) * math.acos(cos_q1)
    q1 = max(-2.75, min(2.75, q1))
    phi = math.atan2(gy, gx)
    psi = math.atan2(l2 * math.sin(q1), l1 + l2 * math.cos(q1))
    q0 = _wrap_angle(phi - psi)
    return q0, q1


class MuJoCoReacherEnv:
    """Real MuJoCo 3.3.7 2-link articulated robotic arm environment."""

    L1 = 0.25
    L2 = 0.25

    def __init__(self, config: ReacherConfig | None = None) -> None:
        self.cfg = config or ReacherConfig()
        xml = _build_reacher_xml(
            link1_mass=self.cfg.link1_mass,
            link2_mass=self.cfg.link2_mass,
            damping0=self.cfg.damping0,
            damping1=self.cfg.damping1,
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
        self.goal_xy = np.array([self.cfg.po_goal_x, self.cfg.po_goal_y], dtype=np.float32)
        self.regime = 0  # 0=no pins (markov), +1=upper clear (pin_lower solid), -1=lower clear (pin_upper solid)

    def set_barrier_regime(self, regime: int) -> None:
        """Configure physical MuJoCo barrier pins: 0=both retracted, +1=upper clear, -1=lower clear."""
        if regime not in (-1, 0, 1):
            raise ValueError("regime must be -1, 0, or +1")
        self.regime = int(regime)
        if regime == 0:
            for gid in (self._pin_upper_id, self._pin_lower_id):
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0
        elif regime == 1:
            # Upper path clear, lower barrier physically solid
            self.model.geom_contype[self._pin_upper_id] = 0
            self.model.geom_conaffinity[self._pin_upper_id] = 0
            self.model.geom_contype[self._pin_lower_id] = 1
            self.model.geom_conaffinity[self._pin_lower_id] = 1
        else:
            # Lower path clear, upper barrier physically solid
            self.model.geom_contype[self._pin_upper_id] = 1
            self.model.geom_conaffinity[self._pin_upper_id] = 1
            self.model.geom_contype[self._pin_lower_id] = 0
            self.model.geom_conaffinity[self._pin_lower_id] = 0

    def reset(
        self,
        *,
        qpos: Optional[Sequence[float]] = None,
        qvel: Optional[Sequence[float]] = None,
        goal_xy: Optional[Sequence[float]] = None,
        regime: int = 0,
    ) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.set_barrier_regime(regime)
        if qpos is not None:
            self.data.qpos[:2] = np.asarray(qpos, dtype=np.float64)
        else:
            self.data.qpos[:2] = 0.0
        if qvel is not None:
            self.data.qvel[:2] = np.asarray(qvel, dtype=np.float64)
        else:
            self.data.qvel[:2] = 0.0
        self.data.ctrl[:] = 0.0
        if goal_xy is not None:
            self.goal_xy = np.asarray(goal_xy, dtype=np.float32).reshape(2)
        else:
            self.goal_xy = np.array([self.cfg.po_goal_x, self.cfg.po_goal_y], dtype=np.float32)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def fingertip_xy(self) -> np.ndarray:
        return self.data.site_xpos[self._tip_site_id, :2].astype(np.float64).copy()

    def get_obs(
        self,
        *,
        cue_rel: float = 0.0,
        cue_irr: float = 0.0,
        phase_cue: float = 0.0,
    ) -> np.ndarray:
        q0 = float(self.data.qpos[0])
        q1 = float(self.data.qpos[1])
        dq0 = float(self.data.qvel[0])
        dq1 = float(self.data.qvel[1])
        tip = self.fingertip_xy()
        reg_obs = float(self.regime) if self.cfg.full_observable else 0.0
        return np.array(
            [
                math.cos(q0),
                math.sin(q0),
                math.cos(q1),
                math.sin(q1),
                dq0 / 6.0,
                dq1 / 6.0,
                float(tip[0]),
                float(tip[1]),
                float(self.goal_xy[0] - tip[0]),
                float(self.goal_xy[1] - tip[1]),
                float(cue_rel),
                float(cue_irr),
                float(phase_cue),
                reg_obs,
            ],
            dtype=np.float32,
        )

    def goal_obs(self, goal_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        g = self.goal_xy if goal_xy is None else np.asarray(goal_xy, dtype=np.float32).reshape(2)
        return np.array(
            [
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
                float(g[0]), float(g[1]),
                0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            dtype=np.float32,
        )

    def _effective_ctrl(self, action: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        s = self.cfg.torque_sign
        c = self.cfg.torque_coupling
        u0 = s * (u[0] + c * u[1]) + self.cfg.torque_bias0
        u1 = s * (u[1] - c * u[0]) + self.cfg.torque_bias1
        return np.clip(np.array([u0, u1], dtype=np.float64), -1.0, 1.0)

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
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
        obs = self.get_obs()
        return obs, {
            "tip_x": float(tip[0]),
            "tip_y": float(tip[1]),
            "goal_dist": dist,
            "reached": bool(dist <= self.cfg.goal_radius),
            "hit_barrier": hit_pin,
        }

    def expert_action(self, target_regime: Optional[int] = None) -> np.ndarray:
        """Closed-loop inverse-kinematics PD torque controller adapted to current physics."""
        q0 = float(self.data.qpos[0])
        q1 = float(self.data.qpos[1])
        dq0 = float(self.data.qvel[0])
        dq1 = float(self.data.qvel[1])
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])
        reg = self.regime if target_regime is None else int(target_regime)

        if reg != 0:
            # PO-Reacher: sweep cleanly through the clear half-plane (upper if reg=+1, lower if reg=-1)
            # without crossing the blocked barrier at x=0!
            q0_goal, q1_goal = _reacher_ik(gx, gy, elbow_sign=reg)
            # Ensure q0_goal is reached by sweeping on the reg side (sign(q0) == reg)
            if reg == 1:
                q0_g_unwrapped = q0_goal if q0_goal >= 0.0 else q0_goal + 2.0 * math.pi
                if q0 < 1.35:
                    q0_des, q1_des = 1.85, 0.85
                else:
                    q0_des, q1_des = q0_g_unwrapped, q1_goal
                e0 = q0_des - q0
            else:
                q0_g_unwrapped = q0_goal if q0_goal <= 0.0 else q0_goal - 2.0 * math.pi
                if q0 > -1.35:
                    q0_des, q1_des = -1.85, -0.85
                else:
                    q0_des, q1_des = q0_g_unwrapped, q1_goal
                e0 = q0_des - q0
            e1 = q1_des - q1
        else:
            # Markovian mode: consistent canonical elbow-up IK branch so expert policy is
            # smooth and single-valued across the entire workspace!
            q0_des, q1_des = _reacher_ik(gx, gy, elbow_sign=1)
            e0 = _wrap_angle(q0_des - q0)
            e1 = q1_des - q1

        # Scale PD torque by link mass / gear so expert succeeds cleanly across shifted physics too
        mass_scale = (self.cfg.link1_mass + self.cfg.link2_mass) / 0.70
        kp0 = 2.6 * mass_scale / max(self.cfg.gear0 / 2.2, 0.4)
        kp1 = 2.4 * mass_scale / max(self.cfg.gear1 / 1.8, 0.4)
        kd0 = 0.42 * math.sqrt(mass_scale) / max(self.cfg.gear0 / 2.2, 0.4)
        kd1 = 0.34 * math.sqrt(mass_scale) / max(self.cfg.gear1 / 1.8, 0.4)

        tau_eff0 = kp0 * e0 - kd0 * dq0
        tau_eff1 = kp1 * e1 - kd1 * dq1

        # Invert actuator coupling/bias/sign so the expert produces the exact true command
        # needed on shifted-physics robots (for K-shot target demonstrations).
        rhs0 = (tau_eff0 - self.cfg.torque_bias0) * self.cfg.torque_sign
        rhs1 = (tau_eff1 - self.cfg.torque_bias1) * self.cfg.torque_sign
        c = self.cfg.torque_coupling
        det = 1.0 + c * c
        u0 = (rhs0 - c * rhs1) / det
        u1 = (c * rhs0 + rhs1) / det
        return np.clip(np.array([u0, u1], dtype=np.float32), -1.0, 1.0)

    def rollout_expert(
        self,
        *,
        qpos: Optional[Sequence[float]] = None,
        qvel: Optional[Sequence[float]] = None,
        goal_xy: Optional[Sequence[float]] = None,
        regime: int = 0,
        chosen_regime: Optional[int] = None,
    ) -> Dict[str, Any]:
        obs = self.reset(qpos=qpos, qvel=qvel, goal_xy=goal_xy, regime=regime)
        obs_list = [obs]
        act_list = []
        hit_barrier = False
        reached = False
        min_dist = float("inf")
        final_dist = float("inf")
        target_reg = regime if chosen_regime is None else int(chosen_regime)
        for _ in range(self.cfg.max_steps):
            act = self.expert_action(target_regime=target_reg)
            obs, info = self.step_physics(act)
            act_list.append(act)
            obs_list.append(obs)
            hit_barrier = hit_barrier or bool(info["hit_barrier"])
            final_dist = float(info["goal_dist"])
            min_dist = min(min_dist, final_dist)
            if info["reached"] and not hit_barrier:
                reached = True
                break
        return {
            "obs": np.stack(obs_list, axis=0),
            "actions": np.stack(act_list, axis=0),
            "reached": reached,
            "hit_barrier": hit_barrier,
            "final_dist": final_dist,
            "min_dist": min_dist,
            "steps": len(act_list),
        }

    def rollout_policy(
        self,
        episode: RoboticsEpisode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Execute a full closed-loop MuJoCo rollout driven by a learned policy."""
        obs = self.reset(
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
            goal_xy=episode.goal_xy,
            regime=episode.regime,
        )
        prev_a = episode.prev_action.copy()
        hit_barrier = False
        reached = False
        min_dist = float("inf")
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
            min_dist = min(min_dist, final_dist)
            if info["reached"] and not hit_barrier:
                reached = True
                break
        return {
            "reached": reached,
            "hit_barrier": hit_barrier,
            "final_dist": final_dist,
            "min_dist": min_dist,
            "chosen_regime": chosen_sign,
            "first_action_correct": bool(chosen_sign == episode.regime) if episode.regime != 0 else bool(reached),
            "steps": steps_taken,
        }

    def verify_physics(self) -> Dict[str, Any]:
        """Verify real MuJoCo hinge torques and PO barrier collision physics."""
        markov = self.rollout_expert(qpos=[0.0, 0.0], qvel=[0.0, 0.0], goal_xy=[-0.22, 0.22], regime=0)
        good_p = self.rollout_expert(qpos=[0.0, 0.0], qvel=[0.0, 0.0], goal_xy=[-0.34, 0.0], regime=1, chosen_regime=1)
        bad_p = self.rollout_expert(qpos=[0.0, 0.0], qvel=[0.0, 0.0], goal_xy=[-0.34, 0.0], regime=1, chosen_regime=-1)
        return {
            "markov_reached": bool(markov["reached"]),
            "po_open_reached": bool(good_p["reached"] and not good_p["hit_barrier"]),
            "po_blocked_collided": bool(bad_p["hit_barrier"] and not bad_p["reached"]),
            "physics_verified": bool(
                markov["reached"] and good_p["reached"] and not good_p["hit_barrier"] and bad_p["hit_barrier"] and not bad_p["reached"]
            ),
        }


def _rule_regime(s_rel: int, s_irr: int, task_id: int) -> int:
    if task_id in (0, 1):
        return int(s_rel)
    if task_id == 2:
        return int(-s_rel)
    if task_id == 3:
        return int(s_rel * s_irr)
    raise ValueError(f"Unknown task_id: {task_id}")


def generate_reacher_dataset(
    seed: int,
    n_episodes: int,
    config: ReacherConfig | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsEpisode]:
    """Generate deterministic MuJoCo Reacher episodes (Markovian or PO quartets)."""
    cfg = config or ReacherConfig()
    env = MuJoCoReacherEnv(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[RoboticsEpisode] = []
    prev_a = np.zeros(2, dtype=np.float32)

    if cfg.mode == "markov":
        for _ in range(n_episodes):
            q0 = float(rng.uniform(-math.pi, math.pi))
            q1 = float(rng.uniform(-1.5, 1.5))
            r_g = float(rng.uniform(0.16, 0.43))
            th_g = float(rng.uniform(-math.pi, math.pi))
            goal_xy = np.array([r_g * math.cos(th_g), r_g * math.sin(th_g)], dtype=np.float32)
            init_qpos = np.array([q0, q1], dtype=np.float64)
            init_qvel = np.zeros(2, dtype=np.float64)

            roll = env.rollout_expert(qpos=init_qpos, qvel=init_qvel, goal_xy=goal_xy, regime=0)
            obs0 = roll["obs"][0]
            # Physically exact zero-velocity goal observation (matching INTACT / V-JEPA2-AC goal frame)
            g_obs = roll["obs"][-1].copy()
            g_obs[4:6] = 0.0
            g_obs[6:8] = goal_xy
            g_obs[8:10] = 0.0
            g_obs[10:] = 0.0
            episodes.append(
                RoboticsEpisode(
                    env_name="reacher",
                    mode="markov",
                    obs_seq=obs0[None, :].copy(),
                    write_mask=np.array([0.0], dtype=np.float32),
                    goal_obs=g_obs,
                    prev_action=prev_a.copy(),
                    first_action_target=roll["actions"][0].copy(),
                    next_obs_target=roll["obs"][1].copy(),
                    nav_obs=roll["obs"].copy(),
                    nav_actions=roll["actions"].copy(),
                    regime=0,
                    relevant_cue=0,
                    irrelevant_cue=0,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                    goal_xy=goal_xy,
                    task_id=task_id,
                    meta={"expert_reached": bool(roll["reached"])},
                )
            )
        return episodes

    # PO-Reacher mode: paired quartets (4 * n_quartets) with bit-identical decision observations
    n_quartets = max(1, (n_episodes + 3) // 4)
    init_qpos = np.array([0.0, 0.0], dtype=np.float64)
    init_qvel = np.array([0.0, 0.0], dtype=np.float64)
    goal_xy = np.array([cfg.po_goal_x, cfg.po_goal_y], dtype=np.float32)
    goal_vec = env.goal_obs(goal_xy)

    expert_cache = {
        +1: env.rollout_expert(qpos=init_qpos, qvel=init_qvel, goal_xy=goal_xy, regime=+1),
        -1: env.rollout_expert(qpos=init_qpos, qvel=init_qvel, goal_xy=goal_xy, regime=-1),
    }
    assert expert_cache[+1]["reached"] and not expert_cache[+1]["hit_barrier"]
    assert expert_cache[-1]["reached"] and not expert_cache[-1]["hit_barrier"]

    cells = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(n_quartets):
        if cfg.distractor_mode == "continuous":
            distractors = rng.uniform(
                -cfg.distractor_scale, cfg.distractor_scale, size=(cfg.delay, 2)
            ).astype(np.float32)
        elif cfg.distractor_mode == "silent":
            distractors = np.zeros((cfg.delay, 2), dtype=np.float32)
        else:
            raise ValueError(f"Unknown distractor_mode: {cfg.distractor_mode}")

        for s_rel, s_irr in cells:
            reg = _rule_regime(s_rel, s_irr, task_id)
            env.reset(qpos=init_qpos, qvel=init_qvel, goal_xy=goal_xy, regime=reg)
            frames: List[np.ndarray] = []
            masks: List[float] = []
            for t_c in range(cfg.n_cue_steps):
                if cfg.no_cue:
                    c0, c1 = 0.0, 0.0
                elif t_c == 0:
                    c0, c1 = float(s_rel), 0.0
                elif t_c == 1:
                    c0, c1 = 0.0, float(s_irr)
                else:
                    c0, c1 = 0.0, 0.0
                frames.append(env.get_obs(cue_rel=c0, cue_irr=c1, phase_cue=1.0))
                masks.append(1.0)
            for t_d in range(cfg.delay):
                frames.append(
                    env.get_obs(
                        cue_rel=float(distractors[t_d, 0]),
                        cue_irr=float(distractors[t_d, 1]),
                        phase_cue=0.0,
                    )
                )
                masks.append(1.0 if cfg.distractor_mode == "continuous" else 0.0)
            frames.append(env.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0))
            masks.append(0.0)

            exp_traj = expert_cache[reg]
            episodes.append(
                RoboticsEpisode(
                    env_name="reacher",
                    mode="po",
                    obs_seq=np.stack(frames, axis=0),
                    write_mask=np.asarray(masks, dtype=np.float32),
                    goal_obs=goal_vec.copy(),
                    prev_action=prev_a.copy(),
                    first_action_target=exp_traj["actions"][0].copy(),
                    next_obs_target=exp_traj["obs"][1].copy(),
                    nav_obs=exp_traj["obs"].copy(),
                    nav_actions=exp_traj["actions"].copy(),
                    regime=reg,
                    relevant_cue=s_rel,
                    irrelevant_cue=s_irr,
                    init_qpos=init_qpos.copy(),
                    init_qvel=init_qvel.copy(),
                    goal_xy=goal_xy.copy(),
                    task_id=task_id,
                    meta={"expert_reached": True},
                )
            )
    return episodes


# ---------------------------------------------------------------------------
# Environment 2: Real MuJoCo Contact-Rich Planar PushCube
# ---------------------------------------------------------------------------


def _build_pushcube_xml(
    *,
    cube_mass: float = 0.60,
    floor_friction: float = 0.45,
    pusher_damping: float = 4.5,
    pusher_gear: float = 18.0,
) -> str:
    return f"""
<mujoco model="mqr_jepa_pushcube">
  <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>
  <worldbody>
    <!-- Tabletop floor with priority=1 so floor_friction governs exact Coulomb cube sliding -->
    <geom name="floor" type="plane" size="1.5 1.5 0.05" pos="0 0 0"
          friction="{floor_friction:.4f} 0.005 0.0001" priority="1"
          solref="0.015 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>

    <!-- Outer arena walls -->
    <geom name="w_left"   type="box" size="0.04 1.14 0.12" pos="-1.14  0.00 0.10" contype="1" conaffinity="1"/>
    <geom name="w_right"  type="box" size="0.04 1.14 0.12" pos=" 1.14  0.00 0.10" contype="1" conaffinity="1"/>
    <geom name="w_top"    type="box" size="1.14 0.04 0.12" pos=" 0.00  1.14 0.10" contype="1" conaffinity="1"/>
    <geom name="w_bottom" type="box" size="1.14 0.04 0.12" pos=" 0.00 -1.14 0.10" contype="1" conaffinity="1"/>

    <!-- Actuated 2-DoF cylindrical robot pusher (hovering 1cm above floor; collides horizontally with cube) -->
    <body name="pusher" pos="0 0 0.055">
      <joint name="pusher_x" type="slide" axis="1 0 0" damping="{pusher_damping:.4f}"/>
      <joint name="pusher_y" type="slide" axis="0 1 0" damping="{pusher_damping:.4f}"/>
      <geom name="pusher_geom" type="cylinder" size="0.060 0.045" mass="1.5"
            friction="0.15 0.005 0.0001" solref="0.015 1" solimp="0.9 0.95 0.001"
            contype="1" conaffinity="1"/>
    </body>

    <!-- Free-sliding rigid tabletop cube experiencing real gravity + Coulomb floor friction -->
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
class PushCubeConfig:
    """Configuration for the MuJoCo Contact-Rich Planar PushCube manipulation environment."""

    mode: str = "markov"               # "markov" or "po"
    delay: int = 32
    distractor_mode: str = "continuous"
    distractor_scale: float = 0.65
    n_cue_steps: int = 2
    substeps: int = 5                  # 5 * 0.01s = 0.05s per control step
    max_steps: int = 60
    goal_radius: float = 0.115
    # Contact & inertial physics parameters (modifiable for shifted-physics transfer)
    cube_mass: float = 0.60
    floor_friction: float = 0.45
    pusher_damping: float = 4.5
    pusher_gear: float = 18.0
    force_bias_x: float = 0.0
    force_bias_y: float = 0.0
    gear_ratio_y: float = 1.0
    # PO symmetric bins
    po_bin_x: float = 0.40
    po_bin_y: float = 0.30
    full_observable: bool = False
    no_cue: bool = False
    obs_dim: int = 16  # [px,py,pvx/2,pvy/2, cx,cy,cvx/2,cvy/2, cos(yaw),sin(yaw), gx,gy, c_rel,c_irr, phase, reg_full]


PUSHCUBE_PHYSICS_SHIFTS: Dict[str, Dict[str, Any]] = {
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
        "pusher_gear": 18.0,
        "pusher_damping": 4.5,
    },
    "biased_asymmetric": {
        "cube_mass": 1.30,
        "floor_friction": 0.65,
        "pusher_gear": 18.0,
        "force_bias_x": -0.32,
        "force_bias_y": 0.42,
        "gear_ratio_y": 1.45,
    },
}


def _quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class MuJoCoPushCubeEnv:
    """Real MuJoCo 3.3.7 contact-rich planar cube-pushing manipulation environment."""

    def __init__(self, config: PushCubeConfig | None = None) -> None:
        self.cfg = config or PushCubeConfig()
        xml = _build_pushcube_xml(
            cube_mass=self.cfg.cube_mass,
            floor_friction=self.cfg.floor_friction,
            pusher_damping=self.cfg.pusher_damping,
            pusher_gear=self.cfg.pusher_gear,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._pusher_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
        self._cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.goal_xy = np.array([self.cfg.po_bin_x, 0.0], dtype=np.float32)
        self.obs_goal_xy = np.array([self.cfg.po_bin_x, 0.0], dtype=np.float32)
        self.regime = 0

    def reset(
        self,
        *,
        pusher_xy: Tuple[float, float] = (-0.22, 0.0),
        cube_xy: Tuple[float, float] = (0.0, 0.0),
        goal_xy: Sequence[float] = (0.40, 0.0),
        obs_goal_xy: Optional[Sequence[float]] = None,
        regime: int = 0,
        qpos: Optional[Sequence[float]] = None,
        qvel: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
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
            # qpos layout: [pusher_x, pusher_y, cube_x, cube_y, cube_z, qw, qx, qy, qz]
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

    def get_obs(
        self,
        *,
        cue_rel: float = 0.0,
        cue_irr: float = 0.0,
        phase_cue: float = 0.0,
    ) -> np.ndarray:
        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        pvx, pvy = float(self.data.qvel[0]), float(self.data.qvel[1])
        cx, cy = float(self.data.qpos[2]), float(self.data.qpos[3])
        cvx, cvy = float(self.data.qvel[2]), float(self.data.qvel[3])
        reg_obs = float(self.regime) if self.cfg.full_observable else 0.0
        return np.array(
            [
                px, py, pvx / 2.0, pvy / 2.0,
                cx, cy, cvx / 2.0, cvy / 2.0,
                cx - px, cy - py,
                float(self.obs_goal_xy[0]) - cx, float(self.obs_goal_xy[1]) - cy,
                float(cue_rel), float(cue_irr), float(phase_cue), reg_obs,
            ],
            dtype=np.float32,
        )

    def goal_obs(self, obs_goal_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        g = self.obs_goal_xy if obs_goal_xy is None else np.asarray(obs_goal_xy, dtype=np.float32).reshape(2)
        return np.array(
            [
                float(g[0]), float(g[1]), 0.0, 0.0,
                float(g[0]), float(g[1]), 0.0, 0.0,
                0.0, 0.0,
                0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            dtype=np.float32,
        )

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        eff_x = np.clip(act[0] + self.cfg.force_bias_x, -1.0, 1.0)
        eff_y = np.clip(act[1] * self.cfg.gear_ratio_y + self.cfg.force_bias_y, -1.0, 1.0)
        self.data.ctrl[0] = float(eff_x)
        self.data.ctrl[1] = float(eff_y)
        pusher_cube_contact = False
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
            for c_idx in range(self.data.ncon):
                con = self.data.contact[c_idx]
                geoms = (int(con.geom1), int(con.geom2))
                if self._pusher_geom_id in geoms and self._cube_geom_id in geoms:
                    pusher_cube_contact = True
        cube_pos = np.array([float(self.data.qpos[2]), float(self.data.qpos[3])], dtype=np.float64)
        cube_speed = float(math.hypot(float(self.data.qvel[2]), float(self.data.qvel[3])))
        dist = float(np.linalg.norm(cube_pos - self.goal_xy.astype(np.float64)))
        obs = self.get_obs()
        return obs, {
            "cube_x": float(cube_pos[0]),
            "cube_y": float(cube_pos[1]),
            "cube_speed": cube_speed,
            "goal_dist": dist,
            "reached": bool(dist <= self.cfg.goal_radius),
            "pusher_cube_contact": pusher_cube_contact,
        }

    def expert_action(self, target_xy: Optional[Sequence[float]] = None) -> np.ndarray:
        """Closed-loop contact-pushing controller calibrated to current cube friction & mass."""
        p = np.array([float(self.data.qpos[0]), float(self.data.qpos[1])], dtype=np.float64)
        pv = np.array([float(self.data.qvel[0]), float(self.data.qvel[1])], dtype=np.float64)
        c = np.array([float(self.data.qpos[2]), float(self.data.qpos[3])], dtype=np.float64)
        cv = np.array([float(self.data.qvel[2]), float(self.data.qvel[3])], dtype=np.float64)
        g = self.goal_xy.astype(np.float64) if target_xy is None else np.asarray(target_xy, dtype=np.float64)

        to_goal = g - c
        dist_g = float(np.linalg.norm(to_goal))
        if dist_g < 0.045:
            # Hold position gently once cube is inside goal zone
            u_eff = -0.35 * pv
        else:
            u_dir = to_goal / max(dist_g, 1e-6)
            perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            rel = p - c
            along = float(np.dot(rel, u_dir))     # negative when pusher is behind cube
            lat = float(np.dot(rel, perp))        # lateral offset from push line

            # Compute friction-calibrated stopping prediction (crucial on slippery ice!)
            friction_force = self.cfg.floor_friction * self.cfg.cube_mass * 9.81
            decel = max(self.cfg.floor_friction * 9.81, 0.35)
            cube_v_along = max(0.0, float(np.dot(cv, u_dir)))
            glide_dist = 0.5 * cube_v_along * cube_v_along / decel

            if along > -0.105 or abs(lat) > 0.075:
                # Stage 1: Swing cleanly around the cube to the behind-cube staging point
                stage_dist = 0.195
                if along > -0.06:
                    # Avoid knocking cube backwards: offset laterally around it
                    side = 1.0 if lat >= 0.0 else -1.0
                    wp = c - 0.14 * u_dir + side * 0.22 * perp
                else:
                    wp = c - stage_dist * u_dir
                u_eff = 3.2 * (wp - p) - 0.45 * pv
            elif glide_dist >= dist_g - 0.02:
                # Stage 2 (ice braking): cube already has enough momentum to glide into goal -> back off!
                wp = c - 0.22 * u_dir
                u_eff = 2.0 * (wp - p) - 0.55 * pv
            else:
                # Stage 3: Aligned behind cube -> push cleanly through center of mass toward goal!
                # Scale drive gain by friction force / pusher_gear so both ice & heavy-rubber hit goal!
                drive_mag = min(1.0, max(0.22, (friction_force / max(self.cfg.pusher_gear, 1.0)) * 1.45 + 0.55 * dist_g))
                if self.cfg.floor_friction < 0.15:
                    # Gentle taps on low-friction ice
                    drive_mag = min(drive_mag, 0.38 * max(0.3, dist_g / 0.35))
                push_target = c - 0.08 * u_dir
                u_eff = drive_mag * u_dir + 2.2 * (push_target - p) * 0.35 - 0.30 * (pv - cv)
                # Keep lateral alignment tight during push
                u_eff = u_eff - 2.6 * lat * perp

        # Compensate for any actuator bias / y-gear asymmetry on shifted robots
        ux = float(u_eff[0]) - self.cfg.force_bias_x
        uy = (float(u_eff[1]) - self.cfg.force_bias_y) / max(self.cfg.gear_ratio_y, 0.25)
        norm = math.hypot(ux, uy)
        if norm > 1.0:
            ux, uy = ux / norm, uy / norm
        return np.clip(np.array([ux, uy], dtype=np.float32), -1.0, 1.0)

    def rollout_expert(
        self,
        *,
        pusher_xy: Tuple[float, float] = (-0.22, 0.0),
        cube_xy: Tuple[float, float] = (0.0, 0.0),
        goal_xy: Sequence[float] = (0.40, 0.0),
        obs_goal_xy: Optional[Sequence[float]] = None,
        regime: int = 0,
        target_xy: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        obs = self.reset(
            pusher_xy=pusher_xy,
            cube_xy=cube_xy,
            goal_xy=goal_xy,
            obs_goal_xy=obs_goal_xy,
            regime=regime,
        )
        obs_list = [obs]
        act_list = []
        any_contact = False
        reached = False
        final_dist = float("inf")
        min_dist = float("inf")
        for _ in range(self.cfg.max_steps):
            act = self.expert_action(target_xy=target_xy)
            obs, info = self.step_physics(act)
            act_list.append(act)
            obs_list.append(obs)
            any_contact = any_contact or bool(info["pusher_cube_contact"])
            final_dist = float(info["goal_dist"])
            min_dist = min(min_dist, final_dist)
            if info["reached"] and info["cube_speed"] < 0.35:
                reached = True
                break
        if not reached and final_dist <= self.cfg.goal_radius:
            reached = True
        return {
            "obs": np.stack(obs_list, axis=0),
            "actions": np.stack(act_list, axis=0),
            "reached": reached,
            "any_contact": any_contact,
            "final_dist": final_dist,
            "min_dist": min_dist,
            "cube_disp": float(np.linalg.norm(self.data.qpos[2:4] - np.asarray(cube_xy, dtype=np.float64))),
            "steps": len(act_list),
        }

    def rollout_policy(
        self,
        episode: RoboticsEpisode,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Execute a full closed-loop MuJoCo pushing rollout driven by a learned policy."""
        obs_goal = episode.meta.get("obs_goal_xy", episode.goal_xy)
        obs = self.reset(
            goal_xy=episode.goal_xy,
            obs_goal_xy=obs_goal,
            regime=episode.regime,
            qpos=episode.init_qpos,
            qvel=episode.init_qvel,
        )
        prev_a = episode.prev_action.copy()
        any_contact = False
        reached = False
        final_dist = float("inf")
        min_dist = float("inf")
        chosen_sign = 0
        steps_taken = 0

        for step in range(self.cfg.max_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            if step == 0:
                # In PO-PushCube: to push toward Upper Bin (+1), pusher first swings DOWN (ay < 0)!
                # To push toward Lower Bin (-1), pusher first swings UP (ay > 0)!
                chosen_sign = 1 if float(act[1]) < 0.0 else -1
            obs, info = self.step_physics(act)
            prev_a = act
            steps_taken = step + 1
            any_contact = any_contact or bool(info["pusher_cube_contact"])
            final_dist = float(info["goal_dist"])
            min_dist = min(min_dist, final_dist)
            if info["reached"] and info["cube_speed"] < 0.40:
                reached = True
                break
        if not reached and final_dist <= self.cfg.goal_radius:
            reached = True
        return {
            "reached": reached,
            "any_contact": any_contact,
            "final_dist": final_dist,
            "min_dist": min_dist,
            "chosen_regime": chosen_sign,
            "first_action_correct": bool(chosen_sign == episode.regime) if episode.regime != 0 else bool(reached),
            "steps": steps_taken,
        }

    def verify_physics(self) -> Dict[str, Any]:
        """Verify real MuJoCo pusher->cube contact displacement and PO bin separation."""
        straight = self.rollout_expert(pusher_xy=(-0.22, 0.0), cube_xy=(0.0, 0.0), goal_xy=(0.40, 0.0), regime=0)
        true_bin = (self.cfg.po_bin_x, self.cfg.po_bin_y)
        wrong_bin = (self.cfg.po_bin_x, -self.cfg.po_bin_y)
        good = self.rollout_expert(goal_xy=true_bin, target_xy=true_bin, regime=1)
        bad = self.rollout_expert(goal_xy=true_bin, target_xy=wrong_bin, regime=1)
        return {
            "straight_reached": bool(straight["reached"]),
            "contact_detected": bool(straight["any_contact"]),
            "cube_disp_m": float(straight["cube_disp"]),
            "po_good_reached": bool(good["reached"]),
            "po_bad_failed": bool(not bad["reached"] and bad["final_dist"] > 0.35),
            "physics_verified": bool(
                straight["reached"] and straight["any_contact"] and straight["cube_disp"] > 0.25 and good["reached"] and not bad["reached"]
            ),
        }


def generate_pushcube_dataset(
    seed: int,
    n_episodes: int,
    config: PushCubeConfig | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsEpisode]:
    """Generate deterministic MuJoCo PushCube episodes (Markovian or PO quartets)."""
    cfg = config or PushCubeConfig()
    env = MuJoCoPushCubeEnv(cfg)
    rng = np.random.default_rng(int(seed))
    episodes: List[RoboticsEpisode] = []
    prev_a = np.zeros(2, dtype=np.float32)

    if cfg.mode == "markov":
        for _ in range(n_episodes):
            cx = float(rng.uniform(-0.10, 0.10))
            cy = float(rng.uniform(-0.10, 0.10))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.32, 0.48))
            gx = cx + dist * math.cos(ang)
            gy = cy + dist * math.sin(ang)
            # Place pusher behind cube with slight lateral & radial variation
            u_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
            back = float(rng.uniform(0.20, 0.25))
            lat = float(rng.uniform(-0.08, 0.08))
            px = cx - back * u_dir[0] + lat * perp[0]
            py = cy - back * u_dir[1] + lat * perp[1]

            goal_xy = np.array([gx, gy], dtype=np.float32)
            env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=goal_xy, regime=0)
            init_qpos = env.data.qpos.copy()
            init_qvel = env.data.qvel.copy()
            roll = env.rollout_expert(pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=goal_xy, regime=0)
            obs0 = roll["obs"][0]
            episodes.append(
                RoboticsEpisode(
                    env_name="pushcube",
                    mode="markov",
                    obs_seq=obs0[None, :].copy(),
                    write_mask=np.array([0.0], dtype=np.float32),
                    goal_obs=env.goal_obs(goal_xy),
                    prev_action=prev_a.copy(),
                    first_action_target=roll["actions"][0].copy(),
                    next_obs_target=roll["obs"][1].copy(),
                    nav_obs=roll["obs"].copy(),
                    nav_actions=roll["actions"].copy(),
                    regime=0,
                    relevant_cue=0,
                    irrelevant_cue=0,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                    goal_xy=goal_xy,
                    task_id=task_id,
                    meta={"obs_goal_xy": goal_xy.copy(), "expert_reached": bool(roll["reached"])},
                )
            )
        return episodes

    # PO-PushCube mode: paired quartets with bit-identical decision-time state & symmetric neutral goal_obs
    n_quartets = max(1, (n_episodes + 3) // 4)
    pusher_xy = (-0.22, 0.0)
    cube_xy = (0.0, 0.0)
    obs_goal_xy = np.array([cfg.po_bin_x, 0.0], dtype=np.float32)
    goal_vec = env.goal_obs(obs_goal_xy)

    expert_cache = {}
    qpos_cache = {}
    for reg in (+1, -1):
        true_goal = np.array([cfg.po_bin_x, float(reg) * cfg.po_bin_y], dtype=np.float32)
        env.reset(pusher_xy=pusher_xy, cube_xy=cube_xy, goal_xy=true_goal, obs_goal_xy=obs_goal_xy, regime=reg)
        qpos_cache[reg] = (env.data.qpos.copy(), env.data.qvel.copy(), true_goal)
        roll = env.rollout_expert(
            pusher_xy=pusher_xy,
            cube_xy=cube_xy,
            goal_xy=true_goal,
            obs_goal_xy=obs_goal_xy,
            regime=reg,
        )
        assert roll["reached"] and roll["any_contact"], f"PO-PushCube expert failed for regime={reg}: {roll['final_dist']}"
        expert_cache[reg] = roll

    cells = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(n_quartets):
        if cfg.distractor_mode == "continuous":
            distractors = rng.uniform(
                -cfg.distractor_scale, cfg.distractor_scale, size=(cfg.delay, 2)
            ).astype(np.float32)
        elif cfg.distractor_mode == "silent":
            distractors = np.zeros((cfg.delay, 2), dtype=np.float32)
        else:
            raise ValueError(f"Unknown distractor_mode: {cfg.distractor_mode}")

        for s_rel, s_irr in cells:
            reg = _rule_regime(s_rel, s_irr, task_id)
            init_qpos, init_qvel, true_goal = qpos_cache[reg]
            env.reset(
                goal_xy=true_goal,
                obs_goal_xy=obs_goal_xy,
                regime=reg,
                qpos=init_qpos,
                qvel=init_qvel,
            )
            frames: List[np.ndarray] = []
            masks: List[float] = []
            for t_c in range(cfg.n_cue_steps):
                if cfg.no_cue:
                    c0, c1 = 0.0, 0.0
                elif t_c == 0:
                    c0, c1 = float(s_rel), 0.0
                elif t_c == 1:
                    c0, c1 = 0.0, float(s_irr)
                else:
                    c0, c1 = 0.0, 0.0
                frames.append(env.get_obs(cue_rel=c0, cue_irr=c1, phase_cue=1.0))
                masks.append(1.0)
            for t_d in range(cfg.delay):
                frames.append(
                    env.get_obs(
                        cue_rel=float(distractors[t_d, 0]),
                        cue_irr=float(distractors[t_d, 1]),
                        phase_cue=0.0,
                    )
                )
                masks.append(1.0 if cfg.distractor_mode == "continuous" else 0.0)
            frames.append(env.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0))
            masks.append(0.0)

            exp_traj = expert_cache[reg]
            episodes.append(
                RoboticsEpisode(
                    env_name="pushcube",
                    mode="po",
                    obs_seq=np.stack(frames, axis=0),
                    write_mask=np.asarray(masks, dtype=np.float32),
                    goal_obs=goal_vec.copy(),
                    prev_action=prev_a.copy(),
                    first_action_target=exp_traj["actions"][0].copy(),
                    next_obs_target=exp_traj["obs"][1].copy(),
                    nav_obs=exp_traj["obs"].copy(),
                    nav_actions=exp_traj["actions"].copy(),
                    regime=reg,
                    relevant_cue=s_rel,
                    irrelevant_cue=s_irr,
                    init_qpos=init_qpos.copy(),
                    init_qvel=init_qvel.copy(),
                    goal_xy=true_goal.copy(),
                    task_id=task_id,
                    meta={"obs_goal_xy": obs_goal_xy.copy(), "expert_reached": True},
                )
            )
    return episodes


# ---------------------------------------------------------------------------
# Environment 3: Unified Adapter for MuJoCoTwoRoomEnv
# ---------------------------------------------------------------------------


def tworoom_episode_to_robotics(ep: TwoRoomEpisode, *, mode: str = "po") -> RoboticsEpisode:
    """Convert a ``TwoRoomEpisode`` into the unified ``RoboticsEpisode`` schema."""
    return RoboticsEpisode(
        env_name="tworoom",
        mode=mode,
        obs_seq=ep.obs_seq.copy(),
        write_mask=ep.write_mask.copy(),
        goal_obs=ep.goal_obs.copy(),
        prev_action=ep.prev_action.copy(),
        first_action_target=ep.first_action_target.copy(),
        next_obs_target=ep.next_obs_target.copy(),
        nav_obs=ep.nav_obs.copy(),
        nav_actions=ep.nav_actions.copy(),
        regime=int(ep.open_door),
        relevant_cue=int(ep.relevant_cue),
        irrelevant_cue=int(ep.irrelevant_cue),
        init_qpos=np.array([float(ep.nav_obs[0, 0]), float(ep.nav_obs[0, 1])], dtype=np.float64),
        init_qvel=np.array([float(ep.nav_obs[0, 2]), float(ep.nav_obs[0, 3])], dtype=np.float64),
        goal_xy=np.array([float(ep.goal_obs[4]), float(ep.goal_obs[5])], dtype=np.float32),
        task_id=int(ep.task_id),
        meta={"cue_sequence": ep.cue_sequence},
    )


def generate_tworoom_robotics_dataset(
    seed: int,
    n_episodes: int,
    config: TwoRoomConfig | None = None,
    *,
    task_id: int = 0,
) -> List[RoboticsEpisode]:
    """Generate TwoRoom episodes wrapped as ``RoboticsEpisode`` instances."""
    cfg = config or TwoRoomConfig()
    n_quartets = max(1, (n_episodes + 3) // 4)
    eps = generate_tworoom_quartet_dataset(seed, n_quartets, cfg, task_id=task_id)
    mode = "markov" if cfg.full_observable else "po"
    return [tworoom_episode_to_robotics(e, mode=mode) for e in eps]


# ---------------------------------------------------------------------------
# Unified Closed-Loop Physics Evaluation & Self-Verification
# ---------------------------------------------------------------------------


def rollout_robotics_episode(
    env: Any,
    episode: RoboticsEpisode,
    policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
    *,
    first_action: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Dispatch closed-loop real MuJoCo rollout for Reacher, PushCube, or TwoRoom."""
    if isinstance(env, (MuJoCoReacherEnv, MuJoCoPushCubeEnv)):
        return env.rollout_policy(episode, policy_fn, first_action=first_action)
    if isinstance(env, MuJoCoTwoRoomEnv) or hasattr(env, "rollout_policy"):
        return env.rollout_policy(episode.regime, policy_fn, first_action=first_action)
    raise TypeError(f"Unsupported environment type: {type(env)}")


def verify_all_robotics_physics() -> Dict[str, Any]:
    """Self-verify real MuJoCo 3.3.7 torques, barrier collisions, cube contacts, and shifted physics."""
    report: Dict[str, Any] = {}

    # 1. Reacher Markovian multi-goal reachability
    r_env = MuJoCoReacherEnv(ReacherConfig(mode="markov"))
    r_eps = generate_reacher_dataset(seed=7, n_episodes=16, config=ReacherConfig(mode="markov"))
    r_markov_success = float(np.mean([e.meta["expert_reached"] for e in r_eps]))
    assert r_markov_success >= 0.95, f"Reacher Markovian expert must succeed, got {r_markov_success}"

    # 2. PO-Reacher physical barrier verification (right side passes, wrong side physically collides!)
    r_po_cfg = ReacherConfig(mode="po", delay=16, distractor_mode="continuous")
    r_po_env = MuJoCoReacherEnv(r_po_cfg)
    for reg in (+1, -1):
        good = r_po_env.rollout_expert(qpos=[0.0, 0.0], qvel=[0.0, 0.0], goal_xy=[-0.34, 0.0], regime=reg, chosen_regime=reg)
        bad = r_po_env.rollout_expert(qpos=[0.0, 0.0], qvel=[0.0, 0.0], goal_xy=[-0.34, 0.0], regime=reg, chosen_regime=-reg)
        assert good["reached"] and not good["hit_barrier"], f"PO-Reacher open path {reg} must reach cleanly"
        assert bad["hit_barrier"] and not bad["reached"], f"PO-Reacher blocked path {-reg} must physically collide"

    # Verify PO-Reacher quartet bit-identity
    r_po_eps = generate_reacher_dataset(seed=11, n_episodes=8, config=r_po_cfg)
    for s in range(0, len(r_po_eps), 4):
        q = r_po_eps[s : s + 4]
        for ep in q[1:]:
            assert np.array_equal(ep.obs_seq[-1], q[0].obs_seq[-1]), "PO-Reacher decision obs must be bit-identical"
            assert np.array_equal(ep.goal_obs, q[0].goal_obs), "PO-Reacher goal obs must be bit-identical"

    # Verify Reacher shifted physics alters dynamics under nominal actions
    r_shift_cfg = ReacherConfig(mode="markov", **REACHER_PHYSICS_SHIFTS["heavy_damped"])
    r_shift_env = MuJoCoReacherEnv(r_shift_cfg)
    nom_ep = r_eps[0]
    r_shift_env.reset(qpos=nom_ep.init_qpos, qvel=nom_ep.init_qvel, goal_xy=nom_ep.goal_xy, regime=0)
    for a in nom_ep.nav_actions[:10]:
        r_shift_env.step_physics(a)
    tip_shift = r_shift_env.fingertip_xy()
    tip_nom = nom_ep.nav_obs[min(10, len(nom_ep.nav_obs) - 1), 6:8]
    reacher_shift_delta = float(np.linalg.norm(tip_shift - tip_nom))
    assert reacher_shift_delta > 0.02, f"Shifted Reacher physics must alter trajectory: {reacher_shift_delta}"
    r_shift_eps = generate_reacher_dataset(seed=13, n_episodes=8, config=r_shift_cfg)
    assert float(np.mean([e.meta["expert_reached"] for e in r_shift_eps])) >= 0.95

    report["reacher"] = {
        "markov_expert_success": r_markov_success,
        "po_barrier_verified": True,
        "po_quartet_bit_identical": True,
        "shifted_dynamics_delta_m": reacher_shift_delta,
    }

    # 3. PushCube Markovian contact-rich pushing
    p_cfg = PushCubeConfig(mode="markov")
    p_eps = generate_pushcube_dataset(seed=17, n_episodes=16, config=p_cfg)
    p_markov_success = float(np.mean([e.meta["expert_reached"] for e in p_eps]))
    assert p_markov_success >= 0.90, f"PushCube Markovian expert must succeed, got {p_markov_success}"

    # Verify real MuJoCo pusher->cube contact displacement
    p_env = MuJoCoPushCubeEnv(p_cfg)
    p_test = p_env.rollout_expert(pusher_xy=(-0.22, 0.0), cube_xy=(0.0, 0.0), goal_xy=(0.40, 0.0), regime=0)
    assert p_test["any_contact"] and p_test["cube_disp"] > 0.25 and p_test["reached"]

    # 4. PO-PushCube verification (right branch reaches target bin, wrong branch fails target bin)
    p_po_cfg = PushCubeConfig(mode="po", delay=16, distractor_mode="continuous")
    p_po_env = MuJoCoPushCubeEnv(p_po_cfg)
    for reg in (+1, -1):
        true_bin = (p_po_cfg.po_bin_x, float(reg) * p_po_cfg.po_bin_y)
        wrong_bin = (p_po_cfg.po_bin_x, -float(reg) * p_po_cfg.po_bin_y)
        good = p_po_env.rollout_expert(goal_xy=true_bin, target_xy=true_bin, regime=reg)
        bad = p_po_env.rollout_expert(goal_xy=true_bin, target_xy=wrong_bin, regime=reg)
        assert good["reached"] and good["any_contact"], f"PO-PushCube right branch {reg} must succeed"
        assert not bad["reached"] and bad["final_dist"] > 0.35, f"PO-PushCube wrong branch must miss target bin"

    p_po_eps = generate_pushcube_dataset(seed=19, n_episodes=8, config=p_po_cfg)
    for s in range(0, len(p_po_eps), 4):
        q = p_po_eps[s : s + 4]
        for ep in q[1:]:
            assert np.array_equal(ep.obs_seq[-1], q[0].obs_seq[-1]), "PO-PushCube decision obs must be bit-identical"
            assert np.array_equal(ep.goal_obs, q[0].goal_obs), "PO-PushCube goal obs must be bit-identical"

    # Verify ice vs heavy_rubber contact friction genuinely alters cube sliding distance
    ice_env = MuJoCoPushCubeEnv(PushCubeConfig(**PUSHCUBE_PHYSICS_SHIFTS["slippery_ice"]))
    rub_env = MuJoCoPushCubeEnv(PushCubeConfig(**PUSHCUBE_PHYSICS_SHIFTS["heavy_rubber"]))
    for e_tmp in (ice_env, rub_env):
        e_tmp.reset(pusher_xy=(-0.18, 0.0), cube_xy=(0.0, 0.0), goal_xy=(0.5, 0.0))
        for t in range(15):
            e_tmp.step_physics(np.array([0.8 if t < 6 else 0.0, 0.0], dtype=np.float32))
    ice_x = float(ice_env.data.qpos[2])
    rub_x = float(rub_env.data.qpos[2])
    assert ice_x > rub_x + 0.10, f"Ice cube ({ice_x:.3f}) must slide further than heavy rubber ({rub_x:.3f})"

    # Verify shifted PushCube experts also succeed
    for sname in ("slippery_ice", "heavy_rubber", "biased_asymmetric"):
        scfg = PushCubeConfig(mode="markov", **PUSHCUBE_PHYSICS_SHIFTS[sname])
        seps = generate_pushcube_dataset(seed=23, n_episodes=8, config=scfg)
        srate = float(np.mean([e.meta["expert_reached"] for e in seps]))
        assert srate >= 0.85, f"PushCube shifted expert '{sname}' rate too low: {srate}"

    report["pushcube"] = {
        "markov_expert_success": p_markov_success,
        "contact_verified": True,
        "po_bins_verified": True,
        "po_quartet_bit_identical": True,
        "ice_vs_rubber_slide_m": (ice_x, rub_x),
    }

    # 5. TwoRoom verification
    t_env = MuJoCoTwoRoomEnv()
    for open_d in (-1, 1):
        good = t_env.rollout_expert(open_d, chosen_door=open_d)
        bad = t_env.rollout_expert(open_d, chosen_door=-open_d)
        assert good["reached"] and not good["hit_closed_gate"]
        assert not bad["reached"] and bad["hit_closed_gate"]
    report["tworoom"] = {"physics_verified": True}
    report["all_verified"] = True
    return report

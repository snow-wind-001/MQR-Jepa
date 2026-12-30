"""Partially Observable TwoRoom physical control benchmark in MuJoCo (mujoco 3.3.7).

Implements the exact physical control domain proposed in ``docs/MQR-JEPA.html`` Section 09:
- Two rooms separated by a central wall with TWO doorways (Upper at y=+0.75, Lower at y=-0.75).
- A physical hidden latch gate blocks one doorway via MuJoCo collision bitmasks while leaving
  the other doorway passable; post-cue observations omit the latch state.
- Paired quartet episodes enforce **bit-for-bit identical** decision-time pose, velocity,
  recent action, and goal across opposite-history branches, isolating early-history memory.
- Supports configurable delay ``L in {8, 16, 32, 64, 128, 256}``, silent wait vs continuous
  distractor writes, negative controls (``no_cue``, ``full_observable``), and continual rule
  streams (A/B base, C polarity reversal, D cross-cue XOR composition, E 7-cue collision).
- Executes true closed-loop MuJoCo physics rollouts via ``mujoco.mj_step`` to verify
  real-world goal reachability and physical collisions with the locked doorway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch


TWOROOM_XML = """
<mujoco model="mqr_jepa_tworoom">
  <option timestep="0.02" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom friction="0.1 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <!-- Floor -->
    <geom name="floor" type="plane" size="3.0 2.5 0.1" pos="0 0 -0.15" contype="0" conaffinity="0"/>

    <!-- Outer boundary walls (x in [-2.0, 2.0], y in [-1.5, 1.5]) -->
    <geom name="wall_left"   type="box" size="0.05 1.55 0.2" pos="-2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_right"  type="box" size="0.05 1.55 0.2" pos=" 2.05  0.0  0.0" contype="1" conaffinity="1"/>
    <geom name="wall_top"    type="box" size="2.10 0.05 0.2" pos=" 0.0   1.55 0.0" contype="1" conaffinity="1"/>
    <geom name="wall_bottom" type="box" size="2.10 0.05 0.2" pos=" 0.0  -1.55 0.0" contype="1" conaffinity="1"/>

    <!-- Central dividing wall at x=0 leaving Upper Door y in (0.45, 1.05) and Lower Door y in (-1.05, -0.45) -->
    <geom name="div_top"    type="box" size="0.06 0.225 0.2" pos="0.0  1.275 0.0" contype="1" conaffinity="1"/>
    <geom name="div_mid"    type="box" size="0.06 0.450 0.2" pos="0.0  0.0   0.0" contype="1" conaffinity="1"/>
    <geom name="div_bottom" type="box" size="0.06 0.225 0.2" pos="0.0 -1.275 0.0" contype="1" conaffinity="1"/>

    <!-- Dynamic latch gates: collision bitmasks toggled per episode -->
    <geom name="gate_upper" type="box" size="0.05 0.30 0.2" pos="0.0  0.75 0.0" contype="1" conaffinity="1"/>
    <geom name="gate_lower" type="box" size="0.05 0.30 0.2" pos="0.0 -0.75 0.0" contype="1" conaffinity="1"/>

    <!-- Goal site (symmetric in right room) -->
    <site name="goal_site" pos="1.35 0.0 0.0" size="0.22"/>

    <!-- Actuated planar 2-DoF agent -->
    <body name="agent" pos="0 0 0">
      <joint name="joint_x" type="slide" axis="1 0 0" damping="3.0"/>
      <joint name="joint_y" type="slide" axis="0 1 0" damping="3.0"/>
      <geom name="agent_geom" type="sphere" size="0.12" mass="1.0" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="joint_x" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="joint_y" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class TwoRoomConfig:
    """Configuration for the MuJoCo Partially Observable TwoRoom task."""

    delay: int = 16
    distractor_mode: str = "silent"  # "silent" or "continuous"
    distractor_scale: float = 0.65
    n_cue_steps: int = 2
    substeps: int = 5
    max_nav_steps: int = 40
    goal_radius: float = 0.28
    decision_x: float = -0.65
    decision_y: float = 0.0
    goal_x: float = 1.35
    goal_y: float = 0.0
    door_y: float = 0.75
    full_observable: bool = False
    no_cue: bool = False
    obs_dim: int = 10  # [x, y, vx, vy, gx, gy, cue_rel, cue_irr, phase_cue, latch_if_full]


@dataclass
class TwoRoomEpisode:
    """One complete paired TwoRoom history + physical ground truth."""

    obs_seq: np.ndarray        # [T_hist, obs_dim] observations up to and including decision step
    write_mask: np.ndarray     # [T_hist] 1.0 when non-silent event/distractor arrives, else 0.0
    goal_obs: np.ndarray       # [obs_dim] goal observation (given before action)
    prev_action: np.ndarray    # [2] action before decision step (identical across twin branches)
    open_door: int             # +1 for upper door (y=+0.75), -1 for lower door (y=-0.75)
    relevant_cue: int          # -1 or +1
    irrelevant_cue: int        # -1 or +1
    cue_sequence: Tuple[int, ...]  # full early cue signs for multi-cue continual tasks
    task_id: int               # 0=A, 1=B, 2=C(reverse), 3=D(XOR), 4=E(collision)
    first_action_target: np.ndarray  # [2] optimal normalized first action toward open doorway
    next_obs_target: np.ndarray      # [obs_dim] true MuJoCo post-first-action observation
    nav_obs: np.ndarray        # [T_nav, obs_dim] expert physical trajectory observations
    nav_actions: np.ndarray    # [T_nav, 2] expert physical trajectory actions


class MuJoCoTwoRoomEnv:
    """Fast, deterministic MuJoCo 3.3.7 simulator for the TwoRoom environment."""

    def __init__(self, config: TwoRoomConfig | None = None) -> None:
        self.cfg = config or TwoRoomConfig()
        self.model = mujoco.MjModel.from_xml_string(TWOROOM_XML)
        self.data = mujoco.MjData(self.model)
        self._gate_upper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_upper")
        self._gate_lower_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_lower")
        self._agent_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "agent_geom")
        self.open_door = 1  # +1 upper open, -1 lower open

    def set_open_door(self, open_door: int) -> None:
        """Configure MuJoCo collision bitmasks so only the open doorway is physically passable."""
        if open_door not in (-1, 1):
            raise ValueError("open_door must be +1 (upper) or -1 (lower)")
        self.open_door = int(open_door)
        if open_door == 1:
            # Upper open, lower physically locked
            self.model.geom_contype[self._gate_upper_id] = 0
            self.model.geom_conaffinity[self._gate_upper_id] = 0
            self.model.geom_contype[self._gate_lower_id] = 1
            self.model.geom_conaffinity[self._gate_lower_id] = 1
        else:
            # Lower open, upper physically locked
            self.model.geom_contype[self._gate_upper_id] = 1
            self.model.geom_conaffinity[self._gate_upper_id] = 1
            self.model.geom_contype[self._gate_lower_id] = 0
            self.model.geom_conaffinity[self._gate_lower_id] = 0

    def reset(self, *, x: float | None = None, y: float | None = None, open_door: int = 1) -> np.ndarray:
        """Reset MuJoCo physics state to exact pose (x, y) with zero velocity."""
        mujoco.mj_resetData(self.model, self.data)
        self.set_open_door(open_door)
        self.data.qpos[0] = self.cfg.decision_x if x is None else float(x)
        self.data.qpos[1] = self.cfg.decision_y if y is None else float(y)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(cue_rel=0.0, cue_irr=0.0, phase_cue=0.0)

    def get_obs(
        self,
        *,
        cue_rel: float = 0.0,
        cue_irr: float = 0.0,
        phase_cue: float = 0.0,
    ) -> np.ndarray:
        """Construct observation vector [x, y, vx, vy, gx, gy, cue_rel, cue_irr, phase, latch]."""
        latch = float(self.open_door) if self.cfg.full_observable else 0.0
        return np.array(
            [
                float(self.data.qpos[0]),
                float(self.data.qpos[1]),
                float(self.data.qvel[0]),
                float(self.data.qvel[1]),
                self.cfg.goal_x,
                self.cfg.goal_y,
                float(cue_rel),
                float(cue_irr),
                float(phase_cue),
                latch,
            ],
            dtype=np.float32,
        )

    def goal_obs(self) -> np.ndarray:
        """Observation corresponding to resting at the goal location."""
        return np.array(
            [
                self.cfg.goal_x,
                self.cfg.goal_y,
                0.0,
                0.0,
                self.cfg.goal_x,
                self.cfg.goal_y,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

    def step_physics(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, float | bool]]:
        """Apply continuous 2D force action in [-1, 1]^2 and advance MuJoCo ``substeps`` steps."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[0] = float(act[0])
        self.data.ctrl[1] = float(act[1])
        hit_closed_gate = False
        closed_id = self._gate_lower_id if self.open_door == 1 else self._gate_upper_id
        for _ in range(self.cfg.substeps):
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
        """Closed-loop proportional controller steering through ``target_door`` (+1/-1) to goal."""
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        door_y = float(target_door) * self.cfg.door_y

        if x < -0.18:
            # First align vertically near doorway approach before pushing through x=0
            tx, ty = -0.15, door_y
        elif x < 0.25:
            # Push cleanly straight through the open doorway
            tx, ty = 0.45, door_y
        else:
            # Head directly to the right-room goal
            tx, ty = self.cfg.goal_x, self.cfg.goal_y

        dx, dy = tx - x, ty - y
        ux = 2.4 * dx - 0.35 * vx
        uy = 2.4 * dy - 0.35 * vy
        norm = math.hypot(ux, uy)
        if norm > 1.0:
            ux, uy = ux / norm, uy / norm
        return np.array([ux, uy], dtype=np.float32)

    def rollout_expert(self, open_door: int, chosen_door: int | None = None) -> Dict[str, object]:
        """Run a full MuJoCo physics rollout from the decision pose through ``chosen_door``."""
        door = open_door if chosen_door is None else int(chosen_door)
        obs = self.reset(open_door=open_door)
        obs_list = [obs]
        act_list = []
        hit_gate = False
        reached = False
        final_dist = float("inf")
        for _ in range(self.cfg.max_nav_steps):
            act = self.expert_waypoint_action(door)
            obs, info = self.step_physics(act)
            act_list.append(act)
            obs_list.append(obs)
            hit_gate = hit_gate or bool(info["hit_closed_gate"])
            final_dist = float(info["goal_dist"])
            if info["reached"]:
                reached = True
                break
        return {
            "obs": np.stack(obs_list, axis=0),
            "actions": np.stack(act_list, axis=0),
            "reached": reached,
            "hit_closed_gate": hit_gate,
            "final_dist": final_dist,
            "steps": len(act_list),
        }

    def rollout_policy(
        self,
        open_door: int,
        policy_fn: Callable[[np.ndarray, int, np.ndarray], np.ndarray],
        *,
        first_action: Optional[np.ndarray] = None,
        commit_branch_after_first: bool = False,
    ) -> Dict[str, object]:
        """Execute a closed-loop MuJoCo rollout driven by a learned policy.

        Args:
            open_door: True open doorway (+1 upper, -1 lower).
            policy_fn: Callable ``(obs, step_idx, prev_action) -> action [2]``.
            first_action: Optional pre-committed first action from Direct / Guarded / CEM.
            commit_branch_after_first: If True, after committing the policy's first action,
                steer through the doorway branch selected by ``sign(first_action[1])`` to
                verify exact physical reachability of the first-action branch commitment.
        """
        obs = self.reset(open_door=open_door)
        prev_a = np.zeros(2, dtype=np.float32)
        hit_gate = False
        reached = False
        final_dist = float("inf")
        chosen_door = 0
        traj_x, traj_y = [float(self.data.qpos[0])], [float(self.data.qpos[1])]

        for step in range(self.cfg.max_nav_steps):
            if step == 0 and first_action is not None:
                act = np.asarray(first_action, dtype=np.float32)
            elif commit_branch_after_first and step > 0:
                act = self.expert_waypoint_action(chosen_door)
            else:
                act = np.asarray(policy_fn(obs, step, prev_a), dtype=np.float32)
            if step == 0:
                chosen_door = 1 if float(act[1]) >= 0.0 else -1
            obs, info = self.step_physics(act)
            prev_a = act
            traj_x.append(float(info["x"]))
            traj_y.append(float(info["y"]))
            hit_gate = hit_gate or bool(info["hit_closed_gate"])
            final_dist = float(info["goal_dist"])
            if info["reached"]:
                reached = True
                break
        return {
            "reached": reached,
            "hit_closed_gate": hit_gate,
            "final_dist": final_dist,
            "chosen_door": chosen_door,
            "first_action_correct": bool(chosen_door == open_door),
            "steps": len(traj_x) - 1,
            "final_x": traj_x[-1],
            "final_y": traj_y[-1],
        }


def _tworoom_task_open_door(cue_seq: Sequence[int], task_id: int) -> int:
    """Map an early cue sequence to the physically open doorway (+1 upper, -1 lower).

    - Task 0 (A): follow cue 0 (``cue_seq[0]``)
    - Task 1 (B): canonicalized shared rule (``cue_seq[0]`` on mirrored role)
    - Task 2 (C): polarity reversal (``-cue_seq[0]``)
    - Task 3 (D): cross-cue composition / XOR (``cue_seq[0] * cue_seq[1]``)
    - Task 4 (E): 7-write collision query (requires retrieving earliest cue ``cue_seq[0]``
      after 6 subsequent writes in the same channel, where a 6D zero-offset ring has
      ``Q^6 = -I`` collision ``b_7 - b_1``!).
    """
    if task_id in (0, 1):
        return int(cue_seq[0])
    if task_id == 2:
        return int(-cue_seq[0])
    if task_id == 3:
        return int(cue_seq[0] * cue_seq[1])
    if task_id == 4:
        return int(cue_seq[0])
    raise ValueError(f"Unknown task_id: {task_id}")


def generate_tworoom_quartet_dataset(
    seed: int,
    n_quartets: int,
    config: TwoRoomConfig | None = None,
    *,
    task_id: int = 0,
) -> List[TwoRoomEpisode]:
    """Generate ``4 * n_quartets`` paired MuJoCo TwoRoom episodes in (--, -+, +-, ++) quartets.

    Invariant: Within every quartet, ALL four episodes share the EXACT same post-delay
    decision observation ``obs_seq[-1]``, goal observation, previous action, and delay
    distractor sequence (unless ``full_observable=True``), differing ONLY in the early
    relevant/irrelevant cue bits!
    """
    cfg = config or TwoRoomConfig()
    env = MuJoCoTwoRoomEnv(cfg)
    rng = np.random.default_rng(int(seed))

    # Pre-cache exact physical expert rollouts for upper-open (+1) and lower-open (-1).
    expert_cache = {
        +1: env.rollout_expert(+1),
        -1: env.rollout_expert(-1),
    }
    assert expert_cache[+1]["reached"] and not expert_cache[+1]["hit_closed_gate"]
    assert expert_cache[-1]["reached"] and not expert_cache[-1]["hit_closed_gate"]

    cells = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    episodes: List[TwoRoomEpisode] = []
    goal_vec = env.goal_obs()
    prev_a = np.zeros(2, dtype=np.float32)

    for _ in range(n_quartets):
        # Shared delay distractors across the quartet so decision-time & delay inputs match identically.
        if cfg.distractor_mode == "continuous":
            distractors = rng.uniform(
                -cfg.distractor_scale, cfg.distractor_scale, size=(cfg.delay, 2)
            ).astype(np.float32)
        elif cfg.distractor_mode == "silent":
            distractors = np.zeros((cfg.delay, 2), dtype=np.float32)
        else:
            raise ValueError(f"Unknown distractor_mode: {cfg.distractor_mode}")

        # For task_id == 4 (7-write collision), sample 5 intermediate middle cues shared per quartet.
        mid_cues = tuple(int(rng.choice([-1, 1])) for _ in range(5))

        for s_rel, s_irr in cells:
            if task_id == 4:
                # 7 writes in channel 0: [s_rel, m1, m2, m3, m4, m5, s_irr]
                # For a zero-offset 6D ring, Q^6 = -I collides write 1 (s_rel) with write 7 (s_irr)!
                cue_seq = (s_rel, *mid_cues, s_irr)
                n_cue_frames = 7
            else:
                cue_seq = (s_rel, s_irr)
                n_cue_frames = cfg.n_cue_steps

            open_door = _tworoom_task_open_door(cue_seq, task_id)
            env.reset(open_door=open_door)

            frames: List[np.ndarray] = []
            masks: List[float] = []

            # 1) Early cue phase
            for t_c in range(n_cue_frames):
                if cfg.no_cue:
                    c0, c1 = 0.0, 0.0
                elif task_id == 4:
                    c0, c1 = float(cue_seq[t_c]), 0.0
                else:
                    if t_c == 0:
                        c0, c1 = float(s_rel), 0.0
                    elif t_c == 1:
                        c0, c1 = 0.0, float(s_irr)
                    else:
                        c0, c1 = 0.0, 0.0
                frames.append(env.get_obs(cue_rel=c0, cue_irr=c1, phase_cue=1.0))
                masks.append(1.0)

            # 2) Delay phase (erased cue, optional continuous distractors)
            for t_d in range(cfg.delay):
                d0, d1 = float(distractors[t_d, 0]), float(distractors[t_d, 1])
                frames.append(env.get_obs(cue_rel=d0, cue_irr=d1, phase_cue=0.0))
                masks.append(1.0 if cfg.distractor_mode == "continuous" else 0.0)

            # 3) Decision frame: identical physical pose, zero cue, zero phase flag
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


def verify_tworoom_quartets(episodes: Sequence[TwoRoomEpisode], *, full_observable: bool = False) -> Dict[str, object]:
    """Independently verify quartet invariants and real MuJoCo physics branch reachability."""
    assert len(episodes) > 0 and len(episodes) % 4 == 0
    env = MuJoCoTwoRoomEnv()
    # Verify physics once on both branches: open door reaches goal, wrong door collides & fails!
    for open_d in (-1, 1):
        good = env.rollout_expert(open_d, chosen_door=open_d)
        bad = env.rollout_expert(open_d, chosen_door=-open_d)
        assert good["reached"] and not good["hit_closed_gate"], f"Open door {open_d} must reach goal"
        assert not bad["reached"] and bad["hit_closed_gate"], f"Closed door {-open_d} must physically block"

    for start in range(0, len(episodes), 4):
        q = episodes[start : start + 4]
        ref_dec = q[0].obs_seq[-1]
        ref_goal = q[0].goal_obs
        ref_prev = q[0].prev_action
        for ep in q[1:]:
            if not full_observable:
                assert np.array_equal(ep.obs_seq[-1], ref_dec), "Decision-time observations must be bit-identical"
            assert np.array_equal(ep.goal_obs, ref_goal), "Goal observations must be bit-identical"
            assert np.array_equal(ep.prev_action, ref_prev), "Previous actions must be bit-identical"
    return {
        "n_episodes": len(episodes),
        "n_quartets": len(episodes) // 4,
        "seq_len": int(episodes[0].obs_seq.shape[0]),
        "physics_verified": True,
    }


def episodes_to_tensors(
    episodes: Sequence[TwoRoomEpisode],
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Collate TwoRoom episodes into batched PyTorch tensors."""
    return {
        "obs_seq": torch.from_numpy(np.stack([e.obs_seq for e in episodes])).to(device),
        "write_mask": torch.from_numpy(np.stack([e.write_mask for e in episodes])).to(device),
        "goal_obs": torch.from_numpy(np.stack([e.goal_obs for e in episodes])).to(device),
        "prev_action": torch.from_numpy(np.stack([e.prev_action for e in episodes])).to(device),
        "open_door": torch.tensor([e.open_door for e in episodes], dtype=torch.float32, device=device),
        "first_action": torch.from_numpy(np.stack([e.first_action_target for e in episodes])).to(device),
        "next_obs": torch.from_numpy(np.stack([e.next_obs_target for e in episodes])).to(device),
        "task_id": torch.tensor([e.task_id for e in episodes], dtype=torch.long, device=device),
    }


def generate_tworoom_continual_stream(
    seed: int,
    *,
    order: Sequence[int] = (0, 1, 2, 0, 3, 1, 4, 0),
    windows_per_phase: int = 4,
    window_size: int = 16,
    delay: int = 16,
    distractor_mode: str = "silent",
) -> Dict[str, object]:
    """Generate a multi-phase continual MuJoCo TwoRoom stream (A->B->C->A->D->B->E->A)."""
    assert window_size % 4 == 0
    cfg = TwoRoomConfig(delay=delay, distractor_mode=distractor_mode)
    phases = []
    counter = 0
    for phase_idx, task_id in enumerate(order):
        windows = []
        for _ in range(windows_per_phase):
            counter += 1
            windows.append(
                generate_tworoom_quartet_dataset(
                    seed * 1000 + counter, window_size // 4, cfg, task_id=task_id
                )
            )
        # Paid independent monitoring panels (new + old A/B)
        counter += 1
        mon_new = generate_tworoom_quartet_dataset(seed * 1000 + counter, window_size // 4, cfg, task_id=task_id)
        counter += 1
        mon_old = generate_tworoom_quartet_dataset(seed * 1000 + counter, window_size // 4, cfg, task_id=0)
        phases.append(
            {
                "phase": phase_idx,
                "task_id": int(task_id),
                "windows": windows,
                "monitor_new": mon_new,
                "monitor_old": mon_old,
            }
        )
    # Sealed held-out evaluation sets for every task appearing in the stream
    unique_tasks = sorted(set(int(t) for t in order))
    sealed = {}
    for t in unique_tasks:
        counter += 1
        sealed[t] = generate_tworoom_quartet_dataset(seed * 1000 + 500 + t, 16, cfg, task_id=t)
    return {
        "seed": seed,
        "order": tuple(int(t) for t in order),
        "config": cfg,
        "phases": phases,
        "sealed": sealed,
    }

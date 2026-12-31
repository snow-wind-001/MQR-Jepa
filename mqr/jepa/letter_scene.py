"""Dual PiPER letter task. State and scores are private to the simulation harness.

The upstream reset, 20 Hz actuator driver and ten-frame target test are reused
verbatim via the pinned sim module. The only custom state writes are at reset.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
import json
from pathlib import Path

import mujoco as mj
import numpy as np

LETTERS = "JEPA"
ORDERS = tuple(permutations(range(4)))
GOAL_XY = np.column_stack(((np.arange(4) - 1.5) * 0.089, np.full(4, -0.092)))
CAMERAS = ("head", "Lwrist", "Rwrist")
PUBLIC = ("clean", "mild", "strong")
SPLITS = {"pilot": 8910, "train": 7123, "dev": 4911, "film": 5187, "test": 8293}


@dataclass(frozen=True)
class RGBD:
    """RGB uint8, optical depth in metres, calibrated camera pose and focal length."""

    color: np.ndarray
    depth: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    focal: float

    def xyz(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Unproject integer pixel centres in a MuJoCo camera."""
        h, w = self.depth.shape
        ray = np.stack(((x + .5 - w / 2) / self.focal,
                        (h / 2 - y - .5) / self.focal, -np.ones_like(x)), axis=1)
        return (ray * self.depth[y, x, None]) @ self.rotation.T + self.position


def scatter(split: str, index: int) -> np.ndarray:
    """Sample four separated free bodies, cycling through all 24 x-orders.

    The rear field is shared, with the goal strip kept empty for placing.
    Each arm has at least one reachable object. No stacking in this task.
    """
    if index < 0:
        raise ValueError(index)
    seed = SPLITS[split]
    rng = np.random.default_rng([seed, index])
    for _ in range(10000):
        xy = rng.uniform([-.209, -.005], [.209, .138], (4, 2))
        if xy[:, 0].min() > -.045 or xy[:, 0].max() < .045:
            continue
        if np.linalg.norm(xy[:, None] - xy, axis=2)[np.triu_indices(4, 1)].min() > .102:
            break
    else:
        raise RuntimeError("Could not sample isolated letters")
    yaw = rng.uniform(-1.2, 1.2, 4)
    pose = np.zeros((4, 7))
    order = ORDERS[(11 * index + seed) % 24]
    pose[list(order), :2] = xy[np.argsort(xy[:, 0])]
    pose[:, 2] = .012
    pose[:, 3] = np.cos(yaw / 2)
    pose[:, 6] = np.sin(yaw / 2)
    return pose


def metrics(xyz: np.ndarray, yaw: np.ndarray, goal: np.ndarray) -> dict:
    """Measure order, absolute placement and pitch in mm, unsigned yaw in degrees."""
    pitch = np.diff(xyz[:, 0]) * 1000
    error = np.linalg.norm(xyz - goal[:, :3], axis=1) * 1000
    row = np.abs(xyz[:, 1] - goal[:, 1]) * 1000
    angle = abs(np.rad2deg(yaw))
    return dict(gaps_mm=pitch.tolist(), pitch_max_mm=float(abs(pitch - 89).max()),
                row_max_mm=float(row.max()), error_mm=error.tolist(),
                yaw_deg=angle.tolist(), ordered=bool(np.all(pitch > 0)),
                precise=bool(abs(pitch - 89).max() < 5 and error.max() < 5 and angle.max() < 5))


class LetterScene:
    """Private environment. A policy receives only RGBD frames and arm commands."""

    def __init__(self, assets: Path, width: int = 480, height: int = 360):
        spec = spec_from_file_location("letters_upstream", assets / "sim/__init__.py")
        self.sim = module_from_spec(spec)
        spec.loader.exec_module(self.sim)
        self.model = self.sim.load("jepa")
        self.model.vis.quality.offsamples = 0
        self.width, self.height = width, height
        self.renderer = None
        self.path = assets
        plan = json.loads((assets / "test/cases.json").read_text())
        self.cases, self.horizon = plan["cases"]["jepa"], plan["horizon"]["jepa"]
        with np.load(assets / "test/initial.npz") as data:
            self.initial = data["jepa_initial_state"]
            self.goals = data["jepa_goal"]
            self.objects = data["jepa_objects"]
        m = self.model
        if (m.nu, m.nq, m.neq, m.nmocap, self.horizon) != (16, 44, 0, 0, 980):
            raise ValueError("Unexpected PiPER scene")
        if not np.allclose(self.goals[:, :, :2], GOAL_XY, rtol=0, atol=1e-10):
            raise ValueError("Unexpected targets")
        self.ids = np.array([m.body(s).id for s in LETTERS])
        self.pad = np.zeros((m.ngeom,), dtype=int)
        for i, name in enumerate(("La", "Lb", "Ra", "Rb")):
            self.pad[m.geom(name).id] = 1 << i
        self.arm = np.zeros(m.ngeom, dtype=int)
        for g, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            if name.startswith(("L", "R")):
                self.arm[g] = 1 + int(name[0] == "R")
        self.code = np.full(m.nbody, -1)
        self.code[self.ids] = np.arange(4)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def reset(self, split: str, index: int) -> np.ndarray:
        """Return initial actuator targets. Never expose freejoint or force state."""
        if index < 0:
            raise ValueError(index)
        public = split in PUBLIC
        row = index if public else 0
        self.goal = self.goals[row]
        self.data = self.sim.reset(self.model, "jepa", self.initial[row], self.objects[row])
        if not public:
            self.data.qpos[16:] = scatter(split, index).ravel()
            self.data.qvel[16:] = 0
            self.data.qacc_warmstart[:] = 0
            mj.mj_fwdPosition(self.model, self.data)
        self.event = self.cases[split][row] if public else {"start": -1, "length": 0}
        self.forces = None
        if self.event["length"]:
            with np.load(self.path / "test/forces.npz") as data:
                self.forces = data[f"jepa_{split}_{row}"]
        self.steps = 0
        self.unsafe = False
        self.peak = 0.
        self.interarm_frames = 0
        self.grip_z = np.zeros(4)
        self.highest = np.zeros(4)
        self.frames = []
        self.counts = {name: 0 for name in CAMERAS}
        self.start = self.data.qpos[16:].reshape(4, 7).copy()
        return self.data.ctrl.copy()

    def observe(self, name: str) -> RGBD:
        """The sole image port. No object IDs, segmented rendering or pose labels."""
        m, d = self.model, self.data
        self.counts[name] += 1
        if self.renderer is None:
            self.renderer = mj.Renderer(m, height=self.height, width=self.width)
        r = self.renderer
        r.update_scene(d, camera=name)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = r.render().copy()
        r.enable_depth_rendering()
        try:
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        i = m.camera(name).id
        f = .5 * self.height / np.tan(np.deg2rad(m.cam_fovy[i]) / 2)
        return RGBD(rgb, depth, d.cam_xpos[i].copy(), d.cam_xmat[i].reshape(3, 3).copy(), f)

    def advance(self, action: np.ndarray) -> None:
        """Execute upstream controls and instrument actual contact after each command."""
        d, m = self.data, self.model
        if self.steps >= self.horizon or action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Invalid step")
        j = self.steps - self.event["start"]
        wrench = self.forces[j] if 0 <= j < self.event["length"] else None
        self.sim.step(m, d, action, "jepa", self.event.get("focus"), wrench)
        self.steps += 1
        self.peak = max(self.peak, float(np.max(np.abs(d.qvel))))
        self.unsafe |= self.peak > 50 or not np.isfinite(d.qpos).all()
        z = d.xpos[self.ids, 2]
        self.highest = np.maximum(self.highest, z)
        if d.ncon:
            a, b = d.contact.geom.T
            self.interarm_frames += int(np.any(self.arm[a] * self.arm[b] == 2))
            fingers = self.pad[a] | self.pad[b]
            touching = fingers > 0
            if np.any(touching):
                codes = self.code[m.geom_bodyid]
                letter = np.maximum(codes[a], codes[b])
                mask = touching & (letter >= 0)
                grip = np.zeros(4, dtype=int)
                np.bitwise_or.at(grip, letter[mask], fingers[mask])
                bilateral = ((grip & 3) == 3) | ((grip & 12) == 12)
                self.grip_z = np.maximum(self.grip_z, z * bilateral)
        if self.steps > self.horizon - 10:
            self.frames.append((self.sim.reached("jepa", d, self.goal), self.measure()))

    def measure(self) -> dict:
        d = self.data
        return metrics(d.xpos[self.ids], np.arctan2(d.xmat[self.ids, 3], d.xmat[self.ids, 0]), self.goal)

    def result(self) -> dict:
        if len(self.frames) != 10:
            raise ValueError("Must evaluate all 980 commands")
        success = not self.unsafe and all(s for s, _ in self.frames)
        lifted = self.grip_z > .032
        precise = success and all(m["precise"] for _, m in self.frames)
        return dict(success=success, precise=precise, lifted=lifted.tolist(),
                    sorted_and_lifted=bool(precise and lifted.all() and not self.interarm_frames),
                    unsafe=self.unsafe, max_qvel=self.peak, interarm_frames=self.interarm_frames,
                    peak_z_mm=(self.highest * 1000).tolist(),
                    bilateral_z_mm=(self.grip_z * 1000).tolist(), final=self.frames[-1][1],
                    initial=self.start.tolist(), views=self.counts.copy())

"""Dual PiPER color-ordered tower. Camera-guided picks, frictional transport.

The callback sees one RGB-D yaw estimate (rad) per lift, in blue, green, red
order. It returns an increment, not the final wrist angle. Geometry handles
the rest of the pick-and-place motion. Only reset writes to simulation state.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .letter_control import arm_pose, park
from .letter_scene import LetterScene, RGBD
from .letter_vision import colors, rotation

ASSETS = (Path(__file__).resolve().parents[2] /
          ".external/jepa-study/letters/act-8533bf3")
SIDE = .042
GOAL = np.column_stack((np.zeros(3), np.full(3, -.074), SIDE * (.5 + np.arange(3))))
NAMES = ("blue", "green", "red")
PIGMENTS = (".11 .49 .89", ".04 .69 .45", ".91 .28 .13")
ARMS = (0, 1, 0)


def scatter(seed: int) -> np.ndarray:
    """XYZ + yaw for separated, individually reachable 42 mm cubes."""
    rng = np.random.default_rng([8043, seed])
    x = rng.uniform([-.2, .1, -.2], [-.1, .2, -.1])
    y = rng.uniform([-.058, -.007, .065], [-.015, .119, .119])
    return np.column_stack((x, y, np.full(3, SIDE / 2), rng.uniform(-.65, .65, 3)))


def build_model(assets: Path = ASSETS) -> mj.MjModel:
    """Replace the four letters with three free bodies in the pinned PiPER scene."""
    root = ET.parse(assets / "sim/jepa.xml")
    root.find("compiler").set("meshdir", str((assets / "sim/lod").resolve()))
    world = root.find("worldbody")
    for name in "JEPA":
        world.remove(world.find(f"body[@name='{name}']"))
    # Painted target and front-face pips are graphically visible only.
    paint = dict(contype="0", conaffinity="0", density="0")
    for s in (-1, 1):
        for j in (0, 1):
            p = GOAL[0, :2].copy()
            p[j] += s * .029
            half = [.0302, .0302]
            half[j] = .0012
            ET.SubElement(world, "geom", type="box", pos=f"{p[0]} {p[1]} .00003",
                          size=f"{half[0]} {half[1]} .00003", rgba=".2 .26 .31 1", **paint)
    for i, (name, rgb) in enumerate(zip(NAMES, PIGMENTS)):
        body = ET.SubElement(world, "body", name=name)
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "geom", name=name, type="box", size=" ".join([str(SIDE / 2)] * 3),
                      rgba=rgb + " 1")
        for x in np.arange(i + 1) * .010 - i * .005:
            ET.SubElement(body, "geom", type="cylinder", pos=f"{x} -.021 0",
                          euler="1.5707963 0 0", size=".003 .00006", rgba=".99 .99 1 1", **paint)
    model = mj.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    if (model.nq, model.nu, model.neq, model.nmocap) != (37, 16, 0, 0):
        raise RuntimeError("unexpected actuator or constraint topology")
    model.vis.quality.offsamples = 0
    return model


def locate(frame: RGBD, mask: np.ndarray) -> np.ndarray | None:
    """Find a known square using top-plane pixels. Yaw prior is ±45 degrees."""
    y, x = np.nonzero(mask)
    points = frame.xyz(y, x)
    valid = abs(points[:, 2] - SIDE) < .0005
    xy = points[valid, :2]
    if len(xy) < 80:
        return None
    centre = xy.mean(0)
    z = (xy - centre) @ np.array([1., 1j])
    angle = np.angle(-np.sum(z ** 4)) / 4
    # Locate the subpixel boundaries at the midpoints of adjacent image samples.
    top = np.zeros_like(mask)
    top[y[valid], x[valid]] = True
    y1, x1 = np.nonzero(top[1:] != top[:-1])
    y2, x2 = np.nonzero(top[:, 1:] != top[:, :-1])
    h, w = top.shape
    u = np.r_[x1 + .5, x2 + 1.] - w / 2
    v = h / 2 - np.r_[y1 + 1., y2 + .5]
    rays = np.stack((u / frame.focal, v / frame.focal, -np.ones_like(v)), 1) @ frame.rotation.T
    edge = frame.position[:2] + rays[:, :2] * ((SIDE - frame.position[2]) / rays[:, 2:3])

    def distance(p: np.ndarray) -> np.ndarray:
        local = (edge - p[:2]) @ rotation(p[2])
        return (np.abs(local).max(axis=1) - SIDE / 2) * 1000

    fit = least_squares(distance, np.r_[centre, angle], loss="soft_l1", f_scale=.45, max_nfev=14)
    return fit.x if np.median(np.abs(fit.fun)) < 1. and np.isfinite(fit.x).all() else None


class Tower:
    """Private simulator and observer. Physics 400 Hz, controls 20 Hz."""

    def __init__(self, assets: Path = ASSETS):
        self.model = build_model(assets)
        self.ids = np.array([self.model.body(n).id for n in NAMES])
        self.width, self.height = 800, 600
        self.counts = {"head": 0}
        self.renderer = None
        self.arm = np.array([{"L": 1, "R": 2}.get(self.model.body(b).name[:1], 0)
                             for b in self.model.geom_bodyid])
        self.contacts = np.array([[self.model.geom(n).id,
                                   *[self.model.geom("LR"[a] + f).id for f in "ab"]]
                                  for n, a in zip(NAMES, ARMS)])

    def reset(self, seed: int, record: bool) -> None:
        m = self.model
        d = self.data = mj.MjData(m)
        self.start = scatter(seed)
        self.q = np.stack((park(0), park(1)))
        d.qpos[:16] = d.ctrl[:] = self.q.ravel()
        for name, (x, y, z, theta) in zip(NAMES, self.start):
            d.joint(name).qpos[:] = [x, y, z, np.cos(theta / 2), 0., 0., np.sin(theta / 2)]
        mj.mj_forward(m, d)
        self.grips = np.zeros(3)
        self.peak = 0.
        self.collisions = 0
        self.steps = 0
        self.record = record
        self.poses = [d.qpos.copy()] if record else []

    def sample(self) -> None:
        """Contact and safety sampled once per 20 Hz actuator command."""
        d = self.data
        self.peak = max(self.peak, float(abs(d.qvel).max()))
        if not np.isfinite(d.qpos).all():
            raise FloatingPointError("Nonfinite robot state")
        a, b = d.contact.geom.T
        self.collisions += int(np.any(self.arm[a] * self.arm[b] == 2))
        for i, (obj, left, right) in enumerate(self.contacts):
            touched = np.r_[a[b == obj], b[a == obj]]
            if left in touched and right in touched:
                self.grips[i] = max(self.grips[i], d.xpos[self.ids[i], 2] - SIDE / 2)

    def move(self, arm: int, goal: np.ndarray, steps: int) -> None:
        """Cosine motion and the same rate-limited driver as 11M-ACT."""
        m, d = self.model, self.data
        target = self.q.copy()
        target[arm] = goal
        delta = target - self.q
        steps = max(steps, int(np.ceil(abs(delta).max() * np.pi / .42)))
        for f in np.arange(1, steps + 1) / steps:
            req = (self.q + (.5 - .5 * np.cos(np.pi * f)) * delta).ravel()
            start = d.ctrl.copy()
            inc = np.clip(req.clip(*m.actuator_ctrlrange.T) - start, -.22, .22) / 5
            for j in range(1, 6):
                d.ctrl[:] = start + j * inc
                mj.mj_step(m, d, nstep=4)
                if self.record:
                    self.poses.append(d.qpos.copy())
            mj.mj_fwdPosition(m, d)
            self.sample()
            self.steps += 1
        self.q = target

    def transfer(self, i: int, pose: np.ndarray, turn: Callable[[float], float]) -> float:
        """An injected planner controls the only post-lift yaw decision."""
        xy, yaw, a = pose[:2], float(pose[2]), ARMS[i]
        target, z = GOAL[i, :2], GOAL[i, 2]
        open_pad, closed = .030, .0175
        high = max(.086, z + .045)

        def reach(xy: np.ndarray, height: float, angle: float, fingers: float, n: int) -> None:
            self.move(a, arm_pose(a, xy, height, angle, fingers), n)

        reach(xy, .08, yaw, open_pad, 27)
        reach(xy, SIDE / 2, yaw, open_pad, 13)
        reach(xy, SIDE / 2, yaw, closed, 7)
        reach(xy, high, yaw, closed, 17)
        command = float(np.clip(turn(yaw), -1.36, 1.36))
        if not np.isfinite(command):
            raise ValueError("Nonfinite wrist command")
        end = yaw + command
        reach(target, high, end, closed, 38)
        reach(target, z + .0015, end, closed, 16)
        reach(target, z + .0015, end, open_pad, 7)
        reach(target, high, end, open_pad, 14)
        self.move(a, park(a), 27)
        return command

    def measure(self) -> tuple[np.ndarray, np.ndarray, bool]:
        xyz, mat = self.data.xpos[self.ids], self.data.xmat[self.ids]
        angle = np.abs(np.rad2deg(np.arctan2(mat[:, 3], mat[:, 0])))
        err = np.linalg.norm(xyz - GOAL, axis=1) * 1000
        good = bool((angle < 5).all() and (err < 5).all() and (mat[:, 8] > .995).all())
        return err, angle, good

    def execute(self, seed: int, turn: Callable[[float], float], record: bool = False) -> dict:
        self.reset(seed, record)
        self.move(0, park(0), 16)
        rgbd = LetterScene.observe(self, "head")
        detections = [locate(rgbd, mask) for mask in colors(rgbd)[:3]]
        angles, turns = [], []
        for i, pose in enumerate(detections):
            if pose is None:
                break
            angles.append(float(pose[2]))
            turns.append(self.transfer(i, pose, turn))
        dwell = []
        for _ in range(20):
            self.move(0, park(0), 1)
            err, angle, good = self.measure()
            dwell.append(good)
        mat = self.data.xmat[self.ids]
        signed = np.arctan2(mat[:, 3], mat[:, 0])[:len(turns)].tolist()
        success = bool(all(dwell) and (self.grips > .03).all() and self.peak < 50
                       and not self.collisions and len(turns) == 3)
        return dict(seed=seed, success=success, angles=angles, turns=turns, steps=self.steps,
                    signed_final_yaws=signed,
                    yaw_deg=float(angle.mean()), position_mm=float(err.mean()),
                    lift_m=self.grips.tolist(), peak_velocity=self.peak, interarm=self.collisions,
                    initial=self.start.tolist(), per_block_mm=err.tolist(),
                    per_block_deg=angle.tolist(), dwell=sum(dwell))

    def close(self) -> None:
        LetterScene.close(self)


def run(seed: int, turn: Callable[[float], float] | None = None, *,
        assets: Path = ASSETS, poses: list[np.ndarray] | None = None) -> dict:
    """Run one tower. turn(yaw) returns a relative wrist rotation in radians."""
    scene = Tower(assets)
    try:
        result = scene.execute(seed, turn if turn is not None else lambda x: -x, record=poses is not None)
        if poses is not None:
            poses.extend(scene.poses)
        return result
    finally:
        scene.close()

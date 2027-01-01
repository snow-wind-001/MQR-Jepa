"""Independent pre-grasp RGB-D control of the two-bearing PiPER fixture.

The original head camera clips most of the elevated cube. The bottom row of
the front stickers is visible near the upper image border. Hue identifies a
quarter turn and the local depth-plane slope resolves a small angular offset.
Known calibration, colour scheme and fixture position/axes are assumed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .bimanual_cube import CENTER, PITCH, CubeRig
from .letter_scene import RGBD

# World +x rotation brings these faces to the front at 0, +90, 180 and -90 deg.
NAMES = ("green", "white", "blue", "yellow")
COLORS = np.array([[0., .64, .28], [1., 1., 1.], [.025, .19, .98], [1., .78, .018]])
UNIT = COLORS / np.linalg.norm(COLORS, axis=1, keepdims=True)


@dataclass(frozen=True)
class Reading:
    """Angle measured about world +x in radians and image evidence."""
    angle: float
    color: str
    pixels: int
    box: tuple[int, int, int, int]


def read_bearings(frame: RGBD) -> tuple[Reading, Reading]:
    """Infer L/R angles from pixels and camera calibration only. Fail closed on missing data."""
    bright = frame.color.max(axis=-1) > 85
    y, x = np.nonzero(bright & (frame.depth > .30) & (frame.depth < .52))
    points = frame.xyz(y, x) - CENTER
    front = ((np.abs(points[:, 1] + 1.5*PITCH) < .006)
             & (np.abs(points[:, 2] + .027) < .009))

    def read_one(side: int) -> Reading:
        keep = front & (np.abs(points[:, 0] - PITCH*side) < .006)
        yy, xx = y[keep], x[keep]
        if xx.size < 80 or len(np.unique(yy)) < 8:
            raise ValueError("Insufficient pixels on a face sticker")
        rgb = np.median(frame.color[yy, xx], axis=0)
        scores = UNIT @ (rgb / np.linalg.norm(rgb))
        key = int(np.argmax(scores))
        if scores[key] < .96 or np.diff(np.sort(scores)[-2:])[0] < .045:
            raise ValueError("Unrecognised sticker colour")
        # A frontal plane at yaw theta has dy/dz = -tan(theta).
        # Reject the two border rows and median-pool each remaining row.
        yz = points[keep, 1:]
        depth, height = np.array([np.median(yz[yy == row], axis=0)
                                  for row in np.unique(yy)[1:-1]]).T
        if np.ptp(height) < .003:
            raise ValueError("Insufficient surface baseline")
        slope, intercept = np.polyfit(height, depth, 1)
        if np.abs(depth - slope*height - intercept).max() > .0005 or abs(slope) > .2:
            raise ValueError("No locally planar sticker in the calibrated range")
        angle = key*np.pi/2 - np.arctan(slope)
        box = (int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max()))
        return Reading(float((angle+np.pi) % (2*np.pi) - np.pi), NAMES[key], int(xx.size), box)

    return read_one(-1), read_one(1)


def plan(away: np.ndarray, close: np.ndarray, measured: tuple[Reading, Reading],
         turn: Callable[[float], float]) -> tuple[np.ndarray, np.ndarray]:
    """Precompute all 240 motor requests. Inputs contain no simulator state or scores.

    The arm IK endpoints are fixed by fixture geometry. Both wrist prealignment
    and the decision use the measured angles. No correction is made in flight.
    """
    yaw = np.array([face.angle for face in measured])
    action = np.array([float(turn(float(v))) for v in yaw])
    if not np.isfinite(action).all() or np.any(np.abs(action) > np.pi):
        raise ValueError("Relative turn must be finite and in [-pi, pi]")
    align = close.copy()
    for i, sign in enumerate([1, -1]):
        start = align[i, 5] + sign*yaw[i]
        choices = start + np.arange(-6, 7) * np.pi/2
        align[i, 5] = min(choices, key=lambda v: max(abs(v), abs(v + sign*action[i])))
    grip = align.copy()
    grip[:, 6:] = .031
    rotate = grip.copy()
    rotate[:, 5] += np.array([1, -1]) * action
    release = rotate.copy()
    release[:, 6:] = .044
    poised, retreat = away.copy(), away.copy()
    poised[:, 5], retreat[:, 5] = align[:, 5], release[:, 5]
    sequence = []
    current = away
    for target, count in ((away, 20), (poised, 28), (align, 24), (grip, 10),
                          (rotate, 64), (rotate, 10), (release, 10), (retreat, 24),
                          (away, 28), (away, 22)):
        for f in np.arange(1, count+1)/count:
            q = current + (.5-.5*np.cos(np.pi*f))*(target-current)
            sequence.append(q.ravel())
        current = target
    return np.stack(sequence), action


def _reset(rig: CubeRig, initial_deg: tuple[float, float]) -> mj.MjData:
    """Environment reset. Only here are starting angles written."""
    d = mj.MjData(rig.model)
    d.qpos[:16] = d.ctrl[:] = rig.away.ravel()
    d.qpos[16:] = np.deg2rad(initial_deg)
    mj.mj_forward(rig.model, d)
    return d


def sense(rig: CubeRig, renderer: mj.Renderer,
          initial_deg: tuple[float, float]) -> RGBD:
    """One synchronised image from the existing head camera. No mask or hinge angles."""
    d = _reset(rig, initial_deg)
    renderer.update_scene(d, camera="head")
    color = renderer.render()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    camera = d.camera("head")
    half_angle = np.deg2rad(rig.model.camera("head").fovy[0]) / 2
    return RGBD(color, depth, camera.xpos.copy(), camera.xmat.copy().reshape(3, 3),
                float(color.shape[0] / (2*np.tan(half_angle))))


def execute(rig: CubeRig, initial_deg: tuple[float, float], commands: np.ndarray) -> dict:
    """Run precomputed 20 Hz requests, score privately at the original tolerances."""
    if commands.shape != (240, 16) or not np.isfinite(commands).all():
        raise ValueError("Invalid motor request array")
    m = rig.model
    d = _reset(rig, initial_deg)
    bilateral = np.zeros(2, dtype=int)
    peak = 0.
    unexpected = 0
    settled = []
    for command in commands:
        origin = d.ctrl.copy()
        change = np.clip(command.clip(*m.actuator_ctrlrange.T)-origin, -.22, .22)
        for j in range(1, 6):
            d.ctrl[:] = origin + j*(change/5)
            mj.mj_step(m, d, nstep=4)
            peak = max(peak, float(np.abs(d.qvel).max()))
            touches = 0
            for a, b in d.contact.geom:
                bit = rig.contact_ids.get((min(a, b), max(a, b)))
                if bit:
                    touches |= bit
                else:
                    unexpected += 1
            for i, both in enumerate((3, 12)):
                if touches & both == both:
                    bilateral[i] += 1
        settled.append(np.abs((d.qpos[16:] + np.pi) % (2*np.pi) - np.pi).max())
    success = (peak < 50. and not unexpected and bilateral.min() > 100
               and np.isclose(d.time, 12) and np.isfinite(d.qpos).all()
               and not d.warning.number.any() and max(settled[-20:]) < np.deg2rad(5))
    return dict(success=bool(success), bilateral_ticks=bilateral.tolist(),
                unexpected=unexpected, peak_speed=peak,
                error_deg=np.rad2deg(np.abs((d.qpos[16:]+np.pi) % (2*np.pi)-np.pi)).tolist())

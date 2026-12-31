"""Dual-arm macro controller. No simulator data, object poses or success port.

Known local grasp points and vertical PiPER kinematics follow the approach
demonstrated in HHFBM/jepa-hl. The relative wrist turning command is a
separate decision made after the lift. All lengths in metres, angles in radians.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .letter_scene import GOAL_XY, LETTERS, RGBD
from .letter_vision import Detector, Sighting, rotation

# Midpoints of isolated strokes. Align fingers with the inclined foot on A.
STROKES = np.array([[.019, .006, 0], [-.019, -.017, 0],
                    [-.018, -.018, 0], [.020, -.027, .313]])


def arm_pose(side: int, xy: np.ndarray, z: float, yaw: float, opening: float) -> np.ndarray:
    """PiPER two-link solution with a bounded outward tilt near full extension."""
    dx, dy = xy - np.array([.492 * side - .246, -.254])
    radius = np.hypot(dx, dy)
    base = np.arctan2(-dx, dy)
    upper, lower, tool = .28503, .25171, .2255
    for tilt in np.arange(0., .46, .01):
        r = radius - tool * np.sin(tilt)
        h = z + tool * np.cos(tilt) - .135
        span = np.hypot(r, h)
        if not abs(upper - lower) < span < upper + lower:
            continue
        heading = np.arctan2(h, r)
        left = np.arccos((upper**2 + span**2 - lower**2) / (2 * upper * span))
        right = np.arccos((lower**2 + span**2 - upper**2) / (2 * lower * span))
        shoulder = 3.00585 - heading - left
        forearm = .17472 - heading + right
        elbow = forearm - shoulder
        pitch = np.pi / 2 - tilt + .087266 - forearm
        if 0 <= shoulder <= np.pi and -2.965 <= elbow <= 0 and abs(pitch) < 1.218:
            return np.array([base, shoulder, elbow, 0., pitch, base - yaw, opening, opening])
    raise ValueError("Unreachable PiPER waypoint")


def park(side: int) -> np.ndarray:
    return arm_pose(side, np.array([.68 * side - .34, -.052]), .1, 0., .018)


def geometric(features: np.ndarray) -> float:
    """An explicit two-frame cache and rigid-body transform baseline."""
    return -float(features[1, 0])


def observations(i: int, head: Sighting, wrist: Sighting | None) -> np.ndarray:
    """Angles, visibility and cue kind for head, near view and carrying token.

    Carrying may hide the target. No tool orientation or object pose is
    provided to the angle predictor at this point.
    """
    x = np.zeros((3, 10), dtype=np.float32)
    x[:, 6 + i] = 1.
    x[0, 0] = head.pose[2]
    x[0, 1] = min(head.support, 1.)
    x[0, 2] = 1.
    x[1, 0] = (wrist or head).pose[2]
    x[1, 1] = min(wrist.support, 1.) if wrist is not None else 0.
    x[1, 3] = 1.
    x[2, 4] = 1.
    return x


def outcome(i: int, angle: float) -> np.ndarray:
    tail = np.zeros(10, dtype=np.float32)
    tail[0] = angle
    tail[1] = tail[5] = tail[6 + i] = 1.
    return tail


class Arranger:
    """Alternate arms, exchanging the shared work area at the park positions."""

    def __init__(self, detector: Detector, turn: Callable[[np.ndarray], float],
                 observe: Callable[[str], RGBD], advance: Callable[[np.ndarray], None],
                 initial: np.ndarray):
        self.detector = detector
        self.turn = turn
        self.observe = observe
        self.advance = advance
        self.q = initial.reshape(2, 8).copy()
        self.steps = 0
        self.log: list[dict] = []

    def move(self, goal: np.ndarray, duration: int) -> None:
        """Cosine ramps bounded below the simulator's per-command rate limit."""
        delta = goal - self.q
        duration = max(duration, int(np.ceil(np.max(abs(delta)) * np.pi / (.21 * 2))))
        for f in np.arange(1, duration + 1) / duration:
            self.advance((self.q + (.5 - .5 * np.cos(np.pi * f)) * delta).ravel())
        self.steps += duration
        self.q = goal.copy()

    def solo(self, arm: int, aim: np.ndarray, count: int) -> None:
        q = self.q.copy()
        q[arm] = aim
        self.move(q, count)

    def transfer(self, i: int, h: Sighting, arm: int) -> dict:
        site, angle = STROKES[i, :2], STROKES[i, 2]
        start = self.steps
        target = GOAL_XY[i] + site
        xy = h.pose[:2] + rotation(h.pose[2]) @ site
        yaw = h.pose[2] + angle
        approach = arm_pose(arm, xy, .064, yaw, .011)
        self.solo(arm, approach, 24)
        w = self.detector.wrist(self.observe("LR"[arm] + "wrist"), i, h)
        obj = (w or h).pose
        source = obj[:2] + rotation(obj[2]) @ site
        yaw = obj[2] + angle
        self.solo(arm, arm_pose(arm, source, .012, yaw, .011), 12)
        self.solo(arm, arm_pose(arm, source, .012, yaw, .002), 5)
        self.solo(arm, arm_pose(arm, source, .063, yaw, .002), 12)
        lift = self.steps
        history = observations(i, h, w)
        turn = float(np.clip(self.turn(history.copy()), -1.36, 1.36))
        # Apply a relative command. Never overwrite a learned turn with the
        # geometric baseline. Only project the final wrist joint into its range.
        base = arm_pose(arm, target, .062, 0., .002)[0]
        end = float(np.clip(yaw + turn, base - 2.96, base + 2.96))
        self.solo(arm, arm_pose(arm, target, .062, end, .002), 30)
        self.solo(arm, arm_pose(arm, target, .0135, end, .002), 12)
        release = self.steps
        self.solo(arm, arm_pose(arm, target, .0135, end, .012), 5)
        self.solo(arm, arm_pose(arm, target, .062, end, .012), 11)
        self.solo(arm, park(arm), 24)
        return dict(letter=LETTERS[i], arm="LR"[arm], start=start, lift=lift, release=release,
                    stop=self.steps, x=history.tolist(), head=h.pose.tolist(),
                    wrist=w.pose.tolist() if w is not None else None,
                    turn=turn, applied=end - yaw, outcome=None)

    def run(self, passes: int = 1) -> list[dict]:
        self.move(np.stack([park(0), park(1)]), 17)
        visible = self.detector.overhead(self.observe("head"))
        previous = 1
        for attempt in range(passes):
            todo = [0, 3, 1, 2]
            while todo and self.steps < 795:
                options = []
                for i in todo:
                    h = visible[i]
                    if h is None:
                        continue
                    if attempt and np.linalg.norm(h.pose[:2] - GOAL_XY[i]) < .004 and abs(h.pose[2]) < .075:
                        continue
                    grip = h.pose[:2] + rotation(h.pose[2]) @ STROKES[i, :2]
                    side = int(grip[0] > 0.)
                    options.append((side == previous, i, side))
                if not options:
                    break
                _, i, previous = min(options, key=lambda t: t[0])
                todo.remove(i)
                record = self.transfer(i, visible[i], previous)
                visible = self.detector.overhead(self.observe("head"))
                if visible[i] is not None:
                    record["outcome"] = visible[i].pose.tolist()
                self.log.append(record)
        return self.log

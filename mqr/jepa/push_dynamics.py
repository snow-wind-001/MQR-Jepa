"""Causal, contact-aware servo for the 27-D full-state PushCube stream.

The observable goal gives the neutral target, not the selected side. A policy must
supply a signed option before acting. No simulator, hidden target or expert is used
by the online flow fit or by the servo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SourcePush:
    """Allowed source data only. Prefix and trajectory both include their final observation."""

    prefix: np.ndarray
    staging_actions: np.ndarray
    goal_obs: np.ndarray
    observations: np.ndarray
    actions: np.ndarray

    def __post_init__(self) -> None:
        for obs, act in ((self.prefix, self.staging_actions), (self.observations, self.actions)):
            check_motion(obs, act)
        if self.goal_obs.shape != (27,) or not np.isfinite(self.goal_obs).all():
            raise ValueError("Expected a finite, neutral 27-D goal observation")


def check_motion(obs: np.ndarray, actions: np.ndarray) -> None:
    """Validate public [T+1,27] state and [T,2] action arrays."""
    if (obs.ndim != 2 or obs.shape[1] != 27 or len(obs) < 2 or actions.shape != (len(obs) - 1, 2)
            or not np.isfinite(obs).all() or not np.isfinite(actions).all()):
        raise ValueError("Expected finite PushCube states [T+1,27] and actions [T,2]")


@dataclass(frozen=True)
class FreeMotion:
    """Per-interval pusher velocity model v_next = decay * v + gain * command + bias."""

    decay: float
    gain: float
    bias: np.ndarray
    inliers: int
    reliable: bool

    def predict(self, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        return self.decay * v + self.gain * a + self.bias

    def inverse(self, v: np.ndarray, desired: np.ndarray) -> np.ndarray:
        return (desired - self.decay * v - self.bias) / self.gain

    @property
    def signature(self) -> np.ndarray:
        """Use bias magnitude to share evidence across mirrored disturbances."""
        return np.array([np.log(self.gain), np.linalg.norm(self.bias) / self.gain])

    @classmethod
    def identify(cls, prefix: np.ndarray, actions: np.ndarray, fallback: FreeMotion | None = None) -> FreeMotion:
        """Robust joint fit on quiet-object staging transitions, without reading mass or gear."""
        check_motion(prefix, actions)
        x = np.asarray(prefix, dtype=np.float64)
        v = 2 * x[:, 2:4]
        still = np.linalg.norm(2 * x[:, 7:9], axis=1) < 0.004
        valid = np.tile(still[:-1] & still[1:], 2)
        design = np.concatenate([
            np.column_stack((v[:-1, i], actions[:, i], np.tile([1-i, i], (len(actions), 1))))
            for i in range(2)
        ])
        target = v[1:].T.reshape(-1)
        keep = valid.copy()
        for _ in range(5):
            if keep.sum() < 8:
                break
            w, _, rank, _ = np.linalg.lstsq(design[keep], target[keep], rcond=1e-6)
            if rank < 4:
                break
            residual = np.abs(design @ w - target)
            keep = valid & (residual <= max(3e-5, float(1.8 * np.median(residual[valid]))))
        else:
            if (0.4 < w[0] < 1.02 and 0.1 < w[1] < 1.8 and keep.sum() >= 8
                    and np.max(residual[keep]) < 1e-3):
                return cls(float(w[0]), float(w[1]), w[2:].copy(), int(keep.sum()), True)
        # A nearly stationary cube can still block the pusher. Seek a short
        # free segment and verify its prediction on additional staging steps.
        count = len(actions)
        best = None
        if valid.sum() >= 6:
            for i in range(count - 1):
                take = np.tile((np.arange(count) >= i) & (np.arange(count) < i + 2), 2)
                if not valid[take].all():
                    continue
                w, _, rank, _ = np.linalg.lstsq(design[take], target[take], rcond=1e-6)
                if rank < 4 or not (0.4 < w[0] < 1.02 and 0.1 < w[1] < 1.8):
                    continue
                good = valid & (np.abs(design @ w - target) < 3e-5)
                joint = np.tile(good[:count] & good[count:], 2)
                if joint.sum() >= 6 and (best is None or joint.sum() > best.sum()):
                    best = joint
            if best is not None:
                w = np.linalg.lstsq(design[best], target[best], rcond=1e-6)[0]
                return cls(float(w[0]), float(w[1]), w[2:].copy(), int(best.sum()), True)
        if fallback is None:
            raise ValueError("Insufficient independent, contact-free staging motion")
        return cls(fallback.decay, fallback.gain, fallback.bias.copy(), 0, False)


@dataclass(frozen=True)
class PushGeometry:
    """Two lateral goal hypotheses and robot length scale estimated on nominal demonstrations."""

    stand_off: float
    lateral: float
    delivery_radius: float
    nominal: FreeMotion

    @classmethod
    def calibrate(cls, demos: Sequence[SourcePush]) -> PushGeometry:
        if len(demos) < 4:
            raise ValueError("At least four nominal demonstrations are required")
        first = np.stack([d.observations[0] for d in demos])
        last = np.stack([d.observations[-1, 4:6] for d in demos])
        goals = np.stack([d.goal_obs[:2] for d in demos])
        rel = last - goals
        if not (np.any(rel[:, 1] < 0.) and np.any(rel[:, 1] > 0.)):
            raise ValueError("Demonstrations must show both lateral outcomes")
        # Demonstrations end on first entry into the success region. Aim half
        # a pusher-object separation past that boundary to avoid stopping short.
        stand_off = float(np.median(np.linalg.norm(first[:, :2] - first[:, 4:6], axis=1)))
        lateral = float(np.median(np.abs(rel[:, 1])) + 0.5 * stand_off)
        radius = float(np.quantile(np.hypot(rel[:, 0], np.abs(rel[:, 1]) - lateral), 0.90))
        estimates = []
        for d in demos:
            try:
                fit = FreeMotion.identify(d.prefix, d.staging_actions)
            except ValueError:
                continue
            estimates.append([fit.decay, fit.gain, *fit.bias])
        if len(estimates) < 3 or not 0 < radius < lateral or stand_off <= 0:
            raise ValueError("Cannot identify nominal push geometry and free motion")
        ref = np.median(estimates, axis=0)
        return cls(stand_off, lateral, radius, FreeMotion(float(ref[0]), float(ref[1]), ref[2:], 0, True))

    def aim(self, neutral: np.ndarray, side: int) -> np.ndarray:
        if side not in (-1, 1):
            raise ValueError("A push option is either -1 or +1")
        return np.asarray(neutral[:2], dtype=np.float64) + [0., side * self.lateral]


@dataclass(frozen=True)
class MotionForecast:
    """One causal motion forecast, before contact telemetry for this action arrives."""

    free: np.ndarray
    pusher: np.ndarray
    cube: np.ndarray
    contact: bool


def _normal(obs: np.ndarray) -> tuple[np.ndarray, float]:
    delta = obs[4:6].astype(np.float64) - obs[:2]
    r = max(float(np.linalg.norm(delta)), 1e-6)
    return delta / r, r


class ContactServo:
    """Use free-space motor inversion and observed impact to adapt a two-stage push.

    Positions and velocities are planar. The benchmark stores linear velocities
    at half scale. Reaction estimates live for one episode only.
    """

    def __init__(self, geometry: PushGeometry, flow: FreeMotion, goal: np.ndarray, *,
                 compensate: bool = True, fit_response: bool = True, dt: float = 0.05) -> None:
        self.geometry = geometry
        self.flow = flow
        self.goal = np.asarray(goal, dtype=np.float64).copy()
        self.compensate = compensate
        self.fit_response = fit_response
        self.dt = dt
        self.contact = False
        self.reaction = np.zeros(2)
        self.last_forecast: MotionForecast | None = None
        self.closest = float("inf")
        self.impacts = 0
        self.wall = False
        # Contact-conditioned linear system for normal cube speed change
        # as a function of the measured pusher impulse and a drag intercept.
        self.gram = np.diag([0.04, 0.04])
        self.rhs = np.array([0.04, 0.])
        self.response = np.array([1., 0.])

    @property
    def delivered(self) -> bool:
        return self.impacts > 0 and self.closest <= self.geometry.delivery_radius and not self.wall

    def action(self, obs: np.ndarray) -> np.ndarray:
        """Steer around the object first. Push along the chosen direction once aligned."""
        n, r = _normal(obs)
        v = obs[2:4].astype(np.float64) * 2
        u = obs[7:9].astype(np.float64) * 2
        toward = self.goal - obs[4:6]
        distance = float(np.linalg.norm(toward))
        h = toward / max(distance, 1e-6)
        tangent = np.array([-n[1], n[0]])
        cross = np.array([-h[1], h[0]])
        angle = np.arctan2(n @ cross, n @ h)
        error = angle - (v - u) @ tangent * self.dt / r
        reach = self.geometry.stand_off
        kp = 0.60 / self.dt
        if distance < 0.18 * reach:
            # Hold the attempted outcome while awaiting binary feedback.
            dv = -0.9 * v
        elif abs(error) > 0.52 or abs(angle) > 0.83:
            radial = np.clip((r - 1.20 * reach) * kp, -0.30, 0.45)
            lateral = np.clip(r * angle * kp, -0.48, 0.48)
            dv = 0.8 * (radial * n + lateral * tangent - v)
        else:
            desired = h * min(0.50, distance * 6)
            desired += cross * np.clip(1.25 * kp * r * (n @ cross), -0.60, 0.60)
            dv = 0.8 * (desired - v)
            if self.compensate and self.contact:
                loss = np.clip(n @ self.reaction, 0., 0.95)
                # Extra load is bounded and vanishes on loss of contact.
                deficit = max(0., float((desired - u) @ n))
                extra = np.clip((deficit - self.response[1]) / max(self.response[0], 0.2), 0., 0.5)
                dv += (0.90 * loss + 0.15 * extra) * n
        return np.clip(self.flow.inverse(v, v + dv), -1., 1.).astype(np.float32)

    def predict(self, obs: np.ndarray, action: np.ndarray) -> MotionForecast:
        """Predict pusher velocity, cube velocity and contact before the real step."""
        n, r = _normal(obs)
        v = obs[2:4].astype(np.float64) * 2
        u = obs[7:9].astype(np.float64) * 2
        free = self.flow.predict(v, action)
        gap = r - self.geometry.stand_off
        approach = float(n @ ((v + free) * 0.5 - u))
        contact = gap <= self.dt * approach and approach > 0
        impulse = 0.
        if contact and self.compensate:
            impulse = max(0., float((free - u) @ n) - self.response[1]) / (1. + self.response[0])
        next_speed = max(0., float(n @ u) + self.response[0] * impulse + self.response[1])
        cube = u + n * (next_speed - n @ u) if contact else u
        return MotionForecast(free, free - impulse * n, cube, bool(contact))

    def observe(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, *,
                contact: bool, wall: bool) -> None:
        """Update after the step. Physical movement is independent of rule reward."""
        predicted = self.predict(obs, action)
        self.last_forecast = predicted
        self.contact = bool(contact)
        self.wall |= bool(wall)
        self.closest = min(self.closest, float(np.linalg.norm(self.goal - next_obs[4:6])))
        v_next = next_obs[2:4].astype(np.float64) * 2
        self.reaction = predicted.free - v_next if contact else np.zeros(2)
        if contact:
            self.impacts += 1
            if not self.fit_response:
                return
            n, _ = _normal(obs)
            impact = max(0., float(n @ self.reaction))
            du = float(n @ (next_obs[7:9] - obs[7:9]) * 2)
            x = np.array([impact, 1.])
            self.gram += np.outer(x, x)
            self.rhs += x * du
            self.response = np.clip(np.linalg.solve(self.gram, self.rhs), [0.10, -0.9], [4., 0.])


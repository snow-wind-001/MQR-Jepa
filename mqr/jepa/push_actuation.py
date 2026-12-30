"""Optional action-conditioned test for a change of actuator polarity in PushCube.

Use the same physical state for both predictions. Neither the task cue nor
the hidden reward enters this one-step test. Both signs act on both motors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import torch

from .grow_world_model import MQRJEPAGrowWorldModel
from .push_dynamics import ContactServo, FreeMotion, SourcePush, _normal

ProbeMode = Literal["none", "jepa", "velocity", "ignore", "effect", "inverse"]


def aligned_action(servo: ContactServo, obs: np.ndarray) -> np.ndarray:
    """Approach the object more tangentially while it is slow, before accelerating it.

    The target normal is planned one step ahead. A light object can slide out
    of reach even after a single oblique impact. Once moving, let the original
    contact controller handle transport, braking and re-acquisition.
    """
    n, radius = _normal(obs)
    v = obs[2:4].astype(np.float64) * 2
    u = obs[7:9].astype(np.float64) * 2
    offset = servo.goal - obs[4:6]
    if (servo.impacts and np.linalg.norm(u) > .12) or np.linalg.norm(offset) < .18 * servo.geometry.stand_off:
        return servo.action(obs)
    tangent = np.array([-n[1], n[0]])
    angle = np.arctan2(-offset @ tangent, offset @ n)
    ahead = angle - (v - u) @ tangent * servo.dt / radius
    if abs(ahead) < .1 and abs(angle) < .35:
        return servo.action(obs)
    kp = .6 / servo.dt
    radial = np.clip((radius - 1.2 * servo.geometry.stand_off) * kp, -.30, .45)
    lateral = np.clip(radius * angle * kp, -.45, .45)
    desired = .2 * v + .8 * (radial * n + lateral * tangent)
    return np.clip(servo.flow.inverse(v, desired), -1., 1.).astype(np.float32)


def _body_code(model: MQRJEPAGrowWorldModel, obs: np.ndarray) -> torch.Tensor:
    """Encode only the 23 body channels of a full-state observation [27]."""
    if model.training or obs.ndim not in (1, 2) or obs.shape[-1] != 27 or not np.isfinite(obs).all():
        raise ValueError("Expected an eval-mode model and finite 27-D observations")
    x = np.asarray(obs, dtype=np.float32).reshape(-1, 27).copy()
    x[:, 23:] = 0.
    return model.encode(torch.from_numpy(x), update_bn=False)[1]


def _features(z: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
    return torch.cat((change, z, torch.ones_like(z[:, :1])), dim=1)


@dataclass(frozen=True)
class LatentActionFit:
    """Map a measured transition to a latent action effect, or directly to an action.

    Fit on the source demonstrations alone. The two candidate commands share
    a predicted midpoint. The observed innovation from this midpoint includes
    a systematic state-dependent error that can dominate a small action effect.
    """

    mode: Literal["effect", "inverse"]
    weights: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, model: MQRJEPAGrowWorldModel, demos: Sequence[SourcePush],
            mode: Literal["effect", "inverse"]) -> LatentActionFit:
        """Fit ridge weights [2D+1,D] or [2D+1,2] on unpadded navigation steps."""
        if mode not in ("effect", "inverse") or not demos:
            raise ValueError("Expected source transitions and effect or inverse calibration")
        z = _body_code(model, np.concatenate([d.observations[:-1] for d in demos]))
        nxt = _body_code(model, np.concatenate([d.observations[1:] for d in demos]))
        a = torch.as_tensor(np.concatenate([d.actions for d in demos]), dtype=z.dtype)
        if mode == "effect":
            memory = z.new_zeros(len(z), model.cfg.mem_dim)
            plus = model.predict_next(z, memory, a)
            minus = model.predict_next(z, memory, -a)
            x = _features(z, nxt - .5 * (plus + minus))
            target = .5 * (plus - minus)
        else:
            x, target = _features(z, nxt - z), a
        x = x.double()
        gram = x.T @ x + .1 * torch.eye(x.shape[-1], dtype=x.dtype)
        weights = torch.linalg.solve(gram, x.T @ target.double()).to(z.dtype)
        return cls(mode, weights)


@dataclass
class ActuatorProbe:
    """One paid lateral command, then a fixed sign decision for this episode.

    Predictions are captured before the step. The alternative velocity rule
    scores the same command pair in observed units. The ignore control pays
    for the same test but keeps the original convention.
    """

    mode: ProbeMode
    side: int
    calibration: LatentActionFit | None = None
    check_velocity: bool = False
    sign: int = field(init=False)
    forecast: torch.Tensor | None = field(default=None, init=False)
    errors: tuple[float, float] | None = field(default=None, init=False)
    before: torch.Tensor | None = field(default=None, init=False)
    motor: torch.Tensor | None = field(default=None, init=False)
    proposed: int | None = field(default=None, init=False)
    velocity_errors: tuple[float, float] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.mode not in ("none", "jepa", "velocity", "ignore", "effect", "inverse") or self.side not in (-1, 1):
            raise ValueError("Unknown actuation mode or invalid side")
        if self.mode in ("effect", "inverse") and (self.calibration is None or self.calibration.mode != self.mode):
            raise ValueError("The probe and source calibration must match")
        self.sign = 1 if self.mode == "none" else 0

    @torch.no_grad()
    def start(self, model: MQRJEPAGrowWorldModel, flow: FreeMotion, obs: np.ndarray) -> np.ndarray:
        """Return a bounded first command [2], keeping forecasts in (+, -) order."""
        if self.sign or self.forecast is not None or not flow.reliable:
            raise RuntimeError("Use one test on a reliable motion prefix")
        command = np.array([0., -.45 * self.side], dtype=np.float32)
        alternatives = np.stack((command, -command))
        if self.mode in ("jepa", "effect", "inverse"):
            self.before = _body_code(model, obs)
            z = self.before.expand(2, -1)
            commands = torch.from_numpy(alternatives)
            self.forecast = (commands if self.mode == "inverse"
                             else model.predict_next(z, z.new_zeros(2, model.cfg.mem_dim), commands))
            if self.check_velocity:
                self.motor = torch.from_numpy(flow.predict(2 * obs[2:4], alternatives))
        elif self.mode == "velocity":
            self.forecast = torch.from_numpy(flow.predict(2 * obs[2:4], alternatives))
        else:
            self.forecast = torch.empty(0)
        return command

    @torch.no_grad()
    def resolve(self, model: MQRJEPAGrowWorldModel, next_obs: np.ndarray) -> int:
        """Compare both forecasts against one measured successor, before any reward."""
        if self.sign or self.forecast is None:
            raise RuntimeError("A pending actuator forecast is required")
        if self.mode == "ignore":
            self.sign = 1
        else:
            choices = self.forecast
            if self.mode == "velocity":
                measured = torch.as_tensor(2 * next_obs[2:4])
            else:
                measured = _body_code(model, next_obs)
            if self.mode in ("effect", "inverse"):
                assert self.calibration is not None and self.before is not None
                center = self.before
                if self.mode == "effect":
                    center = choices.mean(0, keepdim=True)
                    choices = choices - center
                measured = _features(self.before, measured - center) @ self.calibration.weights
            errors = (choices - measured).square().mean(-1)
            if not torch.isfinite(errors).all():
                raise ValueError("Invalid actuator prediction")
            self.errors = (float(errors[0]), float(errors[1]))
            self.sign = 1 if self.errors[0] <= self.errors[1] else -1
            self.proposed = self.sign
            if self.motor is not None:
                other = (self.motor - torch.as_tensor(2 * next_obs[2:4])).square().mean(-1)
                self.velocity_errors = (float(other[0]), float(other[1]))
                # Override the latent estimate only for a decisive physical mismatch.
                if 4 * other.min() < other.max():
                    self.sign = 1 if other[0] <= other[1] else -1
        self.forecast = self.before = self.motor = None
        return self.sign

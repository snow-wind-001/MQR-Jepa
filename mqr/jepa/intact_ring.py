"""Causal orthogonal memory for the released INTACT Direct planner.

A plan writes *imagined* latent increments into a harmonic pair and a DC channel.
At the next real observation, use the endpoint innovation to identify a single
rank-two rotation.  Neither the latent rollouts nor their forecasts count as
new observations.  The planner still uses one actor and one predictor call per
block. No training examples, rewards, intermediate frames or simulator state
enter the update.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .intact_motor import MOTOR_MODES, CalibratedActor, MotorTrace

PATH_MODES = ("path_ring", "path_swap", "path_sum", "path_last")


@dataclass
class PathMemory:
    """Encode a sequence of imagined displacements with one shared rotation axis.

    Rotate [h, s] in the plane of a unit increment u and a common extra
    coordinate. These SO(D+1) rotations generally do not commute. Writing
    zero is exactly the identity. The sum control accumulates the same
    one-step writes from rest, without rotating prior state. Both variants
    use the same final normalization and the same endpoint residual.
    """

    h: torch.Tensor
    s: torch.Tensor
    scale: torch.Tensor
    pending: torch.Tensor

    @classmethod
    def start(cls, z: torch.Tensor, goal: torch.Tensor, horizon: int) -> PathMemory:
        if z.shape != goal.shape or z.ndim != 2 or horizon < 1:
            raise ValueError("Expected matching [B,D] embeddings and a positive horizon")
        scale = (goal - z).norm(dim=1, keepdim=True).clamp_min(1e-6) / math.sqrt(horizon)
        return cls(torch.zeros_like(z), torch.ones_like(scale), scale, torch.zeros_like(z))

    @torch.no_grad()
    def write_block(self, delta: torch.Tensor, mode: str, index: int, horizon: int) -> None:
        """Delay write 2 in every arm. Swap only the order of writes 2 and 3 in path_swap."""
        if not 0 <= index < horizon or horizon < 3:
            raise ValueError("The order control requires a plan of at least three blocks")
        if index == 1:
            self.pending.copy_(delta)
        elif index == 2:
            pair = (delta, self.pending) if mode == "path_swap" else (self.pending, delta)
            for x in pair:
                self.write(x, mode)
            self.pending.zero_()
        else:
            self.write(delta, mode)

    @torch.no_grad()
    def write(self, delta: torch.Tensor, mode: str) -> None:
        if delta.shape != self.h.shape or mode not in PATH_MODES:
            raise ValueError("Invalid path write")
        # sin(theta) u = delta / hypot(scale, ||delta||). The rank-one
        # expression avoids dividing by the norm of a nearly silent step.
        length = torch.sqrt(self.scale.square() + delta.square().sum(1, keepdim=True))
        v = delta / length
        if mode == "path_sum":
            self.h = self.h + v
        elif mode == "path_last":
            self.h = v
        else:
            c = self.scale / length
            dot = (self.h * v).sum(1, keepdim=True)
            self.h, self.s = self.h + (self.s - dot / (1 + c)) * v, c * self.s - dot

    def blend(self, displacement: torch.Tensor, weight: float) -> torch.Tensor:
        """Blend directions with the same magnitude before fitting the transport plane."""
        norm = self.h.norm(dim=-1, keepdim=True)
        length = displacement.norm(dim=-1, keepdim=True)
        memory = torch.where(norm > 1e-6, self.h * (length / norm.clamp_min(1e-6)), displacement)
        return displacement + weight * (memory - displacement)

    def select(self, indices: torch.Tensor) -> PathMemory:
        return PathMemory(*(v.index_select(0, indices) for v in (self.h, self.s, self.scale, self.pending)))

    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in (self.h, self.s, self.scale, self.pending))


@dataclass(frozen=True)
class RingConfig:
    """Dimensionless online gains. Set gain=0 for the exact no-update control."""

    mode: str = "ring"
    gain: float = 0.5
    harmonic: float = 0.75
    max_angle: float = 1.05
    steer_intent: bool = True
    steer_prediction: bool = True

    def __post_init__(self) -> None:
        allowed = {"ring", "endpoint", "reverse", "ema", "additive", "identity", *MOTOR_MODES, *PATH_MODES}
        if self.mode not in allowed:
            raise ValueError(f"Unsupported memory {self.mode!r}")
        if not (0 <= self.gain <= 1 and 0 <= self.harmonic <= 1 and 0 < self.max_angle <= math.pi):
            raise ValueError("Invalid online gain, harmonic weight or angular bound")
        if self.mode in MOTOR_MODES and not (self.steer_intent and self.steer_prediction):
            raise ValueError("Motor variants act on commands, not on a selected latent head")


@dataclass
class PlanTrace:
    """One real start and a fixed-size summary of [B,D] forecast increments."""

    initial: torch.Tensor
    endpoint: torch.Tensor
    real: torch.Tensor
    imag: torch.Tensor
    last_action: torch.Tensor

    @classmethod
    def start(cls, z: torch.Tensor, action: torch.Tensor) -> PlanTrace:
        return cls(z.detach().clone(), z.detach().clone(), torch.zeros_like(z),
                   torch.zeros_like(z), action.detach().clone())

    def write(self, forecast: torch.Tensor, action: torch.Tensor, horizon: int, mode: str) -> None:
        # SO(2) rotation without decay between additive writes. The real
        # quadrature weights the oldest and newest increments by -1 and +1.
        delta = forecast.detach() - self.endpoint
        if mode == "ema":
            self.real = self.real * 0.5 + delta
        elif mode in ("ring", "reverse"):
            phase = math.pi / (horizon - 1) if horizon > 1 else 0.0
            c, s = math.cos(phase), math.sin(phase)
            self.real, self.imag = (c * self.real - s * self.imag + delta,
                                    s * self.real + c * self.imag)
        self.endpoint = forecast.detach().clone()
        self.last_action = action.detach().clone()

    def select(self, indices: torch.Tensor) -> PlanTrace:
        return PlanTrace(*(t.index_select(0, indices) for t in vars(self).values()))

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values())


@dataclass
class PlaneUpdate:
    """Low-rank proper rotation Q from predicted direction to realized direction."""

    u: torch.Tensor
    v: torch.Tensor
    angle: torch.Tensor
    innovation: torch.Tensor

    @classmethod
    def estimate(
        cls, trace: PlanTrace, actual: torch.Tensor, cfg: RingConfig, *, eps: float = 1e-6,
        path: PathMemory | None = None,
    ) -> PlaneUpdate:
        delta = trace.endpoint - trace.initial
        error = actual - trace.endpoint
        # Reverse order changes the sign of the cosine quadrature but leaves
        # the endpoint and innovation intact. EMA forgets older increments.
        sign = -1.0 if cfg.mode == "reverse" else 1.0
        if cfg.mode in ("ring", "reverse", "ema"):
            delta = delta + (sign * cfg.harmonic) * trace.real
        elif cfg.mode in PATH_MODES:
            if path is None:
                raise ValueError("A path update requires previous imagined increments")
            delta = path.blend(delta, cfg.harmonic)
        target = delta + error
        length = delta.norm(dim=-1, keepdim=True)
        u = delta / length.clamp_min(eps)
        along = (target * u).sum(dim=-1, keepdim=True)
        orth = target - u * along
        # Re-orthogonalize before normalization, particularly for near-parallel directions.
        orth = orth - u * (u * orth).sum(dim=-1, keepdim=True)
        width = orth.norm(dim=-1, keepdim=True)
        v = orth / width.clamp_min(eps)
        # Collinear and zero directions do not identify a unique rotation plane.
        valid = ((length > eps) & (width > eps) & (error.norm(dim=-1, keepdim=True) > eps))
        angle = torch.atan2(width, along).clamp_max(cfg.max_angle) * cfg.gain
        angle = torch.where(valid, angle, torch.zeros_like(angle))
        return cls(u, v, angle, error)

    def rotate(self, x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
        """Apply Q or Q^T to [B,D] without allocating a [B,D,D] matrix."""
        a = -self.angle if inverse else self.angle
        c, s = torch.cos(a) - 1, torch.sin(a)
        x_u, x_v = (x * self.u).sum(-1, keepdim=True), (x * self.v).sum(-1, keepdim=True)
        return x + (c * x_u - s * x_v) * self.u + (s * x_u + c * x_v) * self.v


class DirectRingMixin:
    """Mixin for upstream JEPA, called under its real DirectSolver.

    The caller supplies *routing metadata* from the full vector environment.
    It must start a fresh policy per evaluation batch. Multiple consecutive
    plans are supported for a shrinking subset of the original slots.
    """

    def reset_ring(self, cfg: RingConfig) -> None:
        if isinstance(self.intent_actor, CalibratedActor):
            self.intent_actor = self.intent_actor.actor
        if cfg.mode in MOTOR_MODES:
            self.intent_actor = CalibratedActor(self.intent_actor).eval()
        self.ring_config = cfg
        self._prior_slots: list[int] = []
        self._trace: PlanTrace | None = None
        self._motor: MotorTrace | None = None
        self._path: PathMemory | None = None
        self._update: PlaneUpdate | None = None
        self.ring_log: list[dict] = []

    @torch.inference_mode()
    def get_action(
        self, info: dict, horizon: int = 1, prefix_actions: torch.Tensor | None = None
    ) -> torch.Tensor:
        if prefix_actions is not None:
            raise ValueError("A prefix would invalidate the full-horizon Direct contract")
        slots = [int(s) for s in info["_ring_slot"].reshape(-1).tolist()]
        if len(slots) != info["pixels"].shape[0] or len(set(slots)) != len(slots):
            raise ValueError("Expected one unique private memory slot per batch member")
        self._horizon = int(horizon)
        self._block = 0
        self._update = None
        if isinstance(self.intent_actor, CalibratedActor):
            self.intent_actor.clear()
        self._history = info["action"][:, -1]
        if self._trace is not None:
            index = {s: i for i, s in enumerate(self._prior_slots)}
            if any(s not in index for s in slots):
                raise ValueError("New episodes require reset_ring before planning")
            rows = torch.tensor([index[s] for s in slots], device=self._trace.initial.device)
            self._trace = self._trace.select(rows)
            if self._motor is not None:
                self._motor = self._motor.select(rows)
            if self._path is not None:
                self._path = self._path.select(rows)
        self._prior_slots = slots
        self._log = {"batch": len(slots), "online_updates": 0, "nonzero_updates": 0, "slots": slots}
        # The evaluator's raw info dictionary may include goal_action, state,
        # target proprioception or identity. These must never become features.
        visible = {k: info[k] for k in ("pixels", "goal", "action")}
        plan = super().get_action(visible, horizon=horizon)
        if self._block != horizon or self._trace is None:
            raise RuntimeError("Direct planner did not execute the expected number of blocks")
        self._log["forecast_bytes"] = sum(
            item.nbytes() for item in (self._trace, self._motor, self._path) if item is not None
        )
        self._log["forward_calls"] = self._block
        self.ring_log.append(self._log)
        self._update = None
        if isinstance(self.intent_actor, CalibratedActor):
            self.intent_actor.clear()
        self._history = None
        return plan

    def _calibrate_motor(self, error: torch.Tensor) -> None:
        """Fit one inverse rotation or a bounded bias using only a completed plan."""
        cfg = self.ring_config
        mean, discrepancy, explained = self._motor.estimate(error)
        self._log["explained_energy"] = explained.tolist()
        self._log["online_updates"] = len(mean)
        if cfg.mode in ("motor_mean", "motor_additive"):
            self.intent_actor.bias = cfg.gain * discrepancy
            sizes = self.intent_actor.bias.norm(dim=-1)
        else:
            origin = PlanTrace.start(torch.zeros_like(mean), mean)
            origin.endpoint = mean
            rotation = PlaneUpdate.estimate(origin, mean + discrepancy, cfg)
            self.intent_actor.rotation = rotation
            self._log["rotation_angle"] = rotation.angle.flatten().tolist()
            sizes = rotation.angle.flatten()
        self._log["nonzero_updates"] = int((sizes > 1e-6).sum())

    def goal_intent(
        self, current: torch.Tensor, goal: torch.Tensor, steps_remaining: int | float
    ) -> torch.Tensor:
        cfg = self.ring_config
        if self._block == 0:
            history = self._history.to(current)
            if self._trace is not None:
                discrepancy = (history - self._trace.last_action).abs().amax(dim=-1)
                self._log["max_previous_action_error"] = float(discrepancy.max())
                if not torch.isfinite(discrepancy).all() or float(discrepancy.max()) > 1e-4:
                    raise RuntimeError("Previous forecast does not match executed action history")
                update = PlaneUpdate.estimate(self._trace, current, cfg, path=self._path)
                if cfg.mode in ("path_ring", "path_swap"):
                    norm2 = self._path.h.square().sum(1) + self._path.s[:, 0].square()
                    self._log["max_path_norm2_error"] = float((norm2 - 1).abs().max())
                self._log["endpoint_mse"] = update.innovation.square().mean(-1).tolist()
                self._log["persistence_mse"] = (current - self._trace.initial).square().mean(-1).tolist()
                if cfg.mode in MOTOR_MODES and cfg.gain > 0:
                    self._calibrate_motor(update.innovation)
                elif cfg.mode != "identity" and cfg.gain > 0:
                    self._update = update
                    self._log["online_updates"] = current.shape[0]
                    self._log["rotation_angle"] = (
                        update.angle.flatten().tolist() if cfg.mode != "additive" else []
                    )
                    sizes = (update.angle if cfg.mode != "additive"
                             else cfg.gain * update.innovation.norm(dim=-1))
                    self._log["nonzero_updates"] = int((sizes.abs() > 1e-6).sum())
            self._trace = PlanTrace.start(current, history)
            if cfg.mode in MOTOR_MODES:
                self._motor = MotorTrace.start(current, history, self._horizon, cfg.mode)
            if cfg.mode in PATH_MODES:
                self._path = PathMemory.start(current, goal, self._horizon)
        intent = super().goal_intent(current, goal, steps_remaining)
        if self._update is None or not cfg.steer_intent:
            return intent
        if cfg.mode == "additive":
            return intent - cfg.gain * self._update.innovation * (steps_remaining / self._horizon)
        return self._update.rotate(intent, inverse=True)

    def rollout_one_step(
        self, embedding_history: torch.Tensor, action: torch.Tensor,
        action_history: torch.Tensor, history_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, actions = super().rollout_one_step(
            embedding_history, action, action_history, history_size
        )
        cfg = self.ring_config
        pred = embedding[:, -1]
        if self._update is not None and cfg.steer_prediction:
            if cfg.mode == "additive":
                pred = pred + cfg.gain * self._update.innovation / self._horizon
            else:
                z = embedding_history[:, -1]
                pred = z + self._update.rotate(pred - z)
            embedding = torch.cat([embedding[:, :-1], pred[:, None]], dim=1)
        if self._motor is not None:
            self._motor.write(pred - self._trace.endpoint, action)
        if self._path is not None:
            self._path.write_block(pred - self._trace.endpoint, cfg.mode, self._block, self._horizon)
        self._trace.write(pred, action, self._horizon, cfg.mode)
        self._block += 1
        return embedding, actions

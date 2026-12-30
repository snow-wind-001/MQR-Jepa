"""Post-plan rotation using a completed E1 plan and the next unmodified Direct plan.

Only one realized movement is observed. The second *imagined* path provides
another direction for a low-dimensional response estimate. It is not a second
physical sample. The corrected commands have no corresponding reforecast.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .intact_ring import PathMemory


TRANSPORT_MODES = (
    "transport_ring", "transport_swap", "transport_sum", "transport_endpoint",
    "transport_goal", "transport_command", "transport_reverse",
)


@dataclass(frozen=True)
class TransportConfig:
    """Gain and a bound on the unscaled correction in radians."""

    mode: str
    gain: float = 0.5
    max_angle: float = 1.05

    def __post_init__(self) -> None:
        if self.mode not in TRANSPORT_MODES or not 0 <= self.gain <= 1 or not 0 < self.max_angle <= math.pi:
            raise ValueError("Invalid transport configuration")


def _norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def _dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x * y).sum(dim=-1, keepdim=True)


def _basis(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two unit vectors and a per-row mask. A line cannot specify a turning plane."""
    u = x / _norm(x).clamp_min(1e-7)
    w = y - u * _dot(y, u)
    w = w - u * _dot(w, u)
    valid = (_norm(x) > 1e-6) & (_norm(w) > 1e-6 + 1e-3 * _norm(y))
    return u, w / _norm(w).clamp_min(1e-7), valid


def _bytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class PathSummary:
    """Fixed width per-slot state retained across the two solves, no list of waypoints."""

    start: torch.Tensor
    goal: torch.Tensor
    end: torch.Tensor
    motion: torch.Tensor
    command: torch.Tensor
    raw_sum: torch.Tensor

    def select(self, index: torch.Tensor) -> PathSummary:
        return PathSummary(*(t.index_select(0, index) for t in vars(self).values()))

    def nbytes(self) -> int:
        return _bytes(*vars(self).values())


class MotionWriter:
    """Bind imagined motion and raw command in one shared orthogonal rotation.

    A write is in the plane spanned by the paired vector and a shared axis.
    Bound its angle by pi/(2H), so the entire plan cannot wrap the pole.
    All controls cache write 2 until write 3. The endpoint and both source
    sums are independent of write order.
    """

    def __init__(self, z: torch.Tensor, goal: torch.Tensor, axes: int, mode: str, horizon: int = 5):
        if mode not in TRANSPORT_MODES or horizon < 3 or z.ndim != 2 or z.shape != goal.shape:
            raise ValueError("Invalid motion writer")
        self.z = z.detach().clone()
        self.last = self.z.clone()
        self.goal = goal.detach().clone()
        self.horizon = horizon
        self.count = 0
        self.width = z.size(1)
        self.raw_sum = z.new_zeros(len(z), axes)
        self.length = _norm(goal - z).clamp_min(1e-6) / math.sqrt(horizon)
        self.mode = {"transport_swap": "path_swap", "transport_sum": "path_sum"}.get(mode, "path_ring")
        initial = z.new_zeros(len(z), self.width + axes)
        self.path = PathMemory(initial, torch.ones_like(self.length), torch.ones_like(self.length),
                               torch.zeros_like(initial))

    def write(self, forecast: torch.Tensor, primitive: torch.Tensor) -> None:
        """Consume the original prediction [B,D] and raw primitive commands [B,5,A]."""
        if (self.count >= self.horizon or forecast.shape != self.z.shape or primitive.ndim != 3
                or primitive.shape != (len(forecast), 5, self.raw_sum.size(-1))):
            raise ValueError("Mismatched motion or primitive command")
        delta = (forecast - self.last) / self.length
        command = primitive.mean(1)
        self.raw_sum += command
        # Unit-balanced vector. Vanishing writes have exactly zero angle.
        pair = torch.cat((delta, command / math.sqrt(command.size(1))), dim=-1)
        radius = _norm(pair)
        angle = math.pi / (2 * self.horizon) * radius.clamp(max=1)
        tangent = pair * (torch.tan(angle) / radius.clamp_min(1e-10))
        self.path.write_block(tangent, self.mode, self.count, self.horizon)
        self.last = forecast.detach().clone()
        self.count += 1

    def seal(self) -> PathSummary:
        if self.count != self.horizon:
            raise ValueError("Expected a complete Direct plan")
        motion = self.path.h[:, :self.width]
        command = self.path.h[:, self.width:]
        return PathSummary(self.z, self.goal, self.last, motion, command, self.raw_sum)

    def nbytes(self) -> int:
        return self.path.nbytes() + _bytes(self.z, self.goal, self.last, self.length, self.raw_sum)


@dataclass
class PrimitiveRotation:
    """A rotation of each physical primitive in the same estimated actuator plane."""

    u: torch.Tensor
    v: torch.Tensor
    angle: torch.Tensor
    accepted: torch.Tensor
    unscaled: torch.Tensor

    @classmethod
    def fit(cls, prior: PathSummary, current: PathSummary, cfg: TransportConfig) -> PrimitiveRotation:
        """Fit a signed correction using the first plan's observed endpoint residual."""
        mode = cfg.mode
        first, second = prior.motion, current.motion
        a, b = prior.command, current.command
        error = prior.end - current.start
        length = _norm(prior.end - prior.start)
        if mode in ("transport_endpoint", "transport_goal", "transport_command"):
            a, b = prior.raw_sum, current.raw_sum
            first, second = prior.end - prior.start, current.end - current.start
        if mode == "transport_goal":
            # No explicit predictor output beyond the calls made by Direct itself.
            first, second = prior.goal - prior.start, prior.goal - current.start
            error, length = second, _norm(first)
        u, v, valid = _basis(a, b)
        if mode == "transport_command":
            # Pure command baseline estimates the missing motion from the second plan.
            lateral = _dot(b, v)
            forward = torch.maximum(_norm(a) * .5, _dot(a - b, u))
        else:
            x, y, good = _basis(first, second)
            valid = valid & good & (length > 1e-6)
            lateral = _dot(error, y)
            forward = torch.maximum(length * .5, _dot(current.start - prior.start, x))
        unscaled = torch.where(valid, torch.atan2(lateral, forward), 0.)
        angle = unscaled.clamp(-cfg.max_angle, cfg.max_angle) * cfg.gain
        if mode == "transport_reverse":
            angle = -angle
        return cls(u, v, torch.where(angle.abs() > 1e-6, angle, 0.), valid, unscaled)

    def apply(self, raw: torch.Tensor) -> torch.Tensor:
        """Rotate the last dimension of [B,N,A], preserving every primitive norm."""
        if raw.ndim != 3 or self.u.shape != (len(raw), raw.shape[-1]):
            raise ValueError("Invalid raw action shape")
        u, v, theta = self.u[:, None], self.v[:, None], self.angle[:, None]
        c, s = theta.cos() - 1, theta.sin()
        x, y = _dot(raw, u), _dot(raw, v)
        return raw + (c*x - s*y)*u + (s*x + c*y)*v


class PlanTransport:
    """One instance per Direct solver. Initial plans always pass through bitwise."""

    def __init__(self, config: TransportConfig, mean, scale):
        self.config = config
        self.mean = torch.as_tensor(mean).detach().clone()
        self.scale = torch.as_tensor(scale).detach().clone()
        if (self.mean.ndim != 1 or self.mean.shape != self.scale.shape or len(self.scale) not in (2, 5)
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all()
                or not (self.scale > 0).all()):
            raise ValueError("Expected finite two-axis or XYZ/yaw/grip primitive statistics")
        # E1 Cube uses translation, yaw and gripper in different coordinates.
        self.axes = 3 if len(self.scale) == 5 else 2
        self.prior: PathSummary | None = None
        self.slots: list[int] = []
        self.writer: MotionWriter | None = None
        self.closed = False

    def begin(self, current: torch.Tensor, goal: torch.Tensor, horizon: int) -> None:
        if self.closed or self.writer is not None or horizon != 5:
            raise ValueError("Expected at most two complete five-block solves")
        self.mean, self.scale = self.mean.to(current), self.scale.to(current)
        self.writer = MotionWriter(current, goal, self.axes, self.config.mode, horizon)

    def raw(self, commands: torch.Tensor) -> torch.Tensor:
        return commands.reshape(len(commands), -1, len(self.scale)) * self.scale + self.mean

    def write(self, prediction: torch.Tensor, commands: torch.Tensor) -> None:
        if self.writer is None:
            raise ValueError("Begin a solve before writing")
        self.writer.write(prediction, self.raw(commands)[..., :self.axes])

    def finish(self, plan: torch.Tensor, slots: list[int], log: dict) -> torch.Tensor:
        if (self.writer is None or len(slots) != len(set(slots))
                or plan.shape != (len(slots), 5, len(self.scale)*5)):
            raise ValueError("Invalid planner output or routing")
        writer, self.writer = self.writer, None
        current = writer.seal()
        log["motion_writer_bytes"] = writer.nbytes()
        log["transport_axes"] = self.axes
        if self.config.mode != "transport_sum":
            norm2 = writer.path.h.square().sum(1) + writer.path.s[:, 0].square()
            log["max_path_norm2_error"] = float((norm2 - 1.).abs().max())
        if self.prior is None:
            self.slots = list(slots)
            self.prior = current
            log["transport_state_bytes"] = current.nbytes()
            log["forecast_bytes"] += current.nbytes()
            return plan
        index = {slot: i for i, slot in enumerate(self.slots)}
        if not set(slots) <= set(index):
            raise ValueError("New episode requires a fresh solver")
        old = self.prior.select(torch.tensor([index[s] for s in slots], device=plan.device))
        self.closed, self.prior = True, None
        rotation = PrimitiveRotation.fit(old, current, self.config)
        log["transport_state_bytes"] = old.nbytes()
        log["forecast_bytes"] += old.nbytes()
        angle = rotation.angle[:, 0]
        log["rotation_angle"] = angle.tolist()
        log["accepted"] = rotation.accepted[:, 0].tolist()
        if self.axes == 2:
            physical_sign = rotation.u[:, 0] * rotation.v[:, 1] - rotation.u[:, 1] * rotation.v[:, 0]
            log["signed_primitive_rotation"] = (angle * physical_sign).tolist()
            log["unscaled_turn"] = (rotation.unscaled[:, 0] * physical_sign).tolist()
        log["online_updates"] = len(slots) if self.config.gain else 0
        log["nonzero_updates"] = int((angle.abs() > 1e-6).sum())
        full = self.raw(plan)
        cmd = full[..., :self.axes]
        corrected = rotation.apply(cmd)
        log["max_raw_norm_error"] = float((_norm(cmd) - _norm(corrected)).abs().max())
        # Only modify the chosen axes. An inverse scaler round trip is not
        # bitwise neutral, so explicitly preserve the original rows if idle.
        out = plan.clone().view(len(plan), -1, len(self.scale))
        active = (angle != 0)[:, None, None]
        out[..., :self.axes] = torch.where(
            active, (corrected - self.mean[:self.axes]) / self.scale[:self.axes], out[..., :self.axes])
        return out.view_as(plan)

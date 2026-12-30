"""Learn a thin action-to-latent frame inside a frozen INTACT Direct plan.

Each key is a predicted latent displacement. Its value is the corresponding
mean motor command in physical coordinates. A plane rotation transports the
current unit response toward the key, preserving *all* frame inner products.
One real observation at t=25 permits a rank-one secant update. Imagined
transitions are never counted as extra observations. No solver call is added.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


FRAME_MODES = (
    "frame_ring", "frame_swap", "frame_first_swap", "frame_second_swap",
    "frame_sum", "frame_ema", "frame_last", "frame_reset", "frame_stateless",
    "frame_no_feedback", "frame_reverse", "frame_no_terminal",
)


@dataclass(frozen=True)
class FrameConfig:
    """Rotation step, bounded secant extrapolation and relative action limit."""

    mode: str
    gain: float = .5
    step: float = .5
    secant_limit: float = 1.
    max_relative: float = .35

    def __post_init__(self) -> None:
        if (self.mode not in FRAME_MODES or not 0 <= self.gain <= 1
                or not 0 < self.step <= 1 or not 0 < self.secant_limit <= 1
                or not 0 < self.max_relative <= 1):
            raise ValueError("Invalid frame mode or feedback bounds")


def norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / norm(x).clamp_min(1e-7)


def nbytes(*values: torch.Tensor) -> int:
    return sum(v.numel() * v.element_size() for v in values)


def advance(frame: torch.Tensor, key: torch.Tensor, command: torch.Tensor, cfg: FrameConfig) -> torch.Tensor:
    """Apply a rank-two SO(d+a) rotation to a [batch, d+a, a] frame.

    The bottom a coordinates are virtual axes used to initialize an isometry.
    Only an actual key in the first d coordinates is written. Zero keys and
    zero commands leave the frame unchanged. An antipode has no unique plane.
    """
    if (frame.ndim != 3 or key.shape != (len(frame), frame.shape[1]-frame.shape[2])
            or command.shape != (len(frame), frame.shape[2])):
        raise ValueError("Incompatible latent displacement or command")
    y = torch.cat((unit(key), torch.zeros_like(command)), dim=-1)
    x = unit(command)
    valid = (norm(key) > 1e-6) & (norm(command) > 1e-6)
    if cfg.mode in ("frame_sum", "frame_ema", "frame_last"):
        # Same one-step cross moment for all controls. The readout removes
        # the Frobenius scale and never uses the virtual coordinates directly.
        retention = {"frame_sum": 1., "frame_ema": 1. - cfg.step, "frame_last": 0.}[cfg.mode]
        proposal = retention * frame + y.unsqueeze(2)*x.unsqueeze(1)
    else:
        u = unit(torch.bmm(frame, x.unsqueeze(2)).squeeze(2))
        projection = (y*u).sum(1, keepdim=True)
        tangent = y - projection*u
        tangent = tangent - (tangent*u).sum(1, keepdim=True)*u
        width = norm(tangent)
        v = tangent / width.clamp_min(1e-7)
        valid = valid & (width > 1e-6)
        theta = cfg.step * torch.atan2(width, projection)
        c, s = theta.cos()-1, theta.sin()
        p = (frame*u.unsqueeze(2)).sum(1)
        q = (frame*v.unsqueeze(2)).sum(1)
        proposal = (frame + u.unsqueeze(2)*(c*p-s*q).unsqueeze(1)
                    + v.unsqueeze(2)*(s*p+c*q).unsqueeze(1))
    return torch.where(valid.unsqueeze(2), proposal, frame)


@dataclass
class FrameState:
    """A sealed plan stores three latent points, a scalar and a thin frame."""

    start: torch.Tensor
    goal: torch.Tensor
    end: torch.Tensor
    length: torch.Tensor
    frame: torch.Tensor

    def select(self, rows: torch.Tensor) -> FrameState:
        return FrameState(*(x.index_select(0, rows) for x in vars(self).values()))

    def nbytes(self) -> int:
        return nbytes(*vars(self).values())


class FrameWriter:
    """Online five-block writer. Only the order control changes the write order."""

    def __init__(self, z: torch.Tensor, goal: torch.Tensor, axes: int, cfg: FrameConfig,
                 prior: FrameState | None = None):
        if z.ndim != 2 or goal.shape != z.shape or axes not in (2, 3):
            raise ValueError("Expected [B,D] current and goal plus two or three motor axes")
        self.cfg = cfg
        self.swap = cfg.mode in ("frame_swap", "frame_first_swap" if prior is None else "frame_second_swap")
        self.count = 0
        self.axes = axes
        frame = z.new_zeros(len(z), z.size(1)+axes, axes)
        frame[:, -axes:] = torch.eye(axes, device=z.device, dtype=z.dtype)
        if prior is not None and cfg.mode not in ("frame_reset", "frame_stateless"):
            if prior.frame.shape != frame.shape:
                raise ValueError("Wrong frames for surviving environments")
            frame = prior.frame.clone()
        self.state = FrameState(z.clone(), goal.clone(), z.clone(), z.new_zeros(len(z), 1), frame)
        self.pending_key = torch.zeros_like(z)
        self.pending_command = z.new_zeros(len(z), axes)

    def write(self, forecast: torch.Tensor, primitive: torch.Tensor) -> None:
        """Record one already computed [B,D] forecast and [B,5,axes] physical block."""
        state = self.state
        if (self.count >= 5 or forecast.shape != state.start.shape
                or primitive.shape != (len(forecast), 5, self.axes)):
            raise ValueError("Invalid forecast shape or block count")
        delta = forecast - state.end
        action = primitive.mean(1)
        state.length = state.length + norm(delta)
        state.end = forecast.detach().clone()
        if self.count == 1:
            self.pending_key.copy_(delta)
            self.pending_command.copy_(action)
        elif self.count == 2:
            pair = ((self.pending_key, self.pending_command), (delta, action))
            for k, v in (pair[::-1] if self.swap else pair):
                state.frame = advance(state.frame, k, v, self.cfg)
            self.pending_key.zero_()
            self.pending_command.zero_()
        else:
            state.frame = advance(state.frame, delta, action, self.cfg)
        self.count += 1

    def seal(self) -> FrameState:
        if self.count != 5:
            raise ValueError("A frame requires exactly one complete Direct plan")
        return self.state

    def nbytes(self) -> int:
        return self.state.nbytes() + nbytes(self.pending_key, self.pending_command)


def feedback(prior: FrameState, current: FrameState, cfg: FrameConfig) -> tuple:
    """Return the motor correction per unit primitive norm and diagnostics.

    The minimal Frobenius linear change mapping d1 to the measured surprise e
    is e*d1^T/||d1||^2. Apply it only along the observed direction, at most once.
    Backproject the corrected terminal gap through the learned frame. Normalizing
    by predicted path length plus gap bounds step magnitude even for short paths.
    """
    first = prior.end - prior.start
    second = current.end - current.start
    surprise = current.start - prior.end
    along = (second*first).sum(-1, keepdim=True) / first.square().sum(-1, keepdim=True).clamp_min(1e-10)
    along = along.clamp(-cfg.secant_limit, cfg.secant_limit)
    along = torch.where(norm(first) > 1e-5, along, 0.)
    if cfg.mode in ("frame_no_feedback", "frame_stateless"):
        along = torch.zeros_like(along)
    terminal = current.goal - current.end
    if cfg.mode == "frame_no_terminal":
        terminal = torch.zeros_like(terminal)
    gap = terminal - along*surprise
    visible = current.frame[:, :first.size(1)]
    mass = torch.linalg.vector_norm(visible, dim=(1, 2)).unsqueeze(1)
    read = torch.bmm(gap.unsqueeze(1), visible).squeeze(1)
    delta = cfg.gain * read / ((current.length + norm(gap)).clamp_min(1e-6) * mass.clamp_min(1e-6))
    delta = delta * (cfg.max_relative / norm(delta).clamp_min(cfg.max_relative))
    valid = (mass > 1e-6) & (current.length > 1e-6) & (norm(delta) > 1e-6)
    delta = torch.where(valid, -delta if cfg.mode == "frame_reverse" else delta, 0.)
    return delta, along, mass, norm(gap)


class FrameFeedback:
    """Per-batch adapter. All memory is indexed privately by the original live slot."""

    def __init__(self, config: FrameConfig, mean, scale):
        self.config = config
        self.mean = torch.as_tensor(mean).detach().clone()
        self.scale = torch.as_tensor(scale).detach().clone()
        if (self.mean.ndim != 1 or self.mean.shape != self.scale.shape
                or self.mean.numel() not in (2, 5) or not torch.isfinite(self.mean).all()
                or not torch.isfinite(self.scale).all() or not (self.scale > 0).all()):
            raise ValueError("Invalid physical action statistics")
        self.axes = 2 if len(self.mean) == 2 else 3
        self.prior: FrameState | None = None
        self.writer: FrameWriter | None = None
        self.slots: list[int] = []
        self.closed = False

    def begin(self, current: torch.Tensor, goal: torch.Tensor, horizon: int, slots: list[int]) -> None:
        if (self.closed or self.writer is not None or horizon != 5 or len(current) != len(slots)
                or not len(slots) or len(slots) != len(set(slots))):
            raise ValueError("Expected at most two complete plans and unique live slots")
        self.mean, self.scale = self.mean.to(current), self.scale.to(current)
        if self.prior is not None:
            index = {s: i for i, s in enumerate(self.slots)}
            if not set(slots) <= set(index):
                raise ValueError("Unseen episode in the second solve")
            self.prior = self.prior.select(torch.tensor([index[s] for s in slots], device=current.device))
        self.slots = list(slots)
        self.writer = FrameWriter(current, goal, self.axes, self.config, self.prior)

    def raw(self, blocks: torch.Tensor) -> torch.Tensor:
        return blocks.reshape(len(blocks), -1, len(self.mean))*self.scale+self.mean

    def write(self, prediction: torch.Tensor, commands: torch.Tensor) -> None:
        if self.writer is None:
            raise ValueError("A write requires an active plan")
        self.writer.write(prediction, self.raw(commands)[..., :self.axes])

    def finish(self, plan: torch.Tensor, slots: list[int], log: dict) -> torch.Tensor:
        if (self.writer is None or slots != self.slots or plan.shape != (len(slots), 5, 5*len(self.mean))):
            raise ValueError("Invalid planner output or live slot order")
        state = self.writer.seal()
        log["frame_axes"] = self.axes
        log["frame_writer_bytes"] = self.writer.nbytes()
        log["frame_state_bytes"] = state.nbytes()
        log["forecast_bytes"] += state.nbytes()
        if self.config.mode not in ("frame_sum", "frame_ema", "frame_last"):
            gram = state.frame.transpose(-1, -2) @ state.frame
            eye = torch.eye(self.axes, device=gram.device, dtype=gram.dtype)
            log["max_gram_error"] = float((gram - eye).abs().max())
        self.writer = None
        if self.prior is None:
            self.prior = state
            return plan
        delta, along, mass, gap = feedback(self.prior, state, self.config)
        log["frame_correction"] = delta.tolist()
        log["secant_coefficient"] = along[:, 0].tolist()
        log["frame_visible_norm"] = mass[:, 0].tolist()
        log["corrected_gap"] = gap[:, 0].tolist()
        # An emitted command change and a real-innovation update are
        # different events. The terminal-only arm may still alter commands.
        real = self.config.mode not in ("frame_no_feedback", "frame_stateless")
        changed = norm(delta) > 0
        log["online_updates"] = len(plan) if real and self.config.gain else 0
        log["nonzero_updates"] = int((changed & (along != 0)).sum())
        log["corrected_plans"] = int(changed.sum())
        # A zero command remains zero and inactive slots retain their exact bits.
        # For Cube, yaw and gripper are left in their original standardized form.
        physical = self.raw(plan)[..., :self.axes]
        addition = norm(physical)*delta[:, None]
        out = plan.clone().reshape(len(plan), -1, len(self.mean))
        out[..., :self.axes] += addition / self.scale[:self.axes]
        self.prior = None
        self.closed = True
        return out.reshape_as(plan)

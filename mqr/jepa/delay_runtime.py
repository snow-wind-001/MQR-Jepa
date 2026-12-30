"""Streaming inference for the local state controller with unknown execution delays.

This module is a deployment path for frozen NeuralPush weights. It has no
access to environment state, latency labels or task success. The only online
fit is a six-hypothesis score from measured pusher velocity. A separate
controller is required per batch of independent episodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .delay_observer import MAX_DELAY, evidence, linear_next
from .delay_start import Reference
from .neural_push import NeuralPush, limit, mirror, motor


@dataclass
class _Issued:
    """Only observations and hypotheses available when issuing the last command."""
    body: torch.Tensor
    commands: torch.Tensor
    speeds: torch.Tensor
    delay: torch.Tensor
    encoding: torch.Tensor | None


class DelayAwarePolicy:
    """Compensate 0..5 primitive steps using a local queue and a frozen neural actor.

    Inputs are float32 public body states [B,23] in world coordinates. Supply
    one fixed decision (+1 or -1) per row at the start. Each call to step()
    observes the response to the previous step and issues the next [B,2]
    command. reset() discards all observations. issue()/observe() are also
    available for environments with separate send and receive calls.
    """

    def __init__(self, model: NeuralPush, reference: Reference, side: torch.Tensor,
                 *, rollout: str = "body"):
        if rollout not in ("body", "jepa"):
            raise ValueError("Choose body or jepa for arrival prediction")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("A frozen evaluation model is required")
        if model.mean.dtype != torch.float32:
            raise ValueError("This controller is validated with float32 models")
        self.model = model
        self.velocity = reference.velocity
        self.transition = reference.body if rollout == "body" else None
        for weights, shape in ((self.velocity, (5, 2)), (self.transition, (26, 23))):
            if weights is not None and (weights.shape != shape or weights.device != model.mean.device
                                        or weights.dtype != model.mean.dtype or not torch.isfinite(weights).all()):
                raise ValueError("Unexpected source transition")
        self.reset(side)

    def reset(self, side: torch.Tensor | None = None) -> None:
        """Reset all rows together, optionally changing batch size and decisions."""
        if side is None:
            side = self._side
        if (side.ndim != 1 or not len(side) or side.device != self.model.mean.device
                or side.dtype != self.model.mean.dtype or not ((side == 1.) | (side == -1.)).all()):
            raise ValueError("Expected one signed float32 decision per batch member")
        self._side = side.detach().clone()
        self._score = side.new_zeros(len(side), MAX_DELAY+1)
        self._delay = torch.zeros_like(side, dtype=torch.long)
        self._commands = side.new_zeros(len(side), MAX_DELAY, 2)
        self._previous: torch.Tensor | None = None
        self._issued: _Issued | None = None

    @property
    def delay(self) -> torch.Tensor:
        """A copy of the delay estimates [B] before the next issue."""
        return self._delay.clone()

    def state_bytes(self) -> int:
        """Live tensor storage only, excluding the immutable weights and PyTorch allocator."""
        values = [self._side, self._score, self._delay, self._commands, self._previous]
        if self._issued is not None:
            values.extend(vars(self._issued).values())
        unique = {}
        for t in values:
            if t is not None:
                block = t.untyped_storage()
                unique[block.data_ptr()] = block.nbytes()
        return sum(unique.values())

    def _body(self, state: torch.Tensor) -> torch.Tensor:
        if (state.shape != (len(self._side), 23) or state.device != self._side.device
                or state.dtype != self._side.dtype or not torch.isfinite(state).all()):
            raise ValueError("Expected finite public states [B,23] matching the frozen actor")
        return mirror(state, self._side)

    def _forecast(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        delay = self._delay
        n = int(delay.max())
        if n == 0:
            now = self.model.encode(state)
            return now, now
        body = self.transition is not None
        z = None if body else self.model.encode(state)
        x = state if body else z
        # Only read commands that are already in the queue. With a shared
        # horizon, direct slices avoid gather, masking and a full queue copy.
        uniform = bool((delay == n).all())
        if not uniform:
            indices = (delay[:, None]-1-torch.arange(n, device=delay.device)).clamp_min(0)
            actions = self._commands.gather(1, indices[..., None].expand(-1, -1, 2))
        for j in range(n):
            u = self._commands[:, n-1-j] if uniform else actions[:, j]
            xp = (linear_next(self.transition, x, u) if body else x+self.model.increment(x, u))
            x = xp if uniform else torch.where(delay[:, None] > j, xp, x)
        return (self.model.encode(x) if body else x), z

    def _send(self, b: torch.Tensor) -> torch.Tensor:
        forecast, current = self._forecast(b)
        proposal = limit(self.model.propose(forecast))
        delta = self.model.increment(forecast, proposal)
        error = torch.zeros_like(forecast) if self._previous is None else torch.where(
            self._delay[:, None] == 0, forecast-self._previous, 0.)
        u = limit(proposal+self.model.correct(torch.cat([forecast, delta, error], 1)))
        choices = torch.cat((u[:, None], self._commands), 1)
        speed = linear_next(self.velocity, b[:, None, 2:4].expand(-1, MAX_DELAY+1, -1), choices)
        self._issued = _Issued(b, choices, speed, self._delay, current)
        self._commands = choices[:, :MAX_DELAY]
        self._previous = None
        return motor(u, self._side)

    def _receive(self, b: torch.Tensor) -> None:
        last = self._issued
        if last is None:
            raise RuntimeError("No issued action to receive")
        self._score += evidence(last.speeds, b[:, 2:4])
        self._delay = self._score.argmin(1)
        # The actor ignores the error channel for every positive delay. The
        # old model's estimate of the new state is needed only for lag zero.
        if (self._delay == 0).any():
            z = last.encoding if last.encoding is not None else self.model.encode(last.body)
            switched = (self._delay == 0) & (last.delay != 0)
            previous = z + self.model.increment(z, last.commands[:, 0])
            if switched.any():
                # Reproduce the original batch shape, including GEMM rounding.
                bank = z[:, None].expand(-1, MAX_DELAY+1, -1)
                extra = self.model.increment(bank.reshape(-1, z.shape[1]), last.commands.reshape(-1, 2))
                previous[switched] = (bank + extra.reshape_as(bank))[switched, 0]
            self._previous = previous
        self._issued = None

    @torch.inference_mode()
    def step(self, state: torch.Tensor) -> torch.Tensor:
        """Feed one new observation and return one command for each row."""
        body = self._body(state)
        if self._issued is not None:
            self._receive(body)
        return self._send(body)

    @torch.inference_mode()
    def issue(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Explicit send. A second send without observe() is an error."""
        if self._issued is not None:
            raise RuntimeError("Observe the response before the next issue")
        return self._send(self._body(state)), self.delay

    @torch.inference_mode()
    def observe(self, state: torch.Tensor) -> None:
        """Consume exactly one response. Does not return diagnostic forecast losses."""
        self._receive(self._body(state))

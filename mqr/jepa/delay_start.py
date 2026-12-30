"""Separate transport, startup, and transition models in the delay experiment.

Two information sets are supported. A reference may know the transport lag.
The online estimate receives only command history and the public 23-D body.
All trials start with an empty local command history.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .delay_observer import MAX_DELAY, CommandHistory, SourceTransition, evidence, linear_next, ridge
from .neural_push import NeuralPush, mirror, motor

FORECASTS = ("jepa", "sham", "ridge", "reverse", "mean", "last", "zero", "fifo", "drift", "body")
ARMS = ("direct", "full_jepa", *(key+"_"+f for key in ("warm", "blind") for f in FORECASTS))


@dataclass(frozen=True)
class Reference:
    """Source-trained transitions, with no access to the deployment regime."""
    latent: torch.Tensor
    velocity: torch.Tensor
    body: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, model: NeuralPush, data: dict) -> "Reference":
        low = SourceTransition.fit(model, data)
        return cls(low.latent, low.velocity, ridge(data["current"], data["actions"], data["future"]))


def horizon(method: str, submitted: int, score: torch.Tensor, known: int | None) -> torch.Tensor:
    """Use only previous evidence, or the separately marked known-lag schedules."""
    if submitted < 0 or score.ndim != 2 or score.shape[-1] != MAX_DELAY+1:
        raise ValueError("Expected a delay score table and nonnegative command count")
    if method in ("warm", "full"):
        if type(known) is not int or not 0 <= known <= MAX_DELAY:
            raise ValueError("A known transport lag is required for reference controls")
        n = min(submitted, known) if method == "warm" else known
        return score.new_full((len(score),), n, dtype=torch.long)
    if known is not None or method not in ("direct", "blind"):
        raise ValueError("No true lag may enter a blind or direct arm")
    if method == "blind":
        return score.argmin(dim=1)
    return score.new_zeros(len(score), dtype=torch.long)


class Executor:
    """Use one source action policy and interchangeable queue forecasts."""

    def __init__(self, model: NeuralPush, ref: Reference, side: torch.Tensor,
                 arm: str, *, known: int | None = None):
        if (arm not in ARMS or side.ndim != 1 or not len(side) or not side.is_floating_point()
                or not ((side == 1.) | (side == -1.)).all() or model.training
                or any(p.requires_grad for p in model.parameters())):
            raise ValueError("Expected frozen model, committed signs and registered comparison")
        self.method, _, self.forecast = arm.partition("_")
        order = self.forecast if self.forecast in ("fifo", "reverse", "mean", "last", "zero") else "causal"
        self.history = CommandHistory(side, order)
        self.model, self.ref, self.side = model, ref, side.clone()
        self.known = known
        self.score = side.new_zeros((len(side), MAX_DELAY+1))
        self.steps = 0
        self.last_z = self.previous = self.pending = None
        self.calls = self.rows = self.encodes = self.linear_rows = 0
        self.estimate()

    def estimate(self) -> torch.Tensor:
        return horizon(self.method, self.steps, self.score, self.known)

    def _arrive(self, z: torch.Tensor, body: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        """Forecast only commands assumed to be in transit, oldest first."""
        n = int(lag.max())
        if not n:
            return z
        if self.forecast == "drift":
            return z if self.last_z is None else z + lag[:, None]*(z-self.last_z)
        moves = self.history.pending(lag)
        x = body if self.forecast == "body" else z
        for j in range(n):
            if self.forecast in ("body", "ridge"):
                w = self.ref.body if self.forecast == "body" else self.ref.latent
                y = linear_next(w, x, moves[:, j])
                self.linear_rows += len(z)
            else:
                y = x + self.model.increment(x, moves[:, j])
                self.calls += 1
                self.rows += len(z)
            x = torch.where(lag[:, None] > j, y, x)
        if self.forecast == "sham":
            return z
        if self.forecast == "body":
            self.encodes += 1
            return self.model.encode(x)
        return x

    @torch.no_grad()
    def issue(self, body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pending is not None or not torch.isfinite(body).all():
            raise ValueError("Require a completed prior step and a finite observation")
        b = mirror(body, self.side)
        z = self.model.encode(b)
        self.encodes += 1
        lag = self.estimate()
        future = self._arrive(z, b, lag)
        previous = None if self.previous is None else torch.where(lag[:, None] > 0, future, self.previous)
        out = self.model.policy(future, previous, "jepa")
        self.calls += 2
        self.rows += 2*len(z)
        u = out.action
        guesses = None
        if self.method == "direct":
            latent = out.forecast[:, None]
        else:
            candidates = torch.cat([u[:, None], self.history.data], 1)
            expanded = z[:, None].expand(-1, MAX_DELAY+1, -1)
            delta = self.model.increment(expanded.reshape(-1, z.size(1)), candidates.reshape(-1, 2))
            latent = expanded + delta.reshape_as(expanded)
            latent[:, 0] = torch.where(lag[:, None] == 0, out.forecast, latent[:, 0])
            self.calls += 1
            self.rows += len(z)*(MAX_DELAY+1)
            if self.method == "blind":
                velocity = b[:, None, 2:4].expand(-1, MAX_DELAY+1, -1)
                guesses = linear_next(self.ref.velocity, velocity, candidates)
                self.linear_rows += len(z)*(MAX_DELAY+1)
        self.last_z = z
        self.history.push(u)
        self.pending = (lag, latent, guesses)
        return motor(u, self.side), lag.clone()

    @torch.no_grad()
    def observe(self, body: torch.Tensor) -> torch.Tensor:
        if self.pending is None or not torch.isfinite(body).all():
            raise ValueError("A real response must follow exactly one committed command")
        lag, predicted, velocities = self.pending
        b = mirror(body, self.side)
        z = self.model.encode(b)
        self.encodes += 1
        rows = torch.arange(len(z), device=z.device)
        error = (z-predicted[rows, lag]).square().mean(1)
        if velocities is not None:
            self.score += evidence(velocities, b[:, 2:4])
        self.previous = predicted[rows, self.estimate()]
        self.pending = None
        self.steps += 1
        return error

"""Causal delay identification and rollout compensation for a neural executor.

Estimate integer delay from observed transitions. The public policy interface
has no simulator, reward or actual queue argument. An explicit reference arm
accepts a known delay for comparison. All inputs are row-local.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .neural_push import NeuralPush, mirror, motor

MAX_DELAY = 5


@dataclass(frozen=True)
class DelayControl:
    """Delay evidence, future-state extrapolator and queued command ordering."""
    evidence: str = "jepa"
    extrapolate: str = "jepa"
    order: str = "causal"

    def __post_init__(self) -> None:
        if self.evidence not in ("fixed", "known", "jepa", "velocity", "ridge_velocity", "ridge_latent"):
            raise ValueError("Unexpected estimator")
        if self.extrapolate not in ("none", "jepa", "sham", "ridge_latent"):
            raise ValueError("Unexpected extrapolator")
        if self.order not in ("causal", "fifo", "reverse", "mean", "last", "zero"):
            raise ValueError("Unknown memory control")


CONTROLS = {
    "direct": DelayControl("fixed", "none"),
    "ring": DelayControl(),
    "fifo": DelayControl(order="fifo"),
    "reverse": DelayControl(order="reverse"),
    "mean": DelayControl(order="mean"),
    "last": DelayControl(order="last"),
    "zero": DelayControl(order="zero"),
    "identify_only": DelayControl(extrapolate="none"),
    "sham": DelayControl(extrapolate="sham"),
    "velocity": DelayControl("velocity"),
    "ridge_velocity": DelayControl("ridge_velocity"),
    "ridge_latent": DelayControl("ridge_latent"),
    "ridge_rollout": DelayControl("jepa", "ridge_latent"),
    "ridge_both": DelayControl("ridge_latent", "ridge_latent"),
    "known": DelayControl("known"),
    "known_sham": DelayControl("known", "sham"),
    "known_ridge": DelayControl("known", "ridge_latent"),
}


def ridge(x: torch.Tensor, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Source delta regression on [state,action]. Return [D+3,D] affine weights."""
    design = torch.cat((x, u), 1).double()
    target = (y-x).double()
    a, b = design.mean(0), target.mean(0)
    h = design-a
    gram = h.T @ h
    penalty = .001 * gram.trace().clamp_min(1.e-6) / len(gram)
    w = torch.linalg.solve(gram+penalty*torch.eye(len(gram), device=x.device, dtype=gram.dtype),
                           h.T @ (target-b))
    return torch.cat((w, (b-a@w).unsqueeze(0)), 0).to(x)


@dataclass(frozen=True)
class SourceTransition:
    latent: torch.Tensor
    velocity: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, model: NeuralPush, data: dict) -> "SourceTransition":
        x, u, y = data["current"], data["actions"], data["future"]
        return cls(ridge(model.encode(x), u, model.encode(y)), ridge(x[:, 2:4], u, y[:, 2:4]))


def linear_next(matrix: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return x + torch.cat([x, u], -1) @ matrix[:-1] + matrix[-1]


class CommandHistory:
    """Orthogonal block shift followed by overwrite. FIFO is an exact control.

    Each slot stores the last MAX_DELAY commands in its own local coordinates.
    The rotation preserves the joint norm until the oldest pair is overwritten.
    """
    def __init__(self, side: torch.Tensor, order: str):
        if order not in ("causal", "fifo", "reverse", "mean", "last", "zero"):
            raise ValueError("Unknown memory order")
        self.data = side.new_zeros((len(side), MAX_DELAY, 2))
        self.order = order

    def push(self, issued: torch.Tensor) -> None:
        if issued.shape != self.data[:, 0].shape:
            raise ValueError("One new action per slot is required")
        if self.order == "fifo":
            self.data = torch.cat((issued[:, None], self.data[:, :-1]), 1)
        else:
            self.data = torch.roll(self.data, 1, 1)
            self.data[:, 0] = issued

    def pending(self, delay: torch.Tensor) -> torch.Tensor:
        """Return [B,5,2], oldest pending command first, zero-padded on the right."""
        if (delay.dtype != torch.long or delay.shape != self.data.shape[:1]
                or torch.any((delay < 0) | (delay > MAX_DELAY))):
            raise ValueError("Delay out of range")
        time = torch.arange(MAX_DELAY, device=delay.device)[None]
        index = delay[:, None] - 1 - time
        ix = time.expand_as(index) if self.order == "reverse" else index.clamp_min(0)
        queue = self.data.gather(1, ix[:, :, None].expand(-1, -1, 2))
        mask = index[:, :, None] >= 0
        queue = torch.where(mask, queue, 0.)
        if self.order == "zero":
            return torch.zeros_like(queue)
        if self.order == "mean":
            summary = queue.sum(1) / delay[:, None].clamp_min(1)
            return torch.where(mask, summary[:, None], 0.)
        if self.order == "last":
            return torch.where(mask, self.data[:, :1], 0.)
        return queue


def evidence(predicted: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Compute bounded relative evidence from [B,L,D] forecasts and [B,D] outcomes."""
    if predicted.ndim != 3 or observed.shape != predicted[:, 0].shape:
        raise ValueError("Mismatched prediction rows")
    spread = (predicted - predicted.mean(1, keepdim=True)).square().sum(-1).mean(1, keepdim=True)
    err = (observed[:, None] - predicted).square().sum(-1)
    raw = (err-err.min(1, keepdim=True).values) / spread.clamp_min(1.e-8)
    return torch.where(spread > 1.e-8, raw.clamp(0., 1.), 0.)


class DelayObserver:
    """Choose an action first, then observe exactly one real transition."""

    def __init__(self, model: NeuralPush, source: SourceTransition, side: torch.Tensor, cfg: DelayControl,
                 *, known: int | None = None):
        if (side.ndim != 1 or len(side) == 0 or not side.is_floating_point() or not ((side == 1.) | (side == -1.)).all()
                or model.training or any(p.requires_grad for p in model.parameters())):
            raise ValueError("Require a frozen controller and committed signs")
        if ((cfg.evidence == "known") != (known is not None)
                or (known is not None and (type(known) is not int or not 0 <= known <= MAX_DELAY))):
            raise ValueError("Explicit oracle delay must be restricted to its control")
        self.model, self.source, self.cfg = model, source, cfg
        self.side = side.clone()
        self.ring = CommandHistory(side, cfg.order)
        self.score = side.new_zeros((len(side), MAX_DELAY+1))
        self.known = known or 0
        self.previous = None
        self.proposed = None
        self.latent = None
        self.steps = 0
        self.calls = 0
        self.rows = 0

    def estimate(self) -> torch.Tensor:
        if self.cfg.evidence in ("fixed", "known"):
            return self.side.new_full(self.side.shape, self.known, dtype=torch.long)
        return self.score.argmin(1)

    def _forecast(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.rows += z.numel() // z.shape[-1]
        d = self.model.increment(z.reshape(-1, z.shape[-1]), u.reshape(-1, 2))
        return z + d.reshape_as(z)

    @torch.no_grad()
    def issue(self, body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [B,2] command and current pre-feedback delay estimate."""
        if self.proposed is not None:
            raise ValueError("Observation pending")
        body = mirror(body, self.side)
        if not torch.isfinite(body).all():
            raise ValueError("Nonfinite observation")
        z = self.model.encode(body)
        lag = self.estimate()
        rollout = z
        previous = self.previous
        if self.cfg.extrapolate != "none" and int(lag.max()):
            queue = self.ring.pending(lag)
            for j in range(int(lag.max())):
                nxt = (self._forecast(rollout, queue[:, j]) if self.cfg.extrapolate in ("jepa", "sham") else
                       linear_next(self.source.latent, rollout, queue[:, j]))
                rollout = torch.where(lag[:, None] > j, nxt, rollout)
            # Match the error-channel reset and computation without supplying
            # any predicted future state to the actor.
            if self.cfg.extrapolate == "sham":
                rollout = z
            if previous is not None:
                previous = torch.where(lag[:, None] > 0, rollout, previous)
        # Two forward-model calls in the unmodified JEPA policy.
        action = self.model.policy(rollout, previous, "jepa")
        self.calls += 2
        self.rows += 2*len(body)
        u = action.action
        if self.cfg.evidence == "fixed":
            self.latent = action.forecast[:, None]
            self.proposed = self.latent
        else:
            moves = torch.cat([u[:, None], self.ring.data], 1)
            repeated = z[:, None].expand(-1, MAX_DELAY+1, -1)
            self.latent = self._forecast(repeated, moves)
            # Replicate unadapted one-step arithmetic exactly at zero delay.
            zero = (lag == 0)[:, None]
            self.latent[:, 0] = torch.where(zero, action.forecast, self.latent[:, 0])
            if self.cfg.evidence == "ridge_latent":
                self.proposed = linear_next(self.source.latent, repeated, moves)
            elif self.cfg.evidence in ("velocity", "ridge_velocity"):
                v = body[:, None, 2:4].expand(-1, MAX_DELAY+1, -1)
                if self.cfg.evidence == "velocity":
                    # Only velocity increments and command directions enter scoring.
                    self.proposed = torch.nn.functional.normalize(moves, dim=-1)
                    self._velocity = v[:, 0].clone()
                else:
                    self.proposed = linear_next(self.source.velocity, v, moves)
            else:
                self.proposed = self.latent
        self.ring.push(u)
        return motor(u, self.side), lag

    @torch.no_grad()
    def observe(self, body: torch.Tensor) -> torch.Tensor:
        """Only now access the actual next state. Score the previously committed forecast."""
        if self.proposed is None:
            raise ValueError("No submitted command")
        local = mirror(body, self.side)
        if not torch.isfinite(local).all():
            raise ValueError("Nonfinite response")
        z = self.model.encode(local)
        rows = torch.arange(len(local), device=z.device)
        pred = self.latent[rows, self.estimate()]
        if self.cfg.evidence not in ("fixed", "known"):
            outcome = z
            if self.cfg.evidence == "velocity":
                outcome = torch.nn.functional.normalize(local[:, 2:4]-self._velocity, dim=1)
            elif self.cfg.evidence == "ridge_velocity":
                outcome = local[:, 2:4]
            self.score += evidence(self.proposed, outcome)
        self.previous = self.latent[rows, self.estimate()]
        self.steps += 1
        self.proposed = self.latent = None
        return (z-pred).square().mean(1)

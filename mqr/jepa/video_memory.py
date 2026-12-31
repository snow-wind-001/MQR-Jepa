"""Causal, action-conditioned adaptation of a frozen visual world model.

The network forecasts visual changes from a history and one hypothetical
future. Physical state, future observations, and other candidates are absent
from the public inference interface.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .erasure_memory import turn


WIDTH = 48
VISUAL = 192
ARMS = ("ring", "parallel", "sum", "last", "gru", "no_world")
INTERVENTIONS = ("off", "reset", "swap", "mute_world")


class Context(NamedTuple):
    """Current code, five observed events, conditional world forecasts, commands."""
    current: torch.Tensor   # [N,192]
    events: torch.Tensor    # [N,5,394] (command, visual increment, forecast error)
    world: torch.Tensor     # [N,5,192] relative to the last observed frame
    controls: torch.Tensor  # [N,5,12] (commands and cumulative displacement proxy)

    def subset(self, index) -> "Context":
        return Context(*(x[index] for x in self))


def context(past: torch.Tensor, applied: torch.Tensor, prior: torch.Tensor,
            commands: torch.Tensor, rollout: torch.Tensor) -> Context:
    """Build per-candidate inputs without reading other rows or later observations."""
    n = len(past)
    if (not n or past.shape != (n, 6, VISUAL) or applied.shape != (n, 5, 10)
            or commands.shape != applied.shape or prior.shape != (n, 5, VISUAL)
            or rollout.shape != prior.shape):
        raise ValueError("Need six observed codes and five transitions per sequence")
    current = past[:, 5].contiguous().clone()
    events = torch.cat((applied, past[:, 1:] - past[:, :-1], prior - past[:, 1:]), -1)
    summed = commands.reshape(n, 5, 5, 2).sum(2).cumsum(1)
    return Context(current, events, rollout - current[:, None], torch.cat((commands, summed), -1))


def scaled(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Bound each feature independently in the last dimension."""
    q = x / scale.clamp_min(1.e-8)
    return q / (.25 * q.square().mean(-1, keepdim=True).sqrt()).clamp_min(1.)


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.square().mean().sqrt().clamp_min(1.e-8)


class Scale(NamedTuple):
    center: torch.Tensor
    current: torch.Tensor
    event: torch.Tensor
    world: torch.Tensor
    controls: torch.Tensor
    target: torch.Tensor


def fit_scale(x: Context, target: torch.Tensor) -> Scale:
    """Support-only scales. The target contains five changes relative to current."""
    if x.world.shape != target.shape:
        raise ValueError("A support label is required for each horizon")
    avg = x.current.mean(0)
    a, v, e = x.events.split((10, VISUAL, VISUAL), -1)
    u, c = x.controls.split((10, 2), -1)
    event = torch.cat([rms(t).expand(t.size(-1)) for t in (a, v, e)])
    controls = torch.cat([rms(t).expand(t.size(-1)) for t in (u, c)])
    return Scale(avg, rms(x.current - avg), event, rms(x.world), controls, rms(target))


def prepare(x: Context, scale: Scale) -> Context:
    """Normalize each sensor family independently, avoiding cross-family leakage."""
    def groups(y, s, sizes):
        return torch.cat([scaled(a, b) for a, b in zip(
            y.split(sizes, -1), s.split(sizes), strict=True)], -1)
    return Context(scaled(x.current - scale.center, scale.current),
                   groups(x.events, scale.event, (10, VISUAL, VISUAL)),
                   scaled(x.world, scale.world), groups(x.controls, scale.controls, (10, 2)))


def reflect(controls: np.ndarray, stats: np.ndarray) -> np.ndarray:
    """Four [N,4,5,10] alternatives preserving endpoints and raw per-axis energy."""
    if (controls.ndim != 3 or controls.shape[1:] != (5, 10) or stats.shape != (2, 2)
            or not np.isfinite(controls).all() or not np.isfinite(stats).all() or (stats[1] <= 0).any()):
        raise ValueError("Finite five-block records and positive scales required")
    physical = controls.reshape(-1, 25, 2).astype(np.float64) * stats[1] + stats[0]
    curve = np.sin(np.pi * np.arange(1, 16) / 16.)**2
    curve /= np.linalg.norm(curve)
    inner = physical[:, 5:20]
    correction = 2. * (inner * curve[None, :, None]).sum(1)[:, None] * curve[None, :, None]
    # Preserve untouched coordinates, first/last blocks and the recorded candidate bitwise.
    modified = ((inner - correction - stats[0]) / stats[1]).astype(controls.dtype)
    out = np.repeat(controls.reshape(-1, 1, 25, 2), 4, 1)
    out[:, 1, 5:20, 0] = modified[:, :, 0]
    out[:, 2, 5:20, 1] = modified[:, :, 1]
    out[:, 3, 5:20] = modified
    return out.reshape(-1, 4, 5, 10)


def initial(tokens: torch.Tensor) -> torch.Tensor:
    """One unit-RMS starting point per event stream."""
    h = torch.zeros_like(tokens[:, 0])
    h[:, ::2] = 2.**.5
    return h


def fold(values: torch.Tensor, arm: str) -> torch.Tensor:
    """Reduce event angles, never using the goal. Return state minus its initial value."""
    if (values.ndim != 3 or values.size(-1) != WIDTH or values.size(1) < 1
            or arm not in ("ring", "last", "parallel", "sum", "no_world")):
        raise ValueError("Unknown event reduction or malformed input")
    if arm == "sum":
        return values.sum(1)
    if arm == "last":
        values = values[:, -1:]
    base = h = initial(values)
    for event in values.unbind(1):
        a, b = event.chunk(2, -1)
        h = turn(turn(h, a), b, shifted=arm != "parallel")
    return h - base


class Predictor(nn.Module):
    """Update a 48-coordinate history and forecast five visual increments."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown observer")
        self.arm = arm
        self.image = nn.Sequential(nn.Linear(VISUAL, WIDTH), nn.SiLU())
        self.sensor = nn.Sequential(nn.Linear(VISUAL * 2 + 10, 96), nn.SiLU(),
                                    nn.Linear(96, WIDTH), nn.SiLU())
        self.proposal = nn.Sequential(nn.Linear(VISUAL + 12 + 5, 96), nn.SiLU(),
                                      nn.Linear(96, WIDTH), nn.SiLU())
        self.decoder = nn.Sequential(nn.Linear(WIDTH*5, 128), nn.SiLU(),
                                     nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, VISUAL))
        self.register_buffer("time", torch.eye(5))
        if arm == "gru":
            self.write = nn.GRUCell(WIDTH, WIDTH)
        else:
            self.write = nn.Sequential(nn.Linear(WIDTH, 144), nn.SiLU(), nn.Linear(144, WIDTH))

    def memory(self, tokens: torch.Tensor, intervention: str = "keep") -> torch.Tensor:
        """One independent five-step stream per row with no across-batch operations."""
        if (tokens.shape != (len(tokens), 5, WIDTH) or intervention not in ("keep",) + INTERVENTIONS
                or (intervention != "keep" and self.arm != "ring")):
            raise ValueError("Unsupported temporal intervention")
        if self.arm == "gru":
            h = torch.zeros_like(tokens[:, 0])
            for t in tokens.unbind(1):
                h = self.write(t, h)
            return h
        if intervention == "off":
            return torch.zeros_like(tokens[:, 0])
        v = .5 * self.write(tokens).tanh()
        if intervention == "swap":
            a, b, c, d, e = v.unbind(1)
            v = torch.stack((a, c, b, d, e), 1)
        return fold(v, "last" if intervention == "reset" else self.arm)

    def forward(self, x: Context, intervention: str = "keep") -> torch.Tensor:
        """Predict all five increments using only the actions available at each horizon."""
        current, events, world, commands = x
        if self.arm == "no_world" or intervention == "mute_world":
            events = torch.cat((events[..., :10+VISUAL], torch.zeros_like(events[..., -VISUAL:])), -1)
            world = torch.zeros_like(world)
        tokens = self.sensor(events)
        mem = self.memory(tokens, intervention)
        q = self.proposal(torch.cat((world, commands, self.time.expand(len(current), -1, -1)), -1))
        common = torch.cat((self.image(current), tokens[:, -1], mem), -1)
        inputs = torch.cat((common[:, None].expand(-1, 5, -1), q, q * mem[:, None]), -1)
        return self.decoder(inputs)

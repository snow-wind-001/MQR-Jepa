"""Causal object motion over frozen spatial readouts, in a normalized image grid.

The predictor carries learned state only inside one history. Separate copies of
the history may be evaluated with different candidate action prefixes. Changes
are convex mixtures of translated current occupancy and a fixed training mean.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from . import video_memory as vm

SIDE = 14
BINS = SIDE**2
RADIUS = 3
COUNT = (2*RADIUS + 1)**2
WIDTH = vm.WIDTH
HORIZON = 5
ARMS = ("ring", "three", "last", "parallel", "sum", "gru", "no_world", "current", "one",
        "total", "blind", "spatial", "color", "random", "projected")
INTERVENTIONS = ("reset", "swap", "off", "mute_world", "mute_future")


class History(NamedTuple):
    """Six observed codes and grids, five past actions and strictly local priors."""
    z: torch.Tensor       # [n,6,192]
    grid: torch.Tensor    # [n,6,196]
    actions: torch.Tensor # [n,5,10]
    expected: torch.Tensor  # [n,5,192] from one image and one past block only


class Candidate(NamedTuple):
    """The available action blocks and causal JEPA predictions for this candidate."""
    plan: torch.Tensor   # [n,5,10]
    future: torch.Tensor  # [n,5,192]


class Inputs(NamedTuple):
    """Independent [N,...] tensors. No keys for labels, episode numbers or state."""
    appearance: torch.Tensor
    events: torch.Tensor
    proposal: torch.Tensor
    current: torch.Tensor

    def subset(self, rows) -> Inputs:
        return Inputs(*(a[rows] for a in self))


class Scale(NamedTuple):
    """Frozen calibration computed only over the support period."""
    center: torch.Tensor
    factors: torch.Tensor


def fields(h: History, c: Candidate, center: torch.Tensor) -> tuple:
    """Unnormalized channels. Leading dimensions are independent histories and steps."""
    n = len(h.z)
    if n < 1 or any(t.shape != (n, steps, width) for t, steps, width in (
            (h.z, 6, 192), (h.grid, 6, BINS), (h.actions, 5, 10), (h.expected, 5, 192),
            (c.plan, 5, 10), (c.future, 5, 192))) or center.shape != (192,):
        raise ValueError("Expected six observations and two sets of five action blocks")
    now = h.z[:, -1]
    grid = h.grid.clamp(0., 1.)
    block = c.plan.unflatten(-1, (5, 2)).sum(-2)
    total = block.cumsum(1)
    # Preserve the entire prefix, with a causal lower triangular mask per horizon.
    stack = torch.ones(HORIZON, HORIZON, device=now.device, dtype=torch.bool).tril()
    prefix = torch.where(stack[None, :, :, None], c.plan[:, None], 0.).flatten(2)
    return (now - center, grid[:, -1], h.z.diff(dim=1), h.expected - h.z[:, 1:],
            grid.diff(dim=1), c.future - now[:, None], total, prefix)


def calibrate(support: History, c: Candidate) -> Scale:
    """Each sensor family has its own scalar RMS; never fit on the query batch."""
    center = support.z[:, -1].mean(0)
    factors = torch.stack([v.square().mean().sqrt().clamp_min(1.e-6)
                           for v in fields(support, c, center)])
    return Scale(center, factors)


def prepare(h: History, c: Candidate, scale: Scale) -> Inputs:
    """Create observations with a strict per-row and per-horizon dependency mask."""
    if scale.factors.shape != (8,) or not torch.isfinite(scale.factors).all() or (scale.factors <= 0).any():
        raise ValueError("Finite positive support scales required")
    clean = fields(h, c, scale.center)
    z, g, dz, err, dg, w, total, plan = tuple(
        vm.scaled(v, s) for v, s in zip(clean, scale.factors, strict=True))
    # Commands are normalized by the dataset already. In particular a single
    # previous command must not inherit a clip factor from the other four.
    return Inputs(torch.cat((z, g), -1), torch.cat((h.actions, dz, err, dg), -1),
                  torch.cat((plan, total, w), -1), clean[1].clone())


def shifts(current: torch.Tensor) -> torch.Tensor:
    """All 49 zero-padded translated views of [N,196], with identity at index 24."""
    if current.ndim != 2 or current.shape[1] != BINS or not len(current):
        raise ValueError("Expected a population of 14 x 14 readouts")
    v = F.pad(current.reshape(-1, SIDE, SIDE), (RADIUS,)*4)
    return v.unfold(1, SIDE, 1).unfold(2, SIDE, 1).reshape(-1, COUNT, BINS)


def aggregate(prob: torch.Tensor, current: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """Return predicted changes [N,5,196] without mixing rows or action horizons."""
    if prob.shape != (len(current), HORIZON, COUNT+1) or template.shape != (HORIZON, BINS):
        raise ValueError("One probability vector per prediction and a common support template required")
    return prob[..., :COUNT] @ shifts(current) + prob[..., COUNT:] * template - current[:, None]


def channels(x: Inputs, arm: str, mode: str) -> tuple:
    """Isolate history, simulation, and candidate inputs before learned feature maps."""
    image, events, future, _ = x
    no_global = arm in ("spatial", "color", "random")
    if no_global:
        image = image.clone()
        image[:, :192] = 0.
        events = events.clone()
        events[:, :, 10:394] = 0.
    if no_global or arm in ("no_world", "current", "one", "total") or mode == "mute_world":
        events = events.clone()
        events[:, :, 202:394] = 0.
        future = future.clone()
        future[:, :, 52:] = 0.
    if arm in ("current", "total", "one"):
        events = torch.zeros_like(events)
        if arm == "one":
            events[:, -1, 8:10] = x.events[:, -1, 8:10]
    if arm == "total":
        future[:, :, :50] = 0.
    if arm == "blind" or mode == "mute_future":
        future = torch.zeros_like(future)
    return image, events, future


class Predictor(nn.Module):
    """A conditional, bounded motion readout on a frozen spatial representation."""

    def __init__(self, arm: str, template: torch.Tensor) -> None:
        super().__init__()
        if (arm not in ARMS or template.shape != (HORIZON, BINS)
                or not torch.isfinite(template).all() or (template < 0.).any() or (template > 1.).any()):
            raise ValueError("Unknown predictor or malformed support occupancy")
        self.arm = arm
        self.register_buffer("template", template.detach().clone())
        self.register_buffer("horizon", torch.eye(HORIZON))
        self.image = nn.Sequential(nn.Linear(192+BINS, WIDTH), nn.SiLU())
        self.sensor = nn.Sequential(nn.Linear(394+BINS, WIDTH), nn.SiLU())
        self.command = nn.Sequential(nn.Linear(52+192+HORIZON, WIDTH), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(5*WIDTH, 96), nn.SiLU(), nn.Linear(96, COUNT+1))
        # At initialization the stationary component has weight exp(4).
        with torch.no_grad():
            self.output[-1].bias.zero_()
            self.output[-1].bias[COUNT//2] = 4.
            self.output[-1].bias[-1] = 2.
        self.write = nn.GRUCell(WIDTH, WIDTH) if arm == "gru" else nn.Sequential(
            nn.Linear(WIDTH, 3*WIDTH), nn.SiLU(), nn.Linear(3*WIDTH, WIDTH))

    def state(self, tokens: torch.Tensor, mode: str) -> torch.Tensor:
        if self.arm == "gru":
            h = torch.zeros_like(tokens[:, 0])
            for t in tokens.unbind(1):
                h = self.write(t, h)
            return h
        if mode == "off":
            return torch.zeros_like(tokens[:, 0])
        values = .5*self.write(tokens).tanh()
        if mode == "swap":
            values = values[:, (0, 2, 1, 3, 4)]
        if self.arm == "three":
            values = values[:, -2:]
        reducer = self.arm if self.arm in ("parallel", "sum", "last") else "ring"
        return vm.fold(values, "last" if mode == "reset" else reducer)

    def weights(self, x: Inputs, mode: str = "keep") -> torch.Tensor:
        """Estimate probabilities from only the current grid, history and candidate prefix."""
        if mode != "keep" and (self.arm != "ring" or mode not in INTERVENTIONS):
            raise ValueError("An intervention requires the full ring")
        image, events, future = channels(x, self.arm, mode)
        seq = self.sensor(events)
        m = self.state(seq, mode)
        q = self.command(torch.cat((future, self.horizon.expand(len(image), -1, -1)), -1))
        joint = torch.cat((self.image(image), seq[:, -1], m), -1)
        logits = self.output(torch.cat((joint[:, None].expand(-1, HORIZON, -1), q, m[:, None]*q), -1))
        return logits.softmax(-1)

    def forward(self, x: Inputs, mode: str = "keep") -> torch.Tensor:
        return aggregate(self.weights(x, mode), x.current, self.template)

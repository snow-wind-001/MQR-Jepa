"""Incremental causal correction of a frozen JEPA trajectory with two anchors.

Commands are normalized five-step blocks. The predicted change of latent
state is not an observation. The only online target is the second anchor.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from .erasure_memory import turn

CODE, COMMAND, WIDTH, TOKEN, KEYS = 192, 10, 96, 128, 32
ARMS = ("ring", "parallel", "sum", "last", "gru")
INTERVENTIONS = ("base", "off", "reset", "swap", "no_innovation", "no_update", "only_update")


class Trajectory(NamedTuple):
    """Observed anchors [N,2,192], requests [N,T,10], frozen priors [N,T,192]."""
    anchors: torch.Tensor
    commands: torch.Tensor
    priors: torch.Tensor

    def take(self, index: torch.Tensor | slice) -> Trajectory:
        return Trajectory(*(x[index] for x in self))

    def check(self) -> None:
        n = len(self.anchors)
        if (self.anchors.shape != (n, 2, CODE) or not n or self.commands.ndim != 3
                or self.commands.size(1) < 2 or self.commands.shape != (n, self.commands.size(1), COMMAND)
                or self.priors.shape != (n, self.commands.size(1), CODE)):
            raise ValueError("Two visible anchors, followed by one or more hidden blocks")


def ridge_read(error: torch.Tensor, unit_key: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Read W q without forming W, for unit-key singleton regression plus unit ridge."""
    return .5 * error[:, None] * (query * unit_key[:, None]).sum(-1, keepdim=True)


def initial(x: torch.Tensor) -> torch.Tensor:
    """One state with unit RMS per sequence, in the input precision."""
    one = x.new_ones((len(x), WIDTH//2))
    return torch.stack((one * (2.**.5), torch.zeros_like(one)), -1).flatten(1)


def rotate(h: torch.Tensor, angles: torch.Tensor, coupled: bool) -> torch.Tensor:
    a, b = angles.chunk(2, -1)
    return turn(turn(h, a), b, shifted=coupled)


def accumulate(angles: torch.Tensor, name: str, mode: str) -> torch.Tensor:
    """Record all prefixes. Swapping writes 2 and 3 never changes the first two."""
    if angles.ndim != 3 or angles.size(-1) != WIDTH or name not in ARMS[:-1]:
        raise ValueError("Unexpected event tensor or recurrence")
    if mode == "off":
        return torch.zeros_like(angles)
    if name == "sum":
        return angles.cumsum(1)
    start = initial(angles)
    if name == "last" or mode == "reset":
        h = start[:, None].expand_as(angles)
        return rotate(h, angles, True) - h
    h, states = start, []
    for i, w in enumerate(angles.unbind(1)):
        if i == 2 and mode == "swap":
            h = rotate(rotate(states[0], w, True), angles[:, 1], True)
        else:
            h = rotate(h, w, name == "ring")
        states.append(h)
    return torch.stack(states, 1)-start[:, None]


class Corrector(nn.Module):
    """Keep the exact world-model rollout as a residual connection at every step."""

    def __init__(self, name: str):
        super().__init__()
        if name not in ARMS:
            raise ValueError("Unknown residual memory")
        self.name = name
        self.event = nn.Sequential(nn.Linear(3*CODE+COMMAND, TOKEN), nn.SiLU())
        self.match = nn.Linear(TOKEN, WIDTH)
        self.key = nn.Linear(CODE+COMMAND, KEYS)
        self.decode = nn.Sequential(nn.Linear(CODE+TOKEN+2*WIDTH, 192), nn.SiLU(),
                                    nn.Linear(192, 192), nn.SiLU())
        self.residual = nn.Linear(192, CODE)
        self.query = nn.Linear(192, KEYS)
        for layer in (self.residual, self.query):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if name == "gru":
            self.write = nn.GRUCell(TOKEN, WIDTH)
        else:
            self.write = nn.Sequential(nn.Linear(TOKEN, 288), nn.SiLU(), nn.Linear(288, WIDTH))

    def history(self, token: torch.Tensor, mode: str) -> torch.Tensor:
        if self.name == "gru":
            state = token.new_zeros((len(token), WIDTH))
            states = []
            for x in token.unbind(1):
                state = self.write(x, state)
                states.append(state)
            return torch.stack(states, 1)
        return accumulate(.5*self.write(token).tanh(), self.name, mode)

    def forward(self, tr: Trajectory, mode: str = "full") -> torch.Tensor:
        """Return [N,T−1,192] forecasts. Never feed clean hidden codes into the memory."""
        tr.check()
        if mode != "full" and (mode not in INTERVENTIONS or self.name != "ring"):
            raise ValueError("Only the full ring provides the registered interventions")
        a, u, p = tr
        baseline = p[:, 1:]
        if mode == "base":
            return baseline.clone()
        error = a[:, 1]-p[:, 0]
        if mode == "no_innovation":
            error = torch.zeros_like(error)
        previous = torch.cat((a, baseline[:, :-1]), 1)
        current = torch.cat((a[:, 1:2], baseline), 1)
        innovation = torch.cat((error[:, None], torch.zeros_like(baseline)), 1)
        token = self.event(torch.cat((previous, current, u, innovation), -1))
        state = self.history(token, mode)[:, 1:]
        event = token[:, 1:]
        x = self.decode(torch.cat((baseline, event, state, state*self.match(event)), -1))
        delta = .5 * self.residual(x).tanh()
        if mode == "no_update":
            return baseline+delta
        k = F.normalize(self.key(torch.cat((p[:, 0], u[:, 0]), -1)), dim=-1)
        adjustment = ridge_read(error, k, self.query(x).tanh())
        if mode == "only_update":
            return baseline+adjustment
        return baseline+delta+adjustment


def objective(y: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-time contrast against the other examples, with detached clean targets."""
    if target.shape != y.shape or y.shape[-1] != CODE or y.ndim != 3:
        raise ValueError("Mismatched time-dependent JEPA targets")
    v = target.detach()
    mse = (y-v).square().mean()
    # The squared query norm is constant for the softmax over candidates.
    logits = (2.*torch.bmm(y.transpose(0, 1), v.permute(1, 2, 0))
              - v.square().sum(-1).T[:, None]) / (CODE*.1)
    idx = torch.arange(len(y), device=y.device).repeat(y.size(1))
    ce = F.cross_entropy(logits.flatten(0, 1), idx)
    return mse+.03*ce, torch.stack((mse.detach(), ce.detach()))

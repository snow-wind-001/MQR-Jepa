"""Read sequential PushT forecasts to estimate paired gains over a Direct action plan."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .rescue_options import OPTIONS

MODES = ("ring", "second", "swap", "sum", "commuting", "fifo", "endpoint", "commands", "constant")
ABLATIONS = {"reset_at_test": "second", "swap_at_test": "swap"}
N_OUTPUTS = len(OPTIONS)-1


@dataclass(frozen=True)
class Replan:
    """Two ordered [B,6,D] visual paths and their [B,5,2] block command sums."""

    first: torch.Tensor
    second: torch.Tensor
    issued: torch.Tensor
    nominal: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    scale: float

    def __post_init__(self):
        b, steps, d = self.first.shape
        if (not b or not d or steps != 6 or self.second.shape != self.first.shape or
                self.issued.shape != (b, 5, 2) or self.nominal.shape != self.issued.shape or
                self.weight.shape != (d, 2) or self.target.shape != (b, d) or
                not math.isfinite(self.scale) or self.scale <= 0. or
                any(x.dtype != torch.float64 or x.device != self.first.device or not torch.isfinite(x).all()
                    for x in (self.first, self.second, self.issued, self.nominal, self.target, self.weight))):
            raise ValueError("Expected paired double-precision solve records")


def _match(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (2.*x*y).sum(-1)/(x.square()+y.square()).sum(-1).clamp_min(1.e-24)


def event(x: Replan, start: torch.Tensor, end: torch.Tensor, commands: torch.Tensor,
          length: int) -> torch.Tensor:
    """Eight causal bounded descriptors for each [B,T,D] path increment."""
    units = length*x.scale
    scale = math.sqrt(x.target.shape[1])
    remaining, motion = x.target[:, None]-end, end-start
    desired, predicted = remaining@x.weight, motion@x.weight
    return torch.stack((remaining.norm(dim=2)/scale, motion.norm(dim=2)/scale,
                        desired.norm(dim=2)/units, predicted.norm(dim=2)/units,
                        commands.norm(dim=2)/units, (predicted-commands).norm(dim=2)/units,
                        _match(predicted, commands), _match(desired, commands)), dim=2).tanh()


def _turn(state: torch.Tensor, angles: torch.Tensor, shift: int) -> torch.Tensor:
    """Disjoint adjacent Givens rotations with optional wraparound."""
    pairs = state.roll(-shift, dims=1).reshape(-1, 4, 2)
    a, b = pairs.unbind(2)
    s, c = angles.sin(), angles.cos()
    return torch.stack((c*a-s*b, s*a+c*b), 2).flatten(1).roll(shift, dims=1)


def memory(events: torch.Tensor, mode: str) -> torch.Tensor:
    """Summarize [B,11,8] writes, including the innovation at index five."""
    if events.ndim != 3 or events.shape[1:] != (11, 8) or mode not in MODES[:6]:
        raise ValueError("Expected a complete history and its registered operator")
    if mode == "fifo":
        return events.flatten(1)
    if mode == "sum":
        return events.sum(1)
    state = events.new_zeros(len(events), 8)
    state[:, ::2] = .5
    order = list(range(6 if mode == "second" else 0, 11))
    if mode == "swap":
        for j in (1, 7):
            order[j], order[j+1] = order[j+1], order[j]
    for t in order:
        aa, bb = (.5*events[:, t]).chunk(2, dim=1)
        if mode == "commuting":
            state = _turn(state, aa+bb, 0)
        else:
            state = _turn(_turn(state, aa, 0), bb, 1)
    return state


def features(x: Replan) -> dict[str, torch.Tensor]:
    """Produce one independent feature row per slot. No physical labels are accepted."""
    path = torch.cat((x.first, x.second), dim=1)
    u = torch.cat((x.issued, torch.zeros_like(x.issued[:, :1]), x.nominal), dim=1)
    events = event(x, path[:, :-1], path[:, 1:], u, 5)
    end = event(x, x.second[:, :1], x.second[:, -1:], x.nominal.sum(1, keepdim=True), 25)[:, 0]
    result = {name: torch.cat((end, memory(events, name)), dim=1) for name in MODES[:6]}
    actions = torch.cat((x.issued, x.nominal), dim=1).flatten(1)
    return dict(**result, endpoint=end, commands=(actions/(x.scale*5.)).tanh(),
                constant=end.new_empty(len(end), 0))


def labels(success: torch.Tensor) -> torch.Tensor:
    """Paired realized success differences [B,5], Direct first in the supplied menu."""
    if (success.ndim != 2 or success.shape[1] != len(OPTIONS) or success.dtype != torch.bool
            or not len(success)):
        raise ValueError("Require boolean outcomes of every arm at identical origins")
    y = success.double()
    return y[:, 1:]-y[:, :1]


def choose(net: torch.Tensor) -> torch.Tensor:
    """Choose the earliest tied option, including Direct with exact value zero."""
    if net.ndim != 2 or net.shape[1] != N_OUTPUTS or not torch.isfinite(net).all():
        raise ValueError("Invalid paired advantage")
    return torch.cat((torch.zeros_like(net[:, :1]), net), dim=1).argmax(1)


@dataclass(frozen=True)
class Head:
    """An affine [D+1,5] predictor, including an unpenalized intercept."""

    weights: torch.Tensor

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        if (x.ndim != 2 or self.weights.shape != (x.shape[1]+1, N_OUTPUTS)
                or self.weights.dtype != x.dtype or self.weights.device != x.device
                or not torch.isfinite(x).all()):
            raise ValueError("Incompatible feature matrix")
        return self.weights[0]+x@self.weights[1:]


class PairedRidge:
    """Streaming centered ridge with column normalization and lambda = number of examples."""

    def __init__(self, sample: torch.Tensor):
        if sample.ndim != 2 or sample.dtype != torch.float64:
            raise ValueError("Expected a double matrix")
        p = sample.shape[1]+1
        self.gram = sample.new_zeros(p, p)
        self.rhs = sample.new_zeros(p, N_OUTPUTS)

    @torch.no_grad()
    def observe(self, x: torch.Tensor, paired: torch.Tensor) -> None:
        if (x.ndim != 2 or not len(x) or x.shape[1]+1 != len(self.gram) or
                paired.shape != (len(x), N_OUTPUTS) or
                any(v.device != self.gram.device or v.dtype != self.gram.dtype or not torch.isfinite(v).all()
                    for v in (x, paired)) or (paired.abs() > 1.).any() or (paired != paired.round()).any()
                or ((paired.min(1).values < 0.) & (paired.max(1).values > 0.)).any()):
            raise ValueError("Invalid paired observations")
        data = torch.cat((x.new_ones(len(x), 1), x), dim=1)
        self.gram += data.T@data
        self.rhs += data.T@paired

    def head(self) -> Head:
        if self.gram[0, 0] == 0.:
            return Head(torch.zeros_like(self.rhs))
        n = self.gram[0, 0]
        mu, y = self.gram[0, 1:]/n, self.rhs[0]/n
        if not len(mu):
            return Head(y[None])
        cov = self.gram[1:, 1:]/n-torch.outer(mu, mu)
        cross = self.rhs[1:]/n-torch.outer(mu, y)
        sd = cov.diagonal().clamp_min(0.).sqrt()
        inv = torch.where(sd > 1.e-7, sd.reciprocal(), torch.zeros_like(sd))
        reg = cov*inv[None, :]*inv[:, None]+torch.eye(len(mu), dtype=mu.dtype, device=mu.device)
        slope = inv[:, None]*torch.linalg.solve(reg, cross*inv[:, None])
        return Head(torch.cat(((y-mu@slope)[None], slope), 0))

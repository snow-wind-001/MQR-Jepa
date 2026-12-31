"""A single-camera query with a chronological memory and a paired-view regression target.

The online learner stores sufficient statistics, never control labels. All axes use
one support RMS per feature group. Query inputs contain no peer-camera tensors.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .temporal_trust import trace

HISTORY = ("ring", "recent", "sum", "ema", "lag")
LEARNED = (*HISTORY, "ridge", "self", "shuffled", "ridge_matched", "swap_fit")
PREDICTIONS = (*LEARNED, "frozen", "swap")
METHODS = (*PREDICTIONS, "z", "raw", "pair", "untrained", "predicted")
PENALTY = .01


def rms(x: torch.Tensor) -> torch.Tensor:
    """Scalar RMS vector length over all leading axes, in double precision."""
    norm = x.double().square().sum(-1).mean().sqrt()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Missing or constant motion support")
    return norm


def events(past: torch.Tensor) -> torch.Tensor:
    if past.ndim != 3 or past.shape[1:] != (6, 192) or not past.is_floating_point():
        raise ValueError("Expected six causal JEPA observations")
    return past.double().diff(dim=1)


def displacement(window: torch.Tensor) -> torch.Tensor:
    """[N, 4, 192] completed peer readings at steps 25, 30, 40 and 50."""
    if window.ndim != 3 or window.shape[1:] != (4, 192) or not window.is_floating_point():
        raise ValueError("Expected the completed target subtrajectory")
    return window[:, 1:].double()-window[:, :1].double()


def target_scale(window: torch.Tensor) -> torch.Tensor:
    return torch.stack([rms(s) for s in displacement(window).unbind(1)])


def target(window: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Scale the three displacement blocks without using any statistics from the query batch."""
    if scale.shape != (3,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid target normalization")
    return (displacement(window)/scale[None, :, None]).flatten(1)/(3.**.5)


def memory(tokens: torch.Tensor, mode: str = "ring") -> torch.Tensor:
    """Five [N,5,192] events to an independently stored unit key."""
    if tokens.ndim != 3 or tokens.shape[1:] != (5, 192) or tokens.dtype != torch.float64:
        raise ValueError("Need five double-precision events")
    if mode in ("ring", "swap"):
        return trace(tokens, mode)[:, -1].clone(memory_format=torch.contiguous_format)
    if mode == "recent":
        state = tokens[:, -1]
    elif mode == "sum":
        state = tokens.sum(1)
    elif mode == "ema":
        state = torch.zeros_like(tokens[:, 0])
        for x in tokens.unbind(1):
            state = .5*(state+x)
    elif mode == "lag":
        state = tokens.flatten(1)
    else:
        raise ValueError("Unknown history")
    key = torch.cat((state, state.new_ones(len(state), 1)), -1)
    return key / key.norm(dim=1, keepdim=True)


@dataclass(frozen=True)
class Query:
    """Current/goal image changes and the previous five JEPA increments only."""
    raw: torch.Tensor
    z: torch.Tensor
    history: torch.Tensor

    @classmethod
    def observe(cls, codes: torch.Tensor, past: torch.Tensor, goal: torch.Tensor) -> Query:
        """Receive C [N,2,192], Z [N,6,192] and the desired Z [N,192]."""
        n = len(codes)
        steps = events(past)
        if (not n or codes.shape != (n, 2, 192) or goal.shape != (n, 192) or len(steps) != n
                or not codes.is_floating_point() or not goal.is_floating_point()
                or any(t.device != goal.device or not torch.isfinite(t).all() for t in (codes, steps, goal))):
            raise ValueError("Invalid camera measurements")
        return cls(codes[:, 1].double()-codes[:, 0].double(), goal.double()-past[:, -1].double(), steps)

    def scales(self) -> torch.Tensor:
        return torch.stack([rms(t) for t in (self.raw, self.z, self.history)])

    def coordinates(self, scale: torch.Tensor) -> dict[str, torch.Tensor]:
        if scale.shape != (3,) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid observation normalization")
        raw, z, h = self.raw/scale[0], self.z/scale[1], self.history/scale[2]
        pair = torch.cat((raw, z), 1)/(2.**.5)
        x = {mode: torch.cat((pair, memory(h, mode)), 1)/(2.**.5) for mode in (*HISTORY, "swap")}
        x.update(raw=raw, z=z, pair=pair, ridge=pair, self=x["ring"], shuffled=x["ring"],
                 untrained=x["ring"], frozen=x["ring"], ridge_matched=pair/(2.**.5),
                 swap_fit=x["swap"])
        return x


@dataclass(frozen=True)
class Predictor:
    """Use precomputed weights. The intercept does not affect library distances."""
    weight: torch.Tensor
    bias: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight+self.bias

    def to(self, device: str) -> Predictor:
        return Predictor(self.weight.to(device), self.bias.to(device))


@dataclass(frozen=True)
class Statistics:
    """Prefix sufficient statistics for a mean squared error with an unpenalized intercept."""
    count: int
    sx: torch.Tensor
    sy: torch.Tensor
    xx: torch.Tensor
    xy: torch.Tensor

    @classmethod
    @torch.no_grad()
    def include(cls, x: torch.Tensor, y: torch.Tensor, past: Statistics | None = None) -> Statistics:
        if (x.ndim != 2 or y.ndim != 2 or min(x.shape+y.shape) <= 0 or len(x) != len(y)
                or x.dtype != torch.double or y.dtype != torch.double or x.device != y.device
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError("Incomplete or nonfinite regression batch")
        current = cls(len(x), x.sum(0), y.sum(0), x.T@x, x.T@y)
        if past is None:
            return current
        if past.sx.shape != current.sx.shape or past.sy.shape != current.sy.shape or past.count <= 0:
            raise ValueError("Changing regression shape")
        return cls(past.count+len(x), *(a+b.to(x.device) for a, b in zip(
            current.buffers(), past.buffers(), strict=True)))

    def buffers(self) -> tuple[torch.Tensor, ...]:
        return self.sx, self.sy, self.xx, self.xy

    def to(self, device: str) -> Statistics:
        return Statistics(self.count, *(v.to(device) for v in self.buffers()))

    def nbytes(self) -> int:
        return sum(t.numel()*t.element_size() for t in self.buffers())

    @torch.no_grad()
    def solve(self) -> Predictor:
        if self.count <= 0:
            raise ValueError("Empty history")
        x, y = self.sx/self.count, self.sy/self.count
        gram = self.xx/self.count-torch.outer(x, x)
        gram.diagonal().add_(PENALTY)
        cross = self.xy/self.count-torch.outer(x, y)
        weights = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
        return Predictor(weights, y-x@weights)


def augment(pair: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """A direct sum preserves every squared input distance and adds the predicted distance."""
    if (pair.ndim != 2 or prediction.ndim != 2 or len(pair) != len(prediction)
            or pair.device != prediction.device or pair.dtype != prediction.dtype):
        raise ValueError("Cannot combine incompatible image and prediction codes")
    return torch.cat((pair, prediction), dim=1)

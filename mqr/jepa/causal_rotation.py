"""Greedy proper rotations that fix already issued latent forecasts.

All arguments are displacements relative to a common *observed* start.
Matrices act independently per row. The dynamic state lives for one plan.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .arrival_memory import aligned


def dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x*y).sum(-1, keepdim=True)


def component(x: torch.Tensor, basis: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit residual and stable-rank mask after two passes of orthogonalization."""
    v = x
    for _ in range(2):
        for b in basis:
            v = v-dot(v, b)*b
    size = v.norm(dim=-1, keepdim=True)
    good = size > 1.e-10*x.norm(dim=-1, keepdim=True).clamp_min(1.)
    return torch.where(good, v/size.clamp_min(1.e-30), 0.), good


@dataclass(frozen=True)
class Plane:
    """One source/destination pair per row. A zero pair is an identity."""
    source: torch.Tensor
    target: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.source, self.target
        # Two Householder reflections avoid cancellation in 1 + <u,v>.
        bisector = (u+v)/(u+v).norm(dim=1, keepdim=True).clamp_min(1.e-30)
        reflected = x-2.*dot(x, u)*u
        rotated = reflected-2.*dot(reflected, bisector)*bisector
        return torch.where((u == v).all(dim=1, keepdim=True), x, rotated)


class CausalRotation:
    """Up to five online planes, each fixing the span of all previous outputs."""

    def __init__(self, limit: int = 5):
        if type(limit) is not int or not 0 <= limit <= 5:
            raise ValueError("Choose a plane budget between zero and five")
        self.limit = limit
        self.steps = 0
        self.planes: list[Plane] = []

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Transform an arbitrary [B,D] displacement without writing a plane."""
        if x.ndim != 2 or not x.is_floating_point() or not x.numel():
            raise ValueError("Expected a nonempty batch of displacements")
        t = x.double()
        for p in self.planes:
            if p.source.device != t.device or p.source.shape != t.shape:
                raise ValueError("Trajectory batch or latent dimension changed")
            t = p.apply(t)
        return t

    @torch.no_grad()
    def step(self, original: torch.Tensor, proposal: torch.Tensor) -> torch.Tensor:
        """Align one [B,D] direction to the proposal, preserving the preceding Gram matrix."""
        if self.steps >= 5 or original.ndim != 2 or proposal.shape != original.shape:
            raise ValueError("Expected a paired forecast within the five-block horizon")
        aligned(original, proposal)
        out = self.apply(original)
        if self.steps < self.limit:
            basis = [p.target for p in self.planes]
            u, live = component(out, basis)
            v, feasible = component(proposal.double(), basis)
            move = live & feasible & (dot(u, v) > -1.+1.e-8)
            plane = Plane(u, torch.where(move, v, u))
            out = plane.apply(out)
            self.planes.append(plane)
        self.steps += 1
        return out

    @property
    def nbytes(self) -> int:
        """Allocated plane tensors, including zero placeholders in degenerate rows."""
        return sum(x.element_size()*x.numel() for p in self.planes for x in (p.source, p.target))


def rescale(original: torch.Tensor, proposal: torch.Tensor) -> torch.Tensor:
    """Preserve only the current radius and discard the older directions."""
    if original.ndim != 2 or proposal.shape != original.shape:
        raise ValueError("Need paired rows")
    aligned(original, proposal)
    v, valid = component(proposal.double(), [])
    return torch.where(valid, v*original.double().norm(dim=1, keepdim=True), original.double())


READOUTS = {
    "causal": ("channel_ring", 5), "only_first": ("channel_ring", 1), "first_two": ("channel_ring", 2),
    "joint": ("joint_ring", 5), "raw": ("channel_raw", 5), "half": ("half", 5),
    "minimum": ("minimum", 5), "swap": ("swap", 5), "sum": ("sum", 5), "fifo": ("fifo", 5),
    "scale": ("scale", 5), "no_feedback": ("no_feedback", 5),
}
REFERENCES = ("frozen", "joint_ring", "channel_ring", "channel_raw")
NAMES = (*REFERENCES, "independent", *READOUTS)


@torch.no_grad()
def sequence(start: torch.Tensor, predictions: torch.Tensor, sources: tuple[str, ...]) -> tuple[torch.Tensor, int]:
    """Use [B,T,M,D] prefix-causal proposals, each with their own nominal baseline."""
    if (start.ndim != 2 or predictions.ndim != 4 or predictions.shape[0] != len(start)
            or not 1 <= predictions.shape[1] <= 5 or predictions.shape[2:] != (len(sources), start.shape[1])
            or len(set(sources)) != len(sources)):
        raise ValueError("Expected [B,T,M,D] forecasts and [B,D] observed center")
    aligned(start, predictions)
    origin = start.double()
    policies = {k: CausalRotation(n) for k, (_, n) in READOUTS.items()}
    frames = []
    for candidates in predictions.unbind(1):
        rows = dict(zip(sources, candidates.unbind(1), strict=True))
        raw = rows["frozen"].double()-origin
        group = {k: rows[k] for k in REFERENCES}
        group["independent"] = (origin+rescale(raw, rows["channel_ring"].double()-origin)).to(start)
        for name, (key, _) in READOUTS.items():
            new = policies[name].step(raw, rows[key].double()-origin)
            group[name] = (origin+new).to(start)
        frames.append(torch.stack([group[k] for k in NAMES], 1))
    return torch.stack(frames, 1), policies["causal"].nbytes

"""Choose orthogonal temporal directions in a frozen five-block rollout.

Here X is [B,5,D] visual displacement, A [B,5,2] physical command sum.
Each selected time direction multiplies both sides of the inverse dynamics fit.
The projection acts within a proposed plan only. It never updates a JEPA weight.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned

MODES = ("adaptive", "single", "two", "three", "swap", "sum", "endpoint", "rolled",
         "recurrent", "action_matched", "action_two", "full")


def weights(steps: torch.Tensor, mode: str = "ring") -> torch.Tensor:
    """Return [B,5] coefficients of the linear combination stored by this rollout."""
    if steps.ndim != 3 or steps.shape[1] != 5 or mode not in ("ring", "swap", "sum", "endpoint"):
        raise ValueError("Incorrect rotation order or window")
    if mode == "endpoint":
        return torch.ones_like(steps[:, :, 0])
    c = torch.rsqrt(1.+steps.square().sum(2))
    if mode == "sum":
        return c
    h = torch.zeros_like(steps[:, 0])
    s = torch.ones_like(c[:, 0])
    gamma = torch.empty_like(c)
    for i in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
        x = steps[:, i]
        dot = (h*x).sum(1)*c[:, i]
        gamma[:, i] = (s-dot/(1.+c[:, i]))*c[:, i]
        h, s = h+gamma[:, i:i+1]*x, c[:, i]*s-dot
    return gamma


def remainder(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply I-Q^T Q, where q is [B,r,5] with orthonormal rows."""
    return x-q.transpose(1, 2)@(q@x)


def normalize(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Orthogonalize a time vector, using a stable coordinate complement on degeneracy."""
    # Reorthogonalizing prevents a vanishing action residual from reintroducing a used axis.
    v = x[..., None]
    for _ in range(2):
        v = remainder(q, v)
    norm = v.norm(dim=1, keepdim=True)
    pick = q.square().sum(1).argmin(1)
    e = (torch.arange(5, device=q.device)[None, :] == pick[:, None]).to(x)[..., None]
    fallback = remainder(q, e)
    v = torch.where(norm > 1.e-10, v, fallback)
    return (v/v.norm(dim=1, keepdim=True).clamp_min(1.e-30)).transpose(1, 2)


def strongest(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Find the leading left singular vector of the unused component of x."""
    r = remainder(q, x)
    vals, vecs = torch.linalg.eigh(r@r.transpose(1, 2))
    good = vals[:, -1:] > 1.e-16*x.square().sum((1, 2))[:, None]
    return torch.where(good, vecs[:, :, -1], 0.)


def command_span(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Order action directions by singular value, filling excess axes using visual energy."""
    q = x.new_zeros(len(x), 0, 5)
    for _ in range(3):
        v = strongest(a, q)
        row = torch.where(v.norm(dim=1, keepdim=True) > 0., v, strongest(x, q))
        q = torch.cat((q, normalize(row, q)), dim=1)
    return q


def completed(joint: torch.Tensor, a: torch.Tensor, mode: str) -> torch.Tensor:
    """First time axis from memory. Later axes from unrepresented action or a new residual write."""
    first = mode if mode in ("swap", "sum", "endpoint") else "ring"
    q = normalize(weights(joint, first), joint.new_zeros(len(joint), 0, 5))
    for _ in range(2):
        if mode == "recurrent":
            v = weights(remainder(q, joint))
        else:
            r = remainder(q, a)
            column = r.square().sum(1).argmax(1)
            v = r[torch.arange(len(r), device=r.device), :, column]
            v = v/a.norm(dim=(1, 2))[:, None].clamp_min(1.e-30)
        q = torch.cat((q, normalize(v, q)), dim=1)
    return q


def required(q: torch.Tensor, a: torch.Tensor, fraction: float = .95) -> torch.Tensor:
    """Return [B] smallest rank meeting the energy goal, capped by the available axes."""
    if not 0. < fraction <= 1.:
        raise ValueError("Expected a retained energy fraction in (0,1]")
    goal = fraction*a.square().sum((1, 2))
    cumulative = (q@a).square().sum(2).cumsum(1)
    return 1+(cumulative[:, :-1] < goal[:, None]*(1.-1.e-12)).sum(1)


@dataclass(frozen=True)
class Planes:
    """Selected orthonormal time directions plus no long-lived learning state."""
    q: torch.Tensor
    rank: torch.Tensor

    def active(self) -> torch.Tensor:
        return torch.arange(self.q.shape[1], device=self.q.device)[None, :] < self.rank[:, None]

    def rows(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self.active()
        return (self.q@x.double())[mask], (self.q@a.double())[mask]


@torch.no_grad()
def directions(delta: torch.Tensor, motion: torch.Tensor, scale: float) -> dict[str, Planes]:
    """Generate predeclared time projections using first-solve images and actions only."""
    if (delta.ndim != 3 or delta.shape[1] != 5 or motion.shape != (*delta.shape[:2], 2)
            or not math.isfinite(scale) or scale <= 0.):
        raise ValueError("Need [B,5,D], [B,5,2] and a positive physical scale")
    aligned(delta, motion)
    x, a = delta.double(), motion.double()
    joint = torch.cat((x/math.sqrt(x.shape[2]), a/(5.*math.sqrt(2.)*scale)), dim=2)
    q = completed(joint, a, "ring")
    count = required(q, a)
    ones = torch.ones_like(count)
    u = command_span(x, a)
    eye = torch.eye(5, device=x.device, dtype=x.dtype).expand(len(x), -1, -1)
    results = dict(adaptive=Planes(q, count), single=Planes(q, ones),
                   two=Planes(q, 2*ones), three=Planes(q, 3*ones),
                   rolled=Planes(q, count.roll(len(count)//2)),
                   action_matched=Planes(u, count), action_two=Planes(u, 2*ones), full=Planes(eye, 5*ones))
    for mode in ("swap", "sum", "endpoint", "recurrent"):
        other = completed(joint, a, mode)
        results[mode] = Planes(other, required(other, a))
    return {name: results[name] for name in MODES}

"""Streaming regularized readouts coupling adjacent visual prediction horizons."""
from __future__ import annotations

import math
from typing import Sequence

import torch

from .actor_metric import ActorMetric
from .arrival_memory import OnlineFit, aligned


class MotionLink:
    """Collect a single pair of horizons without keeping episode features."""

    def __init__(self, *, coupled: bool = True):
        self.coupled = coupled
        self.stats = OnlineFit()
        self.widths: tuple[int, int] | None = None
        self.energy: torch.Tensor | None = None

    @torch.no_grad()
    def observe(self, left: torch.Tensor, right: torch.Tensor, before: torch.Tensor,
                after: torch.Tensor, reached: torch.Tensor) -> None:
        """Update on rows reaching both times. Inputs [B,P,D], [B,Q,D], twice [B,D] and [B]."""
        if (left.ndim != 3 or right.ndim != 3 or min(left.shape[1], right.shape[1]) < 1 or
                before.shape != left[:, 0].shape or after.shape != right[:, 0].shape or
                before.shape != after.shape or reached.shape != (len(left),) or
                reached.device != left.device or reached.dtype != torch.bool):
            raise ValueError("Expected two aligned prefixes and a Boolean arrival mask")
        widths = (left.shape[1], right.shape[1])
        if self.widths not in (None, widths):
            raise ValueError("Changed widths across observations")
        if not reached.any():
            return
        a, b, r, s = (t[reached] for t in (left, right, before, after))
        aligned(a, b, r, s)
        y = s.double()-r.double()
        if self.coupled:
            self.stats.observe(torch.cat((-a, b), dim=1).double(), y)
        else:
            # Orthogonal output blocks preserve the individual squared errors
            # and their column norms, omitting all cross terms between times.
            left_block = torch.cat((a, torch.zeros_like(a)), dim=2)
            right_block = torch.cat((torch.zeros_like(b), b), dim=2)
            self.stats.observe(torch.cat((left_block, right_block), dim=1).double(),
                               torch.cat((r, s), dim=1).double())
        self.widths = widths
        e = y.square().sum()
        self.energy = e if self.energy is None else self.energy+e

    @property
    def nbytes(self) -> int:
        """Numeric payload, including count but excluding tensor and Python object overhead."""
        return self.stats.nbytes + 8*int(self.energy is not None)


@torch.no_grad()
def solve(fits: Sequence[ActorMetric], links: Sequence[MotionLink],
          strength: float = 1.) -> tuple[torch.Tensor | None, ...]:
    """Fit one normalized visual, motor and adjacent-motion loss per available block."""
    if not (fits and len(links) == len(fits)-1 and math.isfinite(strength) and strength >= 0):
        raise ValueError("Invalid motion loss or horizon count")
    ridge = fits[0].visual.ridge
    widths = []
    for fit in fits:
        if ridge != fit.visual.ridge or ridge != fit.motor.ridge:
            raise ValueError("Use one regularization strength for all columns")
        widths.append(0 if fit.visual.gram is None else len(fit.visual.gram))
    for i, link in enumerate(links):
        if link.stats.count and (link.widths != tuple(widths[i:i+2]) or
                                 link.stats.count > min(f.visual.count for f in fits[i:i+2])):
            raise ValueError("Motion samples inconsistent with single-horizon evidence")
    total = sum(widths)
    if not total:
        return (None,)*len(fits)
    reference = next(f.visual.gram for f in fits if f.visual.gram is not None)
    system = OnlineFit(ridge)
    system.gram = reference.new_zeros(total, total)
    system.rhs = reference.new_zeros(total)

    def add(offset: int, stat: OnlineFit, energy: torch.Tensor | None, scale: float) -> None:
        if not stat.count or not scale or energy is None or not energy.item():
            return
        sl = slice(offset, offset+len(stat.gram))
        system.gram[sl, sl] += scale*(stat.gram/energy)
        system.rhs[sl] += scale*(stat.rhs/energy)

    offset = 0
    for i, fit in enumerate(fits):
        add(offset, fit.visual, fit.visual_energy, 1.)
        add(offset, fit.motor, fit.motor_energy, 1.)
        if i < len(links):
            add(offset, links[i].stats, links[i].energy, strength)
        offset += widths[i]
    coeffs = system.coefficients()
    return tuple(x if len(x) else None for x in coeffs.split(widths))


def action_and_endpoint(fits: Sequence[ActorMetric], links: Sequence[MotionLink],
                        strength: float = 1.) -> tuple[torch.Tensor | None, ...]:
    """Use a separate system for the terminal diagnostic. It cannot alter any action."""
    if len(fits) < 2 or fits[-1].motor.count:
        raise ValueError("Expected a terminal visual target without an action target")
    active = solve(fits[:-1], links[:-1], strength)
    return (*active, solve(fits, links, strength)[-1])

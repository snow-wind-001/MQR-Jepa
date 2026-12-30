"""Causal release of a second JEPA action revision from the first observed response."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _compatible(*rows: torch.Tensor) -> None:
    first = rows[0]
    if any(t.shape != first.shape or t.device != first.device or not t.is_floating_point()
           or not torch.isfinite(t).all() for t in rows):
        raise ValueError("Incompatible or nonfinite proposal")


@dataclass(frozen=True)
class Evidence:
    """One score per live slot, in the squared units of the frozen visual representation."""
    motion: torch.Tensor
    progress: torch.Tensor
    work: torch.Tensor

    @property
    def accept(self) -> torch.Tensor:
        return (self.work > 0) & (self.motion > 0) & (self.progress > 0)

    def apply(self, nominal: torch.Tensor, revised: torch.Tensor) -> torch.Tensor:
        """Mask only the proposal. Keep the original live batch for both actor and predictor."""
        _compatible(nominal, revised)
        if (nominal.ndim != 3 or nominal.size(1) != 5 or not nominal.size(2) or nominal.size(2) % 5
                or nominal.dtype != revised.dtype or self.motion.shape != (len(nominal),)
                or self.motion.device != nominal.device):
            raise ValueError("Expected aligned [live,5,5*A] plans")
        return torch.where(self.accept[:, None, None], revised, nominal)


@dataclass(frozen=True)
class Commitment:
    """Freeze first-solve data before acting. No outcomes, IDs or cross-slot estimates."""
    initial: torch.Tensor
    end: torch.Tensor
    goal: torch.Tensor
    work: torch.Tensor

    @classmethod
    @torch.no_grad()
    def store(cls, initial: torch.Tensor, end: torch.Tensor, goal: torch.Tensor,
              nominal: torch.Tensor, revised: torch.Tensor, gradient: torch.Tensor) -> Commitment:
        """Store [B,D] visual endpoints and projected work from [B,5,5*A] planner tensors."""
        _compatible(initial, end, goal)
        _compatible(nominal, revised, gradient)
        if (initial.ndim != 2 or not initial.numel() or nominal.ndim != 3
                or nominal.shape[:2] != (len(initial), 5) or nominal.size(2) % 5
                or not nominal.size(2) or nominal.device != initial.device):
            raise ValueError("Expected three visual endpoints and a five-block control")
        delta = revised.double() - nominal.double()
        work = -(gradient.double() * delta).sum((1, 2))
        if not torch.isfinite(work).all():
            raise ValueError("Nonfinite projected work")
        return cls(initial.clone(), end.clone(), goal.clone(), work)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.initial, self.end, self.goal, self.work))

    @torch.no_grad()
    def observe(self, arrival: torch.Tensor, slots: list[int]) -> Evidence:
        """At the only replanning boundary, compare motion and projected first-order gain."""
        if (not slots or any(type(i) is not int for i in slots) or slots != sorted(set(slots))
                or slots[0] < 0 or slots[-1] >= len(self.initial)):
            raise ValueError("Require strictly increasing live slot indices")
        x, p, g = (t[slots].double() for t in (self.initial, self.end, self.goal))
        _compatible(x, arrival)
        y = arrival.double()
        work = self.work[slots]
        motion = ((y - x).square() - (y - p).square()).sum(1)
        progress = 2 * ((y - p) * (g - p)).sum(1) - work
        _compatible(motion, progress, work)
        return Evidence(motion, progress, work)

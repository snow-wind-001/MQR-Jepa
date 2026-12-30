"""Two successive Direct solves with the same JEPA and temporal action metric.

No domain ID, reward, dynamics state, previous episode or expert tail enters
the controller. A variant specifies the metric before and after replanning,
and how to use one real observation at the boundary between the two solves.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import temporal_trust as trust


@dataclass(frozen=True)
class Variant:
    first: str
    second: str
    feedback: str = "off"

    def __post_init__(self) -> None:
        plans = ("direct", *trust.MODES)
        if (self.first not in plans or self.second not in plans or self.feedback not in trust.FEEDBACK
                or (self.feedback != "off" and (self.first in ("direct", "none", "constant")
                                               or self.second == "direct"))):
            raise ValueError("Incompatible feedback or temporal metric")


VARIANTS = {
    "direct": Variant("direct", "direct"),
    "first_adjoint": Variant("none", "direct"),
    "adjoint": Variant("none", "none"),
    "constant": Variant("constant", "constant"),
    **{m: Variant(m, m, "learn") for m in ("instant", "sum", "full", "lag", "swap", "ring")},
    "first_ring": Variant("ring", "direct"),
    "ring_adjoint": Variant("ring", "none"),
    "ring_feedback": Variant("ring", "none", "learn"),
    "ring_off": Variant("ring", "ring"),
    "ring_negative": Variant("ring", "ring", "negative"),
    "ring_fixed": Variant("ring", "ring", "fixed"),
}


def store(path: trust.Path, variant: Variant) -> trust.Episode | None:
    """Freeze the nominal endpoint before the first action, not a post-hoc rollout."""
    return trust.Episode.store(path, variant.first) if variant.feedback != "off" else None


def decide(path: trust.Path, goal: torch.Tensor, leaves: list[torch.Tensor], variant: Variant, *,
           previous: trust.Episode | None = None, slots: list[int] | None = None,
           retain_graph: bool = False) -> trust.Plan | None:
    """Update [B,5,5*A] proposals once. None means the Direct proposal is delivered unchanged."""
    second = slots is not None
    metric = variant.second if second else variant.first
    feedback = variant.feedback if second else "off"
    if (second and (not slots or sorted(set(slots)) != slots or slots[0] < 0
                    or len(slots) != len(path.start))):
        raise ValueError("Misaligned second solve")
    if ((previous is not None) != (feedback != "off")
            or previous is not None and previous.mode != variant.first):
        raise ValueError("Unexpected or missing episode key")
    if metric == "direct":
        return None
    backward = trust.derivative(path, goal, leaves, previous, slots if previous is not None else None,
                                feedback, retain_graph=retain_graph)
    return trust.apply(path, backward, metric)

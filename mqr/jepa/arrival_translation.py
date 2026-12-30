"""One causal, shared readout shift for all imagined steps in a replanning call."""
from __future__ import annotations

import math

import torch

from .actor_metric import ActorMetric
from .arrival_memory import OnlineFit, Path, Prior, aligned, directions

MODES = ("ring", "swap", "sum", "fifo", "endpoint_key", "plain", "no_history",
         "wrong_feedback", "no_action")


def basis(prefix: Path, first: Path | None, mode: str, *, transverse: bool = False) -> torch.Tensor:
    """Get [B,P,D] features after one imagined block, matching a previously executed full plan."""
    if mode not in MODES or prefix.issued.shape[1] != 1:
        raise ValueError("Expected a known method and exactly one imagined block")
    if mode == "no_history":
        vectors = directions(prefix, "no_feedback")
    else:
        if first is None or first.issued.shape[1] != 5 or prefix.start.shape != first.start.shape:
            raise ValueError("Expected the matching first solve")
        if mode == "plain":
            vectors = torch.stack((prefix.displacement, prefix.endpoint, prefix.start-first.endpoint,
                                   first.displacement), dim=1)
        else:
            prior = Prior.store(first, mode)
            vectors = directions(prefix, mode, prior)
            extra = prior.key[:, None] if mode != "fifo" else first.steps
            vectors = torch.cat((vectors, extra), dim=1)
    aligned(prefix.start, vectors)
    if not transverse:
        return vectors
    # The first column equals the reference displacement. Drop it rather than
    # fitting a nearly-zero rounding error with relative column regularization.
    d = prefix.displacement.double()[:, None]
    x = vectors[:, 1:].double()
    c = (d*x).sum(2, keepdim=True)/d.square().sum(2, keepdim=True).clamp_min(1.e-30)
    return (x-d*c).to(vectors)


def offset(features: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    """Return a single [B,D] translation. No data means no shift."""
    if features.ndim != 3 or not features.shape[1]:
        raise ValueError("Require a nonempty direction set")
    if weights is None:
        return torch.zeros_like(features[:, 0])
    if weights.shape != (features.shape[1],) or not torch.isfinite(weights).all():
        raise ValueError("Unexpected translation coefficients")
    return (features*weights.to(features)[None, :, None]).sum(1)


class SharedShift:
    """One mixed normal equation built from disjoint per-horizon measurements."""

    def __init__(self, ridge: float = .05):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Require positive finite regularization")
        self.ridge = ridge
        self.blocks = [ActorMetric(ridge) for _ in range(4)]

    def observe(self, k: int, vectors: torch.Tensor, error: torch.Tensor, live: torch.Tensor,
                jac: torch.Tensor | None = None, action_error: torch.Tensor | None = None) -> None:
        """Write reached rows at k=1,...,4. The final diagnostic is never written."""
        if k not in (1, 2, 3, 4):
            raise ValueError("Only actionable horizons are used for fitting")
        for block in self.blocks:
            if block.visual.count and (vectors.ndim != 3 or vectors.shape[1] != len(block.visual.gram)):
                raise ValueError("A shared readout requires a common width")
        self.blocks[k-1].observe(vectors, error, live, jac, action_error)

    @torch.no_grad()
    def coefficients(self) -> torch.Tensor | None:
        """Normalize each observed visual or motor task before sharing a single solution."""
        system = OnlineFit(self.ridge)
        for block in self.blocks:
            for stat, energy in ((block.visual, block.visual_energy), (block.motor, block.motor_energy)):
                if not stat.count or energy is None or not energy.item():
                    continue
                g, v = stat.gram/energy, stat.rhs/energy
                system.gram = g if system.gram is None else system.gram+g
                system.rhs = v if system.rhs is None else system.rhs+v
        return system.coefficients() if system.gram is not None else None

    @property
    def nbytes(self) -> int:
        return sum(block.nbytes for block in self.blocks)

"""Variance-scaled novelty using the same stored slot signatures and counts."""
from __future__ import annotations

import numpy as np

from .visual_slots import ReadoutSlot, VisualBank

EVIDENCE = ("max", "average", "image", "error", "concatenated")


def next_distance(x: np.ndarray, center: np.ndarray, n: int) -> float:
    """Squared distance divided by expected next-sample distance on the unit sphere."""
    if n < 2 or center.shape != x.shape or x.ndim!=1:
        raise ValueError("Need two observations and matching vectors")
    radius = max(1e-8, (1.-center@center) * (n+1) / (n-1))
    return float(np.sum(np.square(x-center))/radius)


class ScaledSlot(ReadoutSlot):
    def __init__(self, dim: int, score: str):
        super().__init__(dim, dim if score in ("image", "error") else dim*2)
        self.score = score

    def match(self, key: np.ndarray) -> tuple[float, float]:
        if self.count < 4:
            return float("inf"), 0.
        c = self.signature_sum / self.count
        if self.score in ("image", "error", "concatenated"):
            return next_distance(key, c, self.count), 3.
        # Joint unit signatures have two equal-energy halves. Recover the
        # original unit vectors before estimating their separate dispersion.
        channels = [next_distance(x,y,self.count) for x,y in zip(
            np.split(key*np.sqrt(2.),2),np.split(c*np.sqrt(2.),2))]
        return (max(channels) if self.score=="max" else sum(channels)/2.), 3.


class ScaledBank(VisualBank):
    def __init__(self, dim: int, score: str = "max", *, limit: int = 4, reserve: bool = False):
        if score not in EVIDENCE:
            raise ValueError("Unknown evidence")
        self.score = score
        style = score if score in ("image","error") else "joint"
        super().__init__(dim, style, limit=limit, reserve=reserve)

    def new_slot(self) -> ScaledSlot:
        return ScaledSlot(self.dim, self.score)

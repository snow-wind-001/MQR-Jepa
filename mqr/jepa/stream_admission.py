"""Online clustering and delayed local admission from observations only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Region:
    center: np.ndarray
    seen: int = 0
    last: int = -1
    status: str = "collect"
    support: list = field(default_factory=list)
    validation: list = field(default_factory=list)


def choose(errors: dict, allow_growth: bool) -> str:
    """Pay a relative 0.5% margin for a readout, another 1% for a ring.

    Scores are on fresh logged transitions and terminal outcomes, not
    counterfactual control rewards. An absolute Brier guard limits regression.
    """
    choices = ("keep", "readout", "grow")
    if set(errors) != set(choices) or any(
            not np.isfinite([v["objective"], v["brier"]]).all() or v["objective"] < 0
            or not 0 <= v["brier"] <= 1 for v in errors.values()):
        raise ValueError("Expected finite prequential losses")
    best = "keep"
    for name in choices[1:3 if allow_growth else 2]:
        margin = .005 if name == "readout" else .01
        if (errors[name]["brier"] <= errors["keep"]["brier"] + .01
                and errors[name]["objective"] < (1-margin)*errors[best]["objective"]):
            best = name
    return best


class StreamAdmission:
    """Batch-causal nearest-prototype discovery. No labels, segment IDs or clock input.

    Prototypes do not move. The first qualifying support packet trains two
    alternatives. Later packets alone can admit them. One decision per region.
    """

    def __init__(self, radius: float = .25, capacity: int = 12,
                 support: int = 6, validation: int = 4):
        if not np.isfinite(radius) or radius <= 0 or min(capacity, support, validation) < 1:
            raise ValueError("Invalid discovery settings")
        self.radius, self.capacity = radius, capacity
        self.support, self.validation = support, validation
        self.regions: list[Region] = []
        self.batch = 0
        self.pending = None

    def _nearest(self, key: np.ndarray) -> int:
        if not self.regions:
            return -1
        d = np.linalg.norm(np.stack([r.center for r in self.regions]) - key, axis=1)
        j = int(d.argmin())
        return j if d[j] <= self.radius else -1

    def begin(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return committed routes and first-packet revisits before feedback."""
        if self.pending is not None:
            raise RuntimeError("Pending batch")
        x = np.array(keys, dtype=np.float64, copy=True)
        if x.ndim != 2 or x.shape[1] != 16 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite probe states [N,16]")
        routes = np.array([self._nearest(key) for key in x])
        revisit = np.array([i >= 0 and self.regions[i].last < self.batch-1 for i in routes])
        self.pending = (x, routes.copy())
        return routes, revisit

    def finish(self, completed: list, train, validate) -> list[dict]:
        """Consume completed rows, then train or decide. Never use one batch for both."""
        if self.pending is None or len(completed) != len(self.pending[0]):
            raise RuntimeError("No matching pre-action batch")
        keys, routes = self.pending
        visits = set()
        for key, route, record in zip(keys, routes, completed, strict=True):
            i = int(route) if route >= 0 else self._nearest(key)
            if i < 0:
                if len(self.regions) >= self.capacity:
                    continue
                i = len(self.regions)
                self.regions.append(Region(key.copy()))
            visits.add(i)
            r = self.regions[i]
            r.seen += 1
            r.last = self.batch
            if r.status == "collect" and len(r.support) < self.support:
                r.support.append(record)
            elif r.status == "trial" and len(r.validation) < self.validation:
                r.validation.append(record)
        events = []
        for i in sorted(visits):
            r = self.regions[i]
            if r.status == "collect" and len(r.support) == self.support:
                train(i, r.support)
                r.support = []
                r.status = "trial"
                events.append(dict(batch=self.batch, region=i, event="trial"))
            elif r.status == "trial" and len(r.validation) == self.validation:
                scores = validate(i, r.validation)
                r.status = choose(scores, True)
                r.validation = []
                events.append(dict(batch=self.batch, region=i, event=r.status,
                                   limited=choose(scores, False), scores=scores))
        self.batch += 1
        self.pending = None
        return events

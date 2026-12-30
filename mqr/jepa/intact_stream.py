"""Causal, task-blind SO(2) compensation across completed E1 development batches.

Each solve receives the same heading prior within a batch. The only evidence
supplied to the learner is a set of inverse-turn estimates from actual t=25
observations in finished trials. No environment label, time schedule, reward
or privileged physical state is part of this interface. A heading is exactly
representable by a scalar. The bank is a reuse experiment, not a test of
whether an orthogonal parameterization is uniquely necessary.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class HeadingConfig:
    """Conservative unlabeled change detection. All angular values are radians."""

    rule: str
    min_evidence: int = 4
    min_turn: float = 0.06
    agreement: float = 2 / 3
    max_heading: float = math.pi / 3
    match_radius: float = 0.15
    capacity: int = 4

    def __post_init__(self) -> None:
        if (self.rule not in ("off", "replace", "ema", "bank") or self.min_evidence <= 0
                or not 0 < self.min_turn < self.match_radius < self.max_heading < math.pi/2
                or not .5 < self.agreement <= 1 or self.capacity < 2):
            raise ValueError("Invalid heading learner")


def _phasor(angle: float) -> tuple[float, float]:
    return math.cos(angle), math.sin(angle)


class HeadingMemory:
    """Allocate a prototype, refine the active one or recall a dormant one unchanged."""

    def __init__(self, cfg: HeadingConfig):
        self.cfg = cfg
        self._vectors = [_phasor(0.)]
        self._updated = [0]
        self._used = [0]
        self._active = 0
        self._round = 0
        self._pending = False

    @property
    def heading(self) -> float:
        u, v = self._vectors[self._active]
        return math.atan2(v, u)

    def _snapshot(self) -> dict:
        return {"slot": self._active, "heading": self.heading, "count": len(self._vectors),
                "version": self._updated[self._active], "vectors": [list(z) for z in self._vectors],
                "versions": self._updated.copy(), "last_used": self._used.copy()}

    def begin(self) -> dict:
        """Latch pre-batch state. No subsequent batch can start until finish is called."""
        if self._pending:
            raise RuntimeError("Complete the pending batch before predicting the next one")
        self._pending = True
        return self._snapshot()

    def finish(self, corrections: list[float]) -> dict:
        """Update only after executing all plans, using reliable surviving slots."""
        if not self._pending:
            raise RuntimeError("Begin a batch first")
        a = np.asarray(corrections, dtype=np.float64)
        if a.ndim != 1 or not np.isfinite(a).all() or np.any(np.abs(a) > math.pi):
            raise ValueError("Expected a finite vector of wrapped residual angles")
        self._round += 1
        self._used[self._active] = self._round
        self._pending = False
        cfg = self.cfg
        turn = float(np.median(a)) if a.size else 0.
        mad = float(np.median(np.abs(a-turn))) if a.size else 0.
        agree = float((a*turn > 0).mean()) if a.size else 0.
        consistent = (len(a) >= cfg.min_evidence and agree >= cfg.agreement and
                      abs(turn) > max(cfg.min_turn, 1.4826*mad/math.sqrt(max(1, len(a)))))
        operation = "hold"
        if consistent and cfg.rule != "off":
            delta = turn * (.5 if cfg.rule == "ema" else 1.)
            proposal = float(np.clip(self.heading+delta, -cfg.max_heading, cfg.max_heading))
            if cfg.rule == "bank":
                operation = self._route(proposal)
            else:
                self._store(0, proposal)
                operation = cfg.rule
        return {"evidence": len(a), "median": turn, "mad": mad, "agreement": agree,
                "consistent": consistent, "operation": operation, "after": self._snapshot()}

    def _store(self, slot: int, heading: float) -> None:
        self._active = slot
        self._vectors[slot] = _phasor(heading)
        self._updated[slot] = self._round

    def _route(self, target: float) -> str:
        # The prior is bounded within one semicircle, so geodesic distances
        # reduce to absolute angular differences on this interval.
        headings = [math.atan2(s, c) for c, s in self._vectors]
        gaps = np.abs(np.asarray(headings)-target)
        slot = int(gaps.argmin())
        if gaps[slot] < self.cfg.match_radius:
            if slot != self._active:
                # The previously used prototype must survive until the first
                # prediction after retrieval. Do not refit it on this support.
                self._active = slot
                return "recall"
            if slot == 0:
                return "hold_origin"
            self._store(slot, (self.heading + target)/2)
            return "refine"
        if len(self._vectors) < self.cfg.capacity:
            self._active = len(self._vectors)
            self._vectors.append(_phasor(target))
            self._updated.append(self._round)
            self._used.append(0)
            return "allocate"
        # Never evict the origin. Prefer an inactive least recently used slot.
        candidates = [i for i in range(1, len(self._vectors)) if i != self._active]
        victim = min(candidates, key=self._used.__getitem__) if candidates else self._active
        self._store(victim, target)
        self._used[victim] = 0
        return "recycle"


def turn_plan(plan: torch.Tensor, heading: float, mean, scale) -> torch.Tensor:
    """Turn [B,5,10] around physical zero. Never mix time steps or coordinates."""
    if (plan.ndim != 3 or plan.shape[1:] != (5, 10) or not math.isfinite(heading)
            or not plan.is_floating_point()):
        raise ValueError("Expected a finite heading and two-axis Direct commands")
    if heading == 0.:
        return plan
    mu = torch.as_tensor(mean, dtype=plan.dtype, device=plan.device)
    std = torch.as_tensor(scale, dtype=plan.dtype, device=plan.device)
    if (mu.shape != (2,) or std.shape != (2,) or not torch.isfinite(mu).all()
            or not torch.isfinite(std).all() or not (std > 0).all()):
        raise ValueError("Invalid physical action statistics")
    c, s = _phasor(heading)
    raw = plan.reshape(len(plan), 25, 2)*std+mu
    x, y = raw.unbind(-1)
    turned = torch.stack((x*c-y*s, x*s+y*c), dim=-1)
    return ((turned-mu)/std).reshape_as(plan)


def query_heading(snapshot: dict, estimated: float, valid: bool, access: str,
                  radius: float) -> tuple[int, float]:
    """Query a frozen *earlier* bank with one current slot's own feedback.

    Return the retrieved index (-1 means no match) and additional rotation
    on top of the within-episode correction. No other live slot is read.
    """
    if access not in ("bank", "active", "origin") or radius <= 0 or not math.isfinite(estimated):
        raise ValueError("Invalid retrieval request")
    if not valid:
        return -1, 0.
    choices = {"origin": [0], "active": sorted({0, snapshot["slot"]}),
               "bank": range(snapshot["count"])}[access]
    angles = [math.atan2(s, c) for c, s in snapshot["vectors"]]
    k = min(choices, key=lambda i: abs(angles[i]-estimated))
    correction = angles[k]-estimated
    if abs(correction) >= radius:
        return -1, 0.
    return k, correction if abs(correction) > 1e-6 else 0.

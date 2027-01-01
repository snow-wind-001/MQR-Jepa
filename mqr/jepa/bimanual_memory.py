"""Action-conditioned orientation memory for the dual-arm transfer probe.

The target is a fixed unit-circle embedding of measured final orientation.
The arm macro supplies the task key. Acquisition and carry are distinct writes.
The rigid rotation prior is shared, including by the no-learning control.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch

from .interaction_ring import HistoryRing

# Each example is (input direction, executed relative command, measured result).
Example = tuple[float, float, float]


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def rotate(x: np.ndarray, angle: float) -> np.ndarray:
    c, s = unit(angle)
    return np.array([c*x[0] - s*x[1], s*x[0] + c*x[1]])


@dataclass
class Alignment:
    """Frozen 8D Givens cell and its fitted [8,2] projection, or a 2-number cache."""
    cell: HistoryRing | None
    weights: np.ndarray

    @classmethod
    def empty(cls, seed: int, cache: bool = False) -> Alignment:
        cell = None if cache else HistoryRing(3, 8, seed).double().requires_grad_(False)
        return cls(cell, np.zeros((1 if cache else 8, 2)))

    def features(self, yaw: float) -> np.ndarray:
        if self.cell is None:
            return np.ones(1)
        x = torch.tensor([[[*unit(yaw), 0.], [0., 0., 1.]]], dtype=torch.float64)
        return self.cell(x)[0].numpy()

    def correction(self, yaw: float) -> np.ndarray:
        return self.features(yaw) @ self.weights

    def fit(self, samples: Sequence[Example], parent: Alignment | None = None,
            device: str = "cuda:0") -> None:
        """Fit the residual of R(yaw+action)([1,0]+Wh) against final unit vectors.

        Orthogonality lets us express this regression in the local frame.
        Only completed episodes may be passed here. No success label is used.
        """
        if not samples or not np.isfinite(samples).all():
            raise ValueError("Need finite observed transitions")
        h = np.stack([self.features(y) for y, _, _ in samples])
        targets = np.stack([unit(final-y-a) - unit(0.) -
                            (parent.correction(y) if parent is not None else 0.)
                            for y, a, final in samples])
        x, t = (torch.as_tensor(arr, device=device) for arr in (h, targets))
        reg = torch.eye(x.shape[1], device=device, dtype=x.dtype) * .005
        self.weights = torch.linalg.solve(x.T @ x + reg, x.T @ t).cpu().numpy()


class TurnBank:
    """A shared prior with optional task-keyed expansion after forward validation."""

    def __init__(self, mode: str, source: Sequence[Example], device: str = "cuda:0"):
        if mode not in ("grow", "cache", "single", "frozen", "geometry", "fixed"):
            raise ValueError(mode)
        self.mode, self.device = mode, device
        self.base = Alignment.empty(870)
        self.base.fit(source, device=device)
        self.slots: dict[str, Alignment] = {}
        if mode == "fixed":
            self.slots = {k: Alignment.empty(871) for k in ("letters", "stack", "rod", "cube")}

    def predict(self, task: str, yaw: float, action: float,
                candidate: Alignment | None = None) -> np.ndarray:
        """Predicted [cos,sin] orientation at release, including a known rigid prior."""
        v = unit(0.)
        if self.mode != "geometry":
            v += self.base.correction(yaw)
        local = candidate if candidate is not None else self.slots.get(
            "*" if self.mode == "single" else task)
        if local is not None:
            v += local.correction(yaw)
        return rotate(v, yaw + action)

    def turn(self, task: str, yaw: float) -> float:
        """Closed-form maximizer of cosine similarity to the upright embedding."""
        x, y = self.predict(task, yaw, 0.)
        return -math.atan2(y, x)

    def admit(self, task: str, support: Sequence[Example],
              future: Sequence[Example]) -> dict:
        """Use disjoint later episodes to decide whether to keep a candidate."""
        if not future:
            raise ValueError("Need forward evaluation")
        trial = Alignment.empty(871, cache=self.mode == "cache")
        trial.fit(support, self.base, self.device)

        def loss(alt: Alignment | None) -> float:
            return float(np.mean([np.sum((self.predict(task, y, a, alt)-unit(f))**2)
                                  for y, a, f in future]))

        old, new = loss(None), loss(trial)
        accept = (self.mode not in ("frozen", "geometry") and
                  old > 2-2*math.cos(math.radians(3)) and new < .5*old)
        if accept:
            self.slots["*" if self.mode == "single" else task] = trial
        return dict(before=old, after=new, accepted=accept, allocated=len(self.slots))


def replay_policy(report: dict, key: str):
    """Reconstruct the deployed growth arm, including the input perturbation."""
    if report["mode"] != "grow":
        raise ValueError("Only for the growth checkpoint")
    base = Alignment.empty(870)
    base.weights = np.asarray(report["base"])
    branch = Alignment.empty(871)
    if key in report["slots"]:
        branch.weights = np.asarray(report["slots"][key])
    offset = math.radians(report["bias_deg"][key])

    def turn(yaw: float) -> float:
        y = yaw + offset
        v = rotate(unit(0.) + base.correction(y) + branch.correction(y), y)
        return -math.atan2(v[1], v[0])

    return turn


class BlindAlignment:
    """Causal routing from the previous episode only. No scene or boundary input.

    On an unexpected result, retrieve a validated head or stage a candidate.
    An unconfirmed head is only evaluated in shadow on the next episode.
    """
    def __init__(self, source: Sequence[Example], mode: str = "ring", device: str = "cuda:0"):
        if mode not in ("ring", "cache", "replace", "immediate", "frozen"):
            raise ValueError(mode)
        self.mode, self.device = mode, device
        self.base = Alignment.empty(870)
        self.base.fit(source, device=device)
        self.heads = [Alignment.empty(871)]
        self.active = 0
        self.pending: Alignment | None = None

    def _forecast(self, h: Alignment, y: float, a: float) -> np.ndarray:
        return rotate(unit(0.) + self.base.correction(y) + h.correction(y), y+a)

    def turn(self, y: float) -> float:
        x, v = self._forecast(self.heads[self.active], y, 0.)
        return -math.atan2(v, x)

    def feedback(self, data: Sequence[Example]) -> dict:
        if not data:
            raise ValueError("Missing post-release readings")

        def cost(h: Alignment) -> float:
            return float(np.mean([np.sum((self._forecast(h, y, a)-unit(f))**2)
                                  for y, a, f in data]))

        errors = [cost(h) for h in self.heads]
        best = int(np.argmin(errors))
        threshold = 2.-2.*math.cos(math.radians(3.))
        before = self.active
        decision = "keep"
        if self.mode != "frozen" and errors[self.active] >= threshold:
            if errors[best] < threshold and self.mode not in ("replace", "immediate"):
                self.active = best
                self.pending = None
                decision = "recall"
            elif self.pending is not None and cost(self.pending) < min(threshold, errors[best]*.5):
                if self.mode == "replace":
                    self.heads = [self.pending]
                else:
                    self.heads.append(self.pending)
                self.active = len(self.heads)-1
                self.pending = None
                decision = "admit"
            else:
                self.pending = Alignment.empty(871, cache=self.mode in ("cache", "immediate"))
                self.pending.fit(data, self.base, self.device)
                decision = "stage"
                if self.mode == "immediate":
                    self.heads = [self.pending]
                    self.pending = None
                    decision = "update"
        else:
            self.pending = None
        return dict(before=before, after=self.active, action=decision,
                    prediction_sse=errors[before], slots=len(self.heads)-1)

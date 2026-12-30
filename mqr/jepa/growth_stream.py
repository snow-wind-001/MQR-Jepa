"""Prequential JEPA endpoint calibration with one held-out candidate ring at a time.

The first true image after the plan can score a prior prediction. It never
trains the controller used to choose actions in the same batch. An accepted
ring is visible only on the next read, with no replay of prior batches.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import CommandFit, aligned, rotate
from .signed_control import distribute
from .signed_stream import FirstSolve

GAINS = (1., .25, 2.)
MODES = ("ring", "swap", "sum", "fifo")
ARMS = ("frozen", "dynamic", "masked", "basic", "two", "three", "swap", "sum", "fifo",
        "signed", "predicted", "first", "complete")
BASE = 3  # displacement, last change, first ring


@dataclass(frozen=True)
class Plan:
    """A nominal Direct solve without observations of what happened after execution."""
    start: torch.Tensor
    path: torch.Tensor
    physical: torch.Tensor
    scale: float

    def __post_init__(self) -> None:
        if (self.start.ndim != 2 or self.path.shape != (len(self.start), 5, self.start.shape[1])
                or self.physical.shape != (len(self.start), 25, 2)
                or not math.isfinite(self.scale) or self.scale <= 0.):
            raise ValueError("Expected [B,D] starts and five aligned blocks")
        aligned(self.start, self.path, self.physical)

    def rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((self.start[:, None], self.path), dim=1).double().diff(dim=1)
        a = self.physical.double().reshape(len(x), 5, 5, 2).sum(2)
        return x, a


@dataclass(frozen=True)
class Metric:
    """Joint latent and action-space inner product for one batch."""
    w: torch.Tensor
    scale: float

    def __post_init__(self) -> None:
        if (self.w.ndim != 2 or self.w.shape[-1] != 2 or self.w.dtype != torch.float64
                or not math.isfinite(self.scale) or self.scale <= 0.):
            raise ValueError("Expected a real D by 2 double-precision decoder and positive scale")
        aligned(self.w)

    def parts(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return [B,...,2] terms. The sum equals the per-row joint inner product."""
        return torch.stack(((x*y).mean(-1), ((x@self.w)*(y@self.w)).mean(-1)/(5.*self.scale)**2), -1)

    def dot(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.parts(x, y).sum(-1)

    def anchor(self, plan: Plan) -> torch.Tensor:
        """A minimum-Euclidean-norm displacement correction consistent with commanded motion."""
        z = plan.path[:, -1].double()
        error = plan.physical.double().sum(1)-(z-plan.start.double())@self.w
        return z + error@torch.linalg.pinv(self.w)


def ring_vectors(x: torch.Tensor, u: torch.Tensor, scale: float, mode: str, number: int) -> list[torch.Tensor]:
    """Produce one or more [B,D] directions, without reading any measured frame."""
    if mode not in MODES or not 1 <= number <= (4 if mode == "fifo" else len(GAINS)):
        raise ValueError("Invalid trajectory memory")
    if mode == "fifo":
        return list(x[:, :number].unbind(1))
    d = x.shape[2]
    joint = torch.cat((x/math.sqrt(d), u/(5.*math.sqrt(2.)*scale)), 2)
    order = (0, 2, 1, 3, 4) if mode == "swap" else range(5)
    result = []
    for gain in GAINS[:number]:
        steps = joint*gain
        if mode == "sum":
            h = (steps*torch.rsqrt(1.+steps.square().sum(2, keepdim=True))).sum(1)
        else:
            h = torch.zeros_like(steps[:, 0])
            s = torch.ones_like(h[:, :1])
            for k in order:
                h, s = rotate(h, s, steps[:, k])
        result.append(h[:, :d])
    return result


def basis(plan: Plan, metric: Metric, mode: str, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the motor-aligned anchor and rowwise joint-orthonormal [B,K,D] directions."""
    x, u = plan.rows()
    start = plan.start.double()
    anchor = metric.anchor(plan)
    raw = [anchor-start, x[:, -1], *ring_vectors(x, u, plan.scale, mode, depth-2)]
    out = []
    for feature in raw:
        v = feature
        for _ in range(2):
            for q in out:
                v = v-metric.dot(v, q)[:, None]*q
        norm = metric.dot(v, v).sqrt()
        alive = norm > 1.e-9*metric.dot(feature, feature).sqrt().clamp_min(1.)
        out.append(torch.where(alive[:, None], v/norm[:, None].clamp_min(1.e-24), 0.))
    return anchor, torch.stack(out, 1)


@dataclass
class Coefficient:
    """One fixed-width online normal equation in a unit-norm column."""
    count: int = 0
    total: float = 0.

    @property
    def value(self) -> float:
        return self.total/(1.05*self.count) if self.count else 0.

    def append(self, feature: torch.Tensor, residual: torch.Tensor, metric: Metric) -> None:
        valid = feature.ne(0.).any(-1)
        self.total += float(metric.dot(feature[valid], residual[valid]).sum())
        self.count += int(valid.sum())


@dataclass
class Confirmation:
    """Cumulate independent pre-update energy pairs only for the current candidate."""
    rows: int = 0
    before_visual: float = 0.
    before_motor: float = 0.
    after_visual: float = 0.
    after_motor: float = 0.

    def observe(self, old: torch.Tensor, new: torch.Tensor, metric: Metric) -> None:
        if old.shape != new.shape or old.ndim != 2:
            raise ValueError("Unpaired errors")
        a, b = metric.parts(old, old).sum(0).tolist()
        c, d = metric.parts(new, new).sum(0).tolist()
        self.rows += len(old)
        self.before_visual += a
        self.before_motor += b
        self.after_visual += c
        self.after_motor += d

    def passed(self) -> bool:
        return (self.rows > 0 and self.after_visual < self.before_visual and self.after_motor < self.before_motor
                and self.after_visual+self.after_motor <= .995*(self.before_visual+self.before_motor))


def apply(anchor: torch.Tensor, directions: torch.Tensor, weights: tuple[float, ...]) -> torch.Tensor:
    """Nested evaluation fixes every lower prefix when a new weight is appended."""
    if not 0 <= len(weights) <= directions.shape[1]:
        raise ValueError("Incompatible column count")
    z = anchor
    for j, value in enumerate(weights):
        z = z + value*directions[:, j]
    return z


@dataclass(frozen=True)
class Snapshot:
    """Immutable per-batch estimates. W and all coefficients precede this batch."""
    number: int
    active: int
    w: torch.Tensor | None
    previous: torch.Tensor | None
    coef: dict[str, tuple[float, ...]]

    @torch.no_grad()
    def predict(self, plan: Plan) -> dict[str, torch.Tensor]:
        """All endpoint estimates [B,D] without any goals, masks, stops, or measured responses."""
        raw = plan.path[:, -1].double()
        if self.w is None:
            return {k: raw.clone() for k in (*ARMS, "trial")}
        current = Metric(self.w, plan.scale)
        anchor, x = basis(plan, current, "ring", 5)
        values = self.coef["ring"]
        predictions = dict(frozen=raw, dynamic=apply(anchor, x, values[:self.active]),
                           masked=apply(anchor, x, values[:BASE]), basic=apply(anchor, x, values[:2]),
                           trial=apply(anchor, x, values), signed=anchor, predicted=raw)
        for name, depth in (("two", 4), ("three", 5)):
            predictions[name] = apply(anchor, x, self.coef["fixed"][:depth])
        for mode in MODES[1:]:
            a, features = basis(plan, current, mode, self.active)
            predictions[mode] = apply(a, features, self.coef[mode][:self.active])
        z, all_steps = basis(plan, current, "fifo", 6)
        predictions["complete"] = apply(z, all_steps, self.coef["complete"])
        old = Metric(self.previous, plan.scale)
        z, first = basis(plan, old, "ring", BASE)
        predictions["first"] = apply(z, first, self.coef["first"])
        return predictions

    @torch.no_grad()
    def control(self, plan: Plan, goal: torch.Tensor) -> tuple[dict, dict]:
        """Postprocess only the last 15 commands. The trial itself cannot actuate here."""
        if goal.shape != plan.start.shape:
            raise ValueError("Expected one goal per nominal plan")
        aligned(plan.start, goal)
        forecasts = self.predict(plan)
        control, requests = {}, {}
        for name in ARMS:
            if self.w is None or name == "frozen":
                control[name] = plan.physical.clone()
                requests[name] = plan.physical.new_zeros((len(goal), 2), dtype=torch.float64)
                continue
            w = self.previous if name == "first" else self.w
            correction = (goal.double()-forecasts[name])@w
            if name == "signed":
                correction = (goal.double()-plan.start.double())@w-plan.physical.double().sum(1)
            requests[name] = correction
            control[name] = distribute(plan.physical, correction, plan.scale, 15)
        return control, requests


class GrowthStream:
    """Allocate a third rotation only after a previously learned second passes confirmation."""

    def __init__(self):
        self.inverse = CommandFit(.01)
        self.first_w: torch.Tensor | None = None
        self.first_coef: tuple[float, ...] = ()
        self.index = 0
        self.active = BASE
        self.terms = {k: [Coefficient() for _ in range(BASE+1)] for k in MODES}
        self.terms["fixed"] = [Coefficient() for _ in range(5)]
        self.terms["complete"] = [Coefficient() for _ in range(6)]
        self.gate = Confirmation()
        self._pending: Snapshot | None = None

    def begin(self, index: int) -> Snapshot:
        """Take a past-only read. Exactly one subsequent commit is required."""
        if self._pending is not None or self.index != index:
            raise ValueError("Concurrent, repeated or out-of-order read")
        estimates = {k: tuple(v.value for v in rows) for k, rows in self.terms.items()}
        estimates["first"] = self.first_coef
        w = self.inverse.coefficients() if self.inverse.count else None
        self._pending = Snapshot(index, self.active, w, self.first_w, estimates)
        return self._pending

    @torch.no_grad()
    def commit(self, index: int, batch: FirstSolve, prior: dict) -> dict:
        """Admit on untouched observations before training. Never use plan two for learning."""
        if self._pending is None or self.index != index:
            raise ValueError("Update without a matching read")
        old = self._pending
        plan = Plan(batch.start, batch.imagined, batch.physical, batch.scale)
        expected = old.predict(plan)
        if set(prior) != set(expected) or any(not torch.equal(prior[k], v) for k, v in expected.items()):
            raise ValueError("The stored first-plan predictions do not match the prior")
        x, a = plan.rows()
        inputs, targets = x.flatten(0, 1), a.flatten(0, 1)
        self.inverse.observe(inputs, targets)
        w = old.w if old.w is not None else self.inverse.coefficients()
        metric = Metric(w, plan.scale)
        ids, y = batch.slots, batch.measured.double()
        before = self.active
        if (self.active < 5 and self.terms["ring"][-1].count and len(ids)):
            self.gate.observe(y-prior["dynamic"][ids], y-prior["trial"][ids], metric)
        tested = vars(self.gate).copy()
        if self.gate.passed():
            self.active += 1
            self.gate = Confirmation()
            if self.active < 5:
                for name in MODES:
                    self.terms[name].append(Coefficient())
        if len(ids):
            for name, columns in self.terms.items():
                mode = {"fixed": "ring", "complete": "fifo"}.get(name, name)
                anchor, directions = basis(plan, metric, mode, len(columns))
                truth = y-anchor[ids]
                for j, term in enumerate(columns):
                    term.append(directions[ids, j], truth, metric)
            self.inverse.observe(*batch.real())
        if not self.index:
            self.first_w = self.inverse.coefficients().clone()
            self.first_coef = tuple(c.value for c in self.terms["ring"][:BASE])
        self.index += 1
        self._pending = None
        return dict(before=before, after=self.active, gate=tested, measured=len(ids),
                    allocated=len(self.terms["ring"])-2, total_rows=self.inverse.count)

"""Causal deployment of a small action-response dictionary.

The public interface separates the prediction, visual reveal, and update.
The learner never receives an environment identifier or success flag.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .motor_memory import (Basis, FLOAT, HORIZON, History, Readout, _ridge, _valid,
                           fit, predict, revise)


K = 17.79997728263376
BOUNDARY = 4.830052334753007 / K
METHODS = ("dynamic", "one_slot", "recent", "total", "static", "ring1", "ring3",
           "ema", "recent3", "all", "pole")
CONTROLS = ("limited", "active", "muted", "short", "swapped", "reset", "no_late")


@dataclass(frozen=True)
class Candidate:
    """Both heads use the same support, before any of its later validation examples."""
    base: Readout
    full: Readout | None = None

    @property
    def nbytes(self) -> int:
        return self.base.nbytes + (self.full.nbytes if self.full is not None else 0)


@dataclass(frozen=True)
class Slot:
    """An immutable admitted response, plus its same-support ablation when requested."""
    head: Readout
    short: Readout | None = None


def improves(loss: float, old: float) -> bool:
    """Both absolute and relative margins are strict."""
    return old - loss > .01 and loss < .9 * old


def instantaneous(history: History, target: torch.Tensor, valid: torch.Tensor,
                  plan: torch.Tensor, boundary: float = BOUNDARY) -> torch.Tensor:
    """Per-row a=0 ridge identification, never pooling tests across an arrival batch."""
    n = len(history.total)
    _valid(plan, (n, HORIZON, 2), history.total.device)
    _valid(target, (n, 2), history.total.device)
    if valid.shape != (n,) or valid.dtype != torch.bool or valid.device != plan.device:
        raise ValueError("Invalid observation mask")
    if not n:
        return plan.clone()
    x = history.total - boundary * history.last
    delta = x[:, :, None] * (target - x)[:, None] / (1. + x.square().sum(1))[:, None, None]
    delta = torch.where(valid[:, None, None], delta, 0.)
    eye = torch.eye(2, dtype=FLOAT, device=plan.device)
    t = torch.eye(HORIZON, dtype=FLOAT, device=plan.device)
    response = torch.triu(torch.ones_like(t)) - boundary * t
    system = (response[None, :, None, :, None] * (eye + delta)[:, None, :, None]).reshape(n, 50, 50)
    nominal = plan.cumsum(1) - boundary * (plan - history.last[:, None])
    error = (-nominal @ delta).reshape(n, 50, 1)
    adjustment = _ridge(system.transpose(1, 2), error).reshape_as(plan)
    return plan + adjustment / adjustment.norm(dim=2).amax(1).clamp_min(1.)[:, None, None]


class MotorBank:
    """One independent stream. All inputs are float64 in a common action unit."""

    def __init__(self, name: str, device: str | torch.device, *, controls: bool = False):
        if name not in METHODS or (controls and name != "dynamic"):
            raise ValueError("Invalid streaming policy")
        self.name, self.controls = name, controls
        self.dynamic = name in ("dynamic", "one_slot")
        self.capacity = 1 if name in ("recent", "one_slot") else 3
        kind = "static" if self.dynamic else ("ring3" if name == "recent" else name)
        self.basis = Basis(kind, device)
        self.slots: dict[int, Slot] = {}
        self.active = 0
        self.serial = 0
        self.pending: Candidate | None = None
        self._stage = "ready"

    def _predictions(self, history: History) -> torch.Tensor:
        heads = [None, *(s.head for s in self.slots.values())]
        return torch.stack([predict(history, head, self.basis, BOUNDARY) for head in heads], 1)

    @torch.no_grad()
    def begin(self, commands: torch.Tensor) -> torch.Tensor:
        """Commit [batch,2] displacements before any current image is supplied."""
        if self._stage != "ready" or not len(commands):
            raise RuntimeError("Previous batch is still open or no requests")
        self._history = self.basis.ingest(commands)
        self._keys = [0, *self.slots]
        self._forecast = self._predictions(self._history)
        self._swapped = None
        if self.controls and self.basis.kind == "ring3":
            other = torch.cat([commands[:, :5], commands[:, 10:15], commands[:, 5:10], commands[:, 15:]], 1)
            self._swapped = self.basis.ingest(other)
        self._stage = "committed"
        return self._forecast[:, self._keys.index(self.active)].clone()

    def _apply(self, route: torch.Tensor, plan: torch.Tensor, what: str) -> torch.Tensor:
        output = plan.clone()
        for number, slot in self.slots.items():
            rows = (route == number).nonzero().flatten()
            if not len(rows):
                continue
            chosen = slot.short if what == "short" and slot.short is not None else slot.head
            history = self._current
            if what == "swapped" and self._swapped is not None:
                history = self._swapped
            output[rows] = revise(history.subset(rows), plan[rows], chosen, self.basis, BOUNDARY,
                                  muted=what == "muted", reset=what == "reset")
        return output

    @torch.no_grad()
    def issue(self, live: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
              late: torch.Tensor, direct: torch.Tensor) -> tuple[dict, dict]:
        """Route at t25 using only the observed displacement of each surviving row."""
        if self._stage != "committed":
            raise RuntimeError("Commit a prediction before routing")
        n, device = len(live), self.basis.device
        if (live.shape != (n,) or live.dtype != torch.long or live.device != device
                or (n and (live.min() < 0 or live.max() >= len(self._forecast)
                           or not bool(torch.all(live[1:] > live[:-1]))))
                or valid.shape != (n,) or valid.dtype != torch.bool or valid.device != device):
            raise ValueError("Survivors must be unique and ordered")
        _valid(target, (n, 2), device)
        for x in (late, direct):
            _valid(x, (n, HORIZON, 2), device)
        self._current = self._history.subset(live)
        if self._swapped is not None:
            self._swapped = self._swapped.subset(live)
        self._target = target[valid].clone()
        self._support = self._current.subset(valid)
        self._loss = (self._forecast[live] - target[:, None]).square().sum(-1)
        keys = torch.tensor(self._keys, dtype=torch.long, device=device)
        score = self._loss + .25 * (keys != self.active).to(FLOAT)
        route = torch.where(valid, keys[score.argmin(1)], self.active)
        routes = {self.name: route}
        plans = {self.name: self._apply(route, late, self.name)}
        if self.controls:
            restricted = score.masked_fill(((keys != self.active) & (keys != 0))[None], torch.inf)
            routes["limited"] = torch.where(valid, keys[restricted.argmin(1)], self.active)
            routes["active"] = torch.full_like(route, self.active)
            for what in CONTROLS:
                plans[what] = self._apply(routes.get(what, route), direct if what == "no_late" else late, what)
            plans["instant"] = instantaneous(self._current, target, valid, late)
        self._loss = self._loss[valid]
        self._stage = "issued"
        return plans, routes

    def _score(self, head: Readout) -> float:
        pred = predict(self._support, head, self.basis, BOUNDARY)
        return float((pred - self._target).square().sum(1).clamp_max(25.).mean())

    def _admit(self, slot: Slot, record: dict) -> None:
        if len(self.slots) == self.capacity:
            first = next(iter(self.slots))
            self.slots.pop(first)
            record["evict"] = first
        self.serial += 1
        self.slots[self.serial] = slot
        self.active = self.serial
        record["admit"] = [self.serial, slot.head.kind, slot.head.index]

    def _select(self, record: dict) -> float:
        scores = self._loss.clamp_max(25.).mean(0).tolist()
        best = min(scores)
        self.active = self._keys[scores.index(best)]
        record["scores"] = scores
        if self.pending is not None:
            c = self.pending
            loss = self._score(c.base)
            choice = Slot(c.base)
            record["validation"] = [loss]
            if c.full is not None:
                long_loss = self._score(c.full)
                record["validation"].append(long_loss)
                if improves(long_loss, loss):
                    choice = Slot(c.full, c.base if self.controls else None)
                    loss = long_loss
            if best > .25 and improves(loss, best):
                self._admit(choice, record)
        return best

    @torch.no_grad()
    def finish(self) -> dict:
        """After all second plans are issued, validate old candidates then fit new ones."""
        if self._stage != "issued":
            raise RuntimeError("Cannot update before issuing the entire batch")
        n = len(self._target)
        event = dict(kind=self.basis.kind, support=n, active=self.active, versions=self._keys,
                     table_bytes=self.basis.nbytes,
                     history_bytes=self._history.nbytes,
                     model_bytes=sum(s.head.nbytes for s in self.slots.values()),
                     pending_bytes=self.pending.nbytes if self.pending else 0,
                     diagnostic_bytes=sum(s.short.nbytes for s in self.slots.values() if s.short))
        if n >= 6:
            best = self._select(event)
            adding = self.dynamic and self.basis.kind == "static" and best > 1.
            if self.name == "recent":
                self._admit(Slot(fit(self._support, self._target, BOUNDARY, self.basis)), event)
            elif not self.dynamic or self.basis.kind != "static" or adding:
                full = fit(self._support, self._target, BOUNDARY, self.basis)
                if self.basis.kind in ("static", "total"):
                    self.pending = Candidate(full)
                else:
                    base = fit(self._support, self._target, BOUNDARY, self.basis, short=True)
                    self.pending = Candidate(base, full)
                event["fit"] = full.kind
            if adding:
                self.basis = Basis("ring3", self.basis.device)
                event["expanded"] = True
        event["next"] = self.active
        event["next_model_bytes"] = sum(s.head.nbytes for s in self.slots.values())
        event["next_candidate_bytes"] = self.pending.nbytes if self.pending else 0
        event["next_table_bytes"] = self.basis.nbytes
        for field in ("_loss", "_forecast", "_current", "_history", "_swapped", "_target", "_support", "_keys"):
            delattr(self, field)
        self._stage = "ready"
        return event

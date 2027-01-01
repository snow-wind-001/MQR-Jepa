"""Paired admission and versioned, reversible storage for action policies.

The caller forks identical simulator starts for validation after fitting.
A key identifies a start, never a policy, label, or hidden regime. This module
uses observed closed-loop outcomes only. Validation is for selection, so
generalization still requires a separate test stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


Outcome = tuple[bool, bool]  # success, collision
Panel = Mapping[str, Outcome]
# Tie order only. Measured runtime and storage must be reported separately.
OPERATIONS = ("keep", "wake", "readout", "calibrate", "fixed", "grow")


@dataclass(frozen=True)
class Trial:
    """One candidate with paired target and protected old-policy rollouts."""
    name: str
    operation: str
    target: Panel
    old: Panel
    payload: bytes = b""


@dataclass(frozen=True)
class Decision:
    """Counts refer to the provided panels. The inference unit is the stream."""
    winner: str
    operation: str
    best_small: str
    reasons: dict[str, str]
    counts: dict[str, dict[str, int]]


def _ids(keys: Iterable[str]) -> set[str]:
    if isinstance(keys, str):
        raise ValueError("Pass a collection of episode IDs")
    rows = list(keys)
    if not rows or any(not isinstance(k, str) or not k for k in rows):
        raise ValueError("Nonempty episode IDs required")
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate episode ID")
    return set(rows)


def _check_panel(panel: Panel, expected: set[str]) -> None:
    if set(panel) != expected:
        raise ValueError("Unpaired episode IDs")
    for row in panel.values():
        if (len(row) != 2 or any(not isinstance(v, (int, np.integer, bool, np.bool_))
                                 or v not in (0, 1) for v in row) or all(row)):
            raise ValueError("Expected mutually exclusive binary success and collision")


def _baseline(operations: Mapping[str, str]) -> str:
    if any(not isinstance(k, str) or not k or v not in OPERATIONS for k, v in operations.items()):
        raise ValueError("Invalid name or operation")
    keep = [name for name, op in operations.items() if op == "keep"]
    if len(keep) != 1:
        raise ValueError("Exactly one keep trial required")
    return keep[0]


def choose_skill(
    trials: Sequence[Trial], *, support_ids: Iterable[str], min_gain: int = 1,
) -> Decision:
    """Select by target success count with old behavior and collision guards.

    No old success may be lost, and no old start may newly collide. Target
    collision count may not exceed the incumbent's. A grow proposal must
    beat the best safe non-growth control by at least min_gain successes.
    Apply statistical tests separately to independent test streams.
    """
    if type(min_gain) is not int or min_gain < 1:
        raise ValueError("min_gain must be a positive integer")
    by_name = {t.name: t for t in trials}
    if len(by_name) != len(trials):
        raise ValueError("Duplicate trial name")
    keep = by_name[_baseline({t.name: t.operation for t in trials})]
    target, old, support = _ids(keep.target), _ids(keep.old), _ids(support_ids)
    if target & old or support & (target | old):
        raise ValueError("Support, target validation and old anchors must be disjoint")
    counts: dict[str, dict[str, int]] = {}
    reasons: dict[str, str] = {}
    _check_panel(keep.target, target)
    _check_panel(keep.old, old)
    collision_limit = sum(bool(v[1]) for v in keep.target.values())
    for t in trials:
        if t is not keep:
            _check_panel(t.target, target)
            _check_panel(t.old, old)
        stats = counts[t.name] = dict(
            successes=sum(bool(v[0]) for v in t.target.values()),
            collisions=sum(bool(v[1]) for v in t.target.values()),
            saved=sum(bool(t.target[k][0] and not keep.target[k][0]) for k in target),
            lost=sum(bool(keep.target[k][0] and not t.target[k][0]) for k in target),
            old_lost=sum(bool(keep.old[k][0] and not t.old[k][0]) for k in old),
            old_new_collisions=sum(bool(t.old[k][1] and not keep.old[k][1]) for k in old),
        )
        if stats["old_lost"] or stats["old_new_collisions"]:
            reasons[t.name] = "old_regression"
        elif stats["collisions"] > collision_limit:
            reasons[t.name] = "more_collisions"

    def rank(t: Trial) -> tuple[int, int, int, str]:
        c = counts[t.name]
        return -c["successes"], c["collisions"], OPERATIONS.index(t.operation), t.name

    safe = [t for t in trials if t.name not in reasons]
    small = min((t for t in safe if t.operation != "grow"), key=rank)
    eligible = [keep]
    for t in safe:
        if t is keep:
            continue
        reference = small if t.operation == "grow" else keep
        if counts[t.name]["successes"] < counts[reference.name]["successes"] + min_gain:
            reasons[t.name] = "insufficient_gain"
        else:
            eligible.append(t)
    winner = min(eligible, key=rank)
    for t in eligible:
        reasons[t.name] = "selected" if t is winner else "outscored"
    return Decision(winner.name, winner.operation, small.name, reasons, counts)


@dataclass(frozen=True)
class Skill:
    """Immutable policy snapshot, with stable identity across reactivations."""
    version: int
    payload: bytes


class SkillBank:
    """Stage frozen candidate bytes before measuring paired validation panels.

    The active version alone is used until commit. The payload must encode
    everything that determines the tested behavior. The caller supplies true
    start IDs and runs the trials. This class never infers a task from IDs.
    Reuse an old start ID only with the original noise and simulator state.
    Every evaluated snapshot must reproduce its recorded outcome there.
    Validation starts are excluded from fitting for the life of the bank.
    """

    def __init__(self, initial: bytes):
        if not isinstance(initial, bytes):
            raise TypeError("Expected immutable snapshot bytes")
        self._versions = [Skill(0, initial)]
        self._active = self._versions[0]
        self._previous: Skill | None = None
        self._pending: dict[str, tuple[str, bytes]] = {}
        self._panels: tuple[set[str], set[str]] | None = None
        self._support: set[str] = set()
        self._seen: set[str] = set()
        self._reserved_old: set[str] = set()
        self._anchors: dict[bytes, dict[str, Outcome]] = {initial: {}}

    @property
    def active(self) -> Skill:
        return self._active

    @property
    def sleeping(self) -> tuple[Skill, ...]:
        return tuple(v for v in self._versions if v is not self.active)

    def _check_split(self, target: set[str], old: set[str], support: set[str]) -> None:
        if target & old or (target | old) & support:
            raise ValueError("Support, target validation and old anchors must be disjoint")
        if target & self._seen or not self._reserved_old.issubset(old):
            raise ValueError("Repeated validation or missing old anchors")

    def stage(
        self, candidates: Mapping[str, tuple[str, bytes]], *, support_ids: Iterable[str],
        target_ids: Iterable[str] | None = None, old_ids: Iterable[str] | None = None,
    ) -> None:
        """Commit the candidate menu before scoring.

        Pass both ID panels to freeze their exact membership up front. Without
        them the caller is responsible for selecting starts before evaluation.
        """
        if self._pending:
            raise RuntimeError("Unsettled validation")
        support = _ids(support_ids)
        if support & self._seen:
            raise ValueError("Validation starts and old anchors cannot be used for fitting")
        panels = None
        if target_ids is not None or old_ids is not None:
            if target_ids is None or old_ids is None:
                raise ValueError("Provide target_ids and old_ids together")
            panels = (_ids(target_ids), _ids(old_ids))
            self._check_split(*panels, self._support | support)
        menu = {k: (op, data) for k, (op, data) in candidates.items()}
        base = _baseline({k: op for k, (op, _) in menu.items()})
        if menu[base][1] != self.active.payload:
            raise ValueError("Stale incumbent")
        for op, data in menu.values():
            if not isinstance(data, bytes):
                raise TypeError("Expected immutable snapshot bytes")
            if op == "wake" and not any(data == v.payload for v in self.sleeping):
                raise ValueError("Unknown sleeping version")
            if op not in ("keep", "wake") and any(data == v.payload for v in self._versions):
                raise ValueError("Existing snapshots must be kept or woken")
        self._pending = menu
        self._panels = panels
        self._support.update(support)

    def commit(self, trials: Sequence[Trial], *, min_gain: int = 1) -> Decision:
        """Atomically publish the winner or keep the prior active version."""
        if not self._pending:
            raise RuntimeError("Stage the policies before validation")
        if ({t.name: (t.operation, t.payload) for t in trials} != self._pending
                or any(not isinstance(t.payload, bytes) for t in trials)):
            raise ValueError("Candidate changed during validation")
        keep = next(k for k in trials if k.operation == "keep")
        panels = (_ids(keep.target), _ids(keep.old))
        if self._panels is not None and self._panels != panels:
            raise ValueError("Validation starts differ from staged panels")
        self._check_split(*panels, self._support)
        # A policy's old result is tied to its bytes even across sleep and
        # rollback. Check every offered wake before trusting any selection.
        recorded = {}
        for trial in trials:
            if trial.operation in ("keep", "wake"):
                _check_panel(trial.old, panels[1])
                prior = self._anchors[trial.payload]
                if any(tuple(trial.old[k]) != row for k, row in prior.items()):
                    raise ValueError("Old incumbent outcome changed for an archived version")
                recorded[trial.payload] = {k: (bool(y), bool(c)) for k, (y, c) in trial.old.items()}
        choice = choose_skill(trials, support_ids=self._support, min_gain=min_gain)
        t = next(t for t in trials if t.name == choice.winner)
        if t.operation != "keep":
            if t.operation == "wake":
                skill = next(v for v in self.sleeping if v.payload == t.payload)
            else:
                skill = Skill(len(self._versions), t.payload)
                recorded[t.payload] = {k: (bool(y), bool(c)) for k, (y, c) in t.old.items()}
                self._versions.append(skill)
            self._previous, self._active = self.active, skill
        self._seen.update(t.target)
        self._seen.update(t.old)
        self._reserved_old.update(t.old)
        self._anchors.update(recorded)
        self._pending.clear()
        self._panels = None
        return choice

    def abort(self) -> None:
        """Discard pending candidates. Their fit IDs remain ineligible for validation."""
        self._pending.clear()
        self._panels = None

    def rollback(self) -> Skill:
        """Undo one switch if the prior skill has evidence for every old start."""
        if self._pending or self._previous is None:
            raise RuntimeError("No settled switch to undo")
        if not self._reserved_old.issubset(self._anchors[self._previous.payload]):
            raise RuntimeError("Evaluate the previous version on new anchors before rollback")
        self._active, self._previous = self._previous, None
        return self.active

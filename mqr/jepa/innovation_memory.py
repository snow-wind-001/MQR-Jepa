"""Causal address and sequence memory for the public-pulse P0 diagnostic.

The invariant is that queries arrive *after* the prefix. A new slot cannot see
events that arrived before its first query. No phase, label, simulator state or
replay of a previous episode is needed. All algebra is float64.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np


def _rows(x: np.ndarray, width: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or (width is not None and a.shape[1] != width) or not np.isfinite(a).all():
        raise ValueError("Expected a finite time by channel matrix")
    return a


def _threshold(x: np.ndarray) -> float:
    """Find the midpoint of a two-cluster split of unlabeled source amplitudes."""
    a, b = np.quantile(x, (.25, .75))
    for _ in range(20):
        lower = x <= .5 * (a + b)
        if not lower.any() or lower.all():
            break
        a, b = x[lower].mean(), x[~lower].mean()
    return float(.5 * (a + b))


@dataclass(frozen=True)
class InnovationBasis:
    """Project source activations to a signed dimension and a shared address plane."""

    center: np.ndarray
    matrix: np.ndarray
    threshold: float
    spectrum: tuple[float, ...]

    @classmethod
    def fit(cls, episodes: list[np.ndarray], idle: float | None = None) -> "InnovationBasis":
        """Fit only on unlabeled source streams. The final frame is always a query."""
        if len(episodes) < 8:
            raise ValueError("Need multiple independent source queries")
        xs = [_rows(x) for x in episodes]
        if any(len(x) < 3 or x.shape[1] != xs[0].shape[1] for x in xs):
            raise ValueError("Inconsistent source streams")
        # P0 starts with a quiet physical frame. This difference is causal for
        # the encoder-only control and a no-op for the original innovations.
        hist = np.concatenate([x[1:-1] - x[0] for x in xs])
        queries = np.stack([x[-1] - x[0] for x in xs])
        amplitude = np.linalg.norm(hist, axis=1)
        level = _threshold(amplitude) if idle is None else float(idle)
        active = hist[amplitude > level]
        if not np.isfinite(level) or level < 0 or len(active) < 8 or hist.shape[1] < 4:
            raise ValueError("Missing excitation")
        center = active.mean(0)
        active = active - center
        variance, axes = np.linalg.eigh(active.T @ active / len(active))
        if variance[-4] <= max(1e-12, 1e-8 * variance[-1]):
            raise ValueError("Insufficient independent source directions")
        whiten = axes[:, -4:] / np.sqrt(variance[-4:])
        # Center the two populations separately when estimating variances.
        # Otherwise a nonzero finite-sample value mean leaks into the null axis.
        q = (queries - queries.mean(0)) @ whiten
        spectrum, basis = np.linalg.eigh(q.T @ q / len(q))
        # A value is absent from queries, two address directions are shared,
        # and the query flag is disproportionately frequent in final frames.
        return cls(center, whiten @ basis[:, :3], level, tuple(map(float, spectrum)))

    def encode(self, history: np.ndarray) -> np.ndarray:
        """Return causal rows [signed value, address x, address y], idle rows zero."""
        x = _rows(history, len(self.center))
        if not len(x):
            raise ValueError("A quiet initial frame is required")
        x = x - x[0]
        out = (x - self.center) @ self.matrix
        out[np.linalg.norm(x, axis=1) <= self.threshold] = 0.
        length = np.linalg.norm(out[:, 1:], axis=1)
        out[:, 1:] /= np.maximum(length[:, None], 1e-12)
        return out

    @property
    def payload(self) -> int:
        """Resident numerical transform, excluding diagnostic eigenvalues."""
        return self.center.nbytes + self.matrix.nbytes + 8


def write(state: np.ndarray, sign: int, method: str = "ring") -> np.ndarray:
    """Map (planes, 2) by an exact signed permutation, or an ordered FIFO control."""
    if sign not in (-1, 1) or state.ndim != 2 or state.shape[1] != 2 or len(state) == 0:
        raise ValueError("Nonempty plane pairs and a signed event required")
    x = state.copy()
    if method != "sum":
        x[1:] = state[:-1]
        x[0] = state[-1]
    if method in ("ring", "sum"):
        # Whole-plane cyclic permutation has determinant +1. The next
        # quarter-turn is in SO(2), independent of floating point trig.
        x[0] = (-sign * x[0, 1], sign * x[0, 0])
    elif method == "fifo":
        x[0] = (0., sign)
    else:
        raise ValueError("Unknown memory transition")
    return x


class Reader:
    """RLS with unit initial precision, no intercept and no replay buffer."""

    def __init__(self, dim: int):
        self.inverse = np.eye(dim, dtype=np.float64)
        self.weights = np.zeros(dim)
        self.updates = 0

    def fit_one(self, h: np.ndarray, target: int) -> None:
        v = self.inverse @ h
        scale = 1. + h @ v
        self.weights += v * ((target - h @ self.weights) / scale)
        self.inverse -= np.outer(v, v) / scale
        self.updates += 1

    def digest(self) -> str:
        return sha256(self.weights.tobytes() + self.inverse.tobytes() +
                      self.updates.to_bytes(8, "little")).hexdigest()

    @property
    def payload(self) -> int:
        return self.inverse.nbytes + self.weights.nbytes + 8


@dataclass
class _Slot:
    uid: int
    center: np.ndarray
    reader: Reader
    last: int
    count: int


@dataclass(frozen=True)
class Decision:
    """Committed action and only the selected sufficient state, before feedback."""

    step: int
    address: tuple[float, float]
    uid: int
    gap: int
    writes: int
    reader_digest: str
    state: tuple[float, ...]
    score: float
    side: int


class AddressMemory:
    """Independent event stores allocated by completed queries, with bounded LRU."""

    def __init__(self, *, capacity: int = 4, method: str = "ring", planes: int = 3,
                 shared: bool = False, reserve: bool = False, clear_after: int | None = None,
                 write_angle: float = .34, match_angle: float = .70):
        if (method not in {"ring", "sum", "fifo"} or planes < 1 or capacity < 1
                or not (0 < write_angle <= match_angle < math.pi / 2)
                or (clear_after is not None and (shared or clear_after < 1))):
            raise ValueError("Invalid memory configuration")
        self.capacity = capacity
        self.method = method
        self.planes = planes
        self.clear_after = clear_after
        self.write_cos = math.cos(write_angle)
        self.match_cos = math.cos(match_angle)
        self.shared = Reader(2 * planes) if shared else None
        self.slots: list[_Slot] = []
        self.free = [self._new() for _ in range(capacity)] if reserve else []
        self.step = 0
        self.created = 0

    def _new(self) -> _Slot:
        return _Slot(-1, np.zeros(2), self.shared or Reader(2 * self.planes), -1, 0)

    @property
    def payload(self) -> int:
        """Serialized numeric state, including reserved slots and two global counters."""
        total = 16 + (self.shared.payload if self.shared is not None else 0)
        for slot in self.slots + self.free:
            total += 24 + slot.center.nbytes
            if self.shared is None:
                total += slot.reader.payload
        return total

    @property
    def event_bytes(self) -> int:
        return 16 * self.planes * len(self.slots)

    def fingerprint(self) -> str:
        """Fingerprint the portable online state, excluding per-episode transients."""
        h = sha256(str((self.step, self.created, self.payload)).encode())
        for slot in self.slots:
            h.update(str((slot.uid, slot.last, slot.count)).encode())
            h.update(slot.center.tobytes())
            h.update(slot.reader.digest().encode())
        return h.hexdigest()

    def prefix(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode all existing slots using only the history, with no query argument."""
        rows = _rows(rows, 3)
        n = len(self.slots)
        states = np.zeros((n, self.planes, 2))
        states[:, :, 0] = 1.
        counts = np.zeros(n, dtype=np.int64)
        if not n:
            return states, counts
        centers = np.stack([s.center for s in self.slots])
        similarity = rows[:, 1:] @ centers.T
        # One address per event; all matches use the pre-episode prototypes.
        nearest = np.argmax(similarity, axis=1)
        accepted = (similarity[np.arange(len(rows)), nearest] >= self.write_cos) & (rows[:, 0] != 0)
        for t in np.flatnonzero(accepted):
            j = nearest[t]
            states[j] = write(states[j], 1 if rows[t, 0] > 0 else -1, self.method)
            counts[j] += 1
        return states, counts

    def decide(self, encoded: np.ndarray) -> Decision:
        """Answer the final query. A cold query gets no access to earlier writes."""
        x = _rows(encoded, 3)
        if len(x) < 2:
            raise ValueError("Need a prefix and a final query")
        states, counts = self.prefix(x[:-1])
        q = x[-1, 1:]
        address = tuple(map(float, q))
        scores = [q @ slot.center for slot in self.slots]
        if not scores or max(scores) < self.match_cos:
            return Decision(self.step, address, -1, 0, 0, "", (), 0., 1)
        i = int(np.argmax(scores))
        slot = self.slots[i]
        gap = self.step - slot.last - 1
        stale = self.clear_after is not None and gap >= self.clear_after
        reader = Reader(2 * self.planes) if stale else slot.reader
        h = states[i].ravel()
        score = float(h @ reader.weights)
        return Decision(self.step, address, slot.uid, gap, int(counts[i]), reader.digest(),
                        tuple(map(float, h)), score, 1 if score >= 0 else -1)

    def observe(self, decision: Decision, *, success: bool, delivered: bool) -> None:
        """Update after one committed choice. Failure without delivery is ambiguous."""
        if decision.step != self.step:
            raise ValueError("Stale or already consumed decision")
        q = np.asarray(decision.address)
        if decision.uid < 0:
            if np.linalg.norm(q) > .99:
                if len(self.slots) == self.capacity:
                    self.slots.remove(min(self.slots, key=lambda s: s.last))
                slot = self.free.pop() if self.free else self._new()
                slot.uid = self.created
                self.created += 1
                slot.center[:] = q
                slot.count, slot.last = 1, self.step
                self.slots.append(slot)
        else:
            slot = next(s for s in self.slots if s.uid == decision.uid)
            if self.clear_after is not None and decision.gap >= self.clear_after:
                slot.reader = Reader(2 * self.planes)
            if slot.reader.digest() != decision.reader_digest:
                raise ValueError("Reader changed since decision")
            center = slot.center * slot.count + q
            slot.center[:] = center / np.linalg.norm(center)
            slot.count += 1
            slot.last = self.step
            if success or delivered:
                target = decision.side if success else -decision.side
                slot.reader.fit_one(np.asarray(decision.state), target)
        self.step += 1

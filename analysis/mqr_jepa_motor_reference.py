"""Independent response reconstruction from causal convolution kernels and augmented regression.

These routines are the CPU audit, never the source of the submitted policy.
They intentionally have no dependence on torch or the deployment implementation.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np


R = 4.830052334753007 / 17.79997728263376
I = np.eye(2)


class Head(NamedTuple):
    kind: str
    weights: np.ndarray
    pole: int = -1


@lru_cache(maxsize=None)
def transfer(kind: str) -> np.ndarray:
    """50 lags, one column per time feature, most recent lag first."""
    lags = np.arange(50)
    if kind in ("ring1", "ring3"):
        a = np.sqrt(.5)
        # h_j = a (a-z)^j / (1-a*z)^(j+1), in the unit delay z.
        terms = [[sum((-1)**p * math.comb(j, p) * math.comb(i-p+j, j) * a**(1+j+i-2*p)
                      for p in range(min(i, j)+1)) for j in range(int(kind[-1]))] for i in range(50)]
        return np.asarray(terms)
    if kind == "ema":
        a = np.asarray([.25, .5, .875])
        return np.sqrt(1. - a*a) * a**lags[:, None]
    if kind in ("recent3", "all"):
        return np.eye(50)[:, 1:(4 if kind == "recent3" else 25)]
    if kind == "pole":
        a = np.arange(39) / 40.
        return (1. - a) * a**lags[:, None]
    if kind in ("total", "static"):
        return np.empty((50, 0))
    raise ValueError(kind)


def features(x: np.ndarray, kind: str) -> np.ndarray:
    """Direct whole-sequence evaluation used only on the audit side."""
    values = [x.sum(1) * .2]
    if kind != "total":
        values.append(x[:, -1])
    if kind not in ("static", "total"):
        h = transfer(kind)[:25].T @ x[:, ::-1]
        values.append(h.reshape(len(x), h.shape[1]*2))
    return np.column_stack(values)


def penalized(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit penalty by adding synthetic identity observations, SVD solve."""
    d = x.shape[1]
    a = np.vstack([x, np.eye(d)])
    b = np.vstack([y, np.zeros((d, y.shape[1]))])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def nominal(x: np.ndarray) -> np.ndarray:
    return x.sum(1) - R*x[:, -1]


def identify(x: np.ndarray, y: np.ndarray, kind: str) -> Head:
    """Independent deterministic fit for checking the compact coefficient record."""
    if kind != "pole":
        return Head(kind, penalized(features(x, kind), y - nominal(x)))
    best, selected = np.inf, None
    for j in range(39):
        a = j / 40.
        v = transfer("pole")[:25, j] @ x[:, ::-1]
        z = x.sum(1) - (a / (1-a) + R) * v
        change = penalized(z, y-z)
        energy = np.sum((y - z @ (I+change))**2) + np.sum(change**2)
        if energy < best:
            best, selected = energy, Head(kind, change, j)
    return selected


def kernel(head: Head | None, mute: bool = False) -> np.ndarray:
    """Kernel of absolute displacement. Its differencing below handles the boundary."""
    if head is not None and head.kind == "pole":
        a = head.pole / 40.
        decay = transfer("pole")[:, head.pole]
        return (1-(a/(1-a)+R)*decay[:, None, None]) * (I + head.weights)
    values = np.broadcast_to(I, (50, 2, 2)).copy()
    values[0] -= R*I
    if head is not None:
        w = head.weights
        values += w[:2] / 5.
        if head.kind != "total":
            values[0] += w[2:4]
        if not mute and len(w) > 4:
            values += np.einsum("ij,jkl->ikl", transfer(head.kind), w[4:].reshape(-1, 2, 2))
    return values

def coded(h: Head) -> list:
    return [h.kind, h.pole, h.weights.tolist()]


def size(h: Head | None) -> int:
    return 0 if h is None else int(h.weights.nbytes) + (8 if h.pole >= 0 else 0)


def table_size(kind: str) -> int:
    width = transfer(kind).shape[1] + int(kind in ("all", "recent3"))
    return int(8 * (26 * (width*width + width) + (39 if kind == "pole" else 0)))


class Stream:
    """Independent chronological reconstruction, retaining no identifiers from the environment."""

    def __init__(self, name: str):
        self.name = name
        self.kind = {"dynamic": "static", "one_slot": "static", "recent": "ring3"}.get(name, name)
        self.bank = {0: (None, None)}
        self.pending = []
        self.counter, self.old = 0, 0

    def batch(self, x: np.ndarray, rows: np.ndarray, y: np.ndarray, seen: np.ndarray,
              late: np.ndarray, direct: np.ndarray) -> tuple:
        ids = sorted(self.bank)
        committed = apply(x, self.bank[self.old][0])
        past = x[rows]
        estimates = np.stack([apply(past, self.bank[i][0]) for i in ids])
        errors = np.sum((estimates - y[None])**2, axis=-1)
        current = self.old

        def choose(subset):
            cost = np.stack([errors[ids.index(i)]+(.25 if i != current else 0.) for i in subset])
            return np.where(seen, np.take(subset, cost.argmin(0)), current)

        routes = {self.name: choose(ids)}
        plans = {}
        variants = [self.name]
        if self.name == "dynamic":
            routes["limited"] = choose(sorted({0, current}))
            routes["active"] = np.full(len(rows), current, np.int64)
            plans["instant"] = single(past, y, seen, late)
            variants.extend(["limited", "active", "muted", "short", "swapped", "reset", "no_late"])
        for name in variants:
            route = routes.get(name, routes[self.name])
            u = direct if name == "no_late" else late
            plans[name] = u.copy()
            for num in np.unique(route):
                if num == 0:
                    continue
                head, short = self.bank[num]
                if name == "short" and short is not None:
                    head = short
                used = route == num
                plans[name][used] = inverse(past[used], u[used], head, name)
        n = int(seen.sum())
        count = {"static": 2, "total": 2, "all": 26, "recent3": 5,
                 "ema": 5, "pole": 41, "ring1": 3, "ring3": 5}[self.kind]
        info = dict(kind=self.kind, support=n, versions=ids, active=current, table_bytes=table_size(self.kind),
                    model_bytes=sum(size(v[0]) for v in self.bank.values()),
                    diagnostic_bytes=sum(size(v[1]) for v in self.bank.values()),
                    history_bytes=16*len(x)*count,
                    pending_bytes=sum(map(size, self.pending)))
        if n >= 6:
            scores = np.minimum(errors[:, seen], 25).mean(1)
            info["scores"] = scores.tolist()
            self.old = ids[int(scores.argmin())]
            best = float(scores.min())
            inputs, observed = past[seen], y[seen]

            def add(main, short=None):
                self.counter += 1
                limit = 1 if self.name in ("one_slot", "recent") else 3
                if len(self.bank) > limit:
                    remove = sorted(self.bank)[1]
                    info["evict"] = remove
                    del self.bank[remove]
                self.old = self.counter
                self.bank[self.old] = main, short
                info["admit"] = [self.old, main.kind, main.pole]

            if self.pending:
                vals = [float(np.mean(np.minimum(25., ((apply(inputs, h)-observed)**2).sum(1))))
                        for h in self.pending]
                info["validation"] = vals
                pick = int(len(vals) == 2 and vals[1] < min(vals[0]-.01, vals[0]*.9))
                if best > .25 and vals[pick] < min(best-.01, best*.9):
                    alt = self.pending[0] if pick and self.name == "dynamic" else None
                    add(self.pending[pick], alt)
            if self.name == "recent":
                add(identify(inputs, observed, "ring3"))
                info["coefficients"] = [coded(self.bank[self.old][0])]
            elif self.kind == "static" and self.name != "static" and best <= 1.:
                pass
            else:
                kinds = [self.kind] if self.kind in ("total", "static") else ["static", self.kind]
                self.pending = [identify(inputs, observed, k) for k in kinds]
                info["fit"] = self.kind
                info["coefficients"] = [coded(head) for head in self.pending]
                if self.kind == "static" and self.name != "static":
                    self.kind = "ring3"
                    info["expanded"] = True
        info["next"] = self.old
        info["next_table_bytes"] = table_size(self.kind)
        info["next_model_bytes"] = sum(size(v[0]) for v in self.bank.values())
        info["next_candidate_bytes"] = sum(map(size, self.pending))
        return committed, plans, routes, info


def apply(x: np.ndarray, head: Head | None, mute: bool = False) -> np.ndarray:
    return np.einsum("bti,tij->bj", x[:, ::-1], kernel(head, mute)[:25])


def inverse(x: np.ndarray, plan: np.ndarray, head: Head | None,
            treatment: str = "full") -> np.ndarray:
    """Build the cumulative responses by time index, then solve the augmented system."""
    if head is None or not len(x):
        return plan.copy()
    if treatment == "swapped":
        x = x.copy()
        x[:, 5:15] = np.concatenate([x[:, 10:15], x[:, 5:10]], 1)
    g = kernel(head, treatment == "muted")
    past = kernel(head, True) if treatment == "reset" else g
    rhs = np.cumsum(plan, 1) + R * (x[:, -1:] - plan)
    mat = np.zeros((50, 50))
    for j in range(25):
        rhs[:, j] -= np.einsum("bti,tij->bj", x[:, ::-1], past[j+1:j+26] - past[:25])
        mat[2*j:2*j+2, :2*j+2] = g[j::-1].reshape(-1, 2).T
    offsets = penalized(mat, rhs.reshape(-1, 50).T - mat @ plan.reshape(-1, 50).T)
    changes = offsets.T.reshape(-1, 25, 2)
    shrink = np.maximum(1., np.linalg.norm(changes, axis=-1).max(1))
    return plan + changes / shrink[:, None, None]


def single(x: np.ndarray, target: np.ndarray, valid: np.ndarray, plan: np.ndarray) -> np.ndarray:
    """Single-episode estimation under zero delay. No pooling of future rows."""
    values = plan.copy()
    for j in np.flatnonzero(valid):
        s = slice(j, j+1)
        z = nominal(x[s])
        w = penalized(z, target[s] - z)
        values[s] = inverse(x[s], plan[s], Head("pole", w, 0))
    return values

"""NumPy check via explicit causal impulse responses. Never used to generate a command."""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter

from analysis.mqr_jepa_intact_audit import check

R = 4.830052334753007 / 17.79997728263376
POINTS = np.arange(39)/40.
POLE = 1./np.sqrt(2.)
N = 25


class Head(NamedTuple):
    index: int
    depth: int
    gain: np.ndarray


@lru_cache(maxsize=256)
def projection(name: str, poles: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Compute the projection of all exponentials on a long impulse grid without the pole formula."""
    if name in ("exact", "history"):
        return POINTS[:, None] ** np.arange(N), np.zeros(39)
    lag = np.arange(2048)
    target = POINTS[:, None] ** lag
    impulse = np.zeros_like(lag, dtype=np.float64)
    impulse[0] = 1.
    cols = [impulse]
    port = -np.roll(impulse, 1)
    for j, p in enumerate(poles, 1):
        if name in ("parallel", "ema"):
            cols.append(np.r_[0., p**lag[:-1]])
        elif name == "cache":
            cols.append(np.roll(impulse, j))
        else:
            cols.append(lfilter([np.sqrt(1-p**2)], [1., -p], port))
            port = lfilter([p, -1.], [1., -p], port)
    basis = np.stack(cols, axis=1)
    coefficients = np.linalg.lstsq(basis, target.T, rcond=None)[0]
    estimated = (basis @ coefficients).T
    residual = np.square(estimated-target).sum(1) / np.square(target).sum(1)
    return estimated[:, :N].copy(), residual


def fit(commands: np.ndarray, target: np.ndarray, kind: str, poles: tuple) -> Head:
    impulse = projection(kind, poles)[0]
    scores, matrices = [], []
    eye = np.eye(2)
    for idx, a in enumerate(POINTS if poles or kind == "last_grid" else POINTS[:1]):
        kernel = 1.-(a+(1.-a)*R)*impulse[idx, ::-1]
        design = kernel @ commands
        gain = np.linalg.lstsq(np.vstack((design, eye)), np.vstack((target, eye)), rcond=None)[0]
        scores.append(np.square(design@gain-target).sum()+np.square(gain-eye).sum())
        matrices.append(gain)
    chosen = int(np.argmin(scores))
    return Head(chosen, len(poles), matrices[chosen])


def predict(x: np.ndarray, model: Head | None, name: str, poles: tuple) -> np.ndarray:
    if model is None:
        return x.sum(1) - R*x[:, -1]
    a = POINTS[model.index]
    weights = projection(name, poles[:model.depth])[0][model.index]
    row = 1.-(a+(1.-a)*R)*weights[::-1]
    return row @ x @ model.gain


def inverse(u: np.ndarray, m: Head, plan: np.ndarray, name: str, poles: tuple,
            mode: str = "keep") -> np.ndarray:
    """Simulate 50 perturbed bases and the initial offset, solve the augmented rectangular system."""
    a = POINTS[m.index]
    width = min(m.depth, 1) if mode == "first_level" else m.depth
    if mode == "drop_level":
        width = max(0, m.depth-1)
    lookup = projection(name, poles[:width])[0][m.index]
    old = u
    if mode == "swapped":
        old = np.concatenate((u[:, :5], u[:, 10:15], u[:, 5:10], u[:, 15:]), axis=1)
    previous = (lookup[::-1] @ old) @ m.gain * (1.-a)
    if mode == "last":
        previous = (1.-a)*u[:, -1] @ m.gain
    if mode == "cleared":
        previous = np.zeros_like(previous)

    def simulate(request, initial):
        filtered = lfilter([1.-a], [1., -a], request @ m.gain, axis=1,
                           zi=(a*initial)[:, None])[0]
        return filtered.cumsum(1) + R*(initial[:, None]-filtered)

    eye = np.eye(50)
    jac = simulate(eye.reshape(-1, N, 2), np.zeros((50, 2))).reshape(50, 50)
    residual = plan.cumsum(1) + R*(u[:, -1:] - plan) - simulate(plan, previous)
    shift = np.linalg.lstsq(np.vstack((jac.T, eye)), np.vstack((
        residual.reshape(len(u), 50).T, np.zeros((50, len(u))))), rcond=None)[0]
    shift = shift.T.reshape(plan.shape)
    bound = np.maximum(1., np.linalg.norm(shift, axis=-1).max(1))
    return plan + shift / bound[:, None, None]


def passed(value: float, best: float) -> bool:
    return best > .25 and value < min(best-.01, .9*best)


class Replay:
    """Only evaluation may retain original command prefixes and the growing state history."""

    def __init__(self, name: str):
        self.name = name
        self.poles = {"exact": tuple(POINTS[1:]), "history": (0.,)*(N-1), "cache": (0.,)*3, "one": (POLE,),
                      "fixed": (POLE,)*3, "ema": (.25, .5, .875)}.get(name, ())
        self.stable, self.temporary, self.serial, self.active = {}, {}, 0, 0

    def begin(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.pool = {0: None, **self.stable}
        if self.name != "slow":
            self.pool.update(self.temporary)
        self.before = {k: predict(x, h, self.name, self.poles) for k, h in self.pool.items()}
        return self.before[self.active]

    def issue(self, live: np.ndarray, target: np.ndarray, valid: np.ndarray, plan: np.ndarray) -> tuple:
        self.u = self.x[live[valid]]
        self.target = target[valid]

        def choose(keys):
            keys = np.asarray(list(keys))
            score = np.stack([((self.before[k][live]-target)**2).sum(1) for k in keys])
            score += .25*(keys != self.active)[:, None]
            return np.where(valid, keys[score.argmin(0)], self.active)

        selected = choose(self.pool)
        routes = {self.name: selected}
        modes = [self.name]
        if self.name == "lattice":
            modes += ["limited", "last", "first_level", "drop_level", "cleared", "swapped"]
            routes["limited"] = choose(k for k in self.pool if k in (0, self.active))
        outputs = {}
        for mode in modes:
            chosen = routes.get(mode, selected)
            y = plan.copy()
            for number in np.unique(chosen):
                if number:
                    keep = (chosen == number)
                    y[keep] = inverse(self.x[live[keep]], self.pool[number], plan[keep], self.name, self.poles, mode)
            outputs[mode] = y
        return outputs, routes

    def score(self, h: Head | None) -> float:
        diff = predict(self.u, h, self.name, self.poles) - self.target
        return float(np.minimum((diff**2).sum(1), 25.).mean())

    def finish(self) -> dict:
        depth = len(self.poles)
        dims = [1+depth] if self.name in ("exact", "history") else list(range(1, depth+2))
        arrays = (39 if depth or self.name == "last_grid" else 1) * sum(dims)
        row = dict(active=self.active, stable=list(self.stable), pending=list(self.temporary),
                   poles=list(self.poles), support=len(self.target),
                   history_bytes=16*(2+depth)*len(self.x), table_bytes=8*(39+depth+arrays))
        if len(self.target) >= 6:
            candidates = {0: None, **self.stable}
            scores = {i: self.score(h) for i, h in candidates.items()}
            self.active = min(scores, key=scores.get)
            best = scores[self.active]
            row["existing"] = list(scores.values())
            if self.temporary and self.name != "recent":
                (i, h), = self.temporary.items()
                loss = row["validation"] = self.score(h)
                if passed(loss, best):
                    self.active = row["admit"] = i
                    self.stable[i] = h
                    best = loss
                    if len(self.stable) > 3:
                        row["evict"] = min(self.stable)
                        del self.stable[row["evict"]]
            self.temporary = {}
            recent = fit(self.u, self.target, self.name, self.poles)
            row["fit"] = [recent.index, recent.depth, recent.gain.tolist()]
            row["loss"] = self.score(recent)
            useful = passed(row["loss"], best)
            if useful or self.name == "recent":
                self.serial += 1
                self.temporary[self.serial] = recent
                if self.name != "slow":
                    self.active = self.serial
            if useful and self.name in ("lattice", "parallel", "slow", "recent") and depth < 3:
                gap = projection(self.name, self.poles)[1][recent.index]
                if not depth or gap > .01:
                    pole = row["appended"] = POINTS[recent.index] if depth else POLE
                    self.poles += (pole,)
        row.update(next=self.active, temporary=list(self.temporary), versions=list(self.stable))
        return row

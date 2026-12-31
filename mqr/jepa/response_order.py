"""Order selection for bounded, causal visual actuator compensation.

A slot is a predicted response in image-displacement units. Neither the
environment label nor actuator state is an input. Insertion and promotion
use different batches, and the source model is always available.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch


POLES = (0., .25, .5, .75, .9)
HORIZONS = (1, 3, 5)
ARM_NAMES = ("grow", "static", "one", "four", "fifo4", "all", "fifo", "recent", "pixels")
INTERVENTIONS = ("no_recall", "drop", "clear", "lower")
METHODS = ("original",) + ARM_NAMES + INTERVENTIONS
CUT, CAP, LIMIT = 12, 4, 8
HUBER, RIDGE = .2, .1


@dataclass(frozen=True, eq=False)
class Slot:
    """Immutable episode-independent response. Version 0 is the unmodified actuator."""
    version: int
    pole: float
    beta: np.ndarray

    def __post_init__(self) -> None:
        if (not isinstance(self.version, int) or self.version < 0 or not 0. <= self.pole < 1.
                or self.beta.shape not in [(2*d+2, 2) for d in range(CAP+1)]
                or not np.isfinite(self.beta).all() or self.beta.dtype != np.float64
                or (not self.version and not np.array_equal(self.beta, np.eye(2)))):
            raise ValueError("Invalid response parameters")
        self.beta.setflags(write=False)

    @property
    def depth(self) -> int:
        return len(self.beta)//2-1

    @property
    def nbytes(self) -> int:
        """Float64 coefficient array and pole, plus integer version, excluding Python."""
        return self.beta.nbytes + 16

    def pack(self) -> dict:
        return dict(version=self.version, pole=self.pole, beta=self.beta.tolist())

    def remove_last(self) -> Slot:
        if self.depth == 0:
            return self
        return Slot(self.version, self.pole, self.beta[:-2].copy())


IDENTITY = Slot(0, 0., np.eye(2))


def features(u: np.ndarray, pole: float, order: int) -> np.ndarray:
    """Rows [N,T,2+2d] contain the current request and d pre-write states."""
    if (u.ndim != 3 or u.shape[2] != 2 or not 0. <= pole < 1. or order not in range(CAP+1)
            or not np.isfinite(u).all()):
        raise ValueError("Expected finite two-axis controls and a stable lattice")
    output = np.empty((*u.shape[:2], 2*(1+order)), float)
    output[:, :, :2] = u
    if not order:
        return output
    h = np.zeros((len(u), order, 2))
    s = sqrt(1.-pole*pole)
    for t in range(u.shape[1]):
        output[:, t, 2:] = h.reshape(len(u), 2*order)
        v = u[:, t].astype(float, copy=False)
        for j in range(order):
            old = h[:, j].copy()
            h[:, j] = pole*old + s*v
            v = pole*v - s*old
    return output


def predict(model: Slot, u: np.ndarray) -> np.ndarray:
    """Unclipped displacement estimate [N,T,2], given requests in bounded units."""
    return features(u, model.pole, model.depth) @ model.beta


def clipped_cost(norm: np.ndarray) -> np.ndarray:
    return np.where(norm <= HUBER, .5*norm**2, HUBER*(norm-.5*HUBER))


def score(predicted: np.ndarray, observed: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Multi-horizon Huber scores for valid prefixes of rows with censored endpoints."""
    if (predicted.shape != observed.shape or observed.ndim != 3 or observed.shape[2] != 2
            or length.shape != (len(observed),) or length.dtype.kind not in "iu"
            or (length < 0).any() or (length > observed.shape[1]).any()):
        raise ValueError("Unaligned transition lengths")
    result = []
    residual = np.pad((predicted-observed).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    for span in HORIZONS:
        difference = (residual[:, span:] - residual[:, :-span]) / sqrt(span)
        valid = np.arange(span, observed.shape[1]+1)[None, :] <= length[:, None]
        if not valid.any():
            raise ValueError("Insufficient observed horizon")
        result.append(clipped_cost(np.linalg.norm(difference[valid], axis=-1)).mean())
    return np.asarray(result)


def allowed(method: str, highest: int) -> tuple[tuple, tuple]:
    """Only the next order can be considered under progressive allocation."""
    if method not in ARM_NAMES or highest not in range(CAP+1):
        raise ValueError("Unknown response bank")
    orders = {"static": (0,), "one": (1,), "four": (4,), "fifo4": (4,),
              "all": tuple(range(CAP+1))}
    return (orders.get(method, tuple(range(min(highest+1, CAP)+1))),
            (0.,) if method in ("fifo", "fifo4") else POLES)


def fit_profiles(u: np.ndarray, displacement: np.ndarray, length: np.ndarray, orders: tuple,
                 poles: tuple, version: int, *, device: str) -> tuple[Slot, ...]:
    """Fit the requested orders only, in FP64. Each response gets an independent solve."""
    if (u.shape != displacement.shape or u.ndim != 3 or u.shape[2] != 2
            or length.shape != (len(u),) or (length < 1).any() or (length > u.shape[1]).any()
            or not np.isfinite(displacement).all() or not orders or not poles or version < 1):
        raise ValueError("Invalid response support")
    mask = np.arange(u.shape[1]) < length[:, None]
    y = torch.as_tensor(displacement[mask], dtype=torch.float64, device=device)
    table = np.stack([features(u, p, max(orders))[mask] for p in (poles if max(orders) else (0.,))])
    x = torch.as_tensor(table, dtype=torch.float64, device=device)
    models = []
    for d in orders:
        n = 2+2*d
        design = x[:len(poles) if d else 1, :, :n]
        eye = torch.eye(n, dtype=x.dtype, device=device)
        w = torch.ones_like(design[..., :1])
        for _ in range(6):
            wt = (w*design).transpose(1, 2)
            beta, info = torch.linalg.solve_ex(wt @ design + RIDGE*eye, wt @ y + RIDGE*eye[:, :2])
            residual = (design @ beta - y).norm(dim=2, keepdim=True)
            w = (HUBER / residual.clamp_min(HUBER)).detach()
        loss = torch.where(residual <= HUBER, .5*residual.square(),
                           HUBER*(residual-.5*HUBER)).sum((1, 2))
        penalty = .5*RIDGE*(beta-eye[:, :2]).square().sum((1, 2))
        if not torch.isfinite(loss).all() or info.any():
            raise RuntimeError("Invalid regularized response")
        i = int((loss+penalty).argmin().item())
        models.append(Slot(version, float(poles[i] if d else 0.), beta[i].cpu().numpy().copy()))
    return tuple(models)


def superior(candidate: float, reference: float) -> bool:
    return candidate < .90*reference and candidate < reference-.001


@dataclass(frozen=True)
class Choice:
    """A successful grade promotion can advance by at most one real state pair."""
    used: Slot
    without_recall: Slot
    was_dormant: bool
    grew: bool
    old: int
    panel: tuple


class Bank:
    """Task-ID-free routing over immutable accepted slots and last-batch proposals."""

    def __init__(self, method: str):
        if method not in ARM_NAMES:
            raise ValueError("Unknown filter")
        self.method = method
        self.active = self.highest = self.completed = 0
        self.stored = {0: IDENTITY}
        self.touched = {0: -1}
        self.pending: tuple[Slot, ...] = ()
        self.waiting_for_support = False

    @property
    def search(self) -> tuple[tuple, tuple]:
        return allowed(self.method, self.highest)

    @property
    def nbytes(self) -> int:
        return (sum(s.nbytes + 8 for s in self.stored.values())
                + sum(s.nbytes for s in self.pending) + 3*8)

    def stage(self, models: tuple[Slot, ...]) -> None:
        """Finish one support batch. No such candidate may select itself on this batch."""
        orders, poles = self.search
        if (not self.waiting_for_support or self.pending
                or tuple(s.depth for s in models) != orders
                or not all(s.version == self.completed+1 and s.pole in poles for s in models)):
            raise ValueError("Cannot insert an unobserved order, version or pole")
        self.pending = models
        self.completed += 1
        self.waiting_for_support = False

    def choose(self, u: np.ndarray, response: np.ndarray, lengths: np.ndarray) -> Choice:
        """Use at most the first 12 steps. Never consult the held-out suffix or task tags."""
        if (self.waiting_for_support or u.shape != response.shape or u.shape[1:] != (CUT, 2)
                or lengths.shape != (len(u),) or (lengths < 1).any() or (lengths > CUT).any()):
            raise ValueError("One censored prefix per trajectory required")
        self.waiting_for_support = True
        current = self.stored[self.active]
        if lengths.max() < max(HORIZONS):
            self.pending = ()
            return Choice(current, current, False, False, self.active, ())
        live = {0, self.active}
        pool = [s for k, s in self.stored.items() if self.method != "recent" or k in live]
        scores = {s: score(predict(s, u), response, lengths) for s in (*pool, *self.pending)}
        if not all(np.isfinite(x).all() for x in scores.values()):
            raise ValueError("Incomplete validation feedback")

        def order(s):
            return (scores[s].mean(), s.depth, s.version, s.pole)

        def best(candidates):
            champion = min(candidates, key=order)
            old = champion if superior(scores[champion].mean(), scores[current].mean()) else current
            for p in sorted(self.pending, key=order):
                if not superior(scores[p].mean(), scores[champion].mean()):
                    break
                if self.method in ("grow", "fifo", "pixels", "recent") and p.depth > self.highest:
                    lower = min((s for s in self.pending if s.depth < p.depth), key=order)
                    if (not superior(scores[p].mean(), scores[lower].mean())
                            or not (scores[p] < scores[lower]).all()):
                        continue
                return p
            return old

        selected = best(pool)
        limited = best([s for s in pool if s.version in live])
        dormant = selected.version in self.stored and selected.version not in live
        new = selected.version not in self.stored
        grew = selected.depth > self.highest
        panel = tuple((s.version, s.depth, s.pole, scores[s].tolist()) for s in scores)
        old = self.active
        if new and len(self.stored) > LIMIT:
            victim = min((k for k in self.stored if k not in live), key=lambda k: (self.touched[k], k))
            del self.touched[victim], self.stored[victim]
        self.stored[selected.version] = selected
        self.active = selected.version
        self.touched[self.active] = self.completed
        self.highest = max(self.highest, selected.depth)
        self.pending = ()
        return Choice(selected, limited, dormant, grew, old, panel)


def linear_map(model: Slot, past: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct H and b so a flattened future command plan maps to H u + b."""
    dim = 2*horizon
    if past.ndim != 2 or past.shape[1] != 2 or horizon < 1:
        raise ValueError("Invalid prefix for inversion")
    h = predict(model, np.eye(dim).reshape(dim, horizon, 2)).reshape(dim, dim).T
    extended = np.vstack((past, np.zeros((horizon, 2))))[None]
    offset = predict(model, extended)[0, -horizon:].reshape(dim)
    return h, offset


def correct(model: Slot, past: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    """Bounded finite-horizon compensation. A nominal slot preserves raw requests."""
    if (past.shape != (25, 2) or nominal.shape != (25, 2) or not np.isfinite(past).all()
            or not np.isfinite(nominal).all()):
        raise ValueError("Expected two real 25-step plans")
    if not model.version:
        return nominal.copy()
    h, b = linear_map(model, past.clip(-1., 1.), 25)
    v = np.clip(nominal, -1., 1.).astype(float).ravel()
    integrate = np.kron(np.tri(25), np.eye(2))
    metric = np.eye(50)+.25*integrate.T @ integrate
    gram = h.T @ metric @ h + .08*np.eye(50)
    rhs = h.T @ metric @ (v-b) + .08*v
    step = 1. / np.linalg.eigvalsh(gram)[-1]
    current = y = v
    t = 1.
    for _ in range(80):
        nxt = np.clip(y-step*(gram@y-rhs), -1., 1.)
        u = (1.+sqrt(1.+4*t*t))/2.
        y = nxt+(t-1.)/u*(nxt-current)
        current, t = nxt, u
    return current.reshape(25, 2).astype("f")

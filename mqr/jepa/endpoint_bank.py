"""Fit actuator memory using only two observations per independently replanned episode.

The learned filter represents a conformal spatial gain and a depth-d temporal
response. The same endpoint correction applies to any action queue. Only
committed earlier batches may supply new filters to a per-episode query.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt

import numpy as np
import torch

from . import response_order as ports

POLES = (0., .25, .5, .75, .875)
BANKS = ("grow", "static", "first", "open", "delay", "recent", "pixels")
METHODS = ("original", *BANKS, "isolated", "refit", "no_recall", "active", "cold", "lower")
MAX_ORDER = 4
CAPACITY = 8


def coefficients(depth: int, pole: float) -> np.ndarray:
    """Project orthogonal ports onto the pre-write state of d stable lag filters."""
    if depth not in range(MAX_ORDER + 1) or not 0 <= pole < 1 or (depth == 0 and pole != 0):
        raise ValueError("Invalid causal lag family")
    if not depth:
        return np.ones(1)
    scale = sqrt(1. - pole*pole) / (1. + pole)**depth
    return np.array([0.] + [scale * (-1)**k * comb(depth - 1, k) * pole**(depth - 1 - k)
                            for k in range(depth)], dtype=float)


@dataclass(frozen=True)
class Model:
    """A fixed version with two real gain components. Depth zero has no stored lag."""
    version: int
    depth: int
    pole: float
    real: float
    imag: float

    def __post_init__(self) -> None:
        coefficients(self.depth, self.pole)
        if (self.version < 0 or not np.isfinite([self.real, self.imag]).all()
                or not self.version and (self.depth, self.real, self.imag) != (0, 1., 0.)):
            raise ValueError("Invalid gain or non-identity origin")

    def slot(self) -> ports.Slot:
        gain = np.array([[self.real, self.imag], [-self.imag, self.real]], dtype=float)
        beta = coefficients(self.depth, self.pole)[:, None, None] * gain
        return ports.Slot(self.version, self.pole, beta.reshape(-1, 2))

    def packet(self) -> dict:
        return dict(version=self.version, depth=self.depth, pole=self.pole, real=self.real, imag=self.imag)


IDENTITY = Model(0, 0, 0., 1., 0.)


def basis(u: np.ndarray, depth: int, pole: float) -> np.ndarray:
    """[episodes,25,2] clipped physical requests to [episodes,2] unit-gain displacements."""
    if (u.ndim != 3 or u.shape[1:] != (25, 2) or not np.isfinite(u).all()
            or np.any(np.abs(u) > 1.)):
        raise ValueError("Expected finite bounded 25-step commands")
    c = coefficients(depth, pole)
    taps = ports.features(u, pole, depth).sum(1).reshape(len(u), depth + 1, 2)
    return (taps * c[None, :, None]).sum(1)


def loss(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 1., .5*a*a, a-.5)


def gains(x: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched conformal IRLS with a unit weight on the identity prior.

    x is [models, examples, 2], target [examples, 2]. Models never share
    residual weights. There is no real-valued pose or task ID input.
    """
    if (x.ndim != 3 or x.shape[-1] != 2 or x.shape[1:] != target.shape or not len(target)
            or x.dtype != torch.double or target.dtype != torch.double or not len(x)
            or not torch.isfinite(x).all() or not torch.isfinite(target).all()):
        raise ValueError("Nonempty groups of paired FP64 displacements required")
    xx = x.square().sum(2)
    re = (x * target).sum(2)
    im = x[..., 0]*target[:, 1] - x[..., 1]*target[:, 0]
    w = torch.ones_like(re)
    for _ in range(6):
        denom = 1. + (w*xx).sum(1)
        a = (1. + (w*re).sum(1)) / denom
        b = (w*im).sum(1) / denom
        y = torch.stack((a[:, None]*x[..., 0] - b[:, None]*x[..., 1],
                         b[:, None]*x[..., 0] + a[:, None]*x[..., 1]), -1)
        norm = torch.linalg.vector_norm(y - target, dim=-1)
        w = norm.clamp_min(1.).reciprocal()
    score = (norm - .5).where(norm > 1., .5 * norm.square()).sum(1)
    score = score + .5 * ((a-1.).square() + b.square())
    return torch.stack((a, b), 1), score


@dataclass(frozen=True)
class Candidate:
    model: Model
    cost: float

    def packet(self) -> dict:
        return dict(fit=self.cost, model=self.model.packet())


def fit(u: np.ndarray, y: np.ndarray, highest: int, version: int,
        *, delays: bool = False, device: str) -> tuple[Candidate, ...]:
    """One proposal per available order, with no fitted parameters for an empty batch."""
    if (highest not in range(MAX_ORDER + 1) or version < 1 or y.shape != (len(u), 2)
            or u.shape != (len(y), 25, 2)):
        raise ValueError("Unexpected support dimensions")
    if not len(u):
        return ()
    pairs = [(d, r) for d in range((highest if len(u) > 1 else 0) + 1)
             for r in ((0.,) if d == 0 or delays else POLES)]
    x = np.stack([basis(u, d, r) for d, r in pairs])
    values, scores = gains(torch.as_tensor(x, dtype=torch.double, device=device),
                           torch.as_tensor(y, dtype=torch.double, device=device))
    ab, cost = values.cpu().numpy(), scores.cpu().numpy()
    candidates = {}
    for j, (d, r) in enumerate(pairs):
        m = Model(version, d, r, float(ab[j, 0]), float(ab[j, 1]))
        if d not in candidates or cost[j] < candidates[d].cost:
            candidates[d] = Candidate(m, float(cost[j]))
    return tuple(candidates.values())


def local_adjust(prior: Model, u: np.ndarray, y: np.ndarray) -> Model:
    """A temporary single-endpoint fit with weight nine on the prior, never retained."""
    if u.shape != (25, 2) or y.shape != (2,) or not np.isfinite(y).all():
        raise ValueError("Expected a single trajectory")
    x = basis(u[None], prior.depth, prior.pole)[0]
    g, z = complex(prior.real, prior.imag), complex(*x)
    e = complex(*y) - g*z
    if abs(e) <= 1.:
        return prior
    g += z.conjugate() * e / (9. + abs(z)**2)
    return Model(max(1, prior.version), prior.depth, prior.pole, g.real, g.imag)


def better(a: float, b: float) -> bool:
    return a < .90*b and a < b-.02


class Bank:
    """Immutable current cohort with separate read and write APIs.

    Queries read one row. Only after committing every row may the caller pass
    completed endpoints to advance. The controller never sees transmission IDs.
    """

    def __init__(self, mode: str):
        if mode not in BANKS:
            raise ValueError("Unknown routing mode")
        self.mode = mode
        self.active = IDENTITY
        self.accepted = {0: IDENTITY}
        self.touched = {0: 0}
        self.pending: tuple[Candidate, ...] = ()
        self.highest = {"first": 1, "open": MAX_ORDER}.get(mode, 0)
        self.round = 0
        self._limit: int | None = None

    def available(self) -> tuple[Model, ...]:
        return tuple(self.accepted.values()) + tuple(c.model for c in self.pending)

    def penalties(self, u: np.ndarray, y: np.ndarray) -> dict[Model, np.ndarray]:
        if y.shape != (len(u), 2) or not np.isfinite(y).all():
            raise ValueError("Invalid visual differences")
        memo, result = {}, {}
        for s in self.available():
            key = (s.depth, s.pole)
            if key not in memo:
                memo[key] = basis(u, *key)
            z = memo[key]
            gain = np.array([[s.real, s.imag], [-s.imag, s.real]])
            result[s] = loss(np.linalg.norm(z @ gain - y, axis=1))
        return result

    def choose(self, scores: dict[Model, float], *, restrict: bool = False) -> Model:
        current = self.active
        pool = [s for s in self.accepted.values()
                if (not restrict and self.mode != "recent") or s.version in (0, current.version)]
        order = lambda m: (scores[m], m.depth, m.version, m.pole)
        champion = min(pool, key=order)
        old = champion if better(scores[champion], scores[current]) else current
        for s in sorted((c.model for c in self.pending), key=order):
            if not better(scores[s], scores[champion]):
                break
            if self.mode not in ("static", "first", "open") and s.depth > self.highest:
                ref = min(scores[a.model] for a in self.pending if a.model.depth < s.depth)
                if not better(scores[s], ref):
                    continue
            return s
        return old

    def query(self, u: np.ndarray, y: np.ndarray) -> tuple[list[Model], list[Model]]:
        """One decision per row with no reduction across simultaneous measurements."""
        if self._limit is not None:
            raise ValueError("Incomplete update")
        part = self.penalties(u, y)
        full, limited = [], []
        for i in range(len(u)):
            scores = {k: float(v[i]) for k, v in part.items()}
            full.append(self.choose(scores))
            limited.append(self.choose(scores, restrict=True))
        return full, limited

    def promote(self, u: np.ndarray, y: np.ndarray) -> int:
        """Confirm the previous proposals only after the current plans are durable."""
        if self._limit is not None or u.shape != (len(y), 25, 2) or y.shape != (len(u), 2):
            raise ValueError("Incomplete support update")
        if len(u):
            scores = {k: float(v.mean()) for k, v in self.penalties(u, y).items()}
            winner = self.choose(scores)
            if winner.version not in self.accepted and len(self.accepted) > CAPACITY:
                victim = min((k for k in self.accepted if k not in (0, self.active.version)),
                             key=lambda k: (self.touched[k], k))
                del self.accepted[victim], self.touched[victim]
            self.active = self.accepted[winner.version] = winner
            self.highest = max(self.highest, winner.depth)
            self.touched[winner.version] = self.round + 1
        self.pending = ()
        self.round += 1
        order = {"static": 0, "first": 1, "open": MAX_ORDER}.get(self.mode, min(MAX_ORDER, self.highest + 1))
        self._limit = order if len(u) > 1 else len(u) - 1
        return max(0, self._limit)

    def stage(self, candidates: tuple[Candidate, ...]) -> None:
        if (self._limit is None or tuple(x.model.depth for x in candidates) != tuple(range(self._limit + 1))
                or any(x.model.version != self.round or x.model.pole not in POLES
                       or self.mode == "delay" and x.model.pole != 0.
                       or not np.isfinite(x.cost) for x in candidates)):
            raise ValueError("Inconsistent proposed filters")
        self.pending = candidates
        self._limit = None

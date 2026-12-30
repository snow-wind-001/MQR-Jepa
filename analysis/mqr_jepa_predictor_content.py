"""Offline, fixed-coordinate diagnostics for equal-length visual sequences."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


def spectrum(features: np.ndarray) -> dict:
    """Entropy rank of a centered covariance, reported separately from its scale."""
    if features.ndim < 2 or not np.isfinite(features).all() or features.size == 0:
        raise ValueError("Invalid feature sample")
    x = np.asarray(features, dtype=np.float64).reshape(-1, features.shape[-1])
    x = x-x.mean(0)
    values = np.linalg.eigvalsh(x.T @ x/len(x))[::-1].clip(0)
    total = float(values.sum())
    fraction = values/total if total > 1.e-20 else np.zeros_like(values)
    p = fraction[fraction > 0]
    return dict(spectrum=values.tolist(), rms=float(np.sqrt(total/x.shape[1])),
                leading=float(fraction[0]), rank=float(np.exp(-p@np.log(p))) if p.size else 0.,
                ceiling=min(x.shape[1], len(x)-1))


def retrieval(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[B,T,D] -> [B,T] unique nearest match in time and among sources at the same time.

    Center both tensors by the same origin before dot products. An exact tie or
    a difference at roundoff scale is a miss, including identical true frames.
    """
    if (query.ndim != 3 or query.shape != reference.shape or min(query.shape[:2]) < 2
            or not np.isfinite(query).all() or not np.isfinite(reference).all()):
        raise ValueError("Retrieval needs at least two sources and two times")
    a, b = np.asarray(query, dtype=np.float64), np.asarray(reference, dtype=np.float64)

    def match(x, y):
        origin = y.mean(1, keepdims=True)
        x, y = x-origin, y-origin
        dist = (np.square(x).sum(-1)[:, :, None]+np.square(y).sum(-1)[:, None, :]
                -2.*(x @ y.transpose(0, 2, 1))).clip(0)
        ids = np.arange(x.shape[1])
        own = dist[:, ids, ids].copy()
        dist[:, ids, ids] = np.inf
        return own+1.e-12*np.maximum(1., own) < dist.min(-1)

    return match(a, b), match(a.swapaxes(0, 1), b.swapaxes(0, 1)).T


def state_axes(state: np.ndarray) -> np.ndarray:
    """PushT pusher x/y, object x/y, sin/cos of yaw, pusher velocity x/y."""
    x = state.astype(np.float64)
    if x.ndim != 3 or x.shape[2] != 7 or not np.isfinite(x).all():
        raise ValueError("Expected finite [B,T,7] labels")
    return np.concatenate((x[:, :, :4], np.sin(x[:, :, 4:5]), np.cos(x[:, :, 4:5]), x[:, :, 5:]), 2)


@dataclass(frozen=True)
class StateProbe:
    center: np.ndarray
    scale: np.ndarray
    location: np.ndarray
    spread: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, labels: np.ndarray) -> StateProbe:
        """Use only the probe partition to normalize and fit a standardized ridge."""
        if (x.ndim != 3 or x.shape[:2] != labels.shape[:2] or labels.shape[2:] != (8,)
                or not np.isfinite(x).all() or not np.isfinite(labels).all()):
            raise ValueError("Mismatched labels or representations")
        x = x.astype(np.float64).reshape(-1, x.shape[2])
        y = labels.astype(np.float64).reshape(-1, 8)
        u, s = x.mean(0), x.std(0).clip(1.e-10)
        v, t = y.mean(0), y.std(0).clip(1.e-10)
        x, y = (x-u)/s, (y-v)/t
        lhs = x.T@x
        reg = .01*np.trace(lhs)/len(lhs)
        w = np.linalg.solve(lhs+max(reg, 1.e-10)*np.eye(len(lhs)), x.T@y)
        return cls(u, s, v, t, w)

    def error(self, x: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
        """Squared errors split into four physical groups, in probe-set standard units."""
        if x.shape[:2] != labels.shape[:2] or x.shape[2] != self.center.size or labels.shape[-1] != 8:
            raise ValueError("Probe data do not align")
        fitted = ((x-self.center)/self.scale) @ self.coefficients
        truth = (labels-self.location)/self.spread
        residual = np.square(fitted-truth).reshape(*labels.shape[:2], 4, 2).mean(-1)
        return {k: residual[:, :, i] for i, k in enumerate(("pusher", "object", "yaw", "speed"))}


def row_metrics(start: np.ndarray, query: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    """Per-origin, per-horizon errors relative to a fixed image coordinate system."""
    temporal, across = retrieval(query, reference)
    if start.shape != query[:, 0].shape:
        raise ValueError("No common trajectory start")
    a, b = (np.diff(np.concatenate((start[:, None], x), 1), axis=1)
            for x in (query, reference))
    scale = np.linalg.norm(a, axis=2)*np.linalg.norm(b, axis=2)
    return dict(mse=np.square(query-reference).mean(-1), temporal=temporal, across=across,
                cosine=(a*b).sum(-1)/scale.clip(1.e-12),
                movement=np.square(a-b).mean(-1), motion_energy=np.square(a).mean(-1))


def contrast(rows: np.ndarray, seed: int = 38177) -> dict:
    """Paired differences [training weight, source] with shared-source resampling."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 3 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected three matched weight rows")
    rng = np.random.default_rng(seed)
    values = x.mean(0)
    bootstrap = [values[rng.integers(len(values), size=(500, len(values)))].mean(1) for _ in range(20)]
    v = x.mean(1)
    signs = np.asarray(list(product((-1., 1.), repeat=3)))
    return dict(mean=float(x.mean()), weights=v.tolist(), n=int(len(values)),
                interval=np.quantile(np.concatenate(bootstrap), [.025, .975]).tolist(),
                p=float((abs(signs@v) >= abs(v.sum())-1.e-12).mean()))

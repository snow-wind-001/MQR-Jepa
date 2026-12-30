"""Score the same Guarded A candidate trajectories using one real endpoint error.

All inputs are local to one episode. A [6,D] path contains an initial
embedding and five unmodified predictions. The correction is deliberately
downstream of proposal generation, so there are no extra model calls.
"""
from __future__ import annotations

import numpy as np

MODES = ("baseline", "ring", "swap", "sum", "last", "endpoint", "observed",
         "constant", "reverse", "minimum", "mixed", "ring_mixed", "swap_mixed",
         "sum_mixed", "endpoint_mixed")


def unit(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x)
    return x/length if length > 1e-6 else np.zeros_like(x)


def direction(path: np.ndarray, goal: np.ndarray, actual: np.ndarray, mode: str) -> np.ndarray:
    """Read one SO(D+1) path state, or its matched controls, from a chosen plan."""
    mode = mode.removesuffix("_mixed")
    if mode == "last":
        return unit(path[-1] - path[-2])
    if mode == "endpoint":
        return unit(path[-1] - path[0])
    if mode == "observed":
        return unit(actual - path[0])
    if mode not in ("ring", "reverse", "swap", "sum"):
        raise ValueError("Unknown path direction")
    increments = np.diff(path.astype(np.float64), axis=0)
    scale = max(np.linalg.norm(goal-path[0]), 1e-6) / np.sqrt(5.)
    h = np.zeros(path.shape[1], dtype=np.float64)
    pole = 1.
    for i in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
        length = np.sqrt(increments[i] @ increments[i] + scale*scale)
        v = increments[i]/length
        if mode == "sum":
            h += v
        else:
            cos, dot = scale/length, h @ v
            h, pole = h + (pole - dot/(1.+cos))*v, cos*pole - dot
    if mode != "sum" and abs(h@h + pole*pole - 1.) > 1e-10:
        raise FloatingPointError("Path norm changed")
    return unit(h)


def scores(first: np.ndarray, goal: np.ndarray, future: np.ndarray,
           original: np.ndarray, mode: str, gain: float = .5) -> np.ndarray:
    """Return one cost for each of [N,6,D] candidates, using no state or reward."""
    if (mode not in MODES or not 0 <= gain <= 1 or first.ndim != 2 or first.shape[0] != 6
            or goal.shape != first.shape[1:] or future.ndim != 3 or future.shape[1:] != first.shape
            or not len(future) or original.shape != (len(future),)
            or not all(np.isfinite(a).all() for a in (first, goal, future, original))):
        raise ValueError("Invalid re-ranking inputs")
    if not np.all(future[:, 0] == future[0, 0]):
        raise ValueError("Candidates must share the same observation")
    if mode == "baseline" or gain == 0.:
        return original.copy()
    mixed = mode == "mixed" or mode.endswith("_mixed")
    paths = future[:, 1:] if mixed or mode == "minimum" else future[:, -1:]
    t = paths.astype(np.float64)
    g = goal.astype(np.float64)
    prior = first.astype(np.float64)
    seen = future[0, 0].astype(np.float64)
    initial_cost = np.square(t-g).sum(2)
    # Keep the original terminal score including its floating point rounding.
    cost = initial_cost.copy()
    cost[:, -1] = original
    if mode not in ("minimum", "mixed"):
        if mode == "constant":
            alpha = np.ones(t.shape[:2])
        else:
            h = direction(prior, g, seen, mode)
            source = prior[-1]-prior[0]
            projection = source@h
            norm = projection**2 + .05*(source@source)
            alpha = np.clip(((t-seen)@h)*projection/max(1e-12, norm), -1., 1.)
        sign = -1. if mode == "reverse" else 1.
        offset = sign * gain * alpha
        innovation = seen-prior[-1]
        cost += offset * (2.*((t-g)@innovation) + offset * (innovation@innovation))
    if mode == "minimum":
        return cost.min(1)
    if mixed:
        return .5*(cost.min(1)+cost[:, -1])
    return cost[:, -1]


def choose(first: np.ndarray, goal: np.ndarray, future: np.ndarray,
           original: np.ndarray, mode: str, gain: float = .5) -> int:
    """Match upstream's strict improvement rule, including first occurrence of ties."""
    return int(scores(first, goal, future, original, mode, gain).argmin())

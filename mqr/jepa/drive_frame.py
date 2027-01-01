"""Factor a lateral motor reversal out of a longitudinal skill lookup.

This assumes separable axes and a known probe with a pure x prefix followed
by opposite y pulses. Changing friction, gain or the probe schedule need not
preserve the sign estimate. The routine has no access to simulator state.
"""
from __future__ import annotations

import numpy as np


def lateral_response(obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Infer +/-1 (0 if ambiguous) from [B,10,16] readings and [B,9,2] inputs."""
    x, u = np.asarray(obs), np.asarray(actions)
    if (x.ndim != 3 or x.shape[1:] != (10, 16) or u.shape != (len(x), 9, 2)
            or not np.isfinite(x).all() or not np.isfinite(u).all()):
        raise ValueError("Expected finite P1 probe observations and commands")
    if (np.any(u[:, :3, 1] != 0) or not np.all(u[:, 3:6, 1] > 0)
            or not np.all(u[:, 6:9, 1] < 0)):
        raise ValueError("Need a pure longitudinal prefix and opposed lateral pulses")
    v = x[:, (3, 6, 9), 3].astype(np.float64)
    forward = np.sign(v[:, 1] - v[:, 0])
    withdraw = np.sign(v[:, 1] - v[:, 2])
    return np.where(forward == withdraw, forward, 0).astype(np.int8)


def majority_frame(signs: np.ndarray) -> int:
    """Require a strict majority across the entire support, including abstentions."""
    x = np.asarray(signs)
    if x.ndim != 1 or not x.size or not np.isin(x, (-1, 0, 1)).all():
        raise ValueError("Expected a nonempty vector of ternary responses")
    for sign in (1, -1):
        if np.sum(x == sign)*2 > len(x):
            return sign
    return 0


def fallback_frame(routes: np.ndarray, signs: np.ndarray, reference: int) -> np.ndarray:
    """Only unmatched probes with consistent opposite response can change frame."""
    idx, signs = np.asarray(routes), np.asarray(signs)
    if (reference not in (-1, 1) or idx.ndim != 1 or idx.shape != signs.shape
            or not np.issubdtype(idx.dtype, np.integer) or np.any(idx < 0)
            or not np.isin(signs, (-1, 0, 1)).all()):
        raise ValueError("Invalid direction or route")
    return np.where((idx == 0) & (signs == -reference), -1, 1)

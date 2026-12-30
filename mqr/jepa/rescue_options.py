"""Bounded PushT alternatives from one frozen Direct replan and a fixed inverse map."""
from __future__ import annotations

import numpy as np

from .signed_live import encode_tail, physical_commands

# Tie order is fixed. The last three arms are outside the learnable menu.
OPTIONS = ("frozen", "predict5", "predict15", "predict25", "double15", "double25")
BASELINES = ("observed15", "damp15", "reverse15")
ARMS = OPTIONS + BASELINES
TAILS = (0, 5, 15, 25, 15, 25, 15, 15, 15)


def proposals(current: np.ndarray, goal: np.ndarray, endpoint: np.ndarray, nominal: np.ndarray,
              scaler: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Return physical [method,B,25,2] commands and cumulative requested corrections.

    Only accepts the current [B,D] image, a goal, a model forecast, standardized
    [B,5,10] nominal commands, a [2,2] scaler and a shared [D,2] readout.
    """
    if (current.ndim != 2 or not current.size or current.shape != goal.shape or
            current.shape != endpoint.shape or nominal.shape != (len(current), 5, 10) or
            weights.shape != (current.shape[1], 2) or
            any(x.dtype.kind != "f" or not np.isfinite(x).all()
                for x in (current, goal, endpoint, nominal, weights, scaler))):
        raise ValueError("Invalid nominal commands or planning inputs")
    original = physical_commands(nominal, scaler)
    limit = float(np.sqrt(np.mean(np.square(scaler[1], dtype=np.float64))))
    total = original.sum(axis=1, dtype=np.float64)
    remaining = (goal.astype(np.float64)-endpoint) @ weights
    observed = (goal.astype(np.float64)-current) @ weights-total
    terms = np.stack((np.zeros_like(total), remaining, remaining, remaining,
                      2*remaining, 2*remaining, observed, -.5*total, -remaining))
    plans, capped, errors = [original], [np.zeros(len(original), dtype=bool)], [0.]
    for n, tail in enumerate(TAILS[1:], start=1):
        change = terms[n]/tail
        size = np.linalg.norm(change, axis=1, keepdims=True)
        limited = change/np.maximum(size/limit, 1.)
        desired = original.copy()
        desired[:, -tail:] = original[:, -tail:]+limited[:, None, :]
        actual, error = encode_tail(nominal, desired, scaler, tail)
        plans.append(physical_commands(actual, scaler))
        capped.append(size[:, 0] > limit)
        errors.append(error)
    return dict(physical=np.stack(plans), requested=terms, capped=np.stack(capped),
                roundtrip=np.asarray(errors))

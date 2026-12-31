"""Bounded impulse correction on a native 25-step, two-motor action queue."""
from __future__ import annotations

import numpy as np


def cancel_impulse(plan: np.ndarray, equivalent: np.ndarray, *, gain: float = 1.,
                   start: int = 0, duration: int = 5, limit: float = .12) -> np.ndarray:
    """Offset [B,25,2] float32 requests by a bounded fraction of [B,2] residual impulse.

    The estimate must already use summed physical command units. The interval
    is relative to the current queue. Do not modify the submitted plan or
    pre-clip its nominal requests to actuator limits.
    """
    if (not isinstance(plan, np.ndarray) or plan.dtype != np.float32 or plan.ndim != 3
            or plan.shape[1:] != (25, 2) or not isinstance(equivalent, np.ndarray)
            or equivalent.shape != (len(plan), 2) or equivalent.dtype.kind != "f"
            or not np.isfinite(plan).all() or not np.isfinite(equivalent).all()):
        raise ValueError("Expected finite physical [B,25,2] requests and floating [B,2] estimates")
    if (type(start) is not int or type(duration) is not int or start < 0 or duration < 1
            or start+duration > 25 or not np.isfinite(gain) or not np.isfinite(limit) or limit <= 0.):
        raise ValueError("Invalid gain, duration or increment bound")
    delta = equivalent.astype(np.float64)*(-gain/duration)
    if not np.isfinite(delta).all():
        raise ValueError("Impulse outside floating-point range")
    length = np.hypot(delta[:, 0], delta[:, 1])
    delta /= np.maximum(1., length[:, None]/limit)
    out = plan.copy()
    span = slice(start, start+duration)
    out[:, span] = plan[:, span].astype(np.float64)+delta[:, None]
    if not np.isfinite(out).all():
        raise ValueError("Unrepresentable revised command")
    return out

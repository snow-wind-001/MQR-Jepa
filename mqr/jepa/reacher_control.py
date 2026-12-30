"""Causal correction of the second camera observation in an INTACT Direct plan."""
from __future__ import annotations

import numpy as np

from .view_memory import apply_bias

PIXELS = ("raw", "spatial", "local", "stale")
RIGID = ("center", "rotation", "reverse", "sum")
MODES = ("raw_ring", "spatial", "spatial_ring", "spatial_swap", "spatial_sum",
         "local", "local_ring", "local_swap", "local_sum", "stale", *RIGID)


def intervention(mode: str) -> tuple[str, str | None]:
    """Return the camera rule and optional path-memory intervention."""
    if mode in ("direct", "identity"):
        return "raw", None
    if mode not in MODES:
        raise ValueError("Unexpected Reacher control")
    view, _, path = mode.partition("_")
    return view, ("progress_"+path if path else None)


def local_frame(initial: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep large within-episode changes. Compute a separate robust fence per camera."""
    if (current.dtype != np.uint8 or initial.dtype != np.uint8 or current.shape != initial.shape
            or current.ndim != 4 or current.shape[-1] != 3 or not all(current.shape)):
        raise ValueError("Expected aligned uint8 [N,H,W,3] images")
    residual = abs(current.astype(np.int16)-initial).max(-1)
    low, high = np.quantile(residual, [.25, .75], axis=(1, 2), keepdims=True)
    keep = residual > high+3.*(high-low)
    return np.where(keep[:, :, :, None], current, initial), keep.mean((1, 2))


def correct(view: str, current: np.ndarray, *, initial: np.ndarray | None = None,
            field: np.ndarray | None = None) -> np.ndarray:
    """Consume only the data authorized for this correction."""
    if ((view in ("stale", "local")) != (initial is not None)
            or (view == "spatial") != (field is not None)):
        raise ValueError("Inconsistent history or calibration access")
    if view == "stale":
        if initial.shape != current.shape or initial.dtype != np.uint8:
            raise ValueError("Inconsistent frozen frame")
        return initial.copy()
    if view == "local":
        return local_frame(initial, current)[0]
    if view == "spatial":
        return apply_bias(current, field)
    if view == "raw" or view in RIGID:
        return current
    raise ValueError("Unknown camera adjustment")

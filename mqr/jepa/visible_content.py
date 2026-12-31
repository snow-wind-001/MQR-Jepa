"""Support-only linear diagnostics for visible object content in predicted video codes."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch


class Map(NamedTuple):
    """An affine map on the last axis. Row vectors multiply weight on the left."""
    weight: np.ndarray
    bias: np.ndarray

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return z.astype(float) @ self.weight + self.bias


def labels(rgb: np.ndarray, threshold: int) -> dict[str, np.ndarray]:
    """Visible red occupancy on a 14x14 grid and (column, row) on 224x224 RGB.

    The placeholder center of empty frames is always accompanied by zero area.
    A caller using the center must mask these frames. No connected-component
    selection is performed because the rod can occlude the middle of the T.
    """
    if (rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3) or rgb.dtype != np.uint8
            or not len(rgb) or not 0 < threshold < 255):
        raise ValueError("Expected a nonempty uint8 RGB video and a positive color gap")
    r = rgb[..., 0].astype(np.int16)
    visible = (r - np.maximum(rgb[..., 1], rgb[..., 2])) > threshold
    grid = visible.reshape(len(rgb), 14, 16, 14, 16).mean((2, 4)).reshape(len(rgb), 196)
    count = visible.sum((1, 2))
    axis = np.arange(224)
    center = np.stack((visible.sum(1) @ axis, visible.sum(2) @ axis), 1) / np.maximum(count[:, None], 1)
    border = visible[:, [0, -1]].any((1, 2)) | visible[:, :, [0, -1]].any((1, 2))
    return dict(target=np.column_stack((grid, center)), count=count, border=border)


def fit(x: np.ndarray, y: np.ndarray, *, device: str) -> Map:
    """Ridge on standardized [N,d] content with an unpenalized intercept and .01*N penalty."""
    if (x.ndim != 2 or y.ndim != 2 or len(x) < 2 or len(x) != len(y)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected paired finite features and targets")
    a, b = (torch.as_tensor(v, dtype=torch.float64, device=device) for v in (x, y))
    mean = a.mean(0)
    scale = a.std(0, unbiased=False).clamp_min(1.e-10)
    z = (a - mean) / scale
    h = z.T @ z + .01 * len(x) * torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    weight = torch.linalg.solve(h, z.T @ (b - b.mean(0))) / scale[:, None]
    offset = b.mean(0) - mean @ weight
    return Map(weight.cpu().numpy(), offset.cpu().numpy())


def decode(x: np.ndarray, target: np.ndarray, count: np.ndarray, *, device: str) -> Map:
    """Fit one common occupancy decoder, with optional censoring for visible centers."""
    if (target.shape != (len(x), 198) or count.shape != (len(x),) or (count < 0).any()
            or not np.allclose(target[:, :196].sum(1) * 256, count)):
        raise ValueError("Invalid target geometry")
    valid = count > 0
    if valid.all():
        return fit(x, target, device=device)
    a = fit(x, target[:, :196], device=device)
    b = fit(x[valid], target[valid, 196:], device=device)
    return Map(np.column_stack((a.weight, b.weight)), np.r_[a.bias, b.bias])


def register(frames: np.ndarray, episodes: np.ndarray, first: int) -> tuple:
    """One support example per frame and no shared frame across the episode split."""
    if frames.ndim != 2 or frames.shape[1] != 11 or episodes.shape != (len(frames),):
        raise ValueError("Expected aligned eleven-image windows")
    mask = episodes < first
    if (not mask.any() or mask.all() or (np.diff(episodes) < 0).any()
            or not (np.diff(frames, axis=1) == 5).all() or (frames < 0).any()
            or np.intersect1d(frames[mask], frames[~mask]).size):
        raise ValueError("Missing, overlapping or misaligned frame groups")
    unique, pos, inv = np.unique(frames.ravel(), return_index=True, return_inverse=True)
    inv = inv.reshape(frames.shape)
    support = np.unique(inv[mask])
    return unique, pos, inv, support


def mismatched(starts: np.ndarray) -> np.ndarray:
    """Cycle among four distinct episodes at the same window number modulo its length."""
    if starts.ndim != 2 or starts.shape[1] != 2 or not len(starts):
        raise ValueError("Expected episode and start per evaluation window")
    base = starts[:, 0].min()
    ids = starts[:, 0] - base
    counts = np.bincount(ids)
    if len(counts) % 4 or not counts.all() or (np.diff(ids) < 0).any():
        raise ValueError("Incomplete ordered quartets")
    offsets = np.cumsum(counts) - counts
    rank = np.arange(len(starts)) - offsets[ids]
    if not np.array_equal(rank * 25, starts[:, 1]):
        raise ValueError("Unexpected window stride")
    other = ids // 4 * 4 + (ids + 1) % 4
    return offsets[other] + rank % counts[other]


def coefficients(current: np.ndarray, target: np.ndarray, final: np.ndarray) -> tuple:
    """Least-squares step toward the common endpoint for masks and centers separately."""
    if (current.ndim != 2 or current.shape != target.shape or target.shape != final.shape
            or current.shape[1] != 198):
        raise ValueError("Need matching occupancy and center arrays")
    mean = final.mean(0)
    step = mean - current
    alpha = np.zeros(198)
    for k in (slice(None, 196), slice(196, None)):
        numer = (step[:, k] * target[:, k]).sum()
        alpha[k] = np.clip(numer / max(1.e-12, np.square(step[:, k]).sum()), 0., 1.)
    return mean, alpha

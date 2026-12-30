"""Mask teachers and moment readouts for disconnected regions of one color."""
from __future__ import annotations

import numpy as np

from .motion_regions import MIN_PIXELS, ORIENTATION_FLOOR, Segmenter


def components(mask: np.ndarray, grouping: str) -> np.ndarray:
    """Return a binary image of the largest region, or a union of its substantial parts."""
    import cv2

    if mask.ndim != 2 or grouping not in ("single", "union"):
        raise ValueError("Expected an image and a known grouping rule")
    n, labels, counts, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    area = counts[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    maximum = area.max()
    if grouping == "single":
        keep = area == maximum
        if maximum < MIN_PIXELS:
            return np.zeros_like(mask, dtype=bool)
        return labels == labels.ravel()[np.argmax(keep[labels])]
    accepted = (area >= MIN_PIXELS) & (8*area >= maximum)
    return accepted[labels]


def moment(mask: np.ndarray) -> np.ndarray:
    """Use every retained pixel once, including for multiple disconnected components."""
    if mask.ndim != 2:
        raise ValueError("Expected a single binary image")
    y, x = np.nonzero(mask)
    if len(x) < MIN_PIXELS:
        return np.zeros(9)
    u = x+1j*y
    center = u.mean()
    radius = np.sqrt(np.square(abs(u-center)).mean())
    r = (u-center)/radius
    a = (r**3).mean()*(r**2).mean().conjugate()
    strength = abs(a)
    arrow = a/strength if strength >= ORIENTATION_FLOOR else 0j
    return np.array([center.real, center.imag, len(x), radius, arrow.real, arrow.imag,
                     strength, 1., float(strength >= ORIENTATION_FLOOR)])


def teacher(engine: Segmenter, frame: np.ndarray, grouping: str) -> np.ndarray:
    """Return [K,H,W] masks from a fixed RGB palette. Training and scoring only."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a single RGB frame")
    codes = engine.table[frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]]
    return np.stack([components(codes == k+1, grouping) for k in range(engine.size)])


def extract(engine: Segmenter, images: np.ndarray, grouping: str) -> np.ndarray:
    """[B,T,H,W,3] -> [B,T,K,9], without labels, actions or simulator inputs."""
    if images.ndim != 5:
        raise ValueError("Expected a batch of image sequences")
    flat = images.reshape(-1, *images.shape[2:])
    rows = [np.stack([moment(m) for m in teacher(engine, x, grouping)]) for x in flat]
    return np.stack(rows).reshape(len(images), images.shape[1], engine.size, 9)

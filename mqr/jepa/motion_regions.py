"""Visual pseudo-targets for two moving components; no simulation or control API.

Color separation and a non-symmetric shape are assumptions. The orientation
is relative to an unknown, object-specific rest orientation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RADIUS = 28
MIN_PIXELS = 12
ORIENTATION_FLOOR = .02
CHANNELS = ("x", "y", "area", "radius", "cos", "sin", "strength", "valid", "oriented")


def centers(images: np.ndarray) -> np.ndarray:
    """Choose three separated RGB histogram modes, breaking ties lexicographically."""
    if images.dtype != np.uint8 or images.shape[-1] != 3 or images.ndim < 3:
        raise ValueError("Expected RGB uint8 calibration images")
    hist = np.zeros(32**3, dtype=np.int64)
    for frame in images.reshape(-1, *images.shape[-3:]):
        x = frame.reshape(-1, 3)
        pixels = x[np.ptp(x, axis=1) > 25].astype(np.int32)//8
        ids = (pixels[:, 0]*32+pixels[:, 1])*32+pixels[:, 2]
        hist += np.bincount(ids, minlength=len(hist))
    selected = []
    for key in np.argsort(-hist, kind="stable"):
        if not hist[key]:
            break
        candidate = np.array(np.unravel_index(key, (32,)*3))*8.+3.5
        if all(np.linalg.norm(candidate-old) >= 63. for old in selected):
            selected.append(candidate)
            if len(selected) == 3:
                return np.stack(selected)
    raise ValueError("Three distinct chromatic components were not found")


def largest(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return x, y in the largest 8-connected component, raster order on ties."""
    import cv2

    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional binary mask")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n == 1:
        return np.empty(0), np.empty(0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    candidates = np.flatnonzero(areas == areas.max())+1
    label = min(candidates, key=lambda v:int(np.argmax(labels == v))) if len(candidates)>1 else candidates[0]
    y, x = np.nonzero(labels == label)
    return x.astype(float), y.astype(float)


def moments(mask: np.ndarray) -> np.ndarray:
    """Return a centroid and a first angular harmonic, each with an explicit visibility bit."""
    x, y = largest(mask)
    if len(x) < MIN_PIXELS:
        return np.zeros(len(CHANNELS))
    z = x+1j*y
    mu = z.mean()
    radius = float(np.sqrt(np.mean(np.square(abs(z-mu)))))
    unit = (z-mu)/radius
    arrow = (unit**3).mean() * (unit**2).mean().conjugate()
    strength = abs(arrow)
    valid = strength >= ORIENTATION_FLOOR
    angle = arrow/strength if valid else 0j
    return np.array([mu.real, mu.imag, len(x), radius, angle.real, angle.imag, strength, 1., float(valid)])


class Segmenter:
    """Use a palette lookup compiled only from discrete source RGB centers."""

    def __init__(self, palette: np.ndarray):
        if (palette.ndim != 2 or palette.shape[1] != 3 or not 1 <= len(palette) <= 3
                or not np.isfinite(palette).all() or (palette < 0).any() or (palette > 255).any()):
            raise ValueError("Expected one to three finite RGB centers")
        self.table = np.zeros((256, 256, 256), dtype=np.uint8)
        self.size = len(palette)
        for index, center in enumerate(palette):
            bounds = tuple(slice(max(0, int(c)-RADIUS), min(256, int(c)+RADIUS+2)) for c in center)
            sub = self.table[bounds]
            distances = sum((axis-c)**2 for axis,c in zip(np.ogrid[bounds], center, strict=True))
            mask = distances < RADIUS**2
            if sub[mask].any():
                raise ValueError("Overlapping palette entries")
            sub[mask] = index+1

    def extract(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected a single RGB frame")
        labels = self.table[frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]]
        return np.stack([moments(labels == k+1) for k in range(self.size)])

    def sequence(self, frames: np.ndarray) -> np.ndarray:
        if frames.ndim not in (4, 5) or not frames.size:
            raise ValueError("Expected [B,(T),H,W,3] images")
        flat = frames.reshape(-1, *frames.shape[-3:])
        return np.stack([self.extract(x) for x in flat]).reshape(*frames.shape[:-3], self.size, len(CHANNELS))


@dataclass(frozen=True)
class Calibration:
    colors: np.ndarray
    motion: np.ndarray
    correlation: np.ndarray
    order: tuple[int, int]

    @property
    def palette(self) -> np.ndarray:
        return self.colors[list(self.order)]

    def report(self) -> dict:
        return dict(colors=self.colors.tolist(), motion=self.motion.tolist(), correlation=self.correlation.tolist(),
                    order=list(self.order), palette=self.palette.tolist(), channels=list(CHANNELS))


def assign(colors: np.ndarray, measured: np.ndarray, displacement: np.ndarray) -> Calibration:
    """Assign the two most mobile colors using the correlation with trajectory motion."""
    if (measured.shape != (len(displacement), 3, 3, len(CHANNELS)) or colors.shape != (3, 3)
            or displacement.shape != (len(measured), 2, 2) or not np.isfinite(displacement).all()
            or not np.isfinite(measured).all()):
        raise ValueError("Invalid calibration records")
    motion, corr = [], []
    for j in range(3):
        x = measured[:, :, j]
        keep = (x[:, 1:, 7] > 0) & (x[:, :-1, 7] > 0)
        delta = np.diff(x[:, :, :2], axis=1)[keep]
        if len(delta) < 2:
            raise ValueError("Insufficient measurements for a color")
        motion.append(float(np.median(np.linalg.norm(delta, axis=-1))))
        u, y = displacement[keep].ravel(), delta.ravel()
        u, y = u-u.mean(), y-y.mean()
        corr.append(float((u @ y)/max(np.linalg.norm(u)*np.linalg.norm(y), 1.e-12)))
    mobile = sorted(range(3), key=lambda i:-motion[i])[:2]
    actuator, obj = sorted(mobile, key=lambda i:-corr[i])
    return Calibration(colors.copy(), np.asarray(motion), np.asarray(corr), (actuator, obj))

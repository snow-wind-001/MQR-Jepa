"""Small-support view calibration, using independent reference and live-camera observations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _images(rgb: np.ndarray) -> None:
    if rgb.ndim != 4 or not all(rgb.shape) or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected nonempty [N,H,W,3] uint8 images")


def bias_field(reference: np.ndarray, local: np.ndarray, *, spatial: bool = True) -> np.ndarray:
    """Median RGB offset on a fixed calibration set. No pose or outcome inputs."""
    _images(reference)
    _images(local)
    if reference.shape != local.shape:
        raise ValueError("Different calibration shapes")
    delta = reference.astype(np.int16)-local
    return np.median(delta, axis=0 if spatial else (0, 1, 2)).astype(np.float32)


def apply_bias(local: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Apply the same frozen map separately to every observed frame."""
    _images(local)
    if offset.shape not in ((3,), local.shape[1:]) or not np.isfinite(offset).all():
        raise ValueError("Expected a finite RGB channel or spatial shift")
    return np.clip(np.rint(local.astype(np.float32)+offset), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class ViewMap:
    """Rigid map of row vectors [N,D], from local to reference coordinates."""
    local: np.ndarray
    reference: np.ndarray
    rotation: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1:] != self.local.shape or not np.isfinite(x).all():
            raise ValueError("Invalid view embeddings")
        return (x-self.local) @ self.rotation + self.reference

    def state_bytes(self) -> int:
        return self.local.nbytes+self.reference.nbytes+self.rotation.nbytes


def half_alignment(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half the alignment angle in the oriented plane and its skew Cayley generator.

    Returns identity on zero or collinear data, where the plane is undetermined.
    """
    if (x.ndim != 1 or x.shape != y.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite vectors of the same width")
    eye = np.eye(len(x))
    x, y = x.astype(float), y.astype(float)
    a, b = np.linalg.norm(x), np.linalg.norm(y)
    if min(a, b) <= 1.e-10:
        return eye, np.zeros_like(eye)
    u = x/a
    target = y/b
    cosine = target @ u
    v = target-cosine*u
    v -= (v @ u)*u
    width = np.linalg.norm(v)
    if width <= 1.e-10:
        return eye, np.zeros_like(eye)
    v /= width
    angle = .5*np.arctan2(width, cosine)
    skew = np.outer(u, v)-np.outer(v, u)
    q = eye+np.sin(angle)*skew+(np.cos(angle)-1.)*(np.outer(u, u)+np.outer(v, v))
    return q, 2.*np.tan(angle*.5)*skew


def view_maps(reference: np.ndarray, local: np.ndarray) -> dict[str, ViewMap]:
    """Estimate centers from support only, then sequentially commit one turn per pair.

    The reverse and summed controls reuse the exact same increments, including
    the dependence of their construction on the forward order.
    """
    if (local.ndim != 2 or min(local.shape) < 2 or reference.shape != local.shape
            or not np.isfinite(local).all() or not np.isfinite(reference).all()):
        raise ValueError("Expected paired finite [N,D] observations")
    x = local.mean(0, dtype=np.float64)
    y = reference.mean(0, dtype=np.float64)
    eye = np.eye(len(x))
    forward = reverse = eye
    total = np.zeros_like(eye)
    for a, b in zip(local-x, reference-y, strict=True):
        q, skew = half_alignment(a @ forward, b)
        forward = forward @ q
        reverse = q @ reverse
        total += skew
    summed = np.linalg.solve(eye-.5*total, eye+.5*total)
    return {name: ViewMap(x, y, q) for name, q in
            (("center", eye), ("rotation", forward), ("reverse", reverse), ("sum", summed))}

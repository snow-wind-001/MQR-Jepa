"""Spatially shared readouts for patch tokens with exact pixel-area resampling."""
from __future__ import annotations

import numpy as np
import torch

from .visible_content import Map


def average(x: np.ndarray, stride: int) -> np.ndarray:
    """Mean nonoverlapping square patches of [N,224,224,C] in row-major order."""
    if x.ndim != 4 or x.shape[1:3] != (224, 224) or stride <= 0 or 224 % stride:
        raise ValueError("Expected a regular grid covering the input")
    r = 224 // stride
    return x.reshape(len(x), r, stride, r, stride, x.shape[3]).mean((2, 4))


def split(grid: np.ndarray) -> np.ndarray:
    """Return 256 rows of four local values from each 32x32 subcell grid."""
    if grid.ndim != 3 or grid.shape[1:] != (32, 32):
        raise ValueError("Expected 32 by 32 scalar inputs")
    return grid.reshape(-1, 16, 2, 16, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 256, 4)


def join(x: np.ndarray) -> np.ndarray:
    """Reassemble a 32x32 grid from four values at each ViT location."""
    if x.ndim != 3 or x.shape[1:] != (256, 4):
        raise ValueError("Expected four ordered values for each of 256 patches")
    return x.reshape(-1, 16, 16, 2, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)


def transfer(x: np.ndarray) -> np.ndarray:
    """Overlap of 7 or 14 pixel cells with the existing 16 pixel evaluation grid."""
    if x.ndim != 3 or x.shape[1] != x.shape[2] or x.shape[1] not in (16, 32):
        raise ValueError("Unsupported input grid")
    width = 224 // x.shape[1]
    a = np.arange(14)[:, None] * 16
    b = np.arange(x.shape[1])[None] * width
    overlap = np.maximum(0, np.minimum(a+16, b+width) - np.maximum(a, b)) / 16.
    return (overlap @ x @ overlap.T).reshape(len(x), 196)


def fit(x: np.ndarray, y: np.ndarray, *, device: str) -> Map:
    """Streaming FP64 moments avoid holding all image patches in GPU memory."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError("Matched features [N,d] and targets [N,p] required")
    n, d = x.shape
    size = d + y.shape[1] + 1
    gram = torch.zeros((size, size), dtype=torch.float64, device=device)
    for start in range(0, n, 8192):
        a, b = (torch.as_tensor(t[start:start+8192], dtype=gram.dtype, device=device) for t in (x, y))
        z = torch.cat((a, b, torch.ones_like(a[:, :1])), 1)
        gram.addmm_(z.T, z)
    if not torch.isfinite(gram).all():
        raise ValueError("Invalid support features")
    mean = gram[-1, :-1] / n
    c = gram[:-1, :-1] - n * torch.outer(mean, mean)
    h = c[:d, :d]
    scale = torch.sqrt((h.diag()/n).clamp_min(1.e-20))
    reg = .01 * n * torch.eye(d, dtype=gram.dtype, device=device)
    g = h / torch.outer(scale, scale)
    w = torch.linalg.solve(g + reg, c[:d, d:] / scale[:, None]) / scale[:, None]
    bias = mean[d:] - mean[:d] @ w
    return Map(w.cpu().numpy(), bias.cpu().numpy())


def apply(readout: Map, x: np.ndarray) -> np.ndarray:
    """Predict on the last axis, with bounded temporary memory."""
    if x.ndim not in (2, 3) or x.shape[-1] != len(readout.weight) or not len(x):
        raise ValueError("Expected aligned observations")
    return np.concatenate([readout(x[j:j+128]) for j in range(0, len(x), 128)])

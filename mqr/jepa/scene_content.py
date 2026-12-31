"""Spatial probes for one image at a time, using frozen 14-pixel ViT patches.

The two visual components are ordered by source-only action correlation.
The directional harmonic has a fixed object-specific phase, not a calibrated
physical angle. Nothing in this module queries a simulator or a task label.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import region_masks
from .visible_content import Map

WIDTH, GRID, CELL = 192, 16, 7
LOCAL = 2*CELL**2
THRESHOLD = .45


class Pose(NamedTuple):
    """[N,6] two image-space centres and one unit direction, plus validity [N]."""
    values: np.ndarray
    valid: np.ndarray


def measured(values: np.ndarray) -> Pose:
    """Extract six observable channels from visible-region moments [N,2,9]."""
    if values.shape != (len(values), 2, 9) or not np.isfinite(values).all():
        raise ValueError("Expected two finite regions per observation")
    good = (values[:, :, 7] > 0.).all(1) & (values[:, 1, 8] > 0.)
    x = np.column_stack((values[:, :, :2].reshape(-1, 4), values[:, 1, 4:6]))
    return Pose(x, good)


def local_targets(bits: np.ndarray) -> np.ndarray:
    """Packed binary masks [N,2,224,28] -> visible fractions [N,256,98]."""
    if bits.shape != (len(bits), 2, 224, 28) or bits.dtype != np.uint8 or not len(bits):
        raise ValueError("Expected packed two-component masks")
    y = np.unpackbits(bits, axis=-1).reshape(-1, 2, GRID, CELL, 2, GRID, CELL, 2)
    sub = y.mean((4, 7), dtype=np.float32)
    return sub.transpose(0, 2, 4, 1, 3, 5).reshape(-1, GRID**2, LOCAL)


def dense(blocks: np.ndarray) -> np.ndarray:
    """Assemble [N,256,98] row-major patches into [N,2,112,112] subcell maps."""
    if (blocks.shape != (len(blocks), GRID**2, LOCAL) or not len(blocks)
            or not np.isfinite(blocks).all()):
        raise ValueError("Expected two local images per patch")
    z = blocks.reshape(-1, GRID, GRID, 2, CELL, CELL)
    return z.transpose(0, 3, 1, 4, 2, 5).reshape(-1, 2, GRID*CELL, GRID*CELL)


def region_pose(blocks: np.ndarray) -> Pose:
    """Threshold and filter the occupancy estimates before taking the moments."""
    binary = (dense(blocks) >= THRESHOLD).repeat(2, axis=-2).repeat(2, axis=-1)
    records = np.stack([[region_masks.moment(region_masks.components(x, "union"))
                         for x in sample] for sample in binary])
    return measured(records)


def projected(z: np.ndarray, head: Map) -> Pose:
    """Read two centres and a normalized direction from a global representation."""
    if z.shape != (len(z), WIDTH) or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected finite global visual embeddings")
    x = head(z)
    if x.shape != (len(z), 6) or not np.isfinite(x).all():
        raise ValueError("Expected a six-coordinate head")
    r = np.linalg.norm(x[:, 4:], axis=-1)
    x[:, 4:] /= r[:, None].clip(1.e-12)
    return Pose(x, r > 1.e-12)


def decode(tokens: np.ndarray, head: Map) -> Pose:
    """Deployment view. No target, scene metadata, command or neighboring frame."""
    if (tokens.shape != (len(tokens), GRID**2, WIDTH) or not np.isfinite(tokens).all()
            or not len(tokens) or head.weight.shape != (WIDTH, LOCAL) or head.bias.shape != (LOCAL,)):
        raise ValueError("Invalid single-frame patch features or readout")
    return region_pose(head(tokens))

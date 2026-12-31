"""Pointwise foreground probes for the frozen spatial LeWM embedding."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import scene_content as sc

ARMS = ("balanced", "uniform", "random")
THRESHOLDS = np.arange(5, 91)/100.


class PatchReader(nn.Module):
    """Map [*,192] tokens to [*,98] occupancy logits; no batch state."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        if (mean.shape != (192,) or scale.shape != (192,)
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError("Invalid normalization")
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.hidden = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 192),
                                    nn.SiLU(), nn.Linear(192, sc.LOCAL))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hidden((x-self.mean)/self.scale)


class VisibleHead(NamedTuple):
    """Host-side double precision readout for [N,256,192] patch grids."""
    mean: np.ndarray
    scale: np.ndarray
    layers: tuple[sc.Map, ...]

    @classmethod
    def load(cls, state: dict[str, np.ndarray]) -> VisibleHead:
        def tensor(name: str, shape: tuple) -> np.ndarray:
            a = state[name]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid readout weights")
            return a.astype(float)
        layers = tuple(sc.Map(tensor(f"hidden.{j}.weight", (w, 192)).T,
                              tensor(f"hidden.{j}.bias", (w,)))
                       for j, w in ((0, 192), (2, 192), (4, sc.LOCAL)))
        scale = tensor("scale", (192,))
        if (scale <= 0.).any() or len(state) != 8:
            raise ValueError("Invalid input scale or extraneous weights")
        return cls(tensor("mean", (192,)), scale, layers)

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        """Return two sets of 49 probabilities for each patch."""
        if (tokens.shape != (len(tokens), sc.GRID**2, sc.WIDTH)
                or not len(tokens) or not np.isfinite(tokens).all()):
            raise ValueError("Expected finite, complete patch grids")
        y = (tokens.astype(float)-self.mean)/self.scale
        for layer in self.layers[:-1]:
            y = layer(y)
            y = y/(1.+np.exp(-np.clip(y, -700., 700.)))
        return 1./(1.+np.exp(-np.clip(self.layers[-1](y), -700., 700.)))

    def decode(self, tokens: np.ndarray) -> sc.Pose:
        return sc.region_pose(self(tokens))


def sample(y: np.ndarray, steps: int, balanced: bool, seed: int = 182995) -> np.ndarray:
    """Draw [steps,1024] row indices. Oversample rare foreground patches only in fit."""
    if (y.shape != (len(y), 98) or not len(y) or steps <= 0 or
            not np.isfinite(y).all() or y.min() < 0 or y.max() > 1):
        raise ValueError("Expected fractions on [0,1] and a nonempty schedule")
    rng = np.random.default_rng(seed)
    table = rng.integers(len(y), size=(steps, 1024))
    if balanced:
        for k, field in enumerate(np.split(y, 2, axis=1)):
            pool = np.flatnonzero((field >= .5).any(axis=1))
            if not len(pool):
                raise ValueError("No foreground for one of the regions")
            table[:, 512+k*256:768+k*256] = rng.choice(pool, size=(steps, 256))
    return table


def bins(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Count negatives and positives by region and threshold bin."""
    if (scores.shape != targets.shape or scores.shape != (len(scores), 98)
            or not np.isfinite(scores).all() or not np.isfinite(targets).all()):
        raise ValueError("Mismatched scores and targets")
    size = len(THRESHOLDS)+1
    z = np.searchsorted(THRESHOLDS, scores, side="right")
    z += size*(targets >= .5)
    z[:, 49:] += 2*size
    return np.bincount(z.ravel(), minlength=4*size).reshape(2, 2, size)


def calibration(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose the smallest threshold attaining the maximum per-region Dice."""
    if (counts.shape != (2, 2, len(THRESHOLDS)+1) or not np.issubdtype(counts.dtype, np.integer)
            or (counts < 0).any() or (counts[:, 1].sum(1) == 0).any()):
        raise ValueError("Invalid or empty calibration")
    suffix = np.cumsum(counts[:, :, :0:-1], axis=2)[:, :, ::-1]
    fp, tp = suffix[:, 0], suffix[:, 1]
    pos = counts[:, 1].sum(1, keepdims=True)
    dice = 2*tp/(tp+fp+pos)
    return THRESHOLDS[dice.argmax(1)], np.stack((tp/np.maximum(1, tp+fp), tp/pos, dice), -1)


def shift(head: sc.Map, cut: np.ndarray) -> sc.Map:
    """Change only the two thresholds, retaining the common downstream mask routine."""
    if (cut.shape != (2,) or not np.isin(cut, THRESHOLDS).all() or head.weight.shape != (192, 98)
            or head.bias.shape != (98,)):
        raise ValueError("Two supported thresholds required")
    return sc.Map(head.weight, head.bias + np.repeat(sc.THRESHOLD-cut, 49))

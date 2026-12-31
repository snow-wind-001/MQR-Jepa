"""Temporal search coordinates for LeWM. No deployment memory is assumed here."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


LENGTH = 25
BASIS = ("original", "orthogonal", "spectrum")


def cosine_basis(*, device: str = "cpu") -> torch.Tensor:
    """Orthonormal DCT-II analysis matrix [frequency,time] in double precision."""
    k = torch.arange(LENGTH, device=device, dtype=torch.float64)
    rows = torch.cos((math.pi / LENGTH) * k[:, None] * (k[None, :] + .5))
    rows *= math.sqrt(2. / LENGTH)
    rows[0] /= math.sqrt(2.)
    return rows


def logged_power(controls: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """Mean power per frequency, pooled over both axes of legal windows."""
    if (controls.ndim != 2 or controls.shape[1] != 2 or starts.ndim != 1 or len(starts) < 1
            or starts.dtype != torch.long or starts.device != controls.device
            or int(starts.min()) < 0 or int(starts.max()) + LENGTH > len(controls)):
        raise ValueError("Out-of-range windows")
    basis = cosine_basis(device=controls.device)
    commands = controls.double().unfold(0, LENGTH, 1)
    energy = torch.zeros_like(basis[0])
    for rows in starts.split(32768):
        x = commands[rows].reshape(-1, LENGTH)
        energy += (x @ basis.T).square().sum(0)
    power = energy / (2*len(starts))
    if not torch.isfinite(power).all() or not power.sum() > 0:
        raise ValueError("Degenerate motion statistics")
    return power


def mapping(mode: str, power: torch.Tensor) -> torch.Tensor:
    """Map a column of innovations to twenty-five normalized physical commands."""
    if (mode not in BASIS or power.shape != (LENGTH,) or not torch.isfinite(power).all()
            or (power < 0).any() or not power.sum() > 0):
        raise ValueError("Need a finite nonnegative motion spectrum")
    if mode == "original":
        return torch.eye(LENGTH, dtype=torch.float32, device=power.device)
    m = cosine_basis(device=power.device).T
    if mode == "spectrum":
        m = m * (.1 + .9 * power.double() / power.double().mean()).sqrt()
    return m.float().contiguous()


def decode(innovations: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Decode [...,5,10] independent axes without sample-dependent normalization."""
    if innovations.shape[-2:] != (5, 10) or matrix.shape != (LENGTH, LENGTH):
        raise ValueError("Expected five blocks of five planar commands")
    u = innovations.reshape(-1, LENGTH, 2)
    # A single GEMM over time avoids mixing the two motors or the candidate axis.
    rows = u.transpose(1, 2).reshape(-1, LENGTH)
    return (rows @ matrix.T).view(-1, 2, LENGTH).transpose(1, 2).reshape_as(innovations)


def temporal_rows(episode: np.ndarray, offsets: np.ndarray, lengths: np.ndarray,
                  forbidden: np.ndarray) -> np.ndarray:
    """Select windows with an observed endpoint, omitting every excluded episode."""
    if (episode.ndim != 1 or offsets.shape != lengths.shape or not len(lengths)
            or len(episode) != lengths.sum() or not np.array_equal(offsets, lengths.cumsum()-lengths)
            or not np.array_equal(np.repeat(np.arange(len(lengths)), lengths), episode)):
        raise ValueError("Expected complete consecutive recorded episodes")
    valid = offsets[episode] + lengths[episode] > np.arange(len(episode)) + LENGTH
    return np.flatnonzero(valid & ~np.isin(episode, forbidden))


class Coordinates(nn.Module):
    """Pure search coordinate transform around the unchanged public rollout cost."""

    def __init__(self, world: nn.Module, mode: str, power: torch.Tensor):
        super().__init__()
        self.world, self.mode = world, mode
        self.register_buffer("matrix", mapping(mode, power))
        self.eval()

    def physical(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.mode == "original" else decode(x, self.matrix)

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        return self.world.get_cost(info, self.physical(candidates))

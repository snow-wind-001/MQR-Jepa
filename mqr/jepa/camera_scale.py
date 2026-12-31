"""Prefix-only calibration of camera coordinates using completed, unique observations."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _validate(x: torch.Tensor) -> None:
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1 or x.dtype != torch.float64 or \
            not torch.isfinite(x).all():
        raise ValueError("Expected finite double [observations, coordinates]")


@dataclass(frozen=True)
class CameraMoments:
    """Sufficient statistics for one camera, with no replay buffer or labels."""
    count: int
    mean: torch.Tensor
    m2: torch.Tensor

    @classmethod
    def start(cls, x: torch.Tensor) -> CameraMoments:
        _validate(x)
        center = x.mean(dim=0)
        return cls(len(x), center, (x-center).square().sum(dim=0))

    def include(self, x: torch.Tensor) -> CameraMoments:
        """Merge completed rows, leaving the pre-update snapshot and past decisions unchanged."""
        other = type(self).start(x)
        if other.mean.shape != self.mean.shape or other.mean.device != self.mean.device or self.count < 1:
            raise ValueError("Camera coordinates changed")
        n = self.count + other.count
        delta = other.mean - self.mean
        new = self.mean + delta * (other.count / n)
        cross = delta.square() * (self.count * other.count / n)
        return type(self)(n, new, self.m2 + other.m2 + cross)

    def scale(self) -> torch.Tensor:
        """Population-variance shrinkage identical to ImageScale.fit."""
        v = self.m2 / self.count
        if not torch.isfinite(v).all() or (v < 0).any() or v.mean() < 1.e-16:
            raise ValueError("No measurable camera variation")
        a2 = v + .01*v.mean()
        return a2.sqrt() * (v/a2).mean().sqrt()

    def energy(self) -> torch.Tensor:
        """RMS centered vector norm on this support, shared across all query rows."""
        v = self.m2.sum() / self.count
        if not torch.isfinite(v) or v < 1.e-16:
            raise ValueError("Degenerate support")
        return v.sqrt()


def dc_parts(code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split [...,192] RGB DCT coefficients into three constant and 189 spatial terms."""
    if code.ndim < 2 or code.shape[-1] != 192 or not code.is_floating_point() or not torch.isfinite(code).all():
        raise ValueError("Expected finite RGB low-frequency codes")
    dc = torch.zeros_like(code)
    dc[..., ::64] = code[..., ::64]
    return dc, code - dc


def contrast(code: torch.Tensor) -> torch.Tensor:
    """Channel offsets and common positive gain cancel. A spatially flat frame maps to zero."""
    _, spatial = dc_parts(code)
    length = torch.linalg.vector_norm(spatial, dim=-1, keepdim=True)
    return spatial / torch.where(length > 0, length, torch.ones_like(length))

"""Test a proposed JEPA correction against an episode's measured prediction error."""
from __future__ import annotations

from typing import NamedTuple

import torch


class Evidence(NamedTuple):
    gain: torch.Tensor
    uncertainty: torch.Tensor
    accept: torch.Tensor


@torch.no_grad()
def evidence(residual: torch.Tensor, error: torch.Tensor, motion: torch.Tensor) -> Evidence:
    """Test both signs of the shared additive residual. Inputs are [batch, latent].

    The error is the second nominal forecast minus goal. The motion is the
    local response after applying the trust radius. Results are slot-local.
    The bound says nothing about unmodelled changes of the physical response.
    """
    values = (residual, error, motion)
    if (error.ndim != 2 or not error.numel() or any(
            x.device != error.device or x.shape != error.shape or not x.is_floating_point()
            or not torch.isfinite(x).all() for x in values)):
        raise ValueError("Expected three aligned finite floating point matrices")
    r, e, v = (x.double() for x in values)
    gain = -((e + .5*v)*v).sum(dim=1)
    uncertainty = (r*v).sum(dim=1).abs()
    if not (torch.isfinite(gain).all() and torch.isfinite(uncertainty).all()):
        raise FloatingPointError("Nonfinite energy")
    return Evidence(gain, uncertainty, gain > uncertainty)

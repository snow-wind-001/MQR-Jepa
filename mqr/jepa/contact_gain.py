"""Fit one response scale from a single completed segment, without ground truth state."""
from __future__ import annotations

import torch

DAMPING = .125
LIMIT = .5


def fit(predicted: torch.Tensor, observed: torch.Tensor, valid: torch.Tensor,
        *, pooled: bool = False) -> torch.Tensor:
    """Return [N] scales or a single pooled scale for translations [N,2] in object radii.

    Minimize ||y-g*p||² + DAMPING*(g-1)² over the specified trust interval.
    Invalid observations and zero predicted displacement contribute no evidence.
    """
    n = len(predicted)
    if (predicted.shape != (n,2) or observed.shape != predicted.shape or valid.shape != (n,)
            or valid.dtype != torch.bool or valid.device != predicted.device
            or not predicted.is_floating_point() or observed.dtype != predicted.dtype
            or observed.device != predicted.device or not predicted.isfinite().all()
            or not observed.isfinite().all()):
        raise ValueError("Expected finite aligned translations and visibility flags")
    action = torch.where(valid[:, None], predicted, 0.)
    energy = action.square().sum(-1)
    innovation = (action*(observed-action)).sum(-1)
    if pooled:
        energy, innovation = energy.sum(), innovation.sum()
    result = 1. + (innovation/(DAMPING+energy)).clamp(-LIMIT, LIMIT)
    if not result.isfinite().all():
        raise ValueError("Unrepresentable gain")
    return result


def apply_gain(pose: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Scale only translational entries in a [B,5,4] local forecast, preserving gradients."""
    if (pose.shape != (len(gain),5,4) or gain.ndim != 1 or not pose.is_floating_point()
            or pose.dtype != gain.dtype or pose.device != gain.device or not pose.isfinite().all()
            or not gain.isfinite().all() or ((gain-1.).abs() > LIMIT).any()):
        raise ValueError("Invalid pose or response coefficient")
    return torch.cat((pose[..., :2]*gain[:, None, None], pose[..., 2:]), dim=-1)

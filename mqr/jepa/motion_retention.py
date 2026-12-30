"""Causal geometric constraints on a calibrated JEPA endpoint."""
from __future__ import annotations

import torch

METHODS = ("unchanged", "last", "total", "rotate", "normalize")


def retain(start: torch.Tensor, last: torch.Tensor, raw: torch.Tensor, estimate: torch.Tensor,
           method: str) -> torch.Tensor:
    """Inputs have equal [...,D] shape. Only the predicted prefix, never its actual target, is used."""
    if (method not in METHODS or raw.ndim < 2 or not raw.is_floating_point() or not raw.numel() or
            any(x.shape != raw.shape or x.dtype != raw.dtype or x.device != raw.device
                for x in (start, last, estimate))):
        raise ValueError("Expected aligned floating forecasts and known geometry")
    if method == "unchanged":
        return estimate
    d, residual = raw-start, estimate-raw
    axis = raw-last if method == "last" else d
    eps = max(torch.finfo(raw.dtype).tiny, 1.e-24)
    norm2 = axis.square().sum(-1, keepdim=True)
    ratio = (residual*axis).sum(-1, keepdim=True)/norm2.clamp_min(eps)
    if method in ("last", "total"):
        # Euclidean projection onto <revision,axis> >= 0.
        value = estimate-ratio.clamp_max(0.)*axis
    elif method == "rotate":
        tangent = residual-ratio*d
        # Cayley map on span(d,tangent) with tan(theta/2) = ||tangent||/(2||d||).
        b = .25*tangent.square().sum(-1, keepdim=True)/norm2.clamp_min(eps)
        value = raw+(tangent-2.*b*d)/(1.+b)
    else:
        x = estimate-start
        length2 = x.square().sum(-1, keepdim=True)
        value = torch.where(length2 > eps, start+x*(norm2/length2.clamp_min(eps)).sqrt(), raw)
    return torch.where((norm2 > eps) & (estimate != raw).any(-1, keepdim=True), value, raw)

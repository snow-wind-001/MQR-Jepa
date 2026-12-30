"""Protect the nearest imagined intermediate waypoint while revising the terminal command.

The five actor proposals are independent leaves. Selection and projection
use only forecasts already available when the first plan is issued.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from . import temporal_trust as temporal

METRICS = ("ring", "none", "constant", "instant", "sum", "lag", "swap", "rbf")


class Derivatives(NamedTuple):
    energy: torch.Tensor
    index: torch.Tensor
    terminal: torch.Tensor
    intermediate: torch.Tensor


class Revision(NamedTuple):
    nominal: torch.Tensor
    protected: torch.Tensor
    conflict: torch.Tensor
    multiplier: torch.Tensor
    scale: torch.Tensor


@torch.enable_grad()
def differentiate(path: temporal.Path, target: torch.Tensor, leaves: list[torch.Tensor]) -> Derivatives:
    """Obtain the two [B,5,5*A] gradients from one graph, with no actor derivatives."""
    loss, terminal, _, _ = temporal.derivative(path, target, leaves, retain_graph=True)
    potential = .5*(path.prediction[:, :4]-target.detach()[:, None]).square().sum(2)
    index = potential.detach().argmin(dim=1)
    early = potential.gather(1, index[:, None]).sum()
    partial = torch.autograd.grad(early, leaves, allow_unused=True)
    intermediate = torch.stack([g if g is not None else torch.zeros_like(x)
                                for g, x in zip(partial, leaves, strict=True)], 1)
    return Derivatives(torch.cat((potential.detach(), loss[:, None]), 1), index, terminal, intermediate)


@torch.no_grad()
def metric(events: torch.Tensor, name: str) -> torch.Tensor:
    """Time metric [B,5,5] from standardized visual and action increments."""
    if (name not in METRICS or events.ndim != 3 or events.size(1) != 5
            or not events.numel() or not events.is_floating_point()):
        raise ValueError("Expected five floating point increments and a supported metric")
    q = events.double()
    if name == "rbf":
        s = q.cumsum(1)
        gram = torch.exp(-.5*(s[:, None]-s[:, :, None]).square().sum(-1))
    else:
        h = temporal.trace(q, name)
        gram = h@h.transpose(1, 2)
    return gram+torch.eye(5, device=q.device, dtype=q.dtype)


@torch.no_grad()
def protect(events: torch.Tensor, derivatives: Derivatives, name: str = "ring") -> Revision:
    """Project a terminal descent direction on one halfspace in the inverse time metric.

    Energy has shape [B,5]. The action gradient rows each flatten five primitive
    actions. Updates are repeated within each block and norm-capped per primitive.
    """
    e, index, end, early = derivatives
    if (end.ndim != 3 or not end.numel() or end.size(1) != 5 or end.size(2) % 5
            or early.shape != end.shape or e.shape != end.shape[:2] or index.shape != (len(end),)
            or index.dtype != torch.long or len(events) != len(e) or not end.is_floating_point()
            or early.dtype != end.dtype or e.dtype != end.dtype
            or any(a.device != end.device for a in (*derivatives, events))):
        raise ValueError("Inconsistent batch of five-block derivatives")
    if (any(not torch.isfinite(x).all() for x in (e, end, early, events)) or (e < 0).any()
            or not torch.equal(index, e[:, :4].argmin(1))):
        raise ValueError("Invalid energy, event, derivative or selected waypoint")
    m = metric(events, name)
    b, c = (g.double().reshape(len(g), 5, 5, -1).mean(2) for g in (end, early))
    d, normal = m@b, m@c
    inner = (d*c).sum((1, 2))
    norm2 = (normal*c).sum((1, 2))
    conflict = (inner < 0.) & (norm2 > 0.)
    coefficient = torch.where(conflict, -inner/torch.where(conflict, norm2, 1.), 0.)
    projected = d+coefficient[:, None, None]*normal

    # The unprotected step is exactly the prior time-metric rule. Retain its
    # rate, further shrinking it only if projection would exceed the same cap.
    work = (d*b).sum((1, 2))*5
    active = (b.square().sum((1, 2))*5 > 1.e-12) & (e[:, -1] > 0.)
    target = .5*e[:, -1].double()/work.clamp_min(1.e-12)
    cap = .20/d.norm(dim=2).amax(1).clamp_min(1.e-12)
    initial_rate = torch.where(active, torch.minimum(target, cap), 0.)
    actual_rate = torch.minimum(initial_rate, .20/projected.norm(dim=2).amax(1).clamp_min(1.e-12))

    def expand(direction: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        return (-rate[:, None, None]*direction).repeat(1, 1, 5).to(end)

    return Revision(expand(d, initial_rate), expand(projected, actual_rate), conflict, coefficient,
                    torch.stack((initial_rate, actual_rate), 1))

"""Calibrate a plane motor from one measured image transition and a JEPA path.

No extra observations, simulator coordinates, map, or task labels are used.
The axes must already agree and free motion must have a common positive gain.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch

from . import marker_response
from .orthogonal_innovation import Path
from .temporal_trust import events, trace


MODES = ("direct", "old", "ring", "brake", "straight",
         "fixed_even", "fixed_shape", "online_even", "online_shape",
         "even", "late", "endpoint", "instant", "sum", "command", "lag", "swap")
KEYS = ("ring", "endpoint", "instant", "sum", "command", "lag", "swap")


@dataclass(frozen=True)
class Prefix:
    """A first decision as seen by the planner. No future observations."""
    path: Path
    previous: torch.Tensor  # [B,5,2] the 5 physical inputs before the initial image
    delivered: torch.Tensor  # [B,25,2] pre-clamp requests verified at the second solve
    start: torch.Tensor  # [B,8] visual marker
    goal: torch.Tensor  # [B,8] visual marker


@dataclass(frozen=True)
class Query:
    path: Path
    nominal: torch.Tensor  # [B,25,2] not yet executed
    current: torch.Tensor  # [B,8] at the second solve


class Revision(NamedTuple):
    queue: torch.Tensor       # [B,25,2] physical requests
    enabled: torch.Tensor     # [B]
    scale: torch.Tensor       # [B]
    residual: torch.Tensor    # [B,2]
    transfer: torch.Tensor    # [B,5]
    weights: torch.Tensor     # [B,5]
    forecast: torch.Tensor    # [B,5,2] nominal visual positions before changing any action
    requested: torch.Tensor   # [B,2] desired total before actuator limits


def measure(start: torch.Tensor, current: torch.Tensor, sent: torch.Tensor) -> torch.Tensor:
    """Estimate pixels per motor unit per row, dropping weak or reversed axes."""
    u = sent.double().clamp(-1., 1.).sum(dim=1)
    move = current[:, :2].double()-start[:, :2].double()
    valid = (u.abs() > 1.e-8) & (4*u.abs() >= u.abs().amax(-1, keepdim=True))
    gain = torch.where(valid, move/torch.where(valid, u, 1.), 0.).amax(-1)
    radius = (start[:, 2].double().clamp_min(0.)/math.pi).sqrt()
    return torch.where((gain > 1.e-8) & (move.norm(dim=1) >= radius), gain, 0.)


def allocate(nominal: torch.Tensor, total: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted least-change box projection with an attainable two-axis sum.

    Each of the 25 weights is positive. A saturated request cannot take
    additional correction in the same direction. Reassign that mass exactly.
    """
    if (nominal.ndim != 3 or nominal.shape[1:] != (25, 2) or total.shape != nominal[:, 0].shape
            or weights.shape != nominal.shape[:2] or (weights <= 0.).any()
            or any(t.device != nominal.device or not t.is_floating_point() or not t.isfinite().all()
                   for t in (nominal, weights, total))):
        raise ValueError("Expected finite [B,25,2], [B,2] and positive [B,25]")
    value = nominal.double().clamp(-1., 1.)
    target = total.double().clamp(-25., 25.)
    direction = (target-value.sum(1)).sign()
    for _ in range(25):
        rest = target-value.sum(dim=1)
        available = (value*direction[:, None] < 1.)
        w = available*weights.double().unsqueeze(2)
        delta = w*rest[:, None]/w.sum(1, keepdim=True).clamp_min(1.e-30)
        trial = value+delta
        value = trial.clamp(-1., 1.)
        if not (trial.abs() > 1.).any():
            break
    if (value.sum(dim=1)-target).abs().amax() > 1.e-10:
        raise ValueError("Invalid projected impulse")
    return value


def order_pair(queue: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two axis-priority interventions with identical effective sums and final five requests."""
    if (queue.ndim != 3 or queue.shape[1:] != (25, 2) or not queue.is_floating_point()
            or not queue.isfinite().all()):
        raise ValueError("Expected [B,25,2] finite requests")
    budget = queue[:, :20].double().clamp(-1., 1.).sum(1)
    front = budget.clamp(-10., 10.)
    back = budget-front
    a = torch.stack((front[:, 0], back[:, 1]), -1)
    b = torch.stack((back[:, 0], front[:, 1]), -1)
    def block(x: torch.Tensor) -> torch.Tensor:
        return (x/10.).to(queue.dtype)[:, None].expand(-1, 10, -1)
    return tuple(torch.cat((block(x), block(y), queue[:, 20:]), 1) for x,y in ((a,b), (b,a)))


def states(path: Path, mode: str) -> torch.Tensor:
    """Five prefix keys, [B,5,K]. The endpoint control receives no intermediate forecasts."""
    if mode not in KEYS:
        raise ValueError("Unknown trajectory key")
    q = events(path)
    if mode == "endpoint":
        q = q.sum(dim=1, keepdim=True).expand(-1, 5, -1)
        return trace(q, "instant")
    if mode == "command":
        return trace(q[..., -2:], "ring")
    return trace(q, mode)


def coefficients(first: Path, second: Path, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-one ridge value transfer and independent allocation weights."""
    u, v = states(first, mode)[:, -1:], states(second, mode)
    weight = ((u*v).sum(-1)).exp()
    h = u.clone()
    h[:, :, -1] -= 1.
    k = v.clone()
    k[:, :, -1] -= 1.
    transfer = (h*k).sum(-1)/(1.+h.square().sum(-1))
    return transfer.clamp(0., 1.), weight


@torch.no_grad()
def revise(first: Prefix, second: Query, mode: str = "ring", *,
           fixed: float | None = None, old_limit: float | None = None) -> Revision:
    """Issue a new queue from one row-local update after the 25th actual request."""
    n = len(first.start)
    tracks = torch.stack((first.start, first.goal, second.current), 1).double()
    u, nominal = first.delivered, second.nominal
    if (mode not in MODES or not n or tracks.shape != (n, 3, 8) or first.previous.shape != (n, 5, 2)
            or u.shape != (n, 25, 2) or nominal.shape != u.shape or u.dtype != nominal.dtype
            or first.path.start.shape != second.path.start.shape
            or any(p.command.shape != (n, 5, 10) for p in (first.path, second.path))
            or any(x.device != u.device or not x.is_floating_point() or not x.isfinite().all()
                   for x in (tracks, u, nominal, first.previous, first.path.start, first.path.prediction,
                             first.path.command, second.path.start, second.path.prediction, second.path.command))):
        raise ValueError("Misaligned visible observations or path")
    if mode.startswith("fixed_"):
        if fixed is None or not math.isfinite(fixed) or fixed <= 0.:
            raise ValueError("Fixed control needs calibration from the fit split")
        gain = tracks.new_full((n,), fixed)
    else:
        gain = measure(first.start, second.current, u)
    good = marker_response.compatible(tracks) & (gain > 0.)
    a = torch.where(good, gain, 1.)[:, None]
    x, g, y = tracks[:, :, :2].unbind(1)
    error = y-x-a*u.double().clamp(-1., 1.).sum(1)
    kernel, weights = coefficients(first.path, second.path, mode if mode in KEYS else "ring")
    if mode.startswith(("fixed_", "online_")) or mode in ("straight", "direct", "old", "brake"):
        kernel.zero_()
    if mode.endswith("even") or mode == "straight":
        weights.fill_(1.)
    unit = weights.repeat_interleave(5, 1)
    if mode == "late":
        unit = torch.arange(1, 26, device=unit.device, dtype=unit.dtype)[None].expand(n, 25)
        weights = unit.view(n, 5, 5).mean(2)
    correction = kernel[:, :, None]*error[:, None]
    predicted = y[:, None]+a[:, None]*nominal.double().clamp(-1., 1.).cumsum(1)[:, 4::5]+correction
    total = (g-y-correction[:, -1])/a
    if mode == "direct":
        queue = nominal.clone()
        good = torch.zeros_like(good)
    elif mode == "brake":
        queue = torch.zeros_like(nominal)
    elif mode == "old":
        if old_limit is None:
            raise ValueError("Legacy alignment requires its original correction cap")
        previous = marker_response.adjust(first.path, second.path, tracks, first.previous[:, -1], u,
                                          nominal, old_limit, "ring")
        queue, good = previous.command, previous.eligible
        predicted[:, (0, 2, 4)] = previous.predicted
    else:
        base = torch.zeros_like(nominal) if mode == "straight" else nominal
        adjusted = allocate(base, total, unit).to(nominal.dtype)
        queue = torch.where(good[:, None, None], adjusted, nominal)
    return Revision(queue, good, gain, error, kernel, weights, predicted, total)

"""Bounded late torque offsets for a simulated two-joint Reacher.

The planned offsets sum to zero before clipping. A stopping rule, inertial
response, or saturation can break that property. Never use as a safety layer.
"""
from __future__ import annotations

import math

import torch

from .arrival_memory import aligned
from .intact_frame import FrameConfig, FrameWriter

DIRECTIONS = ("ring", "swap", "sum", "last", "no_feedback", "only_feedback", "initial", "mean",
              "right", "left", "up", "down")
ARMS = ("frozen", *DIRECTIONS, "reverse", "negate", "line", "weak", "strong")


def unit(x: torch.Tensor) -> torch.Tensor:
    size = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(size > 1.e-10, x/size.clamp_min(1.e-30), 0.)


def trajectory(d: torch.Tensor, sign: int = 1, *, line: bool = False) -> torch.Tensor:
    """Physical torque increments [N,10,2] with unit peak or matched line energy."""
    if sign not in (-1, 1) or d.ndim != 2 or d.shape[1] != 2:
        raise ValueError("Expected two-dimensional phase and a signed orientation")
    aligned(d)
    phase = torch.arange(11, device=d.device, dtype=torch.double)*(math.pi/10.)
    radius = phase.sin()
    radius[[0, -1]] = 0.
    a = (2.*phase).cos()*radius
    b = (sign*2.*phase).sin()*radius
    steps = torch.stack((a, b), 1).diff(dim=0)
    steps = steps/steps.norm(dim=1).max()
    if line:
        x = radius.diff()
        x = x*steps.norm()/x.norm()
        steps = torch.stack((x, torch.zeros_like(x)), 1)
    normal = torch.stack((-d[:, 1], d[:, 0]), 1)
    return steps[None, :, :1]*d[:, None]+steps[None, :, 1:]*normal[:, None]


@torch.no_grad()
def corrections(first: torch.Tensor, second: torch.Tensor, sent: torch.Tensor, sigma: float) -> dict:
    """[N,7,D] = observed, goal, 5 forecasts. Only the first [N,25,2] plan is required."""
    if (first.ndim != 3 or first.shape[1] != 7 or first.shape != second.shape or
            sent.shape != (len(first), 25, 2) or not math.isfinite(sigma) or sigma <= 0.):
        raise ValueError("Expected two Direct traces, issued first commands and a positive scale")
    aligned(first, second, sent)
    first, second, sent = first.double(), second.double(), sent.double()
    x = first[:, -1]-first[:, 0]
    y = second[:, -1]-second[:, 0]
    k = 2.*(x*y).sum(1, keepdim=True)/(x.square()+y.square()).sum(1, keepdim=True).clamp_min(1.e-24)
    err = second[:, 0]-first[:, -1]
    gap = second[:, 1]-second[:, -1]
    innovation = -k*err
    request = gap+innovation
    axes, directions = {}, {}
    for mode in DIRECTIONS[:4]:
        writer = FrameWriter(first[:, 0], first[:, 1], 2, FrameConfig("frame_"+mode))
        for j in range(5):
            writer.write(first[:, j+2], sent[:, 5*j:5*j+5])
        frame = writer.seal().frame
        axes[mode] = frame
        directions[mode] = unit((request[:, None]@frame[:, :-2])[:, 0])
    basis = axes["ring"][:, :-2]
    directions.update(no_feedback=unit((gap[:, None]@basis)[:, 0]),
                      only_feedback=unit((innovation[:, None]@basis)[:, 0]),
                      initial=unit(sent[:, 0]), mean=unit(sent.mean(1)))
    for key, point in zip(DIRECTIONS[-4:], ((1., 0.), (-1., 0.), (0., 1.), (0., -1.)), strict=True):
        directions[key] = first.new_tensor(point).expand(len(first), -1)
    base = directions["ring"]
    scale = sigma/4.
    deltas = {"frozen": torch.zeros_like(sent[:, -10:])}
    deltas.update({k: scale*trajectory(v) for k, v in directions.items()})
    deltas.update(reverse=scale*trajectory(base, -1), negate=-deltas["ring"],
                  line=scale*trajectory(base, line=True), weak=.5*deltas["ring"], strong=2.*deltas["ring"])
    if tuple(deltas) != ARMS:
        raise RuntimeError("Incorrect branch order")
    return dict(offsets=torch.stack(list(deltas.values())), directions=torch.stack(list(directions.values())),
                coefficients=k, frames=torch.stack(list(axes.values())))


def apply(nominal: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Apply a single branch [N,10,2] to a full nominal plan [N,25,2] in native units."""
    if nominal.ndim != 3 or nominal.shape[1:] != (25, 2) or offsets.shape != nominal[:, -10:].shape:
        raise ValueError("Expected complete relative timing for the last ten physical controls")
    aligned(nominal)
    aligned(offsets)
    plan = nominal.clone()
    amended = (nominal[:, -10:].double()+offsets).clamp(-1., 1.)
    mask = offsets.ne(0.).any(dim=2, keepdim=True)
    plan[:, -10:] = torch.where(mask, amended.to(plan), plan[:, -10:])
    return plan

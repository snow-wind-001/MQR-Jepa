"""One measured endpoint and five predicted blocks, without additional searches.

This is a local approximation: changing a command's amplitude need not change
its latent displacement proportionally, especially during contact.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .intact_ring import PathMemory, PlaneUpdate, PlanTrace, RingConfig

MODES = ("ring", "swap", "sum", "endpoint", "identity", "common", "stronger", "weaker")


@dataclass(frozen=True)
class BlockRevision:
    """Physical commands [B,5,5,A], block corrections [B,5] and predicted errors [B]."""

    commands: torch.Tensor
    corrections: torch.Tensor
    angle: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor


def observed_rotation(first: torch.Tensor, measured: torch.Tensor, mode: str) -> PlaneUpdate:
    """Fit a shared rotation from five predictions and one realized endpoint."""
    cfg = RingConfig("endpoint" if mode == "endpoint" else "path_"+mode)
    initial, goal = first[:, 0], first[:, 1]
    trace = PlanTrace.start(initial, initial.new_zeros((len(initial), 1)))
    memory = PathMemory.start(initial, goal, 5)
    for k in range(5):
        point = first[:, k+2]
        if mode != "endpoint":
            memory.write_block(point-trace.endpoint, cfg.mode, k, 5)
        trace.write(point, trace.last_action, 5, cfg.mode)
    return PlaneUpdate.estimate(trace, measured, cfg, path=memory)


@torch.no_grad()
def revise(first: torch.Tensor, second: torch.Tensor, commands: torch.Tensor,
           mode: str = "ring", *, keep: int = 0) -> BlockRevision:
    """Read [B,7,D] traces (start, goal, forecasts) and [B,5,5,A] physical commands.

    Leave the first keep blocks unchanged. Return the original command dtype.
    There is no observation of responses to any modified command at this point.
    """
    if (mode not in MODES or keep not in (0, 2) or first.ndim != 3 or first.shape[1] != 7
            or not first.shape[2] or first.shape != second.shape or commands.ndim != 4
            or commands.shape[:3] != (len(first), 5, 5) or not commands.shape[-1] or not len(first)
            or not all(x.is_floating_point() and x.device == first.device and torch.isfinite(x).all()
                       for x in (first, second, commands))):
        raise ValueError("Invalid paired trajectories, commands, or revision")
    first, second = first.double(), second.double()
    if not torch.allclose(first[:, 1], second[:, 1], rtol=1e-4, atol=1e-4):
        raise ValueError("Goal drift between observations")
    measured, goal = second[:, 0], second[:, 1]
    delta = torch.diff(torch.cat([measured[:, None], second[:, 2:]], dim=1), dim=1)
    angles = first.new_zeros(len(first))
    if mode not in ("identity", "stronger", "weaker"):
        rot = observed_rotation(first, measured, "ring" if mode == "common" else mode)
        angles = rot.angle[:, 0]
        delta = torch.stack([rot.rotate(d) for d in delta.unbind(1)], dim=1)
    error = goal - measured - delta.sum(1)
    a = delta[:, keep:]
    energy = a.square().sum(2).mean(1)
    lam = .2 * energy
    width = a.shape[1]
    valid = energy > 1e-12
    if mode in ("stronger", "weaker"):
        effect = first.new_full((len(first), width), .25 if mode == "stronger" else -.25)
    elif mode == "common":
        total = a.sum(1)
        shift = (total * error).sum(1) / (total.square().sum(1) + width*lam).clamp_min(1e-15)
        effect = shift[:, None].expand(-1, width)
    else:
        gram = a @ a.transpose(1, 2)
        eye = torch.eye(width, dtype=first.dtype, device=first.device)
        lhs = gram + lam.clamp_min(1e-15)[:, None, None]*eye
        effect = torch.linalg.solve(lhs, a @ error.unsqueeze(2)).squeeze(2)
    alpha = first.new_zeros((len(first), 5))
    alpha[:, keep:] = torch.where(valid[:, None], effect.clamp(-.5, .5), 0.)
    output = (commands.double() * (1. + alpha[:, :, None, None])).to(commands)
    residual = error - (alpha[:, :, None]*delta).sum(1)
    if not torch.isfinite(output).all() or not torch.isfinite(residual).all():
        raise FloatingPointError("Non-finite block update")
    return BlockRevision(output, alpha, angles, error.square().sum(1), residual.square().sum(1))

"""Describe a 25-step command by its endpoint and a separate zero-mean time series."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import CommandFit, aligned, rotate

MODES = ("ring", "swap", "sum", "ema", "last", "no_history", "fifo", "history_only", "sequence")
PROJECTED = (*MODES[:-1], "swap_test", "decay", "linear", "actor_shape", "uniform")
HORIZON = 25


def centered(plan: torch.Tensor) -> torch.Tensor:
    """Project [B,25,2] onto the kernel of temporal summation."""
    if plan.ndim != 3 or plan.shape[1:] != (HORIZON, 2):
        raise ValueError("Expected [B,25,2] command readout")
    return plan - plan.mean(1, keepdim=True)


def pairs(starts: torch.Tensor) -> torch.Tensor:
    """Return indices with a complete five-command history in the same episode."""
    if (starts.ndim != 2 or starts.shape[1] != 2 or starts.dtype != torch.int64
            or not len(starts) or (starts < 0).any() or starts[0, 1] != 0):
        raise ValueError("Expected episode ids and local offsets starting at zero")
    same = starts[1:, 0] == starts[:-1, 0]
    if (torch.any(starts[1:, 0] < starts[:-1, 0]) or (starts[1:, 1][~same] != 0).any()
            or (starts[1:, 1][same] != starts[:-1, 1][same]+HORIZON).any() or not same.any()):
        raise ValueError("Noncontiguous support windows")
    return torch.nonzero(same, as_tuple=True)[0]+1


@dataclass(frozen=True)
class Context:
    """Visible [B,D] image change, [B,5,2] preceding physical increments and [B,2] average."""
    change: torch.Tensor
    history: torch.Tensor
    velocity: torch.Tensor
    scale: float

    def __post_init__(self) -> None:
        n = len(self.change)
        if (self.change.ndim != 2 or self.history.shape != (n, 5, 2) or self.velocity.shape != (n, 2)
                or not math.isfinite(self.scale) or self.scale <= 0.):
            raise ValueError("Expected exactly five past commands and a positive physical scale")
        aligned(self.change, self.history, self.velocity)

    def features(self, mode: str) -> torch.Tensor:
        """Map prior commands into a feature vector. The latest command stays separate."""
        if mode not in MODES:
            raise ValueError("Unknown shape readout")
        one, last = torch.ones_like(self.velocity[:, :1]), self.history[:, -1]
        if mode == "sequence":
            return torch.cat((one, self.change, self.history.flatten(1)), 1)
        if mode == "history_only":
            return torch.cat((one, self.history.flatten(1)), 1)
        base = [one, self.velocity]
        if mode == "fifo":
            return torch.cat((*base, self.history.flatten(1)), 1)
        if mode == "no_history":
            return torch.cat(base, 1)
        if mode == "last":
            return torch.cat((*base, last), 1)
        x = self.history[:, :4]/(math.sqrt(8.)*self.scale)
        h = torch.zeros_like(last)
        s = one
        for i in ((0, 2, 1, 3) if mode == "swap" else range(4)):
            v = x[:, i]
            if mode in ("ring", "swap"):
                h, s = rotate(h, s, v)
            else:
                h = (.5 if mode == "ema" else 1.)*h + v*torch.rsqrt(1.+v.square().sum(1, keepdim=True))
        cols = [*base, last, h]
        if mode in ("ring", "swap"):
            cols.append(s)
        return torch.cat(cols, 1)


@torch.no_grad()
def fit(starts: torch.Tensor, change: torch.Tensor, commands: torch.Tensor,
        scale: float) -> dict[str, torch.Tensor]:
    """Only support episodes, with their disjoint first-half [N,25,2] recorded commands."""
    if (change.ndim != 2 or len(change) != len(starts)
            or commands.shape != (len(starts), HORIZON, 2) or starts.device != change.device):
        raise ValueError("Misaligned training command blocks")
    aligned(change, commands)
    ix = pairs(starts)
    u = commands[ix].double()
    context = Context(change[ix].double(), commands[ix-1, -5:].double(), u.mean(1), scale)
    heads = {}
    for mode in MODES:
        reg = CommandFit(.01)
        target = u if mode == "sequence" else centered(u)
        reg.observe(context.features(mode), target.flatten(1))
        heads[mode] = reg.coefficients()
    return heads


@torch.no_grad()
def infer(change: torch.Tensor, history: torch.Tensor, endpoint: torch.Tensor,
          actor: torch.Tensor, scale: float, heads: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Predict [B,25,2] commands. Only a frozen endpoint map and visible inputs are accepted."""
    if (change.ndim != 2 or actor.shape != (len(change), HORIZON, 2)
            or endpoint.shape != (change.shape[1], 2) or set(heads) != set(MODES)):
        raise ValueError("Malformed endpoint, actor or shape heads")
    aligned(change, history, endpoint, actor, *heads.values())
    v = change@endpoint/HORIZON
    c = Context(change, history, v, scale)
    uniform = v[:, None].expand_as(actor)
    age = torch.arange(HORIZON, dtype=v.dtype, device=v.device)[None, :, None]
    momentum = (history[:, -1]-v)[:, None]
    outputs = dict(uniform=uniform, zero=torch.zeros_like(actor), direct=actor,
                   actor_shape=uniform+centered(actor), repeat_last=history[:, -1:].expand_as(actor),
                   decay=uniform+centered(momentum*torch.exp(-age/5.)),
                   linear=uniform+momentum*(1.-age/12.))
    for mode in (*MODES, "swap_test"):
        inputs = c.features("swap" if mode == "swap_test" else mode)
        w = heads["ring" if mode == "swap_test" else mode]
        if w.shape != (inputs.shape[1], 2*HORIZON):
            raise ValueError("Mismatched history readout")
        action = (inputs@w).reshape_as(actor)
        outputs[mode] = action if mode == "sequence" else uniform+centered(action)
    return outputs

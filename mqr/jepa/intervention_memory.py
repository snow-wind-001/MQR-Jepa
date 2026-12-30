"""Correct a fixed JEPA forecast using causal command history and paired physics.

The model never takes paired samples. Pairing is defined only for training losses.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .zero_fusion import apply_cyclic_givens

KINDS = ("ring", "gru", "instant", "sum", "weighted", "plane", "closed")
MODES = ("keep", "reset", "swap", "cut", "off")
LOSSES = ("paired", "uniform", "own")


class Forecast(NamedTuple):
    prediction: torch.Tensor
    adjustment: torch.Tensor
    memory: torch.Tensor
    code: torch.Tensor


def _history(z0: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
    return path - torch.cat((z0[:, None], path[:, :-1]), dim=1)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.detach().double().square().mean().sqrt().clamp_min(1.e-6)


@torch.no_grad()
def units(z0: torch.Tensor, path: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return four shared training scales from own-command rows [B,5,D], excluding t0 in y."""
    if (path.ndim != 3 or path.shape != y.shape or path.shape[1] != 5
            or z0.shape != (len(path), path.shape[2]) or not len(z0)):
        raise ValueError("Expected one own-origin trajectory per row")
    scale = torch.stack([_rms(a) for a in (z0, path, _history(z0, path), path - y)]).to(z0)
    if not torch.isfinite(scale).all():
        raise ValueError("Non-finite calibration units")
    return scale


def interaction(y: torch.Tensor) -> torch.Tensor:
    """[B,4,T,D] -> [B,T,D] difference of two action-order responses."""
    if y.ndim != 4 or y.shape[1] != 4 or not y.numel():
        raise ValueError("Four outcomes are required for each intervention")
    return (y[:, 0] - y[:, 1]) - (y[:, 2] - y[:, 3])


def objective(prediction: torch.Tensor, target: torch.Tensor, scale: torch.Tensor,
              loss: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat per-branch forecasts grouped as [B,4,5,D]. Real targets have no gradient."""
    if (loss not in LOSSES or prediction.shape != target.shape or scale.shape != (4,)
            or prediction.ndim != 4 or prediction.shape[1:3] != (4, 5)):
        raise ValueError("Incorrect intervention loss input")
    residual = prediction - target.detach()
    main = residual.square().mean()
    paired = interaction(residual)[:, 1:].square().mean()
    cost = main + .25 * paired if loss == "paired" else main
    return cost / scale[-1].detach().square(), main.detach(), paired.detach()


@torch.no_grad()
def scale_fit(path: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Least squares for I(target) ~ beta * I(path) per horizon, with identity on null rows."""
    if path.shape != target.shape:
        raise ValueError("Unpaired scalar calibration")
    p, y = interaction(path.double()), interaction(target.double())
    d = p.square().sum((0, 2))
    return torch.where(d > 0., (p * y).sum((0, 2)) / d.clamp_min(1.e-30), 1.)


def rescale(z0: torch.Tensor, path: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Scale displacements without changing the simulated starting point."""
    if (path.ndim != 3 or z0.shape != (len(path), path.size(-1)) or beta.shape != (path.size(1),)
            or beta.requires_grad):
        raise ValueError("Mismatched scalar baseline")
    return z0[:, None] + (path - z0[:, None]) * beta.to(path)[None, :, None]


class InterventionMemory(nn.Module):
    """Read a nominal rollout and emit residuals without writing into the next nominal step.

    Each row of [B,T,D] is a separate trajectory. The only cross-step state
    maintained by the calibration is h. The original JEPA still has its own memory.
    """

    def __init__(self, kind: str, scales: torch.Tensor, *, dim: int = 192, acts: int = 10,
                 width: int = 64):
        super().__init__()
        if (kind not in KINDS or width % 2 or width < 4 or min(dim, acts) < 1
                or scales.shape != (4,) or not scales.is_floating_point()
                or not torch.isfinite(scales).all() or torch.any(scales <= 0.)):
            raise ValueError("Invalid architecture or scales")
        self.kind, self.dim, self.acts = kind, dim, acts
        self.input = nn.Linear(3 * dim + acts, width)
        self.cell = nn.GRUCell(width, width)
        self.output = nn.Linear(3 * width, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        origin = torch.zeros(width)
        if kind not in ("sum", "weighted", "gru"):
            origin[::2] = math.sqrt(2.)
        self.register_buffer("origin", origin)
        self.register_buffer("scale", scales.detach().clone().to(origin))

    def write(self, h: torch.Tensor, q: torch.Tensor, j: int) -> torch.Tensor:
        """Take one recurrent step on [B,H]. j is the one-based position, only used by weighted."""
        if self.kind == "gru":
            return self.cell(q, h)
        a = F.linear(q, self.cell.weight_ih, self.cell.bias_ih)
        context = h - self.origin if self.kind == "closed" else q.square()
        b = F.linear(context, self.cell.weight_hh, self.cell.bias_hh)
        r, z, v = a.chunk(3, dim=-1)
        hr, hz, hv = b.chunk(3, dim=-1)
        angle = math.pi * torch.sigmoid(-z-hz) * torch.tanh(v + torch.sigmoid(r+hr)*hv)
        if self.kind in ("sum", "weighted"):
            return h + angle * (j / 3. if self.kind == "weighted" else 1.)
        even, odd = angle.chunk(2, dim=-1)
        if self.kind == "plane":
            even, odd = (even + odd) / math.sqrt(2.), torch.zeros_like(odd)
        if self.kind == "instant":
            h = self.origin.expand_as(q)
        return apply_cyclic_givens(h, even, odd)

    def forward(self, z0: torch.Tensor, path: torch.Tensor, u: torch.Tensor,
                mode: str = "keep") -> Forecast:
        """Correct [B,T,D] nominal latents from [B,D] z0 and [B,T,A] standardized commands."""
        if (mode not in MODES or (mode == "swap" and self.kind == "instant")
                or path.ndim != 3 or not path.numel() or path.size(2) != self.dim
                or z0.shape != (len(path), self.dim) or u.shape != (*path.shape[:2], self.acts)
                or any(x.device != self.scale.device or x.dtype != self.scale.dtype for x in (z0, path, u))):
            raise ValueError("Invalid latent path or intervention")
        if mode == "off":
            blank = path.new_zeros(*path.shape[:2], len(self.origin))
            return Forecast(path, torch.zeros_like(path), blank, blank)
        data = torch.cat((z0[:, None].expand_as(path)/self.scale[0], path/self.scale[1],
                          _history(z0, path)/self.scale[2], u), dim=-1)
        code = self.input(data).tanh()
        initial = self.origin.expand(len(path), -1)
        h = initial
        states = []
        for t, q in enumerate(code.unbind(1), 1):
            if mode == "reset":
                h = initial
            if mode == "swap" and t == 3:
                # Both codes are now available. Retain the physical order in the nominal JEPA.
                h = self.write(self.write(states[0], q, 2), code[:, 1], 3)
            else:
                h = self.write(h, q, t)
            states.append(h)
            if mode == "cut":
                h = h.detach()
        memory = torch.stack(states, 1)
        h = memory - self.origin
        correction = self.output(torch.cat((code, h, code*h), -1)) * self.scale[3]
        return Forecast(path + correction, correction, memory, code)

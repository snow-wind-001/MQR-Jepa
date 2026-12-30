"""Read two missing JEPA context frames from a completed five-block Direct plan.

The first plan stays unchanged. Only after the real endpoint arrives can a
surviving row correct its imagined history. No other episode is consulted.
"""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn

from . import temporal_trust as temporal

MODES = ("direct", "raw", "repeat", "time", "shift", "instant", "sum", "lag", "swap",
         "rbf", "ring", "negative", "short", "reverse", "no_motor")


@torch.no_grad()
def weights(events: torch.Tensor, mode: str) -> torch.Tensor:
    """Two bounded endpoint regression coefficients [B,2] from five events."""
    if (mode not in MODES or events.ndim != 3 or events.size(1) != 5 or not events.numel()
            or not events.is_floating_point() or not torch.isfinite(events).all()):
        raise ValueError("Need finite five-step events")
    q = events.double()
    linear = q.new_tensor([.6, .8]).expand(len(q), 2)
    if mode in ("raw", "direct", "repeat"):
        return torch.zeros_like(linear)
    if mode == "time":
        return linear.clone()
    if mode == "shift":
        return torch.ones_like(linear)
    if mode == "rbf":
        # Center the cumulative-path Gaussian feature map at the actual start.
        s = q.cumsum(1)[:, 2:]
        k = torch.exp(-.5*(s-s[:, -1:]).square().sum(2))
        zero = torch.exp(-.5*s.square().sum(2))
        col = k-zero-zero[:, -1:]+1.
    else:
        code = mode if mode in ("instant", "sum", "lag", "swap") else "ring"
        states = temporal.trace(q, code)[:, 2:].clone()
        states[:, :, -1] -= 1.
        col = (states*states[:, -1:]).sum(2)
    beta = ((linear+col[:, :2])/(1.+col[:, -1:])).clamp(0., 1.)
    return -beta if mode == "negative" else beta


@dataclass(frozen=True)
class Context:
    """Per-slot plan suffix [B,3,D], preceding action block [B,5*A] and coefficients."""

    mode: str
    suffix: torch.Tensor
    penultimate: torch.Tensor
    beta: torch.Tensor

    @classmethod
    @torch.no_grad()
    def store(cls, path: temporal.Path, mode: str = "ring") -> Context:
        if (mode not in MODES or not len(path.start) or not all(torch.isfinite(x).all()
                for x in (path.start, path.prediction, path.command))):
            raise ValueError("Invalid nominal forecast")
        return cls(mode, path.prediction[:, 2:].detach().clone(),
                   path.command[:, -2].detach().clone(), weights(temporal.events(path), mode))

    @property
    def nbytes(self) -> int:
        return sum(v.numel()*v.element_size() for v in (self.suffix, self.penultimate, self.beta))

    @torch.no_grad()
    def fill(self, rows: list[int], current: torch.Tensor, previous: torch.Tensor) -> tuple:
        """Prepend zero, one or two earlier states. The last action slot will be overwritten."""
        n = len(rows)
        if (not n or not all(type(i) is int for i in rows) or rows != sorted(set(rows))
                or rows[0] < 0 or rows[-1] >= len(self.suffix)
                or current.shape != (n, 1, self.suffix.size(-1))
                or previous.shape != (n, 1, self.penultimate.size(-1))
                or any(t.dtype != self.suffix.dtype or t.device != self.suffix.device
                       or not torch.isfinite(t).all() for t in (current, previous))):
            raise ValueError("Missing actual endpoint or invalid live slots")
        if self.mode == "direct":
            return current, previous
        z = self.suffix[rows]
        missing = (z[:, :2].double()+self.beta[rows, :, None]*
                   (current.double()-z[:, -1:].double())).to(current)
        if self.mode == "repeat":
            missing = current.expand(-1, 2, -1)
        elif self.mode == "reverse":
            missing = missing.flip(1)
        past = torch.cat((self.penultimate[rows, None, :], previous), dim=1)
        if self.mode == "no_motor":
            past = torch.zeros_like(past)
        if self.mode == "short":
            missing, past = missing[:, -1:], past[:, -1:]
        return torch.cat((missing, current), 1), torch.cat((past, previous), 1)


@torch.inference_mode()
def replan(model: nn.Module, images: dict, context: Context, rows: list[int]) -> dict:
    """Call the upstream deterministic actor once and complete its initial predictor context.

    Use one model per worker. The temporary method replacement is scoped
    to this call and is restored even if model evaluation raises.
    """
    if model.training or model.predictor.pos_embedding.size(1) != 3:
        raise ValueError("Expected a frozen three-frame predictor")
    advance = model.rollout_one_step
    states, history = [], []

    def extend(z, u, prior, window):
        if window != 3 or len(states) >= 5:
            raise ValueError("Unexpected horizon")
        if not states:
            z, prior = context.fill(rows, z, prior)
            history.extend((z, prior))
        result, actions = advance(z, u, prior, window)
        states.append(result[:, -1])
        return result, actions

    with patch.object(model, "rollout_one_step", extend):
        plan = model.get_action(images, horizon=5)
    if len(states) != 5 or not torch.isfinite(plan).all():
        raise RuntimeError("Incomplete JEPA replan")
    return dict(actions=plan, forecast=torch.stack(states, 1), initial=history[0], previous=history[1],
                beta=context.beta[rows])

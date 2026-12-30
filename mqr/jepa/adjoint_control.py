"""One bounded action update from the terminal forecast of a frozen Direct plan.

The actor supplies five independent command variables. Only the world model and
its memory transmit derivatives. A solve needs one backward pass, no search.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import nn

from .predictor_fusion import PredictorFusion

STEPS = 5
HORIZON = 5
LIMIT = .20
MIN_ENERGY = 1.e-12


@dataclass(frozen=True)
class Rule:
    """Controls for one solver invocation, independent of all other episodes."""
    method: str = "keep"
    update: str = "blocks"
    stop_history: bool = False

    def __post_init__(self) -> None:
        if (self.method not in ("keep", "reset", "swap", "off")
                or self.update not in ("none", "blocks", "last", "dense", "opposite", "constant")
                or self.stop_history and (self.method != "keep" or self.update == "none")):
            raise ValueError("Unknown or inconsistent adjoint rule")


class Plan(NamedTuple):
    """Original forecast [B,5,D] and proposed, derivative and revised commands [B,5,A]."""
    prediction: torch.Tensor
    proposed: torch.Tensor
    gradient: torch.Tensor | None
    loss: torch.Tensor
    step: torch.Tensor
    actions: torch.Tensor


def correction(gradient: torch.Tensor, loss: torch.Tensor, mode: str) -> torch.Tensor:
    """Project onto block-constant directions, then bound the step in standardized units."""
    if (gradient.ndim != 3 or gradient.shape[1] != HORIZON or gradient.shape[2] % STEPS
            or not gradient.shape[-1] or not len(gradient) or loss.shape != (len(gradient),)
            or gradient.dtype != loss.dtype or gradient.device != loss.device
            or not torch.is_floating_point(loss)
            or mode not in ("blocks", "dense", "last", "opposite", "constant")):
        raise ValueError("Expected [B,5,5*A] derivatives and [B] terminal losses")
    g = gradient.double().reshape(len(gradient), HORIZON, STEPS, -1)
    d = g if mode == "dense" else g.mean(2, keepdim=True).expand_as(g)
    if mode == "last":
        d = torch.cat((torch.zeros_like(d[:, :-1]), d[:, -1:]), 1)
    energy = d.square().sum((1, 2, 3))
    peak = d.norm(dim=3).amax((1, 2))
    safe = energy.clamp_min(MIN_ENERGY)
    magnitude = LIMIT/safe.sqrt() if mode == "constant" else .5*loss.double()/safe
    alpha = torch.minimum(magnitude, LIMIT/peak.clamp_min(MIN_ENERGY))
    alpha = torch.where((energy > MIN_ENERGY) & (loss > 0), alpha, 0.)
    if mode != "opposite":
        alpha = -alpha
    return (alpha[:, None, None]*d.reshape_as(gradient)).to(gradient.dtype)


@torch.enable_grad()
def solve(model: nn.Module, net: PredictorFusion, start: torch.Tensor, goal: torch.Tensor,
          previous: torch.Tensor, rule: Rule) -> Plan:
    """Roll once from [B,D] current and goal images and [B,5*A] already issued history.

    Models must be fixed in eval mode. An outer torch.no_grad is fine, but
    inference tensors cannot be saved for backward. No state survives a solve.
    """
    if (torch.is_inference_mode_enabled() or model.training or net.training
            or any(p.requires_grad for m in (model, net) for p in m.parameters())
            or start.ndim != 2 or start.shape != goal.shape or start.size(1) != net.width
            or previous.shape != (len(start), net.action_dim) or not len(start)
            or net.action_dim % STEPS or net.projection is not None
            or rule.stop_history and net.mode != "ring"):
        raise ValueError("Expected a frozen differentiable world model and aligned observations")
    start, goal, previous = start.detach(), goal.detach(), previous.detach()
    state = net.initial_state(len(start))
    history = start[:, None]
    commands = []
    backward = rule.update != "none"
    for j in range(HORIZON):
        with torch.no_grad():
            z = history[:, -1]
            intent = model.goal_intent(z, goal, HORIZON-j)
            prior = model.action_encoder(previous[:, None])[:, -1]
            proposal = model.intent_actor.action_mean(z, intent, prior)
        # U_j is an independent leaf even when the actor used an earlier prediction.
        previous = proposal.detach().requires_grad_(backward)
        commands.append(previous)
        y, state = net.advance(model, history, torch.stack(commands, 1), state, rule.method)
        if rule.stop_history:
            # Only h crossing a block boundary is cut. Readout, z and command paths remain.
            state = replace(state, h=state.h.detach())
        history = torch.cat((history, y[:, None]), 1)
    loss = (history[:, -1]-goal).square().sum(1)*.5
    proposed = torch.stack(commands, 1).detach()
    g = None
    if backward:
        # Sum independent per-example losses, so the surviving batch size has no influence.
        g = torch.stack(torch.autograd.grad(loss.sum(), commands), 1)
        delta = correction(g, loss.detach(), rule.update)
        actions = proposed+delta
    else:
        delta = torch.zeros_like(proposed)
        actions = proposed
    if not (torch.isfinite(actions).all() and torch.isfinite(loss).all()
            and (g is None or torch.isfinite(g).all())):
        raise FloatingPointError("Non-finite plan, derivative or loss")
    return Plan(history[:, 1:].detach(), proposed, g, loss.detach(), delta, actions)

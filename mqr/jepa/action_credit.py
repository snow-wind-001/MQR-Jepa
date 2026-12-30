"""Next-command supervision through an immutable goal-displacement actor."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

WEIGHT = .05
OBJECTIVES = ("nll", "stop", "wrong_goal", "mean_only", "teacher_mean", "fixed_scale")


class Supervision(NamedTuple):
    loss: torch.Tensor
    inputs: torch.Tensor
    mean: torch.Tensor
    log_std: torch.Tensor
    nll: torch.Tensor
    mse: torch.Tensor
    teacher: torch.Tensor


def next_action(model: nn.Module, predicted: torch.Tensor, commands: torch.Tensor,
                truth: torch.Tensor, objective: str = "nll") -> Supervision:
    """Read p1..4 with u1..4 and z5. Only u2..5 supplies the expert targets.

    Predicted and truth have shapes [B,4,D] and [B,5,D] (z1..5).
    Commands have shape [B,5,A]. The actor and action embedder must be
    frozen. 'stop' measures the same loss on a detached forecast leaf.
    """
    if (objective not in OBJECTIVES or model.intent_mode != "goal_displacement"
            or model.training or model.intent_actor.training or model.action_encoder.training
            or any(p.requires_grad for m in (model.intent_actor, model.action_encoder) for p in m.parameters())):
        raise ValueError("Expected a frozen goal-displacement actor and a supported objective")
    if (predicted.ndim != 3 or predicted.shape[1] != 4 or predicted.numel() == 0
            or truth.shape != (len(predicted), 5, predicted.shape[-1]) or commands.ndim != 3
            or commands.shape[:2] != truth.shape[:2] or commands.size(-1) == 0
            or (objective == "wrong_goal" and len(predicted) < 2)
            or any(x.dtype != predicted.dtype or x.device != predicted.device or not x.is_floating_point()
                   for x in (predicted, truth, commands))):
        raise ValueError("Each query requires four predictions and five aligned observations and commands")
    observed = truth.detach()
    goal = observed[:, 4]
    if objective == "wrong_goal":
        goal = goal.roll(1, 0)
    # Neither history nor the expert target carries a gradient to the forecaster.
    previous, target = commands[:, :4].detach(), commands[:, 1:].detach()
    states = predicted.detach().requires_grad_(True) if objective == "stop" else predicted
    if states.requires_grad:
        states.retain_grad()
    intent = torch.stack([model.goal_intent(states[:, j], goal, 4-j) for j in range(4)], 1)
    output = model.action_nll(states, intent, previous, target)
    mean, log_std = output["mean"], output["log_std"]
    if mean.shape != target.shape or log_std.shape != mean.shape:
        raise ValueError("Actor returned a misaligned command")
    mse = (mean-target).square().mean()
    nll = output["loss"]
    with torch.no_grad():
        current = observed[:, :4]
        expert = model.intent_actor.action_mean(current, goal[:, None]-current, model.action_encoder(previous))
    teacher = (mean-expert).square().mean()
    if objective == "mean_only":
        term = mse
    elif objective == "teacher_mean":
        term = teacher
    elif objective == "fixed_scale":
        fixed = log_std.detach()
        term = .5*((target-mean).square()*torch.exp(-2*fixed)+2*fixed).mean(-1).mean()
    else:
        term = nll
    return Supervision(WEIGHT*term, states, mean, log_std, nll, mse, teacher)


def alignment(base: torch.Tensor, new: torch.Tensor) -> dict:
    """Compare the two losses' direct cotangents on p1..4 before recursion and clipping."""
    if base.ndim != 3 or base.size(1) != 4 or base.shape != new.shape or not base.numel():
        raise ValueError("Four matching predicted state gradients required")
    a, b = base.detach().double(), new.detach().double()
    lengths = torch.stack((a.norm(), b.norm()))
    if not torch.isfinite(lengths).all():
        raise ValueError("Nonfinite supervision gradient")
    old, added = lengths.tolist()
    cosine = float((a*b).sum()/lengths.prod()) if old and added else None
    return dict(base=old, added=added, cosine=cosine, ratio=added/old if old else None,
                per_time=b.norm(dim=(0,2)).tolist())

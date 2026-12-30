"""Convert a calibrated terminal JEPA forecast into one bounded command update.

The actor always sees the original nominal trajectory. The five emitted blocks
are independent leaf variables and carry derivatives only through prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from . import adjoint_control as adjoint
from .intervention_memory import InterventionMemory, rescale


@dataclass(frozen=True)
class Rule:
    """An intervention on the same nominal path, without a distinct actor."""

    source: str = "ring"
    memory: str = "keep"
    derivative: str = "both"
    step: str = "blocks"

    def __post_init__(self) -> None:
        if (self.source not in ("nominal", "scale", "ring", "gru", "instant", "sum",
                                "weighted", "plane", "closed", "uniform_ring", "own_ring",
                                "uniform_gru", "own_gru")
                or self.memory not in ("keep", "reset", "swap", "cut")
                or self.derivative not in ("both", "value", "slope", "path", "command")
                or self.step not in ("blocks", "constant", "none")
                or (self.step == "none" and self.source != "nominal")
                or (self.source != "ring" and (self.memory != "keep" or self.derivative != "both"))
                or (self.memory != "keep" and self.derivative != "both")):
            raise ValueError("Invalid nominal-path intervention")


class Solution(NamedTuple):
    terminal: torch.Tensor
    loss: torch.Tensor
    gradient: torch.Tensor | None
    step: torch.Tensor
    actions: torch.Tensor


def terminal(start: torch.Tensor, path: torch.Tensor, command: torch.Tensor,
             net: InterventionMemory | None, beta: torch.Tensor | None, rule: Rule) -> torch.Tensor:
    """Evaluate the terminal value on [B,5,D] JEPA forecasts and [B,5,A] commands."""
    last = path[:, -1]
    if rule.source == "nominal":
        return last
    if rule.source == "scale":
        if beta is None:
            raise ValueError("No signed calibration")
        return rescale(start, path, beta)[:, -1]
    if (net is None or net.kind != rule.source.split("_")[-1] or net.training
            or any(p.requires_grad for p in net.parameters())):
        raise ValueError("Need matching frozen calibration in evaluation mode")
    # Keep the base p_5 derivative in all four arms. Stop one input to the
    # residual only. In particular, detaching path also stops p_5 - p_4.
    p = path.detach() if rule.derivative == "command" else path
    u = command.detach() if rule.derivative == "path" else command
    d = net(start, p, u, rule.memory).adjustment[:, -1]
    if rule.derivative == "value":
        d = d.detach()
    if rule.derivative == "slope":
        d = d - d.detach()
    return last + d


@torch.enable_grad()
def solve(start: torch.Tensor, goal: torch.Tensor, path: torch.Tensor, leaves: list[torch.Tensor],
          net: InterventionMemory | None = None, beta: torch.Tensor | None = None,
          rule: Rule = Rule(), *, retain_graph: bool = False) -> Solution:
    """Differentiate the terminal objective once, leaving nominal proposals unchanged.

    path is the *differentiable* [B,5,D] trajectory rolled out from start using
    the given five independent [B,5*a] leaves. Its last state is connected to
    each block by the frozen predictor. No gradients flow into the actor.
    Retaining this graph is useful only for within-trajectory comparisons.
    """
    if (torch.is_inference_mode_enabled() or start.ndim != 2 or not len(start)
            or path.shape != (len(start), 5, start.size(1)) or start.shape != goal.shape
            or len(leaves) != 5 or len({id(x) for x in leaves}) != 5
            or leaves[0].ndim != 2 or leaves[0].size(0) != len(start)
            or not leaves[0].size(1) or leaves[0].size(1) % 5
            or any(x.shape != leaves[0].shape or not x.is_leaf for x in leaves)
            or any(x.device != path.device or x.dtype != path.dtype or torch.is_inference(x)
                   for x in (start, goal, path, *leaves))
            or not path.is_floating_point()
            or (rule.step != "none" and (not path.requires_grad
                                         or not all(x.requires_grad for x in leaves)))):
        raise ValueError("Expected five independent command leaves and a live nominal trajectory")
    cmd = torch.stack(leaves, 1)
    target = terminal(start.detach(), path, cmd, net, beta, rule)
    loss = .5 * (target - goal.detach()).square().sum(1)
    if rule.step == "none":
        gradient, delta = None, torch.zeros_like(cmd)
    else:
        gradient = torch.stack(torch.autograd.grad(loss.sum(), leaves, retain_graph=retain_graph), 1)
        delta = adjoint.correction(gradient, loss.detach(), rule.step)
    actions = cmd.detach() + delta
    if not (torch.isfinite(loss).all() and torch.isfinite(actions).all()
            and (gradient is None or torch.isfinite(gradient).all())):
        raise FloatingPointError("Nonfinite terminal forecast or action derivative")
    return Solution(target.detach(), loss.detach(), gradient, delta, actions)

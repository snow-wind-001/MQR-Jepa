"""Replay observed image/action prefixes into an INTACT predictor before imagining new states."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .predictor_fusion import Plan, PredictorFusion, State


@dataclass(frozen=True)
class Prefix:
    """Chronological [B,L+1,D] images and [B,L,A] already delivered action blocks."""
    z: torch.Tensor
    actions: torch.Tensor

    def __post_init__(self) -> None:
        if (self.z.ndim != 3 or self.actions.ndim != 3 or not len(self.z)
                or self.actions.shape[:2] != (len(self.z), self.z.size(1)-1) or self.z.size(1) < 2
                or self.z.dtype != self.actions.dtype or self.z.device != self.actions.device
                or not torch.is_floating_point(self.z)
                or not torch.isfinite(self.z).all() or not torch.isfinite(self.actions).all()):
            raise ValueError("Expected one image after each observed action, including a current image")

    @property
    def current(self) -> torch.Tensor:
        return self.z[:, -1]


@dataclass(frozen=True)
class HistoryPolicy:
    """Past writes and a forecast intervention. Swap only affects the observed past."""
    writes: int = 5
    swap: bool = False
    intervention: str = "keep"
    context: bool = True

    def __post_init__(self) -> None:
        if (self.writes < 0 or (self.swap and self.writes < 3)
                or self.intervention not in ("keep", "off", "reset", "current")):
            raise ValueError("Invalid replay configuration")


def initialize(net: PredictorFusion, data: Prefix, rule: HistoryPolicy, observed: int) -> State | None:
    """Warm up a state from earlier pairs, then align its clock with the planned prefix."""
    n = data.actions.shape[1]
    if rule.writes > n or not 0 <= observed <= n:
        raise ValueError("Unavailable observed history")
    state = net.initial_state(len(data.z))
    if state is None:
        return None
    order = list(range(n-rule.writes, n))
    if rule.swap:
        order[1], order[2] = order[2], order[1]
    if rule.intervention != "off":
        for k in order:
            _, state = net.head.step(data.z[:, k], data.actions[:, k], state)
    # Forecast time counts the observed states present in the AR context.
    # Only h crosses from physical measurements into a new imagined plan.
    return State(state.h, count=observed)


def forecast(model: nn.Module, net: PredictorFusion, data: Prefix, future: torch.Tensor,
             rule: HistoryPolicy) -> torch.Tensor:
    """Predict [B,H,D] given observed history and [B,H,A] commands. No future images."""
    if (future.ndim != 3 or future.shape[0] != len(data.z) or future.shape[2] != data.actions.shape[2]
            or future.shape[1] < 1 or future.device != data.z.device or future.dtype != data.z.dtype):
        raise ValueError("Unknown or mismatched command prefix")
    n = min(model.predictor.pos_embedding.size(1)-1, data.actions.size(1)) if rule.context else 0
    state = initialize(net, data, rule, n)
    z = data.z[:, -(n+1):]
    u = data.actions[:, data.actions.size(1)-n:]
    for command in future.unbind(1):
        u = torch.cat((u, command[:, None]), 1)
        nxt, state = net.advance(model, z, u, state, rule.intervention)
        z = torch.cat((z, nxt[:, None]), 1)
    return z[:, n+1:]


def plan(model: nn.Module, net: PredictorFusion, data: Prefix, goal: torch.Tensor,
         rule: HistoryPolicy, horizon: int = 5) -> Plan:
    """Actor sees one current image, a goal and one prior block. Only h can carry extra past."""
    if goal.shape != data.current.shape or horizon < 1 or model.intent_actor.training:
        raise ValueError("Invalid actor input")
    state = initialize(net, data, rule, 0)
    z = data.current[:, None]
    previous = data.actions[:, -1:]
    commands = []
    for step in range(horizon):
        x = z[:, -1]
        intent = model.goal_intent(x, goal, horizon-step)
        prior = model.action_encoder(previous)[:, -1]
        command = model.intent_actor.action_mean(x, intent, prior)
        commands.append(command)
        nxt, state = net.advance(model, z, torch.stack(commands, 1), state, rule.intervention)
        z = torch.cat((z, nxt[:, None]), 1)
        previous = command[:, None]
    return Plan(z[:, 1:], torch.stack(commands, 1))

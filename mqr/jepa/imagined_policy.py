"""Backpropagate through a frozen INTACT rollout to train an action residual."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .zero_fusion import apply_cyclic_givens

MODES = ("ring", "last", "commuting", "sum", "gru", "linear", "fifo")
INTERVENTIONS = ("keep", "off", "swap", "reset", "current")
OBJECTIVES = ("main", "goal", "no_time", "clone", "detached")


@dataclass(frozen=True)
class Memory:
    """Local to one solve. The swap intervention delays recomposition until write three."""
    h: torch.Tensor
    count: int = 0
    pending: tuple[torch.Tensor, ...] = ()


class Trajectory(NamedTuple):
    prediction: torch.Tensor
    actions: torch.Tensor
    adjustment: torch.Tensor


class ImaginedPolicy(nn.Module):
    """Input [z, g-z, 4*proposal, 4*previous]. Output a bounded correction per command."""

    def __init__(self, mode: str, *, width: int = 192, action_dim: int = 10, dim: int | None = None):
        super().__init__()
        if dim is None:
            dim = 21 if mode == "gru" else 28
        if (mode not in MODES or min(width, action_dim, dim) < 1 or
                (mode in ("ring", "commuting", "last") and dim % 2)):
            raise ValueError("Unknown memory or invalid dimensions")
        self.width, self.action_dim, self.mode = width, action_dim, mode
        self.encoder = nn.Linear(2*(width+action_dim), dim, bias=mode != "linear")
        self.readout = nn.Linear(dim, action_dim, bias=False)
        nn.init.zeros_(self.readout.weight)
        initial = torch.zeros(dim)
        if mode in ("ring", "last", "commuting"):
            initial[::2] = 2.**.5
        elif mode == "gru":
            self.cell = nn.GRUCell(dim, dim)
        self.register_buffer("initial", initial)

    def start(self, batch: int) -> Memory:
        return Memory(self.initial.expand(batch, -1))

    def write(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if self.mode == "sum":
            return h+q
        if self.mode == "gru":
            return self.cell(q, h)
        if self.mode not in ("ring", "commuting", "last"):
            raise ValueError("No recurrent update")
        first, second = (.5*q).chunk(2, -1)
        if self.mode == "commuting":
            first, second = first+second, torch.zeros_like(second)
        return apply_cyclic_givens(h, first, second)

    def step(self, z: torch.Tensor, intent: torch.Tensor, proposal: torch.Tensor,
             previous: torch.Tensor, memory: Memory, method: str = "keep") -> tuple[torch.Tensor, Memory]:
        """Produce a residual before issuing the current block. No successor or teacher input."""
        if (method not in INTERVENTIONS or z.shape != (len(z), self.width) or intent.shape != z.shape
                or proposal.shape != (len(z), self.action_dim) or previous.shape != proposal.shape
                or memory.h.shape != (len(z), len(self.initial)) or not 0 <= memory.count < 5
                or (method == "swap" and self.mode not in ("ring", "commuting", "sum"))):
            raise ValueError("Wrong step inputs, method or memory")
        t = memory.count
        if method == "off":
            return torch.zeros_like(proposal), Memory(memory.h, t+1)
        raw = self.encoder(torch.cat((z, intent, 4.*proposal, 4.*previous), -1))
        if self.mode == "linear":
            return .5*torch.tanh(self.readout(raw)), Memory(memory.h, t+1)
        q = torch.tanh(raw)
        origin = self.initial.expand_as(q)
        pending = ()
        if self.mode == "fifo":
            pending = (*memory.pending, q) if method != "reset" else (q,)
            factors = torch.arange(6-len(pending), 6, device=q.device, dtype=q.dtype)
            h = (torch.stack(pending, 1)*factors[None, :, None]).sum(1)/factors.norm()
        elif method == "swap" and t == 2:
            if len(memory.pending) != 2:
                raise ValueError("Missing stored first write or second event")
            first, prior = memory.pending
            h = self.write(self.write(first, q), prior)
        else:
            old = origin if method == "reset" or self.mode == "last" else memory.h
            h = self.write(old, q)
            if method == "swap" and t == 1:
                pending = (old, q)
        features = q if method == "current" else q+.5*(h-origin)
        return .5*torch.tanh(self.readout(features)), Memory(h, t+1, pending)

    def plan(self, model: nn.Module, start: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
             *, method: str = "keep", detach_prediction: bool = False) -> Trajectory:
        """Five blocks. The frozen actor and predictor both consume our corrected commands."""
        if (model.training or model.intent_actor.training or model.predictor.training
                or model.action_encoder.training or model.pred_proj.training
                or start.shape != goal.shape or start.ndim != 2 or previous.ndim != 2
                or getattr(model, "intent_mode", None) != "goal_displacement"):
            raise ValueError("A frozen goal-displacement model and one starting observation are required")
        k = model.predictor.pos_embedding.size(1)
        state = self.start(len(start))
        history, actions, changes = start[:, None], [], []
        for i in range(5):
            current = history[:, -1]
            intent = model.goal_intent(current, goal, 5-i)
            prior = model.action_encoder(previous[:, None])[:, -1]
            proposed = model.intent_actor.action_mean(current, intent, prior)
            adjustment, state = self.step(current, intent, proposed, previous, state, method)
            previous = proposed+adjustment
            changes.append(adjustment)
            actions.append(previous)
            z = history[:, -k:]
            commands = torch.stack(actions[-k:], 1)
            hidden = model.predictor(z, model.action_encoder(commands))
            prediction = model.pred_proj(hidden.flatten(0, 1)).reshape_as(z)
            if model.predict_residual:
                prediction = prediction+z
            new = prediction[:, -1:]
            history = torch.cat((history, new.detach() if detach_prediction else new), 1)
        return Trajectory(history[:, 1:], torch.stack(actions, 1), torch.stack(changes, 1))


def loss(plan: Trajectory, frames: torch.Tensor, kind: str = "main",
         labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Score completed plans [B,5,D]. Only explicit imitation arms can consume actions."""
    if (kind not in OBJECTIVES or frames.ndim != 3 or frames.shape != plan.prediction.shape
            or frames.size(1) != 5 or plan.actions.shape != plan.adjustment.shape
            or plan.actions.shape[:2] != frames.shape[:2]):
        raise ValueError("Wrong loss, horizon or plan dimensions")
    imitate = kind in ("clone", "detached")
    if (labels is not None) != imitate or (imitate and labels.shape != plan.actions.shape):
        raise ValueError("Expert labels are limited to the two matched imitation conditions")
    target = frames.detach()
    prediction = plan.prediction
    error = (prediction-target).square().mean(-1)
    dist = (prediction[:, :, None]-target[:, None]).square().mean(-1)
    index = torch.arange(5, device=target.device).repeat(len(target))
    time = F.cross_entropy(-dist.flatten(0, 1)/.1, index)
    terms = dict(terminal=error[:, -1].mean(), interior=error[:, :-1].mean(),
                 time=time, correction=plan.adjustment.square().mean())
    if imitate:
        objective = terms["imitation"] = F.mse_loss(plan.actions, labels.detach())
    else:
        objective = terms["terminal"]
        if kind != "goal":
            objective = objective+.25*terms["interior"]
        if kind == "main":
            objective = objective+.05*time
    return dict(terms, total=objective+.25*terms["correction"])

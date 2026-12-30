"""Causal recurrent correction *inside* the INTACT latent predictor.

Only the small residuals are trainable. The public model is passed by reference
and never reconfigured or stored on the adapter. A plan has its own state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .zero_fusion import apply_cyclic_givens

MEMORIES = ("ring", "last", "commuting", "sum", "gru")
HEADS = (*MEMORIES, "linear", "frozen", "shrink")
INTERVENTIONS = ("keep", "swap", "reset", "current", "off")


@dataclass(frozen=True)
class State:
    """Private state for one batch of active slots. The swap needs two extra vectors."""
    h: torch.Tensor
    first: torch.Tensor | None = None
    pending: torch.Tensor | None = None
    count: int = 0


class Plan(NamedTuple):
    prediction: torch.Tensor
    actions: torch.Tensor


class LinearDelta(nn.Module):
    """Zero-initialized, rank-r additive shortcut on a last-dimension feature."""
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class CausalHead(nn.Module):
    """Write [B,D] images and their current [B,A] actions, never successors."""
    def __init__(self, mode: str, width: int = 192, action_dim: int = 10, dim: int | None = None):
        super().__init__()
        dim = (21 if mode == "gru" else 28) if dim is None else dim
        if mode not in MEMORIES or min(width, action_dim, dim) < 1 or (mode != "gru" and dim % 2):
            raise ValueError("Invalid memory type or width")
        self.mode = mode
        self.encoder = nn.Linear(width + action_dim, dim)
        self.feedback = nn.Linear(dim, width, bias=False)
        nn.init.zeros_(self.feedback.weight)
        initial = torch.zeros(dim)
        if mode == "gru":
            self.gru = nn.GRUCell(dim, dim)
        elif mode != "sum":
            initial[::2] = 2.**.5
        self.register_buffer("initial", initial)

    def start(self, batch: int) -> State:
        return State(self.initial.expand(batch, -1))

    def write(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if self.mode == "gru":
            return self.gru(q, h)
        if self.mode == "sum":
            return h+q
        even, odd = (.5*q).chunk(2, dim=-1)
        if self.mode == "commuting":
            return apply_cyclic_givens(h, even+odd, torch.zeros_like(odd))
        return apply_cyclic_givens(h, even, odd)

    def step(self, z: torch.Tensor, action: torch.Tensor, state: State,
             method: str = "keep") -> tuple[torch.Tensor, State]:
        """Emit an additive correction in AR hidden coordinates and the next state."""
        if (method not in INTERVENTIONS or z.ndim != 2 or action.ndim != 2
                or len(z) != len(action) or state.h.shape != (len(z), len(self.initial))):
            raise ValueError("Invalid current transition or memory")
        if method == "off":
            return torch.zeros_like(z), state
        q = torch.tanh(self.encoder(torch.cat((z, 4.*action), dim=-1)))
        initial = self.initial.expand_as(q)
        before = initial if method == "reset" or self.mode == "last" else state.h
        first = pending = None
        if method == "swap" and state.count == 2:
            if state.first is None or state.pending is None:
                raise ValueError("Missing causal swap buffer")
            h = self.write(self.write(state.first, q), state.pending)
        else:
            h = self.write(before, q)
            if method == "swap" and state.count == 1:
                first, pending = state.h, q
        feature = q if method == "current" else q + .5*(h-initial)
        return self.feedback(feature), State(h, first, pending, state.count+1)


class PredictorFusion(nn.Module):
    """Trainable predictor and optional projector residuals for frozen direct control."""
    def __init__(self, mode: str, *, projection: bool = False, width: int = 192, action_dim: int = 10,
                 rank: int = 29, dim: int | None = None):
        super().__init__()
        if mode not in HEADS or min(width, action_dim, rank) < 1:
            raise ValueError("Unknown correction or bad dimensions")
        self.mode, self.width, self.action_dim = mode, width, action_dim
        self.head = CausalHead(mode, width, action_dim, dim) if mode in MEMORIES else None
        self.linear = LinearDelta(width, rank) if mode == "linear" else None
        self.projection = LinearDelta(width, rank) if projection else None

    def project(self, model: nn.Module, cls: torch.Tensor, enabled: bool = True) -> torch.Tensor:
        """Map pre-projector CLS [B,T,D] to the actual coordinates used by policy and dynamics."""
        if cls.ndim != 3 or cls.shape[-1] != self.width or model.projector.training:
            raise ValueError("Expected [B,T,D] CLS with a frozen reference projector")
        z = model.projector(cls.flatten(0, 1)).reshape_as(cls)
        return z + self.projection(cls) if enabled and self.projection is not None else z

    def initial_state(self, batch: int) -> State | None:
        return self.head.start(batch) if self.head is not None else None

    def _validate(self, model: nn.Module, z: torch.Tensor, commands: torch.Tensor, method: str) -> int:
        if (method not in INTERVENTIONS or model.training or model.predictor.training
                or model.pred_proj.training or model.action_encoder.training):
            raise ValueError("Require a fixed eval model and known intervention")
        if (commands.ndim != 3 or commands.shape[0] != len(z) or commands.shape[1] < 1
                or commands.shape[-1] != self.action_dim or z.shape[-1] != self.width):
            raise ValueError("Expected a common batch with valid command and feature widths")
        k = model.predictor.pos_embedding.size(1)
        if k < 2:
            raise ValueError("The public predictor needs at least two context positions")
        return k

    def _finish(self, model: nn.Module, z: torch.Tensor, hidden: torch.Tensor,
                delta: torch.Tensor | None, method: str) -> torch.Tensor:
        if method != "off":
            if self.linear is not None:
                hidden = hidden+self.linear(hidden)
            elif delta is not None:
                hidden = hidden+delta
        output = model.pred_proj(hidden.flatten(0, 1)).reshape_as(z)
        pred = z+output if model.predict_residual else output
        if self.mode == "shrink" and method != "off":
            return z+.95*(pred-z)
        return pred

    def adjacent(self, model: nn.Module, z: torch.Tensor, commands: torch.Tensor,
                 method: str = "keep") -> torch.Tensor:
        """Predict all T-1 transitions with real causal prefixes and the public 2-call folding."""
        k = self._validate(model, z, commands, method)
        if z.ndim != 3 or z.shape[:2] != commands.shape[:2] or z.shape[1] < 2:
            raise ValueError("Require matching [B,T] features and actions")
        action = model.action_encoder(commands)
        n = z.shape[1]-1
        state = self.initial_state(len(z))
        correction = None
        if self.head is not None and method != "off":
            rows = []
            for j in range(n):
                row, state = self.head.step(z[:, j], commands[:, j], state, method)
                rows.append(row)
            correction = torch.stack(rows, dim=1)

        def call(x, a, d):
            return self._finish(model, x, model.predictor(x, a), d, method)

        m = min(k, n)
        prefix = call(z[:, :m], action[:, :m], None if correction is None else correction[:, :m])
        if m == n:
            return prefix

        def fold(x):
            return torch.cat([x[:, j-k+1:j+1] for j in range(k, n)], dim=0)

        tail = call(fold(z), fold(action), None if correction is None else fold(correction))[:, -1]
        return torch.cat((prefix, tail.reshape(n-k, len(z), -1).transpose(0, 1)), dim=1)

    def advance(self, model: nn.Module, history: torch.Tensor, commands: torch.Tensor,
                state: State | None, method: str = "keep") -> tuple[torch.Tensor, State | None]:
        """One autoregressive step. Every z in history is paired with its outgoing action."""
        k = self._validate(model, history, commands, method)
        if history.ndim != 3 or history.shape[:2] != commands.shape[:2]:
            raise ValueError("One command required per observation")
        z = history[:, -k:]
        # Upstream clones the sliced action window before encoding. Match the
        # dense layout for both policy-generated and replayed commands.
        hidden = model.predictor(z, model.action_encoder(commands[:, -k:].contiguous()))
        if self.head is not None and method != "off":
            if state is None or state.count != history.shape[1]-1:
                raise ValueError("Missing, stale or cross-plan memory")
            residual, state = self.head.step(z[:, -1], commands[:, -1], state, method)
            # Only the last hidden token is used, keep the original pred_proj batch shape.
            hidden = torch.cat((hidden[:, :-1], hidden[:, -1:]+residual[:, None]), dim=1)
        return self._finish(model, z, hidden, None, method)[:, -1], state

    def imagine(self, model: nn.Module, start: torch.Tensor, commands: torch.Tensor,
                method: str = "keep") -> torch.Tensor:
        """Open-loop [B,T,D] forecast, given only [B,D] initial state and [B,T,A] commands."""
        self._validate(model, start, commands, method)
        if start.ndim != 2:
            raise ValueError("A rollout may see exactly one initial frame")
        state = self.initial_state(len(start))
        z = start[:, None]
        for i in range(commands.shape[1]):
            nxt, state = self.advance(model, z, commands[:, :i+1], state, method)
            z = torch.cat((z, nxt[:, None]), dim=1)
        return z[:, 1:]

    def plan(self, model: nn.Module, start: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
             horizon: int = 5, method: str = "keep") -> Plan:
        """No-search policy, with prediction feedback on every block and one fresh state per solve."""
        if (start.ndim != 2 or start.shape != goal.shape or previous.shape != (len(start), self.action_dim)
                or horizon < 1 or model.intent_actor.training):
            raise ValueError("Expected [B,D] start and goal, [B,A] previous command and positive horizon")
        self._validate(model, start, previous[:, None], method)
        state = self.initial_state(len(start))
        z = start[:, None]
        commands = []
        for j in range(horizon):
            intent = model.goal_intent(z[:, -1], goal, horizon-j)
            prior = model.action_encoder(previous[:, None])[:, -1]
            previous = model.intent_actor.action_mean(z[:, -1], intent, prior)
            commands.append(previous)
            nxt, state = self.advance(model, z, torch.stack(commands, dim=1), state, method)
            z = torch.cat((z, nxt[:, None]), dim=1)
        return Plan(z[:, 1:], torch.stack(commands, dim=1))


def displacement(start: torch.Tensor, trajectory: torch.Tensor) -> torch.Tensor:
    """Within-row first differences, including the first transition."""
    return trajectory-torch.cat((start[:, None], trajectory[:, :-1]), dim=1)


def response(model: nn.Module, x: torch.Tensor, goal: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Frozen actor outputs on post-action states [B,L,D], with the same goal and history."""
    if (x.ndim != 3 or x.shape[:2] != actions.shape[:2] or goal.shape != x[:, 0].shape
            or model.intent_mode != "goal_displacement" or model.intent_actor.training):
        raise ValueError("Invalid goal-displacement supervision")
    return model.intent_actor.action_mean(x, goal[:, None]-x, model.action_encoder(actions))


def rollout_losses(model: nn.Module, z: torch.Tensor, commands: torch.Tensor,
                   prediction: torch.Tensor) -> dict[str, torch.Tensor]:
    """Supervise an already submitted forecast. No teacher frames enter the rollout."""
    if (prediction.shape != z[:, 1:].shape or commands.shape[:2] != z.shape[:2] or z.shape[1] < 3):
        raise ValueError("Inconsistent teacher and predicted sequences")
    goal = z[:, -1].detach()
    teacher = z[:, 1:].detach()
    past = commands[:, :-2]
    actual = response(model, teacher[:, :-1], goal, past).detach()
    actor = response(model, prediction[:, :-1], goal, past)
    movement = displacement(z[:, 0].detach(), prediction)
    return dict(roll=F.mse_loss(prediction, teacher),
                motion=F.mse_loss(movement, displacement(z[:, 0].detach(), teacher)),
                actor=F.mse_loss(actor, actual))

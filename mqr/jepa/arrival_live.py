"""Run a fitted readout at the existing JEPA actor call, never at the predictor input."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .arrival_control import Readout
from .arrival_memory import Path


@dataclass(frozen=True)
class LiveConfig:
    """The checkpoint and frozen readout are bound by the external study manifest."""

    mode: str
    placement: str
    readouts_sha256: str
    gain: float = 1.


class ActorInput(nn.Module):
    """Preserve the original actor, consuming exactly one pending observation per action."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor
        self.action_dim = actor.action_dim
        self.pending: torch.Tensor | None = None

    def action_mean(self, current: torch.Tensor, intent: torch.Tensor,
                    previous: torch.Tensor) -> torch.Tensor:
        if self.pending is None or self.pending.shape != current.shape:
            raise RuntimeError("Actor did not receive its matching goal intent")
        z, self.pending = self.pending, None
        return self.actor.action_mean(z, intent, previous)


class ArrivalMixin:
    """Mixin inserted before the unedited single-task JEPA class by the evaluation wrapper.

    Uses only visual observations, targets and command history. Slot IDs are
    for retaining matched history between solves, never prediction features.
    """

    coefficients: dict
    store_trace: staticmethod

    def reset_ring(self, cfg: LiveConfig) -> None:
        if cfg.placement not in ("second", "first", "both") or cfg.gain != 1.:
            raise ValueError("Incorrect calibration placement")
        self.ring_config = cfg
        self.ring_log = []
        if not isinstance(self.intent_actor, ActorInput):
            self.intent_actor = ActorInput(self.intent_actor).eval()
        self._retained = None
        self._last_command = None
        self._prior_slots = []

    @torch.inference_mode()
    def get_action(self, info: dict, horizon: int = 1, prefix_actions: torch.Tensor | None = None) -> torch.Tensor:
        solve = len(self.ring_log)
        if prefix_actions is not None or horizon != 5 or solve not in (0, 1):
            raise ValueError("Requires a two-solve, five-block Direct budget")
        current = {k: info[k] for k in ("pixels", "goal", "action")}
        slots = list(map(int, info["_ring_slot"].reshape(-1).tolist()))
        if slots != sorted(set(slots)) or len(slots) != len(current["pixels"]) or not slots:
            raise ValueError("Expected ordered and unique live slots")
        device = next(self.parameters()).device
        last = current["action"][:, -1].to(device)
        cfg = self.ring_config
        enabled = (cfg.placement == "both" or (cfg.placement == "first") == (solve == 0))
        self._readout = Readout.fitted(cfg.mode if enabled else "frozen", self.coefficients, device, solve)
        self._block = 0
        self._observed = []
        self._forecast = []
        self._issued = []
        self._history = None
        record = dict(slots=slots, batch=len(slots), online_updates=0, nonzero_updates=0,
                      parameter_updates=0, applied=enabled, mode=cfg.mode)
        if solve:
            if self._prior_slots != list(range(len(self._prior_slots))) or any(
                    i < 0 or i >= len(self._prior_slots) for i in slots):
                raise ValueError("No matching episode")
            indices = torch.tensor(slots, dtype=torch.long, device=device)
            drift = float((last-self._last_command.index_select(0, indices)).abs().max())
            if not 0 <= drift <= 1.e-4:
                raise ValueError("Mismatched previous action")
            record["max_previous_action_error"] = drift
            if self._retained is not None:
                self._history = self._retained.select(indices)
                record["online_updates"] = len(slots)
        elif slots != list(range(len(slots))):
            raise ValueError("Require all first-solve slots")
        commands = super().get_action(current, horizon=5)
        if self._block != 5 or len(self._observed) != 5 or self.intent_actor.pending is not None:
            raise RuntimeError("Changed actor/predictor call order")
        if not torch.equal(commands, torch.stack(self._issued, 1)):
            raise RuntimeError("Dynamics used different actions")
        forecast, actor_inputs = torch.stack(self._forecast, 1), torch.stack(self._observed, 1)
        if not solve:
            self._prior_slots = slots
            self._last_command = commands[:, -1].detach().clone()
            if cfg.placement != "first":
                next_readout = Readout.fitted(cfg.mode, self.coefficients, device, 1)
                self._retained = next_readout.retain(Path(self._start, forecast, commands))
        else:
            self._retained = self._last_command = None
        if self._history is not None:
            record["nonzero_updates"] = int(((self._start-self._history.endpoint) != 0.).any(1).sum())
        difference = actor_inputs[:, 1:]-forecast[:, :-1]
        record.update(forward_calls=self._block, adjusted_inputs=int(difference.ne(0).any(-1).sum()),
                      previous_bytes=0 if self._history is None else 2*self._start.numel()*self._start.element_size(),
                      evidence=self.store_trace(dict(start=self._start, goal=self._goal, last=last,
                                                    commands=commands, raw=forecast, inputs=actor_inputs)))
        self.ring_log.append(record)
        self._history = self._start = self._goal = self._readout = None
        self._observed = self._forecast = self._issued = None
        return commands

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor, steps_remaining: int) -> torch.Tensor:
        if self.intent_actor.pending is not None or steps_remaining != 5-self._block:
            raise RuntimeError("Broken planning recurrence")
        if not self._block:
            self._start = current
            self._goal = goal
        elif self._readout.weights[self._block-1] is not None:
            prefix = Path(self._start, torch.stack(self._forecast, 1), torch.stack(self._issued, 1))
            current = self._readout.current(prefix, self._history)
        self._observed.append(current)
        self.intent_actor.pending = current
        return super().goal_intent(current, goal, steps_remaining)

    def rollout_one_step(self, states: torch.Tensor, action: torch.Tensor,
                         history: torch.Tensor, history_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.intent_actor.pending is not None or len(self._observed) != self._block+1:
            raise RuntimeError("Rollout missing its action")
        raw, commands = super().rollout_one_step(states, action, history, history_size)
        self._issued.append(action)
        self._forecast.append(raw[:, -1])
        self._block += 1
        return raw, commands

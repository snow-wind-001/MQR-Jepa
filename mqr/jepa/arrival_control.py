"""Use a frozen arrival readout only at the actor, preserving the JEPA recurrence."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import arrival_memory as memory


@dataclass(frozen=True)
class Readout:
    """One fixed checkpoint and solve. Four prefix gains correspond to actor calls 2 to 5."""

    method: str
    weights: tuple[torch.Tensor | None, ...]

    def __post_init__(self) -> None:
        if (self.method not in memory.MODES or self.method == "hold" or len(self.weights) != 4
                or any(w is not None and (w.ndim != 1 or not w.numel() or not torch.isfinite(w).all())
                       for w in self.weights)):
            raise ValueError("Invalid fixed actor readout")

    @classmethod
    def fitted(cls, arm: str, fits: dict, device: torch.device | str, solve: int = 1) -> Readout:
        if arm == "frozen":
            return cls("frozen", (None,)*4)
        metric, method = arm.split("_", 1)
        if solve not in (0, 1) or metric not in ("visual", "joint", "motor", "early"):
            raise ValueError("Invalid actor readout")
        values = []
        for k in range(1, 5):
            coef = fits[f"{solve}_{k}_{method}"]["coef"]["joint" if metric == "early" else metric]
            if metric == "early" and k > 2:
                coef = None
            values.append(None if coef is None else torch.tensor(coef, device=device, dtype=torch.float64))
        return cls(method, tuple(values))

    def retain(self, first: memory.Path) -> memory.Prior | None:
        if self.method in ("frozen", "no_feedback", "scale"):
            return None
        return memory.Prior.store(first, self.method)

    def current(self, prefix: memory.Path, retained: memory.Prior | None) -> torch.Tensor:
        """Correct the next actor input, with no side effects on the predictor context."""
        k = prefix.predicted.shape[1]
        if k > len(self.weights):
            raise ValueError("There is no sixth action block")
        weights = self.weights[k-1]
        if weights is None:
            return prefix.endpoint
        return memory.apply_readout(prefix.endpoint, memory.directions(prefix, self.method, retained), weights)


@torch.inference_mode()
def plan(model, start: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
         readout: Readout, retained: memory.Prior | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct plan [B,5,A], raw forecasts and actor inputs [B,5,D]. No target measurements."""
    if start.ndim != 2 or goal.shape != start.shape or previous.ndim != 2 or len(start) != len(previous):
        raise ValueError("Invalid latent or history shapes")
    memory.aligned(start, goal, previous)
    states = start[:, None]
    history = previous[:, None]
    commands, actor_inputs = [], []
    for step in range(5):
        z = states[:, -1]
        if step and readout.weights[step-1] is not None:
            prefix = memory.Path(start, states[:, 1:], torch.stack(commands, 1))
            z = readout.current(prefix, retained)
        intent = model.goal_intent(z, goal, 5-step)
        prev = model.action_encoder(history[:, -1:])[:, -1]
        u = model.intent_actor.action_mean(z, intent, prev)
        commands.append(u)
        actor_inputs.append(z)
        states, history = model.rollout_one_step(states, u, history, model.predictor.pos_embedding.size(1))
    return torch.stack(commands, dim=1), states[:, 1:], torch.stack(actor_inputs, dim=1)

"""Offline goal-conditioned actions. The caller keeps future commands and state outside this interface."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned
from .signed_stream import calibrate


@dataclass(frozen=True)
class Query:
    """Current and target [B,D] embeddings with only the previous [B,5,2] standardized messages."""
    start: torch.Tensor
    goal: torch.Tensor
    previous: torch.Tensor

    def __post_init__(self):
        if (self.start.ndim != 2 or self.goal.shape != self.start.shape
                or self.previous.shape != (len(self.start), 5, 2)):
            raise ValueError("Require aligned images and exactly five prior XY commands")
        aligned(self.start, self.goal, self.previous)


def visible(embeddings: torch.Tensor, messages: torch.Tensor) -> Query:
    """Take z25, z50 goal and u20:25 from the recorded tensors. Clone to isolate storage."""
    if (embeddings.ndim != 3 or embeddings.shape[1] != 11 or messages.shape != (len(embeddings), 10, 10)):
        raise ValueError("Expected encoded 51-frame windows and 10 blocks")
    return Query(embeddings[:, 5].clone(), embeddings[:, 10].clone(),
                 messages[:, 4].reshape(-1, 5, 2).clone())


@torch.inference_mode()
def actor(model, query: Query) -> torch.Tensor:
    """Five original JEPA decisions without a call to a real or simulated actuator."""
    z = query.start[:, None]
    history = query.previous.reshape(-1, 1, 10)
    plan = []
    for k in range(5):
        state = z[:, -1]
        intent = model.goal_intent(state, query.goal, 5-k)
        context = model.action_encoder(history[:, -1:])[:, -1]
        u = model.intent_actor.action_mean(state, intent, context)
        plan.append(u)
        z, history = model.rollout_one_step(z, u, history, model.predictor.pos_embedding.size(1))
    return torch.stack(plan, 1)


@torch.inference_mode()
def imagine_past(model, start: torch.Tensor, applied: torch.Tensor) -> torch.Tensor:
    """Replay [B,5,10] recorded support blocks from their initial image only."""
    if start.ndim != 2 or applied.shape != (len(start), 5, 10):
        raise ValueError("Only the five historical blocks are available for support")
    aligned(start, applied)
    z = start[:, None]
    history = torch.zeros_like(applied[:, :1])
    for block in applied.unbind(1):
        z, history = model.rollout_one_step(z, block, history, model.predictor.pos_embedding.size(1))
    return z[:, 1:]


@torch.no_grad()
def proposals(query: Query, nominal: torch.Tensor, heads: dict[str, torch.Tensor],
              scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return physical [M,B,25,2] plans and [M,B,2] unrestricted signed totals."""
    if not heads or not math.isfinite(scale) or scale <= 0.:
        raise ValueError("Missing readouts or action scale")
    x = query.goal.double()-query.start.double()
    issued, totals = [], []
    for head in heads.values():
        issued.append(calibrate(head, query.start, query.goal, nominal, scale))
        totals.append(x@head)
    return torch.stack(issued), torch.stack(totals)

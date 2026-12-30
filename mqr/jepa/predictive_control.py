"""Couple inverse-motion calibration to actions *inside* a five-block Direct solve."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .arrival_memory import aligned


@dataclass(frozen=True)
class Rule:
    head: str | None = "adaptive"
    start: int = 2
    source: str = "prediction"
    gain: float = 1.
    actor_feedback: bool = True
    predictor_feedback: bool = True


RULES = {
    "frozen": Rule(None),
    "coupled": Rule(),
    "detached": Rule(actor_feedback=False, predictor_feedback=False),
    "actor_only": Rule(predictor_feedback=False),
    "predictor_only": Rule(actor_feedback=False),
    "command": Rule(source="command"),
    "dampen": Rule(source="zero"),
    "opposite": Rule(gain=-1.),
    "late": Rule(start=4),
    "early": Rule(start=0),
    **{m: Rule(head=m) for m in ("full", "action_two", "action_matched", "swap", "sum", "single", "first")},
}
ARMS = (*RULES, "post")


def physical(block: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    """Decode a standardized [B,10] block with separate fp32 scale and shift roundings."""
    v = block.reshape(len(block), 5, 2)
    return ((v.double()*stats[1]).to(v).double()+stats[0]).to(v)


def revise(rule: Rule, proposal: torch.Tensor, start: torch.Tensor, current: torch.Tensor,
           goal: torch.Tensor, total: torch.Tensor, stats: torch.Tensor, head: torch.Tensor | None,
           step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the current proposal and past decisions only. total sums previous physical blocks."""
    if (step not in range(5) or current.shape != start.shape or current.shape != goal.shape
            or current.ndim != 2 or proposal.shape != (len(start), 10)
            or total.shape != (len(start), 2) or stats.shape != (2, 2)
            or rule not in RULES.values()):
        raise ValueError("Invalid predictive controller input")
    if head is None or rule.head is None or step < rule.start:
        return proposal, torch.zeros_like(total)
    if head.shape != (current.shape[1], 2):
        raise ValueError("Incorrect inverse width")
    count = 5-step
    if rule.source == "command":
        remaining = (goal.double()-start.double())@head-total
    elif rule.source == "zero":
        remaining = torch.zeros_like(total)
    else:
        remaining = (goal.double()-current.double())@head
    proposed_mean = physical(proposal, stats).double().mean(1)
    change = (remaining/(5*count)-proposed_mean)*(rule.gain/count)
    limit = stats[1].square().mean().sqrt()
    shift = change*(limit/change.norm(dim=1, keepdim=True).clamp_min(1.e-24)).clamp_max(1.)
    out = proposal.view(len(start), 5, 2).double()+(shift/stats[1])[:, None]
    return out.reshape_as(proposal).to(proposal), change


@torch.inference_mode()
def solve(model, start: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
          stats: torch.Tensor, head: torch.Tensor | None, name: str) -> dict[str, torch.Tensor]:
    """One original-length solve. The first two arguments are already-encoded public frames."""
    if name not in RULES or start.ndim != 2 or previous.shape != (len(start), 10) or start.shape != goal.shape:
        raise ValueError("Unknown arm or misaligned encoded inputs")
    aligned(start, goal, previous)
    if stats.shape != (2, 2) or stats.dtype != torch.float64 or not torch.isfinite(stats).all() or (stats[1] <= 0.).any():
        raise ValueError("Two finite physical scales required")
    if head is not None:
        aligned(stats, head)
    rule = RULES[name]
    # The actor's previous embedding and the history used for prediction are
    # deliberately separable for two ablations only. Both use the sent command by default.
    embeddings = start[:, None]
    actor_previous = previous
    action_history = previous[:, None]
    total = start.new_zeros(len(start), 2, dtype=torch.float64)
    history_size = model.predictor.pos_embedding.size(1)
    actions, proposals, changes = [], [], []
    for step in range(5):
        z = embeddings[:, -1]
        intent = model.goal_intent(z, goal, 5-step)
        prev = model.action_encoder(actor_previous[:, None])[:, -1]
        nominal = model.intent_actor.action_mean(z, intent, prev)
        action, change = revise(rule, nominal, start, z, goal, total, stats, head, step)
        actions.append(action)
        proposals.append(nominal)
        changes.append(change)
        total = total+physical(action, stats).double().sum(1)
        actor_previous = action if rule.actor_feedback else nominal
        supplied = action if rule.predictor_feedback else nominal
        embeddings, action_history = model.rollout_one_step(embeddings, supplied, action_history, history_size)
    return dict(commands=torch.stack(actions, 1), proposals=torch.stack(proposals, 1),
                path=embeddings[:, 1:], change=torch.stack(changes, 1))

"""Instrument an unmodified Direct controller to apply a per-solve action memory."""
from __future__ import annotations

from unittest.mock import patch

import torch
from torch import nn

from .imagined_policy import ImaginedPolicy
from .intact_predictor import DirectRecord, direct_plan
from .predictor_fusion import PredictorFusion


@torch.inference_mode()
def solve(model: nn.Module, policy: ImaginedPolicy, info: dict[str, torch.Tensor],
          method: str = "keep") -> tuple[DirectRecord, torch.Tensor]:
    """Expose only the current actor input, proposal and actions issued so far."""
    if (policy.training or model.training or model.intent_mode != "goal_displacement"
            or set(info) != {"pixels", "goal", "action"} or info["action"].ndim != 3
            or info["action"].shape[1:] != (1, policy.action_dim)):
        raise ValueError("Expected eval mode and the original single-frame Direct inputs")
    # The existing frozen predictor wrapper only records the two encoded
    # observations and five predictions. It adds no learned predictor tensor.
    reference = PredictorFusion("frozen", width=policy.width, action_dim=policy.action_dim).eval()
    actor = model.intent_actor
    original = actor.action_mean
    prior = info["action"][:, 0].to(policy.initial)
    state = policy.start(len(prior))
    changes, commands = [], []

    def intervene(current, intent, embedded):
        nonlocal state, prior
        suggestion = original(current, intent, embedded)
        delta, state = policy.step(current, intent, suggestion, prior, state, method)
        prior = suggestion+delta
        changes.append(delta)
        commands.append(prior)
        return prior

    with patch.object(actor, "action_mean", intervene):
        record = direct_plan(model, reference, info)
    if state.count != 5 or not torch.equal(record.actions, torch.stack(commands, 1)):
        raise RuntimeError("Controller changed the trajectory after intervention")
    return record, torch.stack(changes, 1)

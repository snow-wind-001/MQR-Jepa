"""Use a causal predictor increment inside the unmodified INTACT Direct planner.

Every call owns a new memory. Hooks only live for the duration of the call.
Like the upstream evaluator, use one planner instance per inference worker.
"""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn

from .predictor_fusion import INTERVENTIONS, PredictorFusion


@dataclass(frozen=True)
class DirectRecord:
    """One solve. T varies by plan, not by example. All arrays are in model coordinates."""
    start: torch.Tensor
    goal: torch.Tensor
    prediction: torch.Tensor
    actions: torch.Tensor


@torch.inference_mode()
def direct_plan(model: nn.Module, net: PredictorFusion, info: dict[str, torch.Tensor],
                *, method: str = "keep", projector: bool = True, horizon: int = 5) -> DirectRecord:
    """Plan from one RGB pair and the actually preceding action block, with no rollout branching.

    Expects unbatched time dimension of size 1 in [B,1,C,H,W] images and [B,1,A]
    history. The hidden correction precedes pred_proj. Only the current token
    is consumed by the upstream rollout. No future physical target enters it.
    """
    if (method not in INTERVENTIONS or model.training or net.training or horizon < 1
            or set(info) != {"pixels", "goal", "action"}
            or info["pixels"].ndim != 5 or info["pixels"].shape[1] != 1
            or info["goal"].shape != info["pixels"].shape
            or info["action"].shape != (len(info["pixels"]), 1, net.action_dim)
            or not len(info["pixels"])):
        raise ValueError("Expected a frozen planner and one image, goal and preceding command")
    batch = len(info["pixels"])
    state = net.initial_state(batch)
    latent, trajectory = [], []
    original = model.rollout_one_step
    pending = None
    calls = 0

    def project(_, inputs, result):
        if projector and net.projection is not None:
            result = result + net.projection(inputs[0])
        latent.append(result)
        return result

    def intervene(_, inputs, hidden):
        nonlocal calls, pending, state
        if pending is None or calls != len(trajectory):
            raise RuntimeError("Unpaired predictor call")
        current, command = pending
        pending = None
        calls += 1
        if method == "off":
            return hidden
        if net.linear is not None:
            return hidden + net.linear(hidden)
        if net.head is None:
            return hidden
        if not torch.equal(inputs[0][:, -1], current) or state.count != calls-1:
            raise RuntimeError("Inconsistent predictor clock")
        update, state = net.head.step(current, command, state, method)
        return torch.cat((hidden[:, :-1], hidden[:, -1:] + update[:, None]), dim=1)

    def advance(history, action, actions, size):
        nonlocal pending
        if pending is not None or history.shape[1] != len(trajectory)+1:
            raise RuntimeError("Unexpected Direct prefix")
        pending = history[:, -1], action
        predicted, issued = original(history, action, actions, size)
        if pending is not None:
            raise RuntimeError("Missing predictor output")
        if net.mode == "shrink" and method != "off":
            value = history[:, -1:] + .95*(predicted[:, -1:]-history[:, -1:])
            predicted = torch.cat((predicted[:, :-1], value), dim=1)
        trajectory.append(predicted[:, -1])
        return predicted, issued

    project_hook = model.projector.register_forward_hook(project)
    predict_hook = model.predictor.register_forward_hook(intervene)
    try:
        with patch.object(model, "rollout_one_step", advance):
            commands = model.get_action(info, horizon=horizon)
    finally:
        predict_hook.remove()
        project_hook.remove()
    if (len(latent) != 2 or calls != horizon or len(trajectory) != horizon
            or commands.shape != (batch, horizon, net.action_dim)
            or any(v.shape != (batch, net.width) for v in (*latent, *trajectory))):
        raise RuntimeError("Unexpected Direct call or tensor budget")
    return DirectRecord(latent[0], latent[1], torch.stack(trajectory, 1), commands)

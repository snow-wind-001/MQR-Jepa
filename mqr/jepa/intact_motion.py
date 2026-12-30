"""Insert a trained motion-memory update into the actual INTACT Direct rollout.

Use one planner instance per inference worker. Hooks are scoped to a single
planning call, including exceptional exits. No released file is modified.
"""
from __future__ import annotations

from unittest.mock import patch

import torch
from torch import nn

from .intact_predictor import DirectRecord
from .predictive_memory import INTERVENTIONS, MotionMemory


@torch.inference_mode()
def direct_plan(model: nn.Module, net: MotionMemory, info: dict[str,torch.Tensor], *,
                method: str = "keep", horizon: int = 5) -> DirectRecord:
    """Apply a post-projector write to each predicted state, including the unused terminal state."""
    if (not isinstance(net,MotionMemory) or net.training or model.training or method not in INTERVENTIONS
            or set(info)!={"pixels","goal","action"} or not all(torch.is_tensor(x) for x in info.values())
            or info["pixels"].ndim!=5 or info["pixels"].shape!=info["goal"].shape
            or info["pixels"].size(1)!=1 or info["action"].shape!=(len(info["pixels"]),1,net.action_dim)
            or not len(info["pixels"]) or horizon<1):
        raise ValueError("Expected a frozen Direct solver, two images and only the previous command")
    n = len(info["pixels"])
    state = net.initial_state(n)
    projected,outputs = [],[]
    upstream = model.rollout_one_step

    def capture(_,args,z):
        projected.append(z)

    def advance(history,action,commands,context):
        nonlocal state
        if (history.shape!=(n,1+len(outputs),net.width)
                or commands.shape!=(n,1+len(outputs),net.action_dim) or len(projected)!=2):
            raise RuntimeError("Unexpected public context or rollout call")
        raw,updated = upstream(history,action,commands,context)
        corrected,state = net.correct(history[:,-1],action,raw[:,-1],state,method)
        outputs.append(corrected)
        return torch.cat((history,corrected[:,None]),1),updated

    hook = model.projector.register_forward_hook(capture)
    try:
        with patch.object(model,"rollout_one_step",advance):
            plan = model.get_action(info,horizon=horizon)
    finally:
        hook.remove()
    if (len(projected)!=2 or len(outputs)!=horizon or plan.shape!=(n,horizon,net.action_dim)
            or any(t.shape!=(n,net.width) for t in (*projected,*outputs))):
        raise RuntimeError("Upstream solver did not execute the requested prediction blocks")
    return DirectRecord(projected[0],projected[1],torch.stack(outputs,dim=1),plan)

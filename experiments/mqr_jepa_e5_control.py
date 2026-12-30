"""Differentiable observation of the unmodified E5 Direct actor and legacy predictor windows."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch

from mqr.jepa import temporal_control as policy
from mqr.jepa.temporal_trust import Path

# These are precisely the previously defined controls. All tasks use every variant.
ARMS = {key:policy.VARIANTS[key] for key in (
    "direct","adjoint","first_adjoint","instant","sum","swap","ring_off","first_ring",
    "ring_adjoint","ring_feedback","ring")}
FIRST = tuple(dict.fromkeys(v.first for v in ARMS.values()))


def expected(count: int, width: int) -> dict:
    """Forward module input widths for one five-block E5 Direct solve."""
    return dict(encoder=[[count,3,224,224]]*2, inverse_actor=[[count,192]]*5,
                predictor=[[count,i,192] for i in (1,2,3,3,3)],
                action_encoder=[[count,i,width] for i in (1,1,1,1,2,1,3,1,3,1,3)])


@contextmanager
def measure(model):
    """Record the first argument shape of each real module call, without an extra forward."""
    shapes = {k:[] for k in expected(1,10)}
    handles = []
    try:
        for key in shapes:
            def hook(module, inputs, key=key):
                shapes[key].append(list(inputs[0].shape))
            handles.append(getattr(model,key).register_forward_pre_hook(hook))
        yield shapes
    finally:
        for handle in handles:
            handle.remove()


def capture(model, plan, inputs: dict, backward: bool) -> tuple:
    """Call E5 once. Stop actor derivatives and preserve its precise action-history semantics."""
    if set(inputs)!={"pixels","goal","action"} or model.training or any(
            p.requires_grad for p in model.parameters()):
        raise ValueError("Use the frozen E5 actor and only the declared inputs")
    batch = len(inputs["pixels"])
    width = model.get_action_dim()
    if not batch or tuple(inputs["action"].shape)!=(batch,1,width) or width not in (10,25):
        raise ValueError("Need exactly five causal commands")
    rollout = model.rollout_one_step
    projections, leaves = [], []
    predicted = actions = None

    def observe(module, args, y):
        projections.append(y)

    def forward(z, u, prior, history_size):
        nonlocal predicted, actions
        if history_size!=3 or z.shape[1]!=len(leaves)+1 or prior.shape[1]!=len(leaves)+1:
            raise ValueError("Different E5 context schedule")
        if not backward:
            leaves.append(u)
            predicted,actions = rollout(z,u,prior,history_size)
            return predicted,actions
        with torch.inference_mode(False), torch.enable_grad():
            if not leaves:
                predicted,actions = z.detach().clone(),prior.detach().clone()
            proposal = u.detach().clone().requires_grad_()
            leaves.append(proposal)
            predicted,actions = rollout(predicted,proposal,actions,history_size)
            return predicted.detach(),actions.detach()

    handle = model.projector.register_forward_hook(observe)
    try:
        with torch.inference_mode(), measure(model) as calls, patch.object(model,"rollout_one_step",forward):
            nominal = plan(inputs,horizon=5)
    finally:
        handle.remove()
    if len(leaves)!=5 or len(projections)!=2 or calls!=expected(batch,width):
        raise ValueError("Incorrect E5 forward budget")
    with torch.inference_mode(False), torch.set_grad_enabled(backward):
        cmd = torch.stack(leaves,1)
        if not torch.equal(cmd,nominal) or not torch.equal(predicted[:,0],projections[0]):
            raise ValueError("Capture changed the planned path")
        path = Path(projections[0].detach().clone(),predicted[:,1:],cmd)
        return path,projections[1].detach().clone(),leaves,calls


def decide(path: Path, goal: torch.Tensor, leaves: list, method: str, *,
           memory=None, slots: list[int] | None = None) -> tuple:
    """One plan for a live World. A plain Direct call adds neither loss nor derivative."""
    variant = ARMS[method]
    with torch.inference_mode(False), torch.enable_grad():
        revision = policy.decide(path,goal,leaves,variant,previous=memory,slots=slots)
        keep = policy.store(path,variant) if slots is None else None
    return (path.command.detach() if revision is None else revision.actions), revision, keep

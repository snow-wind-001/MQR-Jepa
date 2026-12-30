"""Causal replay of observed transitions for a post-projector JEPA motion memory."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .predictive_memory import INTERVENTIONS, MotionMemory
from .predictor_fusion import Plan, State
from .predictor_history import Prefix


@dataclass(frozen=True)
class Recall:
    """Physical writes precede the forecast. Only their order, not the video, can change."""
    context: int = 1
    past: str = "none"
    intervention: str = "keep"

    def __post_init__(self):
        if (self.context not in (1,3) or self.intervention not in INTERVENTIONS
                or self.past not in ("none","all","recent","repeat","swap")
                or (self.past!="none" and self.intervention!="keep")):
            raise ValueError("Unknown or confounded memory intervention")

    def order(self, n: int) -> tuple[int,...]:
        if n<1 or (self.past=="swap" and n<3) or (self.past=="recent" and n<2):
            raise ValueError("Not enough observed transitions")
        if self.past=="none":
            return ()
        if self.past=="recent":
            return n-2,n-1
        if self.past=="repeat":
            return (n-1,)*n
        if self.past=="swap":
            return 0,2,1,*range(3,n)
        return tuple(range(n))


def observed(model: nn.Module, past: Prefix) -> torch.Tensor:
    """Compute nominal [B,L,D] predictions using only actual states up to each command."""
    if model.training:
        raise ValueError("Observation replay requires a frozen teacher")
    k = model.predictor.pos_embedding.size(1)
    out = []
    for i in range(past.actions.size(1)):
        first = max(0,i+1-k)
        prefix = past.actions[:,first:i+1].contiguous()
        z = past.z[:,first:i+1]
        hidden = model.predictor(z,model.action_encoder(prefix))
        y = model.pred_proj(hidden.flatten(0,1)).reshape_as(z)
        if model.predict_residual:
            y = z+y
        out.append(y[:,-1])
    return torch.stack(out,1)


def initialize(net: MotionMemory, past: Prefix, estimates: torch.Tensor | None, policy: Recall) -> State | None:
    """Warm only h. The public autoregressive history starts at the supplied context length."""
    if net.training or policy.context>past.z.size(1):
        raise ValueError("Frozen model and complete context required")
    state = net.initial_state(len(past.z))
    order = policy.order(past.actions.size(1))
    if order:
        if (state is None or estimates is None or estimates.shape!=past.z[:,:-1].shape
                or estimates.dtype!=past.z.dtype or estimates.device!=past.z.device
                or not torch.isfinite(estimates).all()):
            raise ValueError("Preheating requires the aligned nominal history and a recurrent cell")
        for i in order:
            _,state = net.correct(past.z[:,i],past.actions[:,i],estimates[:,i],state)
    elif estimates is not None:
        raise ValueError("No nominal history needed without preheating")
    return None if state is None else State(state.h,count=policy.context-1)


def predict(model: nn.Module, net: MotionMemory, past: Prefix, future: torch.Tensor,
            policy: Recall, estimates: torch.Tensor | None=None) -> torch.Tensor:
    """Blind [B,H,D] forecast under given [B,H,A] commands. No goal image."""
    if (future.ndim!=3 or future.size(1)<1 or future.shape[::2]!=past.actions.shape[::2]
            or future.dtype!=past.z.dtype or future.device!=past.z.device or not torch.isfinite(future).all()):
        raise ValueError("Invalid future command sequence")
    state = initialize(net,past,estimates,policy)
    z = past.z[:,-policy.context:]
    u = past.actions[:,past.z.size(1)-policy.context:]
    for a in future.unbind(1):
        u = torch.cat((u,a[:,None]),1)
        nxt,state = net.advance(model,z,u,state,policy.intervention)
        z = torch.cat((z,nxt[:,None]),1)
    return z[:,policy.context:]


def propose(model: nn.Module, net: MotionMemory, past: Prefix, goal: torch.Tensor,
            policy: Recall, estimates: torch.Tensor | None=None, horizon: int=5) -> Plan:
    """Single-frame goal plan with only the last past command and optional preheated state."""
    if (policy.context!=1 or horizon<1 or model.training or model.intent_actor.training
            or goal.shape!=past.current.shape or goal.dtype!=past.z.dtype
            or goal.device!=past.z.device or not torch.isfinite(goal).all()):
        raise ValueError("Expected a goal, a frozen actor and the single-frame Direct context")
    state = initialize(net,past,estimates,policy)
    z = past.current[:,None]
    last = past.actions[:,-1:]
    actions = []
    for j in range(horizon):
        aim = model.goal_intent(z[:,-1],goal,horizon-j)
        command = model.intent_actor.action_mean(z[:,-1],aim,model.action_encoder(last)[:,-1])
        actions.append(command)
        nxt,state = net.advance(model,z,torch.stack(actions,1),state,policy.intervention)
        z = torch.cat((z,nxt[:,None]),1)
        last = command[:,None]
    return Plan(z[:,1:],torch.stack(actions,1))

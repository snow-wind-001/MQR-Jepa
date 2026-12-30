"""One-shot, within-episode identification of object response after an issued PushT plan.

Two calls of the frozen world model supply the inputs. The first call uses the
committed first plan and ends before any actual response arrives. The second
uses the actuator-corrected plan, prior to the contact adjustment. Only the
second actuator geometry and its query are differentiated.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch

from . import contact_path as cp
from . import object_dynamics as od
from .state_rotation import StateRotation

Tensor = torch.Tensor
DAMPING = .125
TRUST = .5
MAX_ERROR = .5
QUERY = ("history", "constant", "last", "fifo", "total")
EVIDENCE = ("observed", "zero", "target", "negate", "mismatch", "remaining", "transport")


@dataclass(frozen=True)
class Method:
    model: str = "local_ring"
    left: str = "keep"
    right: str = "keep"
    key: str = "history"
    evidence: str = "observed"
    reverse: bool = False
    boundary: bool = True
    key_only_swap: bool = False
    pose_only_swap: bool = False
    detach_query: bool = False

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE or self.key not in QUERY:
            raise ValueError("Unsupported response or query")
        if self.left not in od.METHODS or self.right not in od.METHODS:
            raise ValueError("Unknown intervention")


METHODS = {
    "feedback": Method(),
    "frozen": Method(evidence="zero"),
    "target": Method(evidence="target"),
    "constant": Method(key="constant"),
    "remaining": Method(key="constant", evidence="remaining"),
    "transport": Method(evidence="transport"),
    "opposite": Method(evidence="negate"),
    "mismatch": Method(evidence="mismatch"),
    "reverse": Method(reverse=True),
    "first_swap": Method(left="swap"),
    "key_swap": Method(key_only_swap=True),
    "pose_swap": Method(pose_only_swap=True),
    "detach_query": Method(detach_query=True),
    "last_swap": Method(right="swap"),
    "reset": Method(left="reset", right="reset"),
    "current": Method(left="current", right="current", key="last"),
    "no_dream": Method(left="no_dream", right="no_dream"),
    "no_boundary": Method(boundary=False),
    "path": Method(model="path_ring"),
    **{k: Method(model="local_"+k) for k in ("plane", "sum", "gru", "last")},
    **{"key_"+k: Method(key=k) for k in ("last", "fifo", "total")},
}
MAIN = ("late","frozen","target","constant","first_swap","reset","plane","sum","gru","no_dream")
ARMS = ("nominal","late",*METHODS)


class Estimate(NamedTuple):
    pose: Tensor      # [B,5,4]
    feature: Tensor   # [B,5,D], D=48 for the main path


class Anchor(NamedTuple):
    forecast: Tensor  # [B,4]
    key: Tensor       # [B,D]
    valid: Tensor     # [B]


class Memory(NamedTuple):
    key: Tensor       # [B,D], divided by 1+||k||²
    error: Tensor     # [B,4], bounded response
    valid: Tensor     # [B]

    def predict(self, query: Estimate) -> tuple[Tensor,Tensor]:
        """Evaluate the factorized per-row ridge readout on each prefix independently."""
        if (query.feature.shape != (len(self.key),5,self.key.size(1)) or
                query.pose.shape != (len(self.key),5,4)):
            raise ValueError("The issued path and proposed path need matching keys")
        transfer = (query.feature*self.key[:,None]).sum(-1)
        return query.pose+transfer[...,None]*self.error[:,None],transfer


class Revision(NamedTuple):
    issue: Tensor       # [B,25,2] float32
    predicted: Tensor   # [B,5,4] before extra path correction
    target: Tensor      # [B,4]
    multiplier: Tensor  # [B,5]
    derivative: Tensor  # [B,4,8]
    free: Tensor        # [B,8]
    gain: Tensor        # [B]
    shift: Tensor       # [B,25,2] before rounding
    available: Tensor   # [B]


def read_key(result: od.Forecast, origin: Tensor, commands: Tensor, kind: str) -> Tensor:
    """Keys are pointwise in the episode batch and causal along the five time blocks."""
    n = len(commands)
    if kind not in QUERY or commands.shape != (n,25,2) or result.q.shape != (n,5,48):
        raise ValueError("Incorrect query type or shape")
    if kind=="constant":
        return torch.ones_like(result.pose[:,:,:1])
    if kind=="history":
        x = result.state-origin
    elif kind=="last":
        x = result.q
    elif kind=="total":
        x = commands.reshape(n,5,5,2).sum(2).cumsum(1)
    else:
        mask = torch.ones(5,5,dtype=commands.dtype,device=commands.device).tril()
        x = (result.q[:,None]*mask[None,:,:,None]).flatten(2)
    return x*torch.rsqrt(1.+x.square().sum(-1,keepdim=True))


def estimate(net: StateRotation, image: Tensor, last: Tensor, issued: Tensor, delta: Tensor,
             motion: od.Motion, intervention: str, kind: str) -> Estimate:
    """Predict in the current object's frame. Each z change was computed on this base plan."""
    n = len(issued)
    values = (image,last,issued,delta)
    if (net.training or any(p.requires_grad for p in net.parameters()) or
            any(x.dtype!=torch.float64 or x.device!=net.initial.device for x in values) or
            image.shape!=(n,2,9) or last.shape!=(n,2) or delta.shape!=(n,5,192) or
            issued.shape!=(n,25,2) or not n):
        raise ValueError("A frozen reader and one double precision trajectory per row are required")
    path = od.trajectory(image,last,issued,motion)
    result = net(od.geometry(path),delta,intervention)
    return Estimate(result.pose,read_key(result,net.initial,issued,kind))


@torch.no_grad()
def anticipate(net: StateRotation, initial: Tensor, previous: Tensor, issued: Tensor, delta: Tensor,
               motion: od.Motion, spec: Method) -> Anchor:
    """No future image, goal, success, or survival input is available at this point."""
    if net.variant!=spec.model:
        raise ValueError("Unexpected contact model")
    actuator = motion if spec.boundary else od.Motion(motion.slope,0.)
    pred = estimate(net,initial,previous,issued,delta,actuator,spec.left,spec.key)
    if spec.key_only_swap or spec.pose_only_swap:
        other = estimate(net,initial,previous,issued,delta,actuator,"swap",spec.key)
        pred = Estimate(other.pose if spec.pose_only_swap else pred.pose,
                        other.feature if spec.key_only_swap else pred.feature)
    valid = od.observed(initial)
    return Anchor(pred.pose[:,-1].clone(),pred.feature[:,-1].clone(),valid.clone())


@torch.no_grad()
def identify(anchor: Anchor, initial: Tensor, measured: Tensor, goal: Tensor,
             evidence: str = "observed") -> Memory:
    """One new image after a complete first leg. No fitting or pooling across rows.

    Only the mismatch negative control permutes residuals among visible rows.
    """
    n = len(initial)
    if (not n or evidence not in EVIDENCE or initial.shape!=measured.shape or goal.shape!=initial.shape
            or anchor.forecast.shape!=(n,4) or anchor.valid.shape!=(n,) or anchor.valid.dtype!=torch.bool
            or anchor.key.ndim!=2 or anchor.key.size(0)!=n or anchor.key.size(1)<1
            or any(a.dtype!=torch.float64 or a.device!=initial.device or not a.isfinite().all()
                   for a in (initial,measured,goal,anchor.forecast,anchor.key))
            or torch.any(anchor.key.square().sum(1)>1.+1.e-12)):
        raise ValueError("Missing, nonfinite or unbounded response keys")
    valid = anchor.valid & od.observed(initial) & od.observed(measured) & od.observed(goal)
    expected = od.target(initial,goal[:,None])[0][:,0] if evidence=="target" else anchor.forecast
    error = od.target(initial,measured[:,None])[0][:,0]-expected
    if evidence=="remaining":
        error = -od.target(measured,goal[:,None])[0][:,0]
    elif evidence=="transport":
        turn = od.local(measured[:,1,4:6],initial[:,1,4:6])
        error = od.local(error.reshape(n,2,2),turn).flatten(1)
    error = torch.where(valid[:,None],error,0.)
    error = error*(MAX_ERROR/error.norm(dim=-1,keepdim=True).clamp_min(MAX_ERROR))
    if evidence=="mismatch":
        if valid.sum()<2:
            error.zero_()
        else:
            error[valid] = error[valid].roll(1,0)
    elif evidence=="zero":
        error.zero_()
    elif evidence=="negate":
        error = -error
    dual = anchor.key/(1.+anchor.key.square().sum(-1,keepdim=True))
    return Memory(torch.where(valid[:,None],dual,0.),error,valid.clone())


def symmetric_limit(offset: Tensor, change: Tensor) -> Tensor:
    """Largest shared scalar on both rays within the original per-command unit balls."""
    if (offset.ndim!=3 or offset.shape!=change.shape or offset.shape[1:]!=(25,2)
            or offset.dtype!=torch.float64 or change.dtype!=torch.float64
            or offset.device!=change.device or not len(change) or not change.isfinite().all()
            or not offset.isfinite().all() or (offset.norm(dim=2)>1.+2.e-6).any()):
        raise ValueError("Invalid prior command envelope")
    room = (1.-offset.square().sum(-1)).clamp_min(0.)
    dot = (offset*change).sum(-1).abs()
    norm2 = change.square().sum(-1)
    factor = room/(dot+(dot.square()+room*norm2).sqrt()).clamp_min(1.e-300)
    feasible = torch.where(norm2>0.,factor,1.).amin(1)
    cap = TRUST/change.norm(dim=2).amax(1).clamp_min(1.e-300)
    return torch.minimum(cap,feasible).clamp(0.,1.)


@torch.inference_mode(False)
@torch.enable_grad()
def revise(net: StateRotation, memory: Memory, image: Tensor, goal: Tensor, last: Tensor,
           nominal: Tensor, late: Tensor, delta: Tensor, motion: od.Motion, scale: float,
           spec: Method) -> Revision:
    """One damped solve at L, with the JEPA increment held fixed and the query differentiated."""
    n = len(nominal)
    if (net.variant!=spec.model or nominal.shape!=(n,25,2) or nominal.shape!=late.shape
            or nominal.dtype!=torch.float32 or nominal.dtype!=late.dtype or not math.isfinite(scale)
            or scale<=0. or memory.error.shape!=(n,4) or memory.valid.shape!=(n,)
            or memory.valid.dtype!=torch.bool or image.shape!=goal.shape or goal.dtype!=torch.float64
            or any(x.device!=image.device or not x.isfinite().all() for x in
                   (*memory,image,goal,nominal,late,last,delta))):
        raise ValueError("Wrong controller inputs")
    u = late.detach().double().clone()
    clean = Memory(*(v.detach().clone() for v in memory))
    x = torch.zeros(n,8,dtype=torch.float64,device=u.device,requires_grad=True)
    query = estimate(net,image.detach().clone(),last.detach().clone(),u+scale*cp.project(x),
                     delta.detach().clone(),motion,spec.right,spec.key)
    if spec.detach_query:
        query = query._replace(feature=query.feature.detach())
    corrected,coeff = clean.predict(query)
    jac = torch.stack([torch.autograd.grad(corrected[:,-1,k].sum(),x,retain_graph=k<3)[0]
                       for k in range(4)],1)
    with torch.no_grad():
        wanted = od.target(image,goal[:,None])[0][:,0]
        usable = (clean.valid & od.observed(image) & od.observed(goal) &
                  jac.isfinite().all((1,2)) & corrected.isfinite().all((1,2)))
        j = torch.where(usable[:,None,None],jac,0.)
        error = torch.where(usable[:,None],wanted-corrected[:,-1],0.)
        jt = j.transpose(1,2)
        eye = torch.eye(4,device=u.device,dtype=u.dtype)
        alpha = torch.linalg.solve(j@jt+DAMPING*eye,error.unsqueeze(2))
        step = (jt@alpha).squeeze(2)
        proposed = cp.project(step)
        factor = symmetric_limit((u-nominal.double())/scale,proposed)
        factor = torch.where(usable & (proposed.abs().amax((1,2))>0.),factor,0.)
        actual = scale*proposed*factor[:,None,None]*(-1 if spec.reverse else 1)
        commands = (u+actual).float()
        if (not torch.equal(commands[:,20:],late[:,20:]) or not torch.equal(commands[~usable],late[~usable])
                or (coeff.abs()>.5+1.e-12).any() or not commands.isfinite().all()
                or ((commands.double()-nominal.double()).norm(dim=2)>scale*(1.+4.e-6)).any()):
            raise ArithmeticError("Invalid projection or transfer")
        return Revision(commands,corrected.detach(),wanted,coeff.detach(),j,step,factor,actual,usable)

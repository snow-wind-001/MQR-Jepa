"""Project a learned object forecast's action gradient onto fixed-endpoint paths.

A nominal Direct solve provides the frozen JEPA increments. This derivative is
with respect to the actuator trajectory only, with those increments held fixed.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from . import object_dynamics as od


class Linearization(NamedTuple):
    pose: torch.Tensor
    derivative: torch.Tensor
    desired: torch.Tensor
    valid: torch.Tensor


class Adjustment(NamedTuple):
    command: torch.Tensor
    proposal: torch.Tensor
    factor: torch.Tensor
    singular: torch.Tensor
    enabled: torch.Tensor


def project(x: torch.Tensor) -> torch.Tensor:
    """Map [B,8] to piecewise constants on steps 1–20 and zeros on steps 21–25."""
    if x.ndim!=2 or x.shape[1]!=8 or not x.is_floating_point():
        raise ValueError("Expected four time blocks of two-dimensional changes")
    pieces = x.reshape(-1,4,2)
    first = (pieces-pieces.mean(1,keepdim=True)).repeat_interleave(5,dim=1)
    return torch.cat((first,torch.zeros_like(first[:,:5])),dim=1)


@torch.inference_mode(False)
@torch.enable_grad()
def linearize(net: od.ObjectDynamics,initial: torch.Tensor,goal: torch.Tensor,previous: torch.Tensor,
              nominal: torch.Tensor,start: torch.Tensor,dz: torch.Tensor,actuator: od.Motion,
              scale: float,method: str="keep") -> Linearization:
    """Differentiate the four final image coordinates per row at the unmodified plan.

    A stopped observation path and explicitly cloned tensors are required even
    under the upstream inference-mode wrapper. No parameters receive gradients.
    """
    n = len(initial)
    if (net.training or initial.shape!=goal.shape or initial.shape!=(n,2,9)
            or nominal.shape!=(n,25,2) or previous.shape!=(n,2) or start.shape!=(n,192)
            or dz.shape!=(n,5,192) or not math.isfinite(scale) or scale<=0. or n==0):
        raise ValueError("Expect an evaluation network and one complete nominal solve per row")
    parameters = dict(net.named_parameters())
    buffers = dict(net.named_buffers())
    template = net.image.weight
    tensors = [a.detach().to(template).clone() for a in (initial,goal,previous,nominal,start,dz)]
    current,target,last,u,z0,difference = tensors
    visible = od.observed(current)&od.observed(target)
    finite = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in tensors]).all(0)
    valid = visible & finite
    desired = od.target(current,target[:,None])[0][:,0]
    # Handle invalid rows independently, with no gradient or state shared across rows.
    current,last,u,z0,difference = [torch.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)
                                    for a in (current,last,u,z0,difference)]
    x = torch.zeros(n,8,dtype=template.dtype,device=template.device,requires_grad=True)
    position = od.trajectory(current,last,u+project(x)*scale,actuator)
    data = od.geometry(position)
    params = {k:(v.detach().clone() if torch.is_inference(v) else v.detach())
              for k,v in {**parameters,**buffers}.items()}
    out = torch.func.functional_call(net,params,(data,difference,method,z0),strict=True).pose[:,-1]
    # A pure visual reader has no input for a change in actuator path.
    score = out + x[:,:4]*0.
    jac = torch.stack([torch.autograd.grad(score[:,k].sum(),x,retain_graph=k<3)[0]
                       for k in range(4)],1)
    valid = valid & torch.isfinite(jac).all((1,2)) & torch.isfinite(out).all(1)
    return Linearization(torch.where(valid[:,None],out.detach(),0.),
                         torch.where(valid[:,None,None],jac,0.),
                         torch.where(valid[:,None],desired,0.),valid)


@torch.no_grad()
def adjust(info: Linearization,nominal: torch.Tensor,calibrated: torch.Tensor,scale: float) -> Adjustment:
    """Apply a damped minimum-norm step, sharing the same remaining envelope with the reverse."""
    n = len(nominal)
    if (not math.isfinite(scale) or scale<=0. or nominal.shape!=calibrated.shape or nominal.shape!=(n,25,2)
            or info.pose.shape!=info.desired.shape or info.pose.shape!=(n,4) or info.derivative.shape!=(n,4,8)
            or info.valid.shape!=(n,) or info.valid.dtype!=torch.bool
            or not torch.isfinite(nominal).all() or not torch.isfinite(calibrated).all()):
        raise ValueError("Invalid action correction or observation batch")
    J = info.derivative.double()
    e = info.desired.double()-info.pose.double()
    finite = info.valid & J.isfinite().all((1,2)) & e.isfinite().all(1)
    J = torch.where(finite[:,None,None],J,0.)
    e = torch.where(finite[:,None],e,0.)
    gram = J@J.transpose(1,2)
    s = torch.linalg.eigvalsh(gram).clamp_min(0.).sqrt().flip(1)
    active = finite & (s[:,0]>1.e-8)
    eye = torch.eye(4,dtype=J.dtype,device=J.device)
    alpha = torch.linalg.solve(gram+.25*eye,e.unsqueeze(-1))
    x = (J.transpose(1,2)@alpha).squeeze(-1)
    raw = scale*project(x)
    # One common scalar for the entire path. Per-command clipping would spoil
    # the endpoint constraint. Leave room for the same four blocks in reverse.
    room = (scale-(calibrated.double()-nominal.double()).norm(dim=2)[:,:20]).clamp(0.,.15*scale)
    steps = raw[:,:20].norm(dim=-1).reshape(n,4,5)
    required = torch.maximum(steps,steps.flip(1)).reshape(n,20)
    limits = torch.where(required>0.,room/required.clamp_min(1.e-30),1.)
    factor = torch.where(active,limits.min(1).values.clamp(0.,1.),0.)
    shift = raw*factor[:,None,None]
    return Adjustment(shift,raw,factor,s,active)


def combine(base: torch.Tensor,step: torch.Tensor,method: str="keep") -> torch.Tensor:
    """Keep all final commands bitwise identical to the chosen base A or Direct."""
    if (method not in ("keep","opposite","reverse") or base.shape!=step.shape or base.shape[1:]!=(25,2)
            or not torch.isfinite(step).all() or torch.count_nonzero(step[:,20:])):
        raise ValueError("Bad endpoint-preserving residual")
    delta = step[:,:20].double()
    if method=="opposite":
        delta = -delta
    if method=="reverse":
        delta = delta.reshape(-1,4,5,2).flip(1).flatten(1,2)
    return torch.cat(((base[:,:20].double()+delta).to(base),base[:,20:]),dim=1)

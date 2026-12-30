"""Endpoint-preserving contact corrections with a JEPA first-order constraint.

All inputs belong to a single nominal PushT proposal. The direction is measured
in the scale of the visual response model. Total trust limits use the original
actor's per-axis standardized coordinates.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from .contact_path import Linearization, project

RADIUS = .20
CONTACT = .15


class Joint(NamedTuple):
    actions: torch.Tensor         # [B,5,10], standardized
    contact: torch.Tensor         # [B,25,2], standardized increment before rounding
    free: torch.Tensor            # [B,8], unconstrained least squares
    direction: torch.Tensor       # [B,8], after half-space projection
    conflict: torch.Tensor        # [B]
    motor_limit: torch.Tensor     # [B]
    fraction: torch.Tensor        # [B]
    derivative: torch.Tensor      # [B], nominal JEPA increment from contact only
    pose_gain: torch.Tensor       # [B], reduction of the damped quadratic
    enabled: torch.Tensor         # [B]


def reach(base: torch.Tensor, movement: torch.Tensor) -> torch.Tensor:
    """Largest fraction in [0,1] on a ray satisfying every command norm limit."""
    if (base.ndim!=3 or base.shape!=movement.shape or base.shape[1:]!=(25,2)
            or base.dtype!=torch.float64 or movement.dtype!=torch.float64
            or base.device!=movement.device or not len(base)):
        raise ValueError("Expected two double-precision [B,25,2] trajectories")
    dot = (base*movement).sum(-1)
    size = movement.square().sum(-1)
    room = (RADIUS**2-base.square().sum(-1)).clamp_min(0.)
    root = (dot.square()+room*size).sqrt()
    # The rationalized root avoids cancellation at a nearly active constraint.
    outward = room/(root+dot).clamp_min(1.e-300)
    inward = (root-dot)/size.clamp_min(1.e-300)
    direct = torch.where(dot>0.,outward,inward)
    return torch.where(size>0.,direct,1.).amin(1).clamp(0.,1.)


@torch.no_grad()
def solve(command: torch.Tensor, gradient: torch.Tensor, base_step: torch.Tensor,
          sigma: torch.Tensor, local: Linearization, *, protect: bool = True,
          common_radius: bool = False, reverse: bool = False) -> Joint:
    """Apply one metric projection and one scalar trust contraction per independent row.

    command, gradient and base_step have shape [B,5,10]. sigma has shape [2].
    local.derivative is the derivative of the four final pose coordinates with
    respect to eight centered block perturbations, evaluated at command.
    """
    n = len(command)
    arrays = (command,gradient,base_step)
    if (not n or any(x.shape!=(n,5,10) or x.dtype!=command.dtype for x in arrays)
            or command.dtype not in (torch.float32,torch.float64)
            or sigma.shape!=(2,) or not sigma.is_floating_point() or torch.any(sigma<=0.)
            or local.valid.shape!=(n,) or local.valid.dtype!=torch.bool
            or local.pose.shape!=local.desired.shape or local.pose.shape!=(n,4)
            or local.derivative.shape!=(n,4,8) or reverse and not common_radius
            or any(a.device!=command.device for a in (*arrays,sigma,*local))
            or not all(torch.isfinite(x).all() for x in (*arrays,sigma))
            or any(not x.is_floating_point() for x in (local.pose,local.desired,local.derivative))):
        raise ValueError("Inconsistent joint control inputs")
    base = base_step.double().reshape(n,25,2)
    if torch.any(base.norm(dim=2)>RADIUS+1.e-7):
        raise ValueError("Untrusted original update")
    std = sigma.double()
    unit = std.square().mean().sqrt()/std
    g = gradient.double().reshape(n,5,5,2)
    q = g[:,:4].sum(2)*unit
    q = (q-q.mean(1,keepdim=True)).reshape(n,8,1)
    J = local.derivative.double()
    error = local.desired.double()-local.pose.double()
    valid = local.valid & J.isfinite().all((1,2)) & error.isfinite().all(1)
    J = torch.where(valid[:,None,None],J,0.)
    error = torch.where(valid[:,None],error,0.)
    Jt = J.transpose(1,2)
    h = Jt@J+.25*torch.eye(8,dtype=J.dtype,device=J.device)
    rhs = Jt@error.unsqueeze(2)
    free, dual = torch.linalg.solve(h,torch.cat((rhs,q),2)).unbind(-1)
    c = q.squeeze(-1)
    dot = (c*free).sum(1)
    denom = (c*dual).sum(1)
    conflict = dot>0.
    if protect:
        coefficient = torch.where(conflict,dot/denom.clamp_min(1.e-300),0.)
        direction = free-coefficient[:,None]*dual
    else:
        direction = free
    enabled = valid & (J.square().sum((1,2))>0.)
    direction = torch.where(enabled[:,None],direction,0.)
    path = project(direction)
    step = path*unit
    limit = reach(base,step)
    if common_radius:
        limit = torch.minimum(limit,reach(base,-step))
    cap = CONTACT/path.norm(dim=2).amax(1).clamp_min(1.e-300)
    fraction = torch.where(enabled,torch.minimum(limit,cap),0.)
    if reverse:
        direction,step = -direction,-step
    contact = fraction[:,None,None]*step
    x = fraction[:,None]*direction
    residual = error-(J@x.unsqueeze(2)).squeeze(2)
    gain = error.square().sum(1)-residual.square().sum(1)-.25*x.square().sum(1)
    slope = (g.reshape_as(contact)*contact).sum((1,2))
    revised = base+contact
    delivered = command+revised.reshape_as(command).to(command)
    # At the exact boundary retain the original endpoint increment, including its last block.
    if (not torch.isfinite(delivered).all() or not torch.isfinite(gain).all()
            or not torch.isfinite(slope).all() or torch.any(revised.norm(dim=2)>RADIUS+1.e-7)
            or (not reverse and (torch.any(gain < -1.e-9) or protect and torch.any(slope>1.e-9)))):
        raise FloatingPointError("Invalid constrained step")
    return Joint(delivered,contact,free,direction,conflict,limit,fraction,slope,gain,enabled)

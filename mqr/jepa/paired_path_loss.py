"""Supervise one nominal JEPA trajectory with two observed contact perturbations."""
from __future__ import annotations

from typing import NamedTuple
import torch
from torch.nn import functional as F

from . import object_dynamics as od
from . import state_rotation as sr


class Samples(NamedTuple):
    """Paths [B,K,5,22], shared increments [B,5,192], poses [B,K,5,4], valid [B,K,5]."""
    path: torch.Tensor
    world: torch.Tensor
    pose: torch.Tensor
    valid: torch.Tensor

    def select(self, rows: torch.Tensor) -> Samples:
        return Samples(*(v.index_select(0, rows) for v in self))


def observed_pairs(initial: torch.Tensor, last: torch.Tensor, actions: torch.Tensor,
                   start: torch.Tensor, nominal: torch.Tensor, observed: torch.Tensor,
                   present: torch.Tensor, response: od.Motion) -> Samples:
    """Build [nominal,+,−] data. No imputation for t10 or lost camera frames."""
    n = len(initial)
    if (not n or initial.shape != (n,2,9) or last.shape != (n,2) or actions.shape != (n,3,25,2)
            or start.shape != (n,192) or nominal.shape != (n,5,192)
            or observed.shape != (n,3,4,2,9) or present.shape != (n,3,4) or present.dtype != torch.bool
            or not (present[:,:,:-1] | ~present[:,:,1:]).all()):
        raise ValueError("Expected aligned initial readings, nominal increments and paired frames")
    x = initial.double().repeat_interleave(3,0)
    prior = last.double().repeat_interleave(3,0)
    u = actions.double().reshape(-1,25,2)
    path = od.geometry(od.trajectory(x,prior,u,response)).reshape(n,3,5,22)
    sensor = torch.where(present[...,None,None],observed,0.)
    y,ok = od.target(x,sensor.double().reshape(-1,4,2,9))
    ids = torch.tensor([0,2,3,4],device=x.device)
    ok = ok.reshape(n,3,4)&present
    label = y.new_zeros(n,3,5,4)
    valid = ok.new_zeros(n,3,5)
    valid[:,:,ids] = ok
    label[:,:,ids] = torch.where(ok[...,None],y.reshape(n,3,4,4),0.)
    safe = od.observed(initial)
    return Samples(torch.where(safe[:,None,None,None],path,0.),od.increments(start,nominal),label,valid)


def path_inputs(tape: Samples, epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [5*B,5,...] for three real paths and two matched derivative queries."""
    if (not 0.<epsilon<=1. or tape.path.shape!=(len(tape.world),3,5,22)
            or tape.world.shape[1:]!=(5,192)):
        raise ValueError("Need three paths and exactly one nominal JEPA forecast")
    center,a,b = tape.path.unbind(1)
    step = .5*epsilon*(a-b)
    return torch.cat((center,a,b,center+step,center-step)),tape.world.repeat(5,1,1)


def smooth(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    """Ignore unavailable measurements without allowing padding to enter the loss."""
    difference = torch.where(mask[...,None],x-y,0.)
    return F.smooth_l1_loss(difference,torch.zeros_like(difference),beta=beta,reduction="none").mean(-1)


def deviation(forecasts: torch.Tensor, pairs: Samples, epsilon: float) -> torch.Tensor:
    """Hold the JEPA forecast fixed. Normalize separately at each observed horizon."""
    if forecasts.shape!=(2,len(pairs.path),5,4) or not 0.<epsilon<=1.:
        raise ValueError("Need +/- query paths with a strictly positive step")
    left,right = forecasts.unbind(0)
    y = .5*(pairs.pose[:,1]-pairs.pose[:,2])
    valid = pairs.valid[:,1]&pairs.valid[:,2]
    error = smooth((left-right)/(2.*epsilon),y,valid,.05)
    return (error.sum(0)/valid.sum(0).clamp_min(1)).sum()*.25


def loss_terms(predicted: torch.Tensor, raw: Samples, pairs: Samples,
               epsilon: float) -> torch.Tensor:
    """Three scalars for ordinary pose, real intervention poses and local path response."""
    n = len(raw.path)
    if (predicted.shape!=(n+5*len(pairs.path),5,4) or raw.path.shape[1]!=1
            or pairs.path.shape[1]!=3 or pairs.pose.shape[1:]!=(3,5,4)):
        raise ValueError("Unexpected prediction layout")
    y = predicted[n:].reshape(5,len(pairs.path),5,4)
    one = raw.valid[:,0]
    ordinary = smooth(predicted[:n],raw.pose[:,0],one,.25).sum()/one.sum().clamp_min(1)
    d = smooth(y[:3].transpose(0,1),pairs.pose,pairs.valid,.25).sum()/pairs.valid.sum().clamp_min(1)
    return torch.stack((ordinary,d,deviation(y[3:],pairs,epsilon)))


def training_pose(net: sr.StateRotation, trajectory: torch.Tensor, dz: torch.Tensor,
                  unit: torch.Tensor, reflect: torch.Tensor) -> torch.Tensor:
    """StateRotation forward with the two constant vectors preallocated for CUDA graphs."""
    if net.scope=="global":
        return net(trajectory,dz).pose
    if net.scope=="path":
        dz = torch.zeros_like(dz)
    projected = torch.tanh(net.image(dz/net.rms))
    origin = net.initial.expand(len(dz),-1)
    pose = trajectory.new_zeros((len(dz),4))
    h,poses = origin,[]
    def normalized(a):
        r = a.norm(dim=-1,keepdim=True)
        return torch.where(r>1.e-8,a/r.clamp_min(1.e-8),unit)
    for geometry,latent in zip(trajectory.unbind(1),projected.unbind(1),strict=True):
        axis = pose[:,2:]+unit
        blocks = geometry.reshape(-1,11,2)
        local = torch.cat((blocks[:,:6]-.5*pose[:,None,:2],blocks[:,6:]),dim=1)
        x = torch.cat((od.local(local,axis).flatten(1),latent),-1)
        q = torch.tanh(net.angle(F.silu(net.input(x))))
        h = net.write(origin if net.kind=="last" else h,q)
        delta = net.output(F.silu(net.read(torch.cat((q,h-origin),-1))))
        shift = pose[:,:2]+od.local(delta[:,:2],axis*reflect)
        heading = normalized(od.local(normalized(delta[:,2:]+unit),axis*reflect))
        pose = torch.cat((shift,heading-unit),-1)
        poses.append(pose)
    return torch.stack(poses,1)


def objective(net: sr.StateRotation, ordinary: Samples, paired: Samples, epsilon: float,
              scale: float, unit: torch.Tensor, reflect: torch.Tensor) -> tuple:
    """Evaluate all branches in one independent-row forward."""
    p,z = path_inputs(paired,epsilon)
    poses = training_pose(net,torch.cat((ordinary.path[:,0],p)),
                          torch.cat((ordinary.world,z)),unit,reflect)
    terms = loss_terms(poses,ordinary,paired,epsilon)
    return terms[0]+.5*terms[1]+scale*terms[2],terms.detach()

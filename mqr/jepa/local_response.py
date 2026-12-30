"""Separate imagined motion, measured history, and forward-response estimates within a solve."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned
from .local_inverse import Episode, projected, solve
from .signed_control import distribute
from .temporal_planes import Planes, completed, command_span, required


@dataclass(frozen=True)
class Config:
    part: str = "both"
    feedback: bool = False
    basis: str = "adaptive"
    forward: bool = False
    endpoint_error: bool = False
    tail: int = 15

    def __post_init__(self):
        if (self.part not in ("first","second","both") or self.basis not in
            ("adaptive","single","two","full","swap","sum","endpoint","action_two","action_matched")
            or self.tail not in (5,10,15,25) or self.endpoint_error and not self.forward):
            raise ValueError("Unknown local response experiment")


CONFIG = {**{part+suffix:Config(part,bool(suffix)) for part in ("first","second","both")
             for suffix in ("","_feedback")},
          **{key:Config(basis=key) for key in ("swap","sum","endpoint","single","two","action_two",
                                               "action_matched","full")},
          **{"tail"+str(h):Config(tail=h) for h in (5,10,25)},
          "response":Config(forward=True), "response_error":Config(forward=True,endpoint_error=True),
          "response_feedback":Config(forward=True,feedback=True), "response_second":Config("second",forward=True),
          **{"response_"+b:Config(basis=b,forward=True) for b in ("full","swap","endpoint","action_two")}}


def response(x: torch.Tensor, u: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """A [B,R,2] to [B,R,D] local tangent followed by the damped inverse on [B,D]."""
    if x.ndim!=3 or x.shape[1]==0 or u.shape!=(*x.shape[:2],2) or goal.shape!=x[:,0].shape:
        raise ValueError("Expected paired visual and physical intervals")
    aligned(x,u,goal)
    eye = torch.eye(2,dtype=x.dtype,device=x.device)
    def regress(lhs, rhs):
        g = lhs@lhs.transpose(1,2)
        ridge = .005*g.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1.e-12)
        return torch.linalg.solve(g+ridge[:,None,None]*eye,lhs@rhs)
    tangent = regress(u.transpose(1,2),x)
    return regress(tangent,goal[:,:,None])[:,:,0]


def subspace(x: torch.Tensor, a: torch.Tensor, scale: float, mode: str) -> Planes:
    """Use only chosen episode segments, with no ranks or coefficients shared across slots."""
    n = len(x)
    ones = torch.ones(n,dtype=torch.long,device=x.device)
    if mode == "full":
        return Planes(torch.eye(5,device=x.device,dtype=x.dtype).expand(n,-1,-1),ones*5)
    if mode == "action_two":
        return Planes(command_span(x,a)[:,:2],ones*2)
    joint = torch.cat((x/math.sqrt(x.shape[2]), a/(5.*math.sqrt(2.)*scale)),dim=2)
    q = completed(joint,a,"ring")
    if mode=="single":
        return Planes(q[:,:1],ones)
    if mode=="two":
        return Planes(q[:,:2],2*ones)
    rank = required(q,a)
    if mode=="action_matched":
        q = command_span(x,a)
    elif mode in ("swap","sum","endpoint"):
        q = completed(joint,a,mode)
    elif mode!="adaptive":
        raise ValueError("Unknown time projection")
    return Planes(q,rank)


def revision(trial: Episode, cfg: Config) -> tuple[torch.Tensor,torch.Tensor]:
    """Return per-episode [B,2] adjustments and the retained row counts."""
    return _revision(trial, cfg, {})


def _revision(trial: Episode, cfg: Config, cache: dict) -> tuple[torch.Tensor,torch.Tensor]:
    k = (cfg.part,cfg.basis)
    if k not in cache:
        x,a = trial.data()
        b = len(x)
        if cfg.part == "both":
            reg = .01*x.square().sum(3).mean((1,2)).clamp_min(1.e-12)
        else:
            # Match the original two-slot tensor layout while discarding all
            # imagination evidence from the segment excluded by this control.
            chosen = int(cfg.part == "second")
            reg = .01*x[:,chosen].square().sum(2).mean(1).clamp_min(1.e-12)
            x[:,1-chosen] = 0.
            a[:,1-chosen] = 0.
        raw,u = x.flatten(0,1),a.flatten(0,1)
        basis = subspace(raw,u,trial.scale,cfg.basis)
        xp,ap = projected(raw,u,basis)
        xp,ap = [z.reshape(b,2,-1,z.shape[-1]) for z in (xp,ap)]
        if cfg.part == "both":
            cache[k] = (xp.flatten(1,2),ap.flatten(1,2),reg,basis.rank.reshape(b,2).sum(1))
        else:
            cache[k] = (xp[:,chosen],ap[:,chosen],reg,basis.rank.reshape(b,2)[:,chosen])
    xp,ap,reg,rank = cache[k]
    if cfg.feedback:
        xp = torch.cat((xp,trial.start.double().diff(dim=1)),1)
        ap = torch.cat((ap,trial.commands[:,0].double().sum(1,keepdim=True)),1)
    target = trial.goal.double()-(trial.predicted[:,1,-1] if cfg.endpoint_error else trial.start[:,1]).double()
    estimate = response(xp,ap,target) if cfg.forward else solve(xp,ap,target,reg)
    adjustment = estimate if cfg.endpoint_error else estimate-trial.commands[:,1].double().sum(1)
    return adjustment,rank


@torch.no_grad()
def all_plans(trial: Episode) -> dict[str,torch.Tensor]:
    """Limit the additive revision on each selected suffix, without clipping the actor."""
    base = trial.commands[:,1]
    revised = [base]
    ranks = [torch.zeros(len(base),device=base.device,dtype=torch.long)]
    desired = [torch.zeros_like(base[:,0],dtype=torch.float64)]
    cache = {}
    for cfg in CONFIG.values():
        amount, rank = _revision(trial,cfg,cache)
        desired.append(amount)
        ranks.append(rank)
        revised.append(distribute(base,amount,trial.scale,cfg.tail))
    return dict(physical=torch.stack(revised),requested=torch.stack(desired),rank=torch.stack(ranks))

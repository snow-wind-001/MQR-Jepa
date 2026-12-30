"""Packed per-episode visual memory for two Direct solve calls and no cross-episode learning."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned
from .local_inverse import projected, solve
from .local_response import subspace
from .signed_control import distribute


@dataclass(frozen=True)
class Policy:
    mode: str
    basis: str = "adaptive"
    feedback: bool = False
    keep_first: bool = True
    tail: int = 15
    gain: float = 1.


CONTROLS = {f"local_{k}": Policy(f"local_{k}",k) for k in
            ("adaptive","swap","sum","endpoint","single","two","action_two","action_matched","full")}
CONTROLS.update(local_second=Policy("local_second",keep_first=False),
                local_feedback=Policy("local_feedback",feedback=True),
                local_unpaired=Policy("local_unpaired"), local_opposite=Policy("local_opposite",gain=-1.),
                local_dampen=Policy("local_dampen",keep_first=False))


@dataclass(frozen=True)
class Solve:
    """One existing solve, [B,D] current, [B,5,D] forecast and [B,25,2] physical commands."""
    start: torch.Tensor
    predictions: torch.Tensor
    commands: torch.Tensor

    def __post_init__(self) -> None:
        if (self.start.ndim!=2 or self.predictions.shape!=(len(self.start),5,self.start.shape[1])
                or self.commands.shape!=(len(self.start),25,2)):
            raise ValueError("Wrong solve record")
        aligned(self.start,self.predictions,self.commands)

    def rows(self, cfg: Policy, scale: float) -> tuple:
        if cfg != CONTROLS.get(cfg.mode) or not math.isfinite(scale) or scale<=0.:
            raise ValueError("Unregistered episode control")
        x = torch.cat((self.start[:,None],self.predictions),1).double().diff(dim=1)
        a = self.commands.double().reshape(len(x),5,5,2).sum(2)
        planes = subspace(x,a,scale,cfg.basis)
        xp,ap = projected(x, a.flip(1) if cfg.mode=="local_unpaired" else a,planes)
        return xp,ap,planes.rank,x.square().sum((1,2))


@dataclass(frozen=True)
class Packed:
    """Retain one block of r_i active rows per slot plus its own energy and optional measured start."""
    policy: Policy
    scale: float
    values: torch.Tensor
    count: torch.Tensor
    energy: torch.Tensor
    feedback: torch.Tensor | None

    @property
    def nbytes(self) -> int:
        return sum(v.numel()*v.element_size() for v in (self.values,self.count,self.energy,self.feedback)
                   if v is not None)

    def unpack(self, slots: list[int], width: int) -> tuple:
        if (not slots or slots!=sorted(set(slots)) or slots[0]<0 or slots[-1]>=len(self.count)
                or self.count.max()>width):
            raise ValueError("Inconsistent replanning slots")
        k = self.count[slots]
        offset = (self.count.cumsum(0)-self.count)[slots]
        column = torch.arange(width,device=k.device)
        # Invalid padding indexes the same episode's own first row and is then zeroed.
        keep = column[None]<k[:,None]
        idx = offset[:,None]+torch.where(keep,column[None],0)
        data = self.values[idx]*keep[:,:,None]
        feedback = self.feedback[slots] if self.feedback is not None else None
        return data[:,:,:-2],data[:,:,-2:],k,self.energy[slots],feedback


@torch.no_grad()
def remember(first: Solve, cfg: Policy, scale: float) -> Packed | None:
    """Record only projected rows and the statistics needed by the selected policy."""
    if cfg != CONTROLS.get(cfg.mode):
        raise ValueError("Wrong controller")
    if not cfg.keep_first:
        return None
    x,u,count,energy = first.rows(cfg,scale)
    active = torch.arange(x.shape[1],device=x.device)[None]<count[:,None]
    values = torch.cat((x,u),2)[active]
    measured = (torch.cat((first.start.double(),first.commands.double().sum(1)),1)
                if cfg.feedback else None)
    return Packed(cfg,scale,values,count.clone(),energy,measured)


@torch.no_grad()
def revise(second: Solve, goal: torch.Tensor, cfg: Policy, scale: float,
           memory: Packed | None, slots: list[int]) -> tuple[torch.Tensor,dict]:
    """Return a [B,25,2] plan using prior history, without querying the model again."""
    if (goal.shape!=second.start.shape or cfg!=CONTROLS.get(cfg.mode) or
            (memory is not None)!=cfg.keep_first or not math.isfinite(scale) or scale<=0.
            or (memory is not None and (memory.policy!=cfg or memory.scale!=scale))
            or len(slots)!=len(goal) or slots!=sorted(set(slots)) or slots[0]<0):
        raise ValueError("Wrong memory, controller or slot order")
    aligned(goal,second.start)
    total = second.commands.double().sum(1)
    previous = torch.zeros(len(goal),dtype=torch.long,device=goal.device)
    if cfg.mode=="local_dampen":
        delta,rank = -.5*total,previous
    else:
        x,a,rank,energy = second.rows(cfg,scale)
        length = 5
        if memory is not None:
            old,u,previous,prior_energy,feedback = memory.unpack(slots,x.shape[1])
            x,a = torch.cat((old,x),1),torch.cat((u,a),1)
            energy = energy+prior_energy
            length = 10
            if cfg.feedback:
                observed = second.start.double()-feedback[:,:-2]
                x = torch.cat((x,observed[:,None]),1)
                a = torch.cat((a,feedback[:,None,-2:]),1)
        ridge = .01*(energy/length).clamp_min(1.e-12)
        delta = cfg.gain*(solve(x,a,goal.double()-second.start.double(),ridge)-total)
    plan = distribute(second.commands,delta,scale,cfg.tail)
    return plan,dict(earlier=previous,current=rank,requested=delta)

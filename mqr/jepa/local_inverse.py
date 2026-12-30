"""Episode-local visual inverse dynamics fitted solely to two existing Direct solves."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned
from .signed_control import distribute
from .temporal_planes import Planes, directions

PROJECTIONS = ("adaptive", "single", "two", "full", "swap", "sum", "endpoint", "recurrent",
               "action_two", "action_matched")
MODES = ("frozen", *PROJECTIONS, "measured", "first", "second", "imagined", "unpaired",
         "opposite", "strong_ridge", "half", "residual", "stop", "double", "dampen")


@dataclass(frozen=True)
class Episode:
    """[B,2,D] starts, [B,D] goals, [B,2,5,D] predictions, [B,2,25,2] physical commands."""
    start: torch.Tensor
    goal: torch.Tensor
    predicted: torch.Tensor
    commands: torch.Tensor
    scale: float

    def __post_init__(self):
        if (self.start.ndim != 3 or self.start.shape[1] != 2 or self.goal.shape != self.start[:,0].shape
                or self.predicted.shape != (*self.start.shape[:2],5,self.start.shape[2])
                or self.commands.shape != (len(self.start),2,25,2)
                or not math.isfinite(self.scale) or self.scale <= 0.):
            raise ValueError("Expected two aligned five-block plans")
        aligned(self.start, self.goal, self.predicted, self.commands)

    def data(self) -> tuple[torch.Tensor,torch.Tensor]:
        x = torch.cat((self.start[:,:,None], self.predicted),2).double().diff(dim=2)
        u = self.commands.double().reshape(len(x),2,5,5,2).sum(3)
        return x,u


def solve(x: torch.Tensor, a: torch.Tensor, q: torch.Tensor, ridge: torch.Tensor) -> torch.Tensor:
    """Independent dual ridge solves for [B,R,D], [B,R,2] rows and [B,D] queries."""
    if (x.ndim != 3 or not x.shape[1] or a.shape != (*x.shape[:2],2) or q.shape != x[:,0].shape
            or ridge.shape != (len(x),) or (ridge<=0.).any()):
        raise ValueError("Invalid local inverse")
    aligned(x,a,q,ridge)
    g = x@x.transpose(1,2)
    gram = g+torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*ridge[:,None,None]
    weights = torch.linalg.solve(gram,a)
    return ((q[:,None]@x.transpose(1,2))@weights)[:,0]


def projected(x: torch.Tensor, u: torch.Tensor, planes: Planes) -> tuple[torch.Tensor,torch.Tensor]:
    """Keep zero padded rows to allow a different number of writes for every slot."""
    q = planes.q*planes.active()[:,:,None]
    return q@x,q@u


@torch.no_grad()
def plans(e: Episode, modes: tuple[str,...] = MODES) -> dict[str,torch.Tensor]:
    """Return proposals by mode, with no mutable state shared across episodes."""
    if not modes or len(set(modes)) != len(modes) or set(modes)-set(MODES):
        raise ValueError("Missing or unknown control")
    x, a = e.data()
    h = e.start.double().diff(dim=1)
    y = a[:,0].sum(1,keepdim=True)
    query = e.goal.double()-e.start[:,1].double()
    c = e.commands[:,1].double().sum(1)
    base = e.commands[:,1]
    b = len(x)
    ridge = .01*x.square().sum(3).mean((1,2)).clamp_min(1.e-12)
    options = directions(x.flatten(0,1), a.flatten(0,1), e.scale)
    rank = options["adaptive"].rank
    answers, amounts, ranks = [], [], []
    fitted = {}
    for name in modes:
        proj = name if name in PROJECTIONS else "adaptive"
        q = options[proj]
        if name in ("sum","swap","endpoint","recurrent"):
            q = Planes(q.q,rank)
        active = q.rank.reshape(b,2).clone()
        if name in ("frozen", "stop", "dampen", "double", "measured"):
            active.zero_()
        elif name in ("first","second"):
            active[:,int(name=="first")] = 0
        ranks.append(active)
        if name in ("frozen","stop","dampen","double"):
            correction = {"frozen": 0., "stop": -1., "dampen": -.5, "double": 1.}[name]*c
        elif name == "measured":
            correction = solve(h,y,query,.01*h.square().sum((1,2)).clamp_min(1.e-12))-c
        elif name in ("opposite","half") and "adaptive" in fitted:
            correction = fitted["adaptive"]*(-1. if name=="opposite" else .5)
        else:
            u = a.flip(2) if name=="unpaired" else a
            xp, ap = projected(x.flatten(0,1),u.flatten(0,1),q)
            xp, ap = [v.reshape(b,2,-1,v.shape[-1]) for v in (xp,ap)]
            if name in ("first","second"):
                xp, ap = xp[:,int(name=="second")], ap[:,int(name=="second")]
            else:
                xp, ap = xp.flatten(1,2), ap.flatten(1,2)
            if name not in ("second","imagined"):
                xp, ap = torch.cat((xp,h),1), torch.cat((ap,y),1)
            lam = ridge*10. if name=="strong_ridge" else ridge
            if name in ("first","second"):
                lam = .01*x[:,int(name=="second")].square().sum(2).mean(1).clamp_min(1.e-12)
            if name == "residual":
                correction = solve(xp,ap,e.goal.double()-e.predicted[:,1,-1].double(),lam)
            else:
                correction = solve(xp,ap,query,lam)-c
                if name=="opposite":
                    correction = -correction
                if name=="half":
                    correction *= .5
        fitted[name] = correction
        answers.append(base if name=="frozen" else distribute(base,correction,e.scale,15))
        amounts.append(correction)
    return dict(physical=torch.stack(answers),requested=torch.stack(amounts),
                rank=torch.stack(ranks),ridge=ridge)

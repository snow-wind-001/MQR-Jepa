"""A bounded linear extension of corrections along one causal JEPA trajectory.

Each row has its own operator (I + C U^T), where U has orthonormal active
columns and ||C||_2 < rho. A new column only acts in a direction orthogonal
to previous inputs. No assumptions are made about pairs of different rows.
"""
from __future__ import annotations

import math

import torch

from .arrival_memory import aligned


class TrajectoryGuard:
    """Retain up to five input directions and corrections per [B,D] visual stream."""

    def __init__(self, rho: float = .5, limit: int = 5):
        if not math.isfinite(rho) or not 0. < rho < 1. or type(limit) is not int or not 0 <= limit <= 5:
            raise ValueError("Invalid distance radius or storage limit")
        self.rho = float(rho)
        self.limit = limit
        self.steps = 0
        self.axes: list[torch.Tensor] = []
        self.columns: list[torch.Tensor] = []

    @property
    def nbytes(self) -> int:
        return sum(t.element_size()*t.numel() for t in (*self.axes,*self.columns))

    def _bound(self, direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Radial bound in the remaining ellipsoid, using a rank <=4 Woodbury solve."""
        r2 = self.rho**2
        cost = direction.square().sum(1,keepdim=True)
        if self.columns:
            c = torch.stack(self.columns,dim=2)
            ct = c.transpose(1,2)
            eye = torch.eye(c.shape[2],dtype=c.dtype,device=c.device)
            overlap = ct@direction[:,:,None]
            dual = torch.linalg.solve(r2*eye-ct@c,overlap)
            cost = cost+(overlap*dual).sum(1)
        ratio = (cost/r2).clamp_min(1.e-30).sqrt()
        return direction*(.98/ratio).clamp_max(1.), ratio[:,0] > .98

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Read without writing, including after all five updates."""
        if (x.ndim!=2 or not x.numel() or not x.is_floating_point() or
                self.axes and (x.shape!=self.axes[0].shape or x.device!=self.axes[0].device)):
            raise ValueError("Expected aligned [B,D] visual displacements")
        value = x.double()
        out = value
        for u,c in zip(self.axes,self.columns,strict=True):
            out = out+(value*u).sum(1,keepdim=True)*c
        return out

    def step(self, x: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Condition on the current [B,D] forecast and proposal. No future target is used."""
        if self.steps>=5 or target.shape!=x.shape:
            raise ValueError("One proposal for each of at most five predictions")
        aligned(x,target)
        value = x.double()
        out = self.apply(x)
        diagnostics = {}
        if self.steps<self.limit:
            residual = value
            for _ in range(2):
                for u in self.axes:
                    residual = residual-(u*residual).sum(1,keepdim=True)*u
            length = residual.norm(dim=1,keepdim=True)
            live = length>1.e-10*value.norm(dim=1,keepdim=True).clamp_min(1.)
            # A discarded small but nonzero component could move under a later
            # write. Retire the slot for the rest of this plan at the first
            # unreliable direction. A zero axis is also the retirement flag.
            if self.axes:
                live = live & (self.axes[-1].square().sum(1,keepdim=True)>.5)
            denom = torch.where(live,length,1.)
            direction = torch.where(live,residual/denom,0.)
            requested = torch.where(live,(target.double()-out)/denom,0.)
            column, clipped = self._bound(requested)
            out = out+column*(direction*value).sum(1,keepdim=True)
            self.axes.append(direction)
            self.columns.append(column)
            diagnostics = dict(degenerate=~live[:,0],clipped=clipped)
        self.steps += 1
        return out, diagnostics


REFERENCES = ("frozen","joint_ring","channel_ring","channel_raw")
VARIANTS = {
    "guard": ("channel_ring",.50,5), "narrow": ("channel_ring",.25,5),
    "wide": ("channel_ring",.75,5), "single": ("channel_ring",.50,1),
    "two": ("channel_ring",.50,2), "weak": ("half",.50,5), "raw": ("channel_raw",.50,5),
    "minimum": ("minimum",.50,5), "joint": ("joint_ring",.50,5),
    **{m:(m,.50,5) for m in ("no_feedback","fifo","swap","sum")},
}
NAMES = (*REFERENCES,"pointwise","midpoint",*VARIANTS)


def sequence(start: torch.Tensor, prediction: torch.Tensor, sources: tuple[str,...]) -> tuple:
    """Apply each protection policy to identical pre-control [B,T,M,D] proposals."""
    if (start.ndim!=2 or prediction.ndim!=4 or prediction.shape[0]!=len(start)
            or not 1<=prediction.shape[1]<=5 or prediction.shape[2:]!=(len(sources),start.shape[1])
            or len(sources)!=len(set(sources)) or not set(REFERENCES).issubset(sources)
            or not {k for k,_,_ in VARIANTS.values()}.issubset(sources)):
        raise ValueError("Missing or invalid causal proposals")
    aligned(start,prediction)
    systems = {k:TrajectoryGuard(r,n) for k,(_,r,n) in VARIANTS.items()}
    commands = []
    origin = start.double()
    diagnostics = []
    for block in prediction.unbind(1):
        targets = dict(zip(sources,block.unbind(1),strict=True))
        raw = targets["frozen"].double()-origin
        change = targets["channel_ring"].double()-targets["frozen"].double()
        cap = .5*raw.norm(dim=1,keepdim=True)/change.norm(dim=1,keepdim=True).clamp_min(1.e-30)
        rows = {k:targets[k] for k in REFERENCES}
        rows["pointwise"] = (origin+raw+change*cap.clamp_max(1.)).to(start)
        rows["midpoint"] = (origin+raw+.5*change).to(start)
        step_info = []
        for k,(source,_,_) in VARIANTS.items():
            value,info = systems[k].step(raw,targets[source].double()-origin)
            rows[k] = (origin+value).to(start)
            step_info.append(torch.stack((info["degenerate"],info["clipped"]),1) if info else
                             torch.zeros(len(start),2,dtype=torch.bool,device=start.device))
        diagnostics.append(torch.stack(step_info,1))
        commands.append(torch.stack([rows[k] for k in NAMES],1))
    sizes = {k:v.nbytes for k,v in systems.items()}
    return torch.stack(commands,1),torch.stack(diagnostics,1),sizes

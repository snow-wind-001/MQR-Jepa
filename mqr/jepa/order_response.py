"""Energy-preserving visual and action residuals from five causally observed events.

Two SO(4) states retain the non-commuting part of a sequence. Their difference
changes sign on reversal. The output transformation preserves the length of
the proposed visual displacement, or both net action and centered plan length.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import recording_memory as history
from . import shadow_ring as shadow

MODELS = ("calibration", "sum", "order", "area", "time", "no_error", "permuted", "swap")
LIMIT = .35


def read_order(v: torch.Tensor, mode: str) -> torch.Tensor:
    """Map [B,5,A,3] to [B,A,2]. Forward and reverse products use one causal pass."""
    history._finite(v)
    if v.ndim!=4 or v.shape[1::2]!=(5,3) or mode not in ("order","area","time"):
        raise ValueError("Require five 3-vector writes")
    if mode=="order":
        left = v.new_zeros((len(v),v.size(2),4))
        left[...,0] = 1.
        inverse = left.clone()
        # inverse is the conjugate of the product accumulated from the right.
        for event in v.unbind(1):
            left = history.rotation(left,event)
            inverse = history.rotation(inverse,-event)
        return .5*(left[...,1:3]+inverse[...,1:3])
    denominator = (1.+v.square().sum(3)).sqrt().prod(1)[...,None]
    if mode=="area":
        past = v.cumsum(1)-v
        return torch.linalg.cross(v,past).sum(1)[...,:2]/denominator
    # Linear time contrast with the same normalization. For a constant third
    # coordinate the explicit cross product reduces to a rotated linear contrast.
    weights = v.new_tensor([-4.,-2.,0.,2.,4.])
    slope = (v[...,:2]*weights[None,:,None,None]).sum(1)
    return .2*torch.stack((slope[...,1],-slope[...,0]),2)/denominator


def features(task: str, data: shadow.Inputs, mode: str,
             permutation: torch.Tensor | None = None) -> torch.Tensor:
    """Cumulative content and, optionally, a signed order direction [B,D,K]."""
    if mode not in MODELS or task not in shadow.CHANNELS:
        raise ValueError("Unsupported order hypothesis")
    # The omitted column equals the radius, which has zero tangent projection.
    common = data.direct[..., [0,2]] if task=="f25" else data.direct[...,1:]
    if mode=="calibration":
        return common
    def timed(code: torch.Tensor) -> torch.Tensor:
        if task=="f25":
            return code
        t = torch.arange(25,dtype=code.dtype,device=code.device)[None,:,None,None]
        # Uniform directions would disappear under the zero-total constraint.
        pair = torch.cat((code[:,None]*(t/12.-1.),code[:,None]*torch.exp(-t/5.)),-1)
        return pair.reshape(len(code),50,4)
    total = data.events.sum(1)
    total = total[...,:2]/(1.+total.square().sum(-1,keepdim=True)).sqrt()
    x = torch.cat((common,timed(total)),-1)
    if mode=="sum":
        return x
    v = data.events
    if mode=="no_error":
        # Only remove JEPA information from the *extra* channel. Keep the common sum fixed.
        v = v*v.new_tensor((1.,0.,1.) if task=="f25" else (1.,1.,0.))
    if mode=="swap":
        v = v[:,[0,2,1,3,4]]
    if mode=="permuted":
        if (permutation is None or permutation.shape!=v.shape[:2] or permutation.dtype!=torch.long
                or permutation.device!=v.device or not torch.equal(permutation.sort(1).values,
                    torch.arange(5,device=v.device)[None].expand_as(permutation))):
            raise ValueError("Not a row-wise permutation")
        v = v[torch.arange(len(v),device=v.device)[:,None], permutation]
    code = read_order(v, mode if mode in ("time","area") else "order")
    return torch.cat((x,2.*timed(code)),dim=-1)


def center(x: torch.Tensor) -> torch.Tensor:
    """Project [B,50,...] onto the two-axis zero-total action subspace."""
    seq = x.reshape(len(x),25,2,*x.shape[2:])
    return (seq-seq.mean(1,keepdim=True)).reshape_as(x)


@dataclass(frozen=True)
class Orbit:
    task: str
    base: torch.Tensor
    scale: torch.Tensor
    direction: torch.Tensor
    square: torch.Tensor

    @classmethod
    def create(cls, task: str, base: torch.Tensor, scale: torch.Tensor,
               current: torch.Tensor | None = None) -> Orbit:
        """Visual anchor is the current code. Policy anchor is each plan's mean action."""
        if (task not in shadow.CHANNELS or base.ndim!=2 or base.size(1)!=shadow.CHANNELS[task][0]
                or scale.ndim or scale<=0 or (task=="f25")!=(current is not None)
                or current is not None and current.shape!=base.shape):
            raise ValueError("Invalid residual origin")
        history._finite(base,scale)
        u = (center(base) if current is None else base-current)/scale
        history._finite(u)
        return cls(task,base,scale,u,u.square().sum(1,keepdim=True))

    def tangent(self, x: torch.Tensor) -> torch.Tensor:
        """Remove radial components column by column, leaving degenerate origins unchanged."""
        if x.ndim!=3 or x.shape[:2]!=self.base.shape:
            raise ValueError("Invalid sequence basis")
        history._finite(self.base,x)
        y = center(x) if self.task=="policy" else x
        u = self.direction[...,None]
        y = y-u*((u*y).sum(1)/self.square.clamp_min(1.e-20))[:,None]
        return torch.where(self.square[...,None]>1.e-20,y,0.)

    def rotate(self, tangent: torch.Tensor) -> torch.Tensor:
        """Apply a bounded plane rotation using a tangent vector [B,D] as a half-angle chart."""
        if tangent.shape!=self.base.shape:
            raise ValueError("Incompatible increment")
        history._finite(self.base,tangent)
        # Re-project here to make the public method safe for arbitrary upstream increments.
        v = self.tangent(tangent[...,None]).squeeze(2)
        bound = LIMIT*self.square.sqrt()
        v = v*(bound/v.norm(dim=1,keepdim=True).clamp_min(1.e-30)).clamp_max(1.)
        q = .25*v.square().sum(1,keepdim=True)/self.square.clamp_min(1.e-20)
        out = self.base+self.scale*(v-2.*q*self.direction)/(1.+q)
        history._finite(out)
        return out


class Learner:
    """Stepwise ridge readout of bounded directions. Only the pending batch is retained."""

    def __init__(self, width: int, scale: torch.Tensor):
        history._finite(scale)
        if width<1 or scale.ndim or scale<=0:
            raise ValueError("Invalid readout dimensions")
        self.map = shadow.Moments(width,scale)
        self.step = 0
        self.pending = None

    @torch.no_grad()
    def submit(self, step: int, orbit: Orbit, x: torch.Tensor, episodes: torch.Tensor,
               alternatives: dict[str,torch.Tensor] | None = None) -> dict:
        if (step!=self.step or self.pending is not None or x.ndim!=3
                or not 1<=len(x)<=shadow.MAX_PENDING or x.shape[2]!=len(self.map.cross)
                or episodes.dtype!=torch.long or episodes.device!=x.device or episodes.shape!=(len(x),)
                or torch.any(episodes[1:]<episodes[:-1])):
            raise ValueError("Expected one aligned, unscored group")
        design = orbit.tangent(x)
        coeff = self.map.solve()
        out = {"main":orbit.rotate(design@coeff)}
        for k,t in (alternatives or {}).items():
            if k=="main" or t.shape!=x.shape:
                raise ValueError("Invalid counterfactual")
            out[k] = orbit.rotate(orbit.tangent(t)@coeff)
        self.pending = (design.clone(),orbit.base.clone(),orbit.scale.clone(),episodes.clone())
        return out

    @torch.no_grad()
    def reveal(self, step: int, y: torch.Tensor) -> None:
        if self.pending is None or step!=self.step or y.shape!=self.pending[1].shape:
            raise ValueError("Missing corresponding prediction")
        a,b,s,ids = self.pending
        history._finite(b,y)
        _,rev,n = torch.unique_consecutive(ids,return_inverse=True,return_counts=True)
        w = 1./(n[rev].to(b.dtype)*y.size(1))
        self.map = self.map.updated(a,(y-b)/s,w)
        self.step += 1
        self.pending = None

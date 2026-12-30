"""Predict translation of a visible actuator in the original camera coordinates.

The slope and boundary term are fitted from images and physical-unit commands.
No simulator constants, pose probes or success labels enter the readout.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch


class Examples(NamedTuple):
    total: torch.Tensor
    previous: torch.Tensor
    final: torch.Tensor
    delta: torch.Tensor
    valid: torch.Tensor


def examples(physical: torch.Tensor, centers: torch.Tensor, visible: torch.Tensor) -> Examples:
    """Form [B,5,5,...] previous-action aligned intervals (start, duration)."""
    n = len(physical)
    if (physical.shape != (n,50,2) or centers.shape != (n,11,2) or visible.shape != (n,11)
            or not n or visible.dtype != torch.bool or centers.device != physical.device
            or visible.device != physical.device or not physical.is_floating_point()
            or physical.dtype != centers.dtype or not torch.isfinite(physical).all()
            or not torch.isfinite(centers[visible]).all()):
        raise ValueError("Need paired commands, visible centers and coverage")
    blocks = physical.reshape(n,10,5,2)
    total = blocks.sum(2)
    start = torch.arange(1,6,device=physical.device)
    end = start[:,None]+start[None,:]
    cumulative = torch.cat([torch.zeros_like(total[:,:1]),total.cumsum(1)],1)
    delta = centers[:,end]-centers[:,start,None]
    valid = visible[:,end] & visible[:,start,None]
    return Examples(cumulative[:,end]-cumulative[:,start,None],
                    blocks[:,start-1,None].expand(-1,-1,5,-1,-1),blocks[:,end-1],
                    torch.where(valid[...,None],delta,0.),valid)


def design(x: Examples, mode: str) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    """Last axis contains scalar regressors shared by the two image axes."""
    if mode=="total":
        basis = x.total[...,None]
    elif mode in ("boundary","boundary25"):
        basis = torch.stack((x.total,x.previous[..., -1,:]-x.final[..., -1,:]),-1)
        if mode=="boundary25":
            return basis[:,:,-1:],x.delta[:,:,-1:],x.valid[:,:,-1:]
    elif mode=="full":
        basis = torch.cat([x.total[...,None],x.previous.transpose(-2,-1),x.final.transpose(-2,-1)],-1)
        return basis[:,:,-1:],x.delta[:,:,-1:],x.valid[:,:,-1:]
    else:
        raise ValueError("Unknown motion model")
    return basis,x.delta,x.valid


@torch.no_grad()
def fit(x: Examples, mode: str) -> torch.Tensor:
    """Unpenalized least squares on all and only the visible coordinate pairs."""
    features,labels,valid = design(x,mode)
    matrix = features[valid].reshape(-1,features.size(-1)).double()
    target = labels[valid].reshape(-1).double()
    if len(matrix) <= matrix.size(1) or not torch.isfinite(matrix).all() or not torch.isfinite(target).all():
        raise ValueError("Insufficient finite image displacement measurements")
    gram = matrix.T @ matrix
    condition = float(torch.linalg.cond(gram))
    if not math.isfinite(condition) or condition >= 1.e10:
        raise ValueError("Unidentifiable actuator response")
    return torch.linalg.solve(gram,matrix.T@target)


@dataclass(frozen=True)
class Motion:
    """Shared coefficients of the additive actuator response in image pixels."""
    slope: float
    boundary: float

    def __post_init__(self):
        if (not math.isfinite(self.slope) or not math.isfinite(self.boundary)
                or self.slope<=0. or self.sensitivity <= 1.e-8):
            raise ValueError("Unusable motion coefficients")

    @property
    def sensitivity(self) -> float:
        return 325.*self.slope-25.*self.boundary

    def predict(self, previous: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """Return [B,2] displacement for all 25 steps of an issued plan."""
        if (plan.shape != (len(plan),25,2) or previous.shape != (len(plan),2)
                or not plan.is_floating_point() or plan.dtype!=previous.dtype
                or plan.device!=previous.device or not torch.isfinite(plan).all()
                or not torch.isfinite(previous).all()):
            raise ValueError("Expected 25 physical command pairs and one previous command")
        return plan.sum(1)*self.slope + (previous-plan[:,-1])*self.boundary

    def revise(self, previous: torch.Tensor, plan: torch.Tensor, offset: torch.Tensor,
               valid: torch.Tensor, limit: float, reverse: bool = False) -> tuple:
        """Ramp a displacement error onto the nominal plan, enforcing a per-step norm limit."""
        nominal = self.predict(previous,plan)
        if (offset.shape!=nominal.shape or offset.dtype!=plan.dtype or offset.device!=plan.device
                or valid.shape!=(len(plan),) or valid.dtype!=torch.bool or valid.device!=plan.device
                or not math.isfinite(limit) or limit<=0. or not torch.isfinite(offset[valid]).all()):
            raise ValueError("Invalid visible displacement or step limit")
        difference = torch.where(valid[:,None],offset-nominal,0.)
        gain = torch.arange(1,26,device=plan.device,dtype=plan.dtype)/self.sensitivity
        raw = difference[:,None]*gain[None,:,None]
        if reverse:
            raw = -raw
        lengths = torch.linalg.vector_norm(raw,dim=-1,keepdim=True)
        delta = raw*(limit/lengths.clamp_min(limit))
        return torch.where(valid[:,None,None],plan+delta,plan),difference,raw

"""Condition an object-centric displacement prediction on a causal JEPA rollout.

All positions are measured in the input image. The sensor supplies two masks'
moments, never a simulator pose. The actuator and the moving object are distinct.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .patch_motion import Motion
from .zero_fusion import apply_cyclic_givens

MODES = ("ring","last","commuting","sum","gru","path_ring","path_last","dream",
         "fifo","path_fifo","static")
METHODS = ("keep","reset","swap","current","no_dream")
STATE_DIM = 48
OBS_DIM = 192


def local(v: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Project row vectors [B,...,2] onto an object's initial right-handed frame."""
    if v.ndim<2 or v.shape[-1]!=2 or axis.shape!=(len(v),2):
        raise ValueError("Invalid two-axis image geometry")
    x,y = v.unbind(-1)
    c,s = axis.reshape(len(v),*(1,)*(v.ndim-2),2).unbind(-1)
    return torch.stack((x*c+y*s,y*c-x*s),-1)


def observed(image: torch.Tensor, require_pusher: bool = True) -> torch.Tensor:
    """Validity of each [..,2,9] image reading. Missing object direction is explicit."""
    if image.shape[-2:]!=(2,9) or not image.is_floating_point():
        raise ValueError("Expected two image masks and nine descriptors per mask")
    obj = image[...,1,:]
    valid = ((obj[...,7]>0)&(obj[...,8]>0)&torch.isfinite(obj[...,:2]).all(-1)
             &((obj[...,4:6].square().sum(-1)-1.).abs()<1.e-4))
    if require_pusher:
        valid = valid & (image[...,0,7]>0) & torch.isfinite(image[...,0,:2]).all(-1)
    return valid


def target(initial: torch.Tensor, measured: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    """Object-relative translation / 16 and circular (cos-1,sin), plus a visibility mask."""
    if initial.shape!=(len(initial),2,9) or measured.ndim!=4 or measured.shape[0]!=len(initial):
        raise ValueError("Mismatched initial and measured frames")
    valid = observed(initial)[:,None] & observed(measured,False)
    c = initial[:,1,4:6]
    shift = local(measured[:,:,1,:2]-initial[:,None,1,:2],c)/16.
    orientation = local(measured[:,:,1,4:6],c)-c.new_tensor([1.,0.])
    y = torch.cat([shift,orientation],2)
    return torch.where(valid[...,None],y,0.),valid


def trajectory(initial: torch.Tensor, previous: torch.Tensor, actions: torch.Tensor,
               response: Motion) -> torch.Tensor:
    """Return per-command pusher locations [B,26,2] in the initial object's frame."""
    n = len(initial)
    if (initial.shape!=(n,2,9) or previous.shape!=(n,2) or actions.shape!=(n,25,2)
            or initial.device!=actions.device or previous.device!=actions.device
            or actions.dtype!=initial.dtype or actions.dtype!=previous.dtype):
        raise ValueError("Expected paired observations and a 25-command plan")
    delta = actions.cumsum(1)*response.slope + (previous[:,None]-actions)*response.boundary
    path = torch.cat([torch.zeros_like(delta[:,:1]),delta],1)
    start = initial[:,0,:2]-initial[:,1,:2]
    return local(path+start[:,None],initial[:,1,4:6])


def geometry(positions: torch.Tensor) -> torch.Tensor:
    """Each [B,5,22] token contains six relative positions and five displacements."""
    if positions.shape!=(len(positions),26,2):
        raise ValueError("Expected the initial and 25 subsequent pusher positions")
    ends = positions[:,1:].reshape(len(positions),5,5,2)
    times = torch.cat((positions[:,0:25:5,None],ends),dim=2)
    displacements = (ends-times[:,:,:-1])/5.
    return torch.cat([(times/32.).flatten(2),displacements.flatten(2)],2)


def increments(initial: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
    """[B,5,192] temporal differences, not a difference against a repeated endpoint."""
    if initial.shape!=(len(path),OBS_DIM) or path.shape!=(len(path),5,OBS_DIM):
        raise ValueError("Missing or misaligned JEPA forecast")
    return path-torch.cat([initial[:,None],path[:,:-1]],1)


class Forecast(NamedTuple):
    pose: torch.Tensor
    state: torch.Tensor
    q: torch.Tensor


class ObjectDynamics(nn.Module):
    """Predict relative object pose after each 5-command block without future observations."""

    def __init__(self, mode: str="ring", rms: float=1.):
        super().__init__()
        if mode not in MODES or not math.isfinite(rms) or rms<=1.e-10:
            raise ValueError("Invalid dynamics variant or forecast scale")
        self.mode = mode
        self.register_buffer("rms",torch.tensor(rms,dtype=torch.float32))
        self.image = nn.Linear(OBS_DIM,16)
        self.input = nn.Linear(38,96)
        self.angle = nn.Linear(96,STATE_DIM)
        self.read = nn.Linear(STATE_DIM*2,96)
        self.output = nn.Linear(96,4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        origin = torch.zeros(STATE_DIM)
        if mode=="gru":
            self.cell = nn.GRUCell(STATE_DIM,STATE_DIM)
        elif mode not in ("sum","fifo","path_fifo"):
            origin[::2] = math.sqrt(2.)
        self.register_buffer("initial",origin)

    def write(self,h: torch.Tensor,q: torch.Tensor) -> torch.Tensor:
        if self.mode=="sum":
            return h+q
        if self.mode=="gru":
            return self.cell(q,h)
        even,odd = (.5*q).chunk(2,-1)
        if self.mode=="commuting":
            even,odd = even+odd,torch.zeros_like(odd)
        return apply_cyclic_givens(h,even,odd)

    def forward(self,physical: torch.Tensor,dz: torch.Tensor,method: str="keep",
                start: torch.Tensor | None=None) -> Forecast:
        """Read [B,5,22] path and [B,5,192] JEPA innovations in temporal order."""
        if (method not in METHODS or physical.shape!=(len(dz),5,22) or dz.shape!=(len(dz),5,OBS_DIM)
                or physical.dtype!=dz.dtype or physical.device!=dz.device):
            raise ValueError("Incorrect object dynamics prefix")
        if self.mode=="static":
            if start is None or start.shape!=(len(dz),OBS_DIM):
                raise ValueError("Static visual control requires an actual initial encoding")
            dz = start[:,None].expand(-1,5,-1)
        if self.mode in ("path_ring","path_last","path_fifo") or method=="no_dream":
            dz = torch.zeros_like(dz)
        if self.mode=="dream":
            physical = torch.zeros_like(physical)
        projected = torch.tanh(self.image(dz/self.rms))
        q = torch.tanh(self.angle(F.silu(self.input(torch.cat([physical,projected],-1)))))
        origin = self.initial.expand(len(dz),-1)
        h,states = origin,[]
        for i,code in enumerate(q.unbind(1)):
            if self.mode in ("fifo","path_fifo"):
                if method!="keep":
                    raise ValueError("FIFO is a separately fitted control")
                weights = torch.arange(1,i+2,dtype=q.dtype,device=q.device)
                h = (q[:,:i+1]*weights[None,:,None]).sum(1)/weights.norm()
            elif self.mode in ("last","path_last") or method=="reset":
                h = self.write(origin,code)
            elif i==2 and method=="swap":
                # At time 3 only, rebuild from the stored time-1 state and both available codes.
                h = self.write(self.write(states[0],code),q[:,1])
            else:
                h = self.write(h,code)
            states.append(h)
        sequence = torch.stack(states,1)
        history = sequence-origin[:,None] if method!="current" else torch.zeros_like(sequence)
        joint = torch.cat([q,history],-1)
        return Forecast(self.output(F.silu(self.read(joint))),sequence,q)


def objective(result: torch.Tensor,y: torch.Tensor,valid: torch.Tensor) -> torch.Tensor:
    """Average only over measured four-coordinate targets. No implicit missing-as-zero."""
    if (result.shape!=y.shape or result.shape!=(len(y),5,4) or valid.shape!=y.shape[:2]
            or valid.dtype!=torch.bool or not valid.any()):
        raise ValueError("A valid pose supervision mask is required")
    return F.smooth_l1_loss(result[valid],y[valid],beta=.25)

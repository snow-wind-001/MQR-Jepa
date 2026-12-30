"""Single-episode translation calibration for a compact, visible color marker.

Coordinates are image columns and rows. Only the first two physical controls
are revised. There are no queries to JEPA or to the environment in this module.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from .orthogonal_innovation import Path
from .temporal_trust import events, trace

MODES = ("ring","uniform","swap","sum","instant","lag","command","vision",
         "scalar","plain","reverse","goal")


def detect(pixels: np.ndarray) -> np.ndarray:
    """RGB uint8 [...,224,224,3] to [x,y,area,peak,moment,red,green,blue]."""
    if (pixels.ndim<4 or pixels.shape[-3:]!=(224,224,3) or not pixels.size
            or pixels.dtype!=np.uint8):
        raise ValueError("Expected nonempty RGB input")
    result = []
    for frame in pixels.reshape(-1,224,224,3):
        diff = frame.max(-1).astype(np.int32)-frame.min(-1)
        peak = int(diff.max())
        row,col = np.nonzero(10*diff>=9*peak)
        pixels_ = frame[row,col]
        result.append([col.mean(),row.mean(),len(row),peak,col.var()+row.var(),*pixels_.mean(0)])
    return np.asarray(result).reshape(*pixels.shape[:-3],8)


def compatible(tracks: torch.Tensor) -> torch.Tensor:
    """Accept compact, high-contrast, chromatically matched dots on all supplied frames."""
    if tracks.ndim!=3 or tracks.shape[-1]!=8 or not tracks.numel() or not tracks.is_floating_point():
        raise ValueError("Expected [N,T,8] visual measurements")
    area,peak,spread = tracks[:,:,2:5].unbind(-1)
    centered = tracks[:,:,5:]-tracks[:,:,5:].mean(-1,keepdim=True)
    color = centered/centered.norm(dim=-1,keepdim=True).clamp_min(1.e-12)
    ok = ((peak>=64)&(area>=16)&(area<=2048)&(area>=.65*2*math.pi*(spread+1/6)))
    return (ok.all(1)&(area.amax(1)<=2*area.amin(1))&((color@color.mT).amin((1,2))>=.90))


def effective(u: torch.Tensor, past: torch.Tensor, boundary: float) -> torch.Tensor:
    """Net translation command [N,2] including a first-order boundary correction."""
    return u[:,:,:2].double().sum(1)+boundary*(past[:,:2].double()-u[:,-1,:2].double())


def keys(path: Path, mode: str) -> torch.Tensor:
    q = events(path)
    if mode=="command":
        q = q[...,path.start.shape[-1]:]
    elif mode=="vision":
        q = q[...,:path.start.shape[-1]]
    return trace(q,mode if mode in ("sum","instant","lag","swap") else "ring")


def action_shape(first: Path, second: Path, mode: str) -> torch.Tensor:
    """Positive per-command weight [N,25] from two *nominal* JEPA histories."""
    if mode not in MODES or first.start.shape!=second.start.shape:
        raise ValueError("Expected two aligned paths")
    t = torch.arange(1,26,dtype=torch.double,device=first.start.device)
    if mode=="uniform":
        return t.expand(len(first.start),25)
    score = (keys(first,mode)[:,[-1]]*keys(second,mode)).sum(-1)
    return t*torch.repeat_interleave(score.exp(),5,dim=1)


class Adjustment(NamedTuple):
    command: torch.Tensor
    eligible: torch.Tensor
    gain: torch.Tensor
    wanted: torch.Tensor
    weights: torch.Tensor
    uncapped: torch.Tensor
    predicted: torch.Tensor


@torch.no_grad()
def adjust(first: Path, second: Path, tracks: torch.Tensor, previous: torch.Tensor,
           sent: torch.Tensor, proposed: torch.Tensor, limit: float, mode: str="ring") -> Adjustment:
    """One observed translation fits a 2-D similarity. No candidate ranking or rollout.

    tracks is [N,3,8] in start, goal, measured order. previous [N,D] and
    sent, proposed [N,25,D] are physical requests before actuator clipping.
    """
    n,width = previous.shape
    values = (tracks,previous,sent,proposed,first.command,first.start,first.prediction,
              second.command,second.start,second.prediction)
    if (width<2 or n<1 or not math.isfinite(limit) or limit<=0. or mode not in MODES
            or sent.shape!=proposed.shape or sent.shape!=(n,25,width) or tracks.shape!=(n,3,8)
            or first.command.shape!=second.command.shape or first.command.shape!=(n,5,5*width)
            or any(not t.is_floating_point() or not torch.isfinite(t).all()
                   or t.device!=sent.device for t in values)):
        raise ValueError("Misaligned plans, measurements or physical commands")
    tracks = tracks.double()
    x,g,y = tracks[:,:,:2].unbind(1)
    lag = 0. if mode=="plain" else .25
    f = effective(sent,previous,lag)
    b = effective(proposed,sent[:,-1],lag)
    length = f.norm(dim=-1)
    radius = (tracks[:,:,2].amax(1)/math.pi).clamp_min(0).sqrt()

    def aligned(v: torch.Tensor) -> torch.Tensor:
        size = v.norm(dim=-1)
        return ((size>=radius)&((v*f).sum(-1)>=math.cos(math.pi/6)*size*length))

    eligible = compatible(tracks)&(length>1.e-6)&aligned(y-x)
    if mode=="goal":
        eligible &= aligned(g-x)
    observed = (g if mode=="goal" else y)-x
    real = (f*observed).sum(-1)
    imag = f[:,0]*observed[:,1]-f[:,1]*observed[:,0]
    if mode=="scalar":
        imag = torch.zeros_like(real)
    pair = torch.stack((real,imag),1)/f.square().sum(-1,keepdim=True).clamp_min(1.e-12)
    pair = torch.where(eligible[:,None],pair,0.)
    a,r = pair.unbind(1)
    matrix = torch.stack((a,-r,r,a),1).reshape(n,2,2)
    target = ((g-y)[:,None]@matrix).squeeze(1)/pair.square().sum(-1,keepdim=True).clamp_min(1.e-30)
    wanted = torch.where(eligible[:,None],target-b,0.)
    weights = action_shape(first,second,mode)
    raw = (weights/(weights.sum(1,keepdim=True)-lag*weights[:,[-1]]))[:,:,None]*wanted[:,None,:]
    if mode=="reverse":
        raw = -raw
    step = raw*(limit/raw.norm(dim=2,keepdim=True).clamp_min(limit))
    u = proposed.clone()
    u[:,:,:2] = (u[:,:,:2].double()+step).to(u.dtype)
    # Predict real measurements only on the unchanged second plan. At test
    # time the scores are masked by eligibility and actual first-hit time.
    query = torch.stack([effective(proposed[:,:j],sent[:,-1],lag) for j in (5,15,25)],1)
    predicted = y[:,None]+query @ matrix.mT
    return Adjustment(u,eligible,pair,wanted,weights,raw,predicted)

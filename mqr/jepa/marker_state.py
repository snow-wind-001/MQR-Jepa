"""Compact two-solve E1 memory for a visible translation landmark.

Only the final history key is needed between solves. A new command is
never returned before the second measurement or for a slot that has stopped.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import marker_response as response
from .marker_runtime import MarkerRuntime, _check, _goal_signature
from .orthogonal_innovation import Path


def measure(pixels: np.ndarray) -> np.ndarray:
    """Reference color centroids on [...,224,224,3] RGB, without channel-axis reductions."""
    _check(pixels.dtype == np.uint8 and pixels.ndim >= 4 and pixels.shape[-3:] == (224,224,3)
           and pixels.size > 0, "Invalid color frames")
    flat = pixels.reshape(-1,224,224,3)
    output = np.empty((len(flat),8),np.float64)
    for j, frame in enumerate(flat):
        r,g,b = frame.transpose(2,0,1)
        hi = np.maximum(np.maximum(r,g),b)
        lo = np.minimum(np.minimum(r,g),b)
        chroma = hi-lo
        peak = int(chroma.max())
        # Integer ceil avoids overflow near 255 and includes an exact boundary.
        row,col = np.nonzero(chroma >= (9*peak+9)//10)
        output[j] = [col.mean(), row.mean(), len(row), peak, col.var()+row.var(), *frame[row,col].mean(0)]
    return output.reshape(*pixels.shape[:-3],8)


def last_key(path: Path, mode: str) -> torch.Tensor:
    """Return a detached, independently owned final key. Never retain the five-key storage."""
    if mode == "uniform":
        return torch.empty((len(path.start),0),dtype=torch.float64,device=path.start.device)
    return response.keys(path,mode)[:,-1].detach().clone(memory_format=torch.contiguous_format)


def profile(key: torch.Tensor, query: Path, mode: str) -> torch.Tensor:
    """Time weights [survivors,25] using no retained first-plan tokens."""
    t = torch.arange(1,26,dtype=torch.float64,device=query.start.device)
    _check(key.ndim==2 and len(key)==len(query.start) and key.device==t.device
           and key.dtype==t.dtype, "Mismatched prefix key")
    if mode=="uniform":
        _check(key.shape[-1]==0,"A uniform ramp must not depend on a prefix key")
        return t.expand(len(key),25)
    states = response.keys(query,mode)
    _check(states.shape[2]==key.size(1),"Unexpected event dimension")
    score = (key[:,None]*states).sum(-1)
    return t*score.exp().repeat_interleave(5,dim=1)


def calibrated(tracks: torch.Tensor, previous: torch.Tensor, sent: torch.Tensor, plan: torch.Tensor,
               weights: torch.Tensor, limit: float) -> response.Adjustment:
    """A single similarity transform. The only first-plan state inputs are issued primitives."""
    n = len(plan)
    x, goal, measured = tracks[:,:,:2].unbind(1)
    control = response.effective(sent,previous,.25)
    predicted = response.effective(plan,sent[:,-1],.25)
    move = measured-x
    scale, distance = control.norm(dim=-1), move.norm(dim=-1)
    radius = (tracks[:,:,2].amax(1)/math.pi).clamp_min(0).sqrt()
    dot = (control*move).sum(-1)
    visible = response.compatible(tracks)
    valid = (visible & (scale>1.e-6) & (distance>=radius)
             & (dot>=math.cos(math.pi/6)*distance*scale))
    cross = control[:,0]*move[:,1]-control[:,1]*move[:,0]
    pair = torch.stack((dot,cross),1)/control.square().sum(1,keepdim=True).clamp_min(1.e-12)
    gain = torch.where(valid[:,None],pair,0.)
    a,b = gain.unbind(1)
    matrix = torch.stack((a,-b,b,a),1).reshape(n,2,2)
    required = ((goal-measured)[:,None]@matrix).squeeze(1)/gain.square().sum(1,keepdim=True).clamp_min(1.e-30)
    offset = torch.where(valid[:,None],required-predicted,0.)
    share = weights/(weights.sum(1,keepdim=True)-.25*weights[:,[-1]])
    raw = share[:,:,None]*offset[:,None,:]
    change = raw*(limit/raw.norm(dim=2,keepdim=True).clamp_min(limit))
    result = plan.clone()
    result[:,:,:2] = (plan[:,:,:2].double()+change).to(plan.dtype)
    query = torch.stack([response.effective(plan[:,:t],sent[:,-1],.25) for t in (5,15,25)],1)
    return response.Adjustment(result, valid, gain, offset, weights, raw, measured[:,None]+query@matrix.mT)


class MarkerState(MarkerRuntime):
    """Physical FIFO adapter. The ring carries 192 + D + 1 doubles per open slot."""
    MODES = ("ring","uniform","command","vision","swap","instant","sum","lag")

    def __init__(self, scale: np.ndarray, count: int, mode: str = "ring") -> None:
        _check(mode in self.MODES,"This interface varies the time profile only")
        super().__init__(scale,count,mode)
        self._key: torch.Tensor | None = None

    def storage(self) -> dict[str,int]:
        report = super().storage()
        report["key"] = 0 if self._key is None else self._key.untyped_storage().nbytes()
        return report

    @torch.no_grad()
    def plan(self, slots: list[int], path: Path, history: np.ndarray,
             pixels: np.ndarray, goal: np.ndarray) -> response.Adjustment | None:
        ix = self._slots(slots)
        n, width = len(ix), self.width
        _check(self.time in (0,25) and self.time==self._planned_at+25 and (self.time or self.count==n),
               "Out-of-order control plan")
        _check(history.shape==(n,5,width) and history.dtype==np.float32 and np.isfinite(history).all()
               and pixels.shape==goal.shape==(n,224,224,3) and pixels.dtype==goal.dtype==np.uint8,
               "Invalid measurements")
        _check(path.command.shape==(n,5,5*width) and path.start.shape==(n,192)
               and path.command.dtype==torch.float32, "Different nominal trajectory layout")
        device = path.command.device
        nominal = path.command.detach().cpu().numpy().reshape(n,25,width).copy()
        nominal *= self.scale[1]
        nominal += self.scale[0]
        _check(np.isfinite(nominal).all() and
               bool(torch.isfinite(torch.cat((path.start[:,None],path.prediction),1)).all()),
               "Nonfinite plan")
        signature = _goal_signature(goal)
        if self.time == 0:
            self._key = last_key(path,self.mode)
            self._tracks = np.stack((measure(pixels),measure(goal)),axis=1)
            self._previous = history[:,-1].copy()
            self._goals = signature
            result = None
        else:
            _check(self._key is not None and self._key.device==device
                   and np.array_equal(signature,self._goals[ix])
                   and np.array_equal(history,self._nominal[ix,-5:]), "Changed input, device or actual history")
            weights = profile(self._key[slots],path,self.mode)
            tracks = np.concatenate((self._tracks[ix],measure(pixels)[:,None]),axis=1)
            arrays = (tracks, self._previous[ix], self._nominal[ix], nominal)
            result = calibrated(*(torch.as_tensor(a,device=device) for a in arrays),weights,self.cap)
            issued = result.command.cpu().numpy().copy()
            _check(np.isfinite(issued).all(), "Nonfinite issued command")
            self._replacement = issued
            self._key = self._previous = self._goals = self._tracks = None
        self._nominal = nominal
        self._slot_row.fill(-1)
        self._slot_row[ix] = np.arange(n)
        self._planned_at = self.time
        return result

"""Cross recorded controls with independent video histories, without changing the frozen encoder."""
from __future__ import annotations

import numpy as np
import torch

from .video_memory import Context


def quartets(starts: np.ndarray, support: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global window indices [groups,4], per-group candidate permutation, and update index."""
    if (starts.ndim != 2 or starts.shape[1] != 2 or starts.dtype.kind not in "iu"
            or support<4 or support%4 or not len(starts)):
        raise ValueError("Expected chronological video and frame identifiers")
    ids = starts[:,0]
    count = int(ids.max())+1
    if count%4 or count<=support or np.any(np.diff(ids)<0) or not np.array_equal(np.unique(ids),np.arange(count)):
        raise ValueError("The stream must contain complete groups of four distinct episodes")
    windows, groups = [],[]
    for i in range(support,count,4):
        sequence = [np.flatnonzero(ids==j) for j in range(i,i+4)]
        length = min(map(len,sequence))
        row = np.stack([x[:length] for x in sequence],1)
        if not np.array_equal(starts[row,1],np.broadcast_to(25*np.arange(length)[:,None],row.shape)):
            raise ValueError("Matching requires a common physical window offset")
        windows.extend(row)
        groups.extend([(i-support)//4]*length)
    rows = np.stack(windows)
    rng = np.random.default_rng(768581)
    perm = rng.permuted(np.broadcast_to(np.arange(4),rows.shape),axis=1)
    return rows, perm, np.asarray(groups)


def schedule(rows: np.ndarray, order: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """For each fixed history use all four candidate controls in the stored order."""
    if (rows.shape != order.shape or rows.ndim!=2 or rows.shape[1]!=4
            or not np.all(np.sort(order,axis=1)==np.arange(4))):
        raise ValueError("One full permutation per quartet")
    return rows.repeat(4,axis=1).ravel(), np.tile(np.take_along_axis(rows,order,axis=1),(1,4)).ravel()


def latest(x: Context, *, previous: bool = False) -> Context:
    """Single image, optionally the last two-axis action, never a past visual input."""
    events = torch.zeros_like(x.events)
    if previous:
        events[:, -1, 8:10] = x.events[:, -1, 8:10]
    return Context(x.current, events, torch.zeros_like(x.world), x.controls)


def smoothness(applied: torch.Tensor, proposed: torch.Tensor) -> torch.Tensor:
    """Return [N,1,1] gain using the last and first standardized two-axis requests."""
    if applied.ndim != 3 or applied.shape[1:] != (5, 10) or proposed.shape != applied.shape:
        raise ValueError("Expected five past and proposed blocks per recording")
    jump = applied[:, -1, -2:].double() - proposed[:, 0, :2].double()
    return (1. + (1. + jump.square().sum(-1)).reciprocal())[:, None, None]


def features(u: torch.Tensor, end: int, name: str) -> torch.Tensor:
    """Past-independent command design [N,features] through the specified future block."""
    if u.ndim!=3 or u.shape[1:]!=(5,10) or end not in (1,3,5):
        raise ValueError("Expected five blocks of five two-axis commands")
    x = u[:,:end].double().reshape(len(u),end,5,2)
    if name=="total":
        return x.sum((1,2))
    if name=="blocks":
        return x.sum(2).flatten(1)
    if name=="full":
        return x.flatten(1)
    raise ValueError("Unknown action regressor")


def fit_motion(x: torch.Tensor, y: torch.Tensor, queries: torch.Tensor) -> tuple:
    """Fit normalized linear visual displacement on support videos, no target labels at query."""
    if (x.ndim!=2 or y.ndim!=2 or queries.ndim!=2 or x.size(1)!=queries.size(1)
            or len(x)!=len(y) or len(x)<2):
        raise ValueError("Unmatched support and query")
    x,y,queries = x.double(),y.double(),queries.double()
    mean = x.mean(0)
    std = x.std(0,unbiased=False).clamp_min(1.e-10)
    phi = (x-mean)/std
    reg = .01*len(x)*torch.eye(phi.shape[1],device=x.device,dtype=x.dtype)
    w = torch.linalg.solve(phi.T@phi+reg,phi.T@(y-y.mean(0)))
    result = ((queries-mean)/std)@w+y.mean(0)
    return result,w


def restore_order(p: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Restore axes [group,history,command,...] without altering the predictions."""
    if (p.ndim<4 or p.shape[:3]!=(len(perm),4,4) or perm.shape!=(len(p),4)
            or not np.all(np.sort(perm,axis=1)==np.arange(4))):
        raise ValueError("Incomplete permutation")
    return p[np.arange(len(p))[:,None,None],np.arange(4)[None,:,None],perm.argsort(1)[:,None]]


def contrasts(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return [group,6,3] factual, unrelated, and matched-target energy for all pairs."""
    if (y.ndim!=3 or y.shape[1]!=4 or p.shape!=(len(y),4,4,y.shape[2])
            or not np.isfinite(y).all() or not np.isfinite(p).all()):
        raise ValueError("Need four histories crossed with four real commands")
    p,y = p.astype(float),y.astype(float)
    i,j = np.triu_indices(4,1)
    dy = y[:,i]-y[:,j]
    d = 2*np.einsum("ghkd,gkd->ghk",p[:,:,i]-p[:,:,j],dy)
    f = (d[:,i,np.arange(6)]+d[:,j,np.arange(6)])*.5
    b = d.sum(1)*.5-f
    return np.stack((f,b,2*(dy*dy).sum(2)),2)


def score(p: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict:
    """One score per synchronized update batch. A numerical tie counts half."""
    if p.shape[0]!=len(group) or not len(group) or group.shape!=(len(p),):
        raise ValueError("Missing batch assignments")
    table = contrasts(p,y)
    out = {k:[] for k in ("match","interaction","positive","margin","relative_mse")}
    hit = lambda z: np.mean(np.where(np.abs(z)<=1.e-10,.5,z>0))
    for b in np.unique(group):
        mask = group==b
        f,background,energy = np.moveaxis(table[mask],2,0)
        d = f-background
        norm = energy.sum()
        target = np.square(y[mask]).sum()
        if norm<=1.e-15 or target<=1.e-15:
            raise ValueError("No target variation for this update batch")
        error = p[mask][:,np.arange(4),np.arange(4)]-y[mask]
        out["margin"].append(float(f.sum()/norm))
        out["match"].append(float(hit(f)))
        out["interaction"].append(float(d.sum()/norm))
        out["positive"].append(float(hit(d)))
        out["relative_mse"].append(float((error*error).sum()/target))
    return out

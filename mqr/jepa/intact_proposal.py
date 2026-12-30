"""Use already scored JEPA trajectories to update the next Guarded A proposal.

Each instance lives for one five-block optimization of one observation.
It never sees environment state, outcomes, other episodes, or future pixels.
The regressions summarize imagined perturbations. They do not identify true
environment dynamics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MODES = ("neutral", "ring", "swap", "sum", "endpoint", "coherent", "recent")
ROUNDS = 3
SAMPLES = 128
START = 65
BLOCK = 5


def rms_rows(x: np.ndarray) -> float:
    """RMS Euclidean norm over all row axes, final dimension holds features."""
    return float(np.sqrt(np.square(x).sum(-1).mean()))


def encode(deltas: np.ndarray, scale: float, mode: str) -> np.ndarray:
    """[N,5,D] deviations of states from a reference, expressed in shared planes."""
    if (mode not in ("ring","swap","sum","recent") or deltas.ndim != 3 or deltas.shape[1] != BLOCK
            or not np.isfinite(deltas).all() or not np.isfinite(scale) or scale < 1e-8):
        raise ValueError("Invalid deviation paths or shared scale")
    x = deltas.astype(np.float64, copy=False)
    velocity = np.diff(x, axis=1, prepend=np.zeros_like(x[:,:1]))
    pole = np.ones((len(x),1))
    h = np.zeros_like(x[:,0])
    for i in ((0,2,1,3,4) if mode == "swap" else range(BLOCK)):
        d = velocity[:,i]
        length = np.sqrt(scale**2 + np.square(d).sum(1, keepdims=True))
        step = d/length
        if mode == "sum":
            h += step
        else:
            dot = (step*h).sum(1,keepdims=True)
            c = scale/length
            h, pole = h+(pole-dot/(1.+c))*step, c*pole-dot
    if mode != "sum" and not np.allclose((h*h).sum(1)+pole[:,0]**2,1.,atol=1e-12,rtol=0):
        raise FloatingPointError("Orthonormal path state lost norm")
    return h


@dataclass
class Moments:
    """Store sufficient statistics for a ridge regression with free intercept."""

    n: int
    sx: np.ndarray
    sy: np.ndarray
    xx: np.ndarray
    xy: np.ndarray

    @classmethod
    def from_batch(cls, x: np.ndarray, y: np.ndarray) -> Moments:
        return cls(len(x),x.sum(0),y.sum(0),x.T@x,x.T@y)

    def add(self, batch: Moments) -> None:
        self.n += batch.n
        self.sx += batch.sx
        self.sy += batch.sy
        self.xx += batch.xx
        self.xy += batch.xy

    @property
    def nbytes(self) -> int:
        return 8 + sum(t.nbytes for t in (self.sx,self.sy,self.xx,self.xy))

    def command(self, target: np.ndarray) -> np.ndarray:
        """Damped action-space inverse, reporting a [5 * action_dim] vector."""
        xx = self.xx - np.outer(self.sx,self.sx)/self.n
        xy = self.xy - np.outer(self.sx,self.sy)/self.n
        dx = len(xx)
        strength = np.trace(xx)/dx
        if strength <= 1e-12:
            return np.zeros(dx)
        jac = np.linalg.solve(xx+.05*strength*np.eye(dx),xy)
        gram = jac@jac.T
        step = np.trace(gram)/dx
        if step <= 1e-12:
            return np.zeros(dx)
        error = target - self.sy/self.n + self.sx@jac/self.n
        d = np.linalg.solve(gram+.05*step*np.eye(dx), jac@error)
        if not np.isfinite(d).all():
            raise FloatingPointError("Unstable proposal direction")
        return d*min(1.,.75/max(1e-12,float(np.sqrt((d*d).mean()))))


class Proposal:
    """Two read-after-score updates in one three-round optimization."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError("Unknown proposal mode")
        self.mode = mode
        self.count = 0
        self.scale = 0.
        self.ratio = 0.
        self.stats: Moments | None = None
        self.offset: np.ndarray | None = None
        self._ref: np.ndarray | None = None
        self._path: np.ndarray | None = None
        self._goal: np.ndarray | None = None

    def update(self, actions: np.ndarray, paths: np.ndarray, goal: np.ndarray) -> None:
        """Use only scores' own action and prediction inputs, after a completed round."""
        if (self.count >= ROUNDS-1 or actions.ndim != 3 or actions.shape[:2] != (SAMPLES,BLOCK)
                or not actions.shape[2] or actions.shape[2]%BLOCK or paths.ndim != 3
                or paths.shape[:2] != (SAMPLES,BLOCK+1) or goal.shape != paths.shape[2:]
                or not all(np.isfinite(a).all() for a in (actions,paths,goal))
                or not np.array_equal(paths[:,0], np.broadcast_to(paths[0,0],paths[:,0].shape))):
            raise ValueError("Expected one complete round on a single observation")
        if self.count == 0:
            self._ref = actions[0].copy()
            self._path = paths[0].copy()
            self._goal = goal.copy()
        elif any(not np.array_equal(a,b) for a,b in
                 ((self._ref,actions[0]),(self._path,paths[0]),(self._goal,goal))):
            raise ValueError("Mixed reference plan, predictions or goal")
        self.count += 1
        if self.mode == "neutral":
            return
        offsets = actions.astype(np.float64) - self._ref
        dx = offsets.reshape(SAMPLES,BLOCK,BLOCK,-1).mean(2).reshape(SAMPLES,-1)
        deviations = paths[:,1:].astype(np.float64) - self._path[None,1:]
        residual = self._goal.astype(np.float64) - self._path[-1]
        if self.count == 1:
            self.scale = rms_rows(np.diff(deviations,axis=1,prepend=np.zeros_like(deviations[:,:1])))
        if (self.scale < 1e-8 or np.linalg.norm(residual) < 1e-8 or rms_rows(dx) < 1e-8
                or rms_rows(deviations[:,-1]) < 1e-8):
            self.offset = None
            return
        if self.mode == "coherent":
            self.offset = np.zeros((BLOCK,1,actions.shape[-1]//BLOCK))
            return
        y = deviations[:,-1]
        target = residual
        if self.mode != "endpoint":
            ramp = (np.arange(1,BLOCK+1)/BLOCK)[:,None]*residual
            h = encode(np.concatenate((deviations,ramp[None])), self.scale, self.mode)
            if self.count == 1:
                self.ratio = rms_rows(y)/max(rms_rows(h[:-1]),1e-8)
            y = np.concatenate((y,self.ratio*h[:-1]),axis=1)
            target = np.concatenate((target,self.ratio*h[-1]))
        batch = Moments.from_batch(dx,y)
        if self.stats is None or self.mode == "recent":
            self.stats = batch
        else:
            self.stats.add(batch)
        command = self.stats.command(target)
        self.offset = command.reshape(BLOCK,1,-1) if np.any(command) else None

    def revise(self, proposed: np.ndarray, mean: np.ndarray) -> np.ndarray:
        """Replace 63 of 128 draws, preserving Direct, global best and 63 IID draws."""
        if (not self.count or proposed.shape != (SAMPLES,*self._ref.shape) or
                proposed.dtype != self._ref.dtype or mean.shape != self._ref.shape or
                not np.array_equal(proposed[0],self._ref) or not np.isfinite(proposed).all()
                or not np.isfinite(mean).all()):
            raise ValueError("No matching completed round")
        out = proposed.copy()
        if self.offset is None:
            return out
        noise = (proposed[START:].astype(np.float64)-mean).reshape(-1,BLOCK,BLOCK,self.offset.shape[2])
        coherent = noise.mean(2, keepdims=True)*math.sqrt(BLOCK)
        coherent[::21] = 0.
        strength = np.repeat([.5,1.,1.5],21)[:,None,None,None]
        ref = self._ref.reshape(BLOCK,BLOCK,-1)
        out[START:] = (ref + strength*self.offset + coherent).reshape(out[START:].shape)
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite proposal")
        return out

    def receipt(self) -> dict:
        return {"updates":self.count, "scale":self.scale, "ratio":self.ratio,
                "regression_rows":0 if self.stats is None else self.stats.n,
                "regression_bytes":0 if self.stats is None else self.stats.nbytes,
                "offset":None if self.offset is None else self.offset[:,0].tolist()}

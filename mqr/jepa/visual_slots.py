"""Causal calibration slots for a stream of frozen JEPA forecasts.

A slot is an online per-horizon ridge readout and a signature centroid.
The ordered history feature is a separate, per-window orthogonal memory.
No method in this module accepts a camera ID, phase number or success label.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

HORIZONS = (0, 2, 4)
MODELS = {"current":(0,), "jepa":(0,1), "recent":(0,1,2), "ring":(0,1,2,3),
          "swap":(0,1,2,4), "sum":(0,1,2,5), "last":(0,1,2,6)}
ORDER = ("joint","image","error")


def unit(x: np.ndarray) -> np.ndarray:
    return x/np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def history(earlier: np.ndarray) -> tuple[np.ndarray, ...]:
    """Four past innovations [B,4,D]. Use one common axis in D+1 dimensions."""
    if earlier.ndim != 3 or earlier.shape[1] != 4 or not np.isfinite(earlier).all():
        raise ValueError("Need four earlier innovations")
    earlier = earlier.astype(np.float64, copy=False)
    scale = np.sqrt(np.square(earlier).sum(-1).mean(1, keepdims=True))
    lengths = np.sqrt(np.square(earlier).sum(-1,keepdims=True) + scale[:,None]**2)
    v = earlier / np.maximum(lengths, 1e-12)
    c = np.divide(scale[:,None], lengths, out=np.ones_like(lengths), where=lengths>1e-12)

    def rotate(sequence):
        h = np.zeros_like(earlier[:, 0])
        s = np.ones_like(scale)
        for j in sequence:
            coef = (h * v[:,j]).sum(1, keepdims=True)
            h, s = h+(s-coef/(1+c[:,j]))*v[:,j], c[:,j]*s-coef
        if not np.allclose((h*h).sum(1,keepdims=True)+s*s, 1., atol=1e-10, rtol=0.):
            raise ArithmeticError("Memory norm drift")
        return scale * unit(h)
    return (rotate(range(4)), rotate((0,2,1,3)), scale*unit(v.sum(1)), scale*unit(v[:,-1]))


@dataclass(frozen=True)
class WindowFeatures:
    """Predictions and current inputs only. The signature uses the first window."""
    x: np.ndarray
    image: np.ndarray
    error: np.ndarray

    @classmethod
    def from_history(cls, past: np.ndarray, realized_forecasts: np.ndarray,
                     imagined: np.ndarray) -> WindowFeatures:
        if (past.ndim != 3 or past.shape[1]!=6 or len(past)<1
                or realized_forecasts.shape!=past[:,1:].shape or imagined.shape!=realized_forecasts.shape
                or not all(np.isfinite(v).all() for v in (past,realized_forecasts,imagined))):
            raise ValueError("Expected six history frames and five causal predictions per window")
        past = past.astype(float)
        residual = past[:,1:] - realized_forecasts
        prior = history(residual[:,:4])
        p = imagined[:, list(HORIZONS)].astype(float)

        def expand(x):
            return np.broadcast_to(x[:,None], p.shape)
        base = (expand(past[:,-1]), p, expand(residual[:,-1]))
        x = np.stack((*base, *[expand(v) for v in prior]),axis=2)
        return cls(x, unit(past[0].mean(0)), unit(residual[0].mean(0)))

    def signature(self, style: str) -> np.ndarray:
        if style == "image":
            return self.image
        if style == "error":
            return self.error
        if style != "joint":
            raise ValueError("Unknown routing evidence")
        return unit(np.concatenate([self.image, self.error]))


def validate_target(obs: WindowFeatures, target: np.ndarray) -> None:
    if target.shape != obs.x[:,:,0].shape or not np.isfinite(target).all():
        raise ValueError("Expected all [windows,3,D] observations of the submitted episode")


def errors(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.square(pred-target).mean((0, 2))


class ReadoutSlot:
    """Float64 sufficient statistics. One equal-weight contribution per episode."""

    def __init__(self, dim: int, signature_dim: int):
        self.signature_sum = np.zeros(signature_dim)
        self.x_sum = np.zeros((3,7,dim))
        self.y_sum = np.zeros((3,dim))
        self.xx = np.zeros((3,7,7))
        self.xy = np.zeros((3,7))
        self.losses = deque(maxlen=8)
        self.count = 0

    def clear(self) -> None:
        """Reset a preallocated slot in place before returning it to the pool."""
        for value in (self.signature_sum, self.x_sum, self.y_sum, self.xx, self.xy):
            value.fill(0)
        self.losses.clear()
        self.count = 0

    @property
    def enabled(self) -> bool:
        if len(self.losses) < 8:
            return False
        a,b = np.asarray(self.losses).transpose(1, 0, 2)
        return bool((b.sum(0) <= .99*a.sum(0)).all() and ((b<a).sum(0)>=6).all())

    def fingerprint(self) -> str:
        h = sha256(str(self.count).encode())
        for a in (self.signature_sum,self.x_sum,self.y_sum,self.xx,self.xy,np.asarray(self.losses)):
            h.update(a.tobytes())
        return h.hexdigest()

    def numeric_bytes(self) -> int:
        """Resident numeric state, including shadow history and loss arrays."""
        return sum(t.nbytes for t in (self.signature_sum,self.x_sum,self.y_sum,self.xx,self.xy,
                                     np.asarray(self.losses))) + 8

    def match(self, key: np.ndarray) -> tuple[float, float]:
        if not self.count:
            return float("inf"), 0.
        avg = self.signature_sum / self.count
        radius = np.clip(3.*(1.-np.linalg.norm(avg)), .06, .55)
        return float(1.-key.dot(unit(avg))), float(radius)

    def predict(self, obs: WindowFeatures) -> dict[str, np.ndarray]:
        """Do not use any moments of the query batch for parameter estimation."""
        x = obs.x
        if self.count == 0:
            return {k:x[:,:,0].copy() for k in (*MODELS,"mean","selected")}
        xm, ym = self.x_sum/self.count, self.y_sum/self.count
        gram = self.xx/self.count - xm@xm.swapaxes(1,2)
        rhs = self.xy/self.count - (xm*ym[:,None]).sum(2)
        ridge = .05*np.maximum(np.diagonal(gram,axis1=1,axis2=2),0.) + 1e-9
        full = gram + np.eye(gram.shape[1])*ridge[:,None]
        result = {"mean":np.broadcast_to(ym,x[:,:,0].shape)}
        for name, indices in MODELS.items():
            k = list(indices)
            w = np.linalg.solve(full[:,k][:,:,k],rhs[:,k,None])[...,0]
            result[name] = ym+np.einsum("nhkd,hk->nhd", x[:,:,k]-xm[:,k], w)
        result["selected"] = result["ring" if self.enabled else "recent"]
        return result

    def update(self, obs: WindowFeatures, key: np.ndarray, y: np.ndarray, submitted: dict) -> None:
        validate_target(obs,y)
        if key.shape != self.signature_sum.shape or not np.isfinite(key).all():
            raise ValueError("Bad signature")
        if self.count >= 4:
            self.losses.append(np.stack([errors(submitted[k], y) for k in ("recent","ring")]))
        self.signature_sum += key
        self.x_sum += obs.x.mean(0)
        self.y_sum += y.mean(0)
        self.xx += np.einsum("nhkd,nhjd->hkj",obs.x,obs.x)/len(y)
        self.xy += np.einsum("nhkd,nhd->hk",obs.x,y)/len(y)
        self.count += 1


class VisualBank:
    """Novelty proposes a new slot. Subsequent episodes judge its predictive value."""

    def __init__(self, dim: int, style: str = "joint", *, limit: int = 4, reserve: bool = False):
        if dim <= 0 or style not in ORDER or limit < 1:
            raise ValueError("Invalid visual bank")
        self.dim, self.style, self.limit = dim, style, limit
        self.reserved = reserve
        self.spare = [self.new_slot() for _ in range(limit)] if reserve else []
        self.slots = [self.allocate()]
        self.active = 0
        self.candidate = None
        self.test = []
        self._pending = None

    def new_slot(self) -> ReadoutSlot:
        return ReadoutSlot(self.dim, self.dim * (2 if self.style=="joint" else 1))

    def allocate(self) -> ReadoutSlot:
        return self.spare.pop() if self.reserved else self.new_slot()

    def numeric_bytes(self) -> int:
        slots = self.slots + self.spare + ([self.candidate] if self.candidate is not None else [])
        return sum(s.numeric_bytes() for s in slots) + np.asarray(self.test).nbytes

    def submit(self, obs: WindowFeatures) -> tuple[dict, dict]:
        if self._pending is not None:
            raise RuntimeError("Previous episode has no feedback")
        key = obs.signature(self.style)
        matches = [s.match(key) for s in self.slots]
        eligible = [(dist,j) for j,(dist,radius) in enumerate(matches) if dist<=radius]
        cold = len(self.slots)==1 and self.slots[0].count < 8
        novel = not cold and not eligible and len(self.slots)<self.limit
        if cold or novel:
            idx = self.active
        else:
            idx = min(eligible or [(d,j) for j,(d,_) in enumerate(matches)])[1]
        tag = {"index":idx, "previous_index":self.active, "novel":novel, "slots":len(self.slots),
               "old_count":self.slots[idx].count, "before":self.slots[idx].fingerprint(),
               "distances":[[d if np.isfinite(d) else None,r] for d,r in matches],
               "history_enabled":self.slots[idx].enabled, "prior_bytes":self.numeric_bytes()}
        output = self.slots[idx].predict(obs)
        output["carry"] = (self.slots[self.active].predict(obs)["selected"]
                           if idx != self.active else output["selected"])
        output["clear"] = obs.x[:,:,0].copy()
        shadow = None
        tag["discarded"] = False
        if novel:
            if self.candidate is None:
                self.candidate = self.allocate()
            shadow = self.candidate.predict(obs)
        elif self.candidate is not None:
            self._discard()
            tag["discarded"] = True
        self._pending = (key,obs,idx,output,shadow)
        return {k:v.copy() for k,v in output.items()},tag

    def _discard(self) -> None:
        if self.reserved:
            self.candidate.clear()
            self.spare.append(self.candidate)
        self.candidate = None
        self.test.clear()

    def observe(self, target: np.ndarray) -> dict:
        """Release targets only after all forecasts, including shadow, have committed."""
        if self._pending is None:
            raise RuntimeError("Submit an episode before observing it")
        key,obs,idx,output,shadow = self._pending
        validate_target(obs,target)
        self.active = idx
        record = {"admission":None}
        if shadow is not None:
            if self.candidate.count:
                self.test.append(np.stack([errors(v["selected"],target) for v in (output,shadow)]))
            self.candidate.update(obs,key,target,shadow)
            if len(self.test) == 3:
                old,new = np.asarray(self.test).transpose(1,0,2)
                passed = bool(new[:,2].mean() <= .95*old[:,2].mean() and
                              (new[:,2]<old[:,2]).sum()>=2 and
                              (new[:,:2].mean(0)<=old[:,:2].mean(0)).all())
                record["admission"] = {"accepted":passed, "incumbent":old.tolist(), "shadow":new.tolist()}
                if passed:
                    self.slots.append(self.candidate)
                    self.test.clear()
                    self.candidate = None
                else:
                    self._discard()
        else:
            self.slots[idx].update(obs,key,target,output)
        self._pending = None
        record["states"] = [s.fingerprint() for s in self.slots]
        record["counts"] = [s.count for s in self.slots]
        record["bytes_after"] = self.numeric_bytes()
        return record

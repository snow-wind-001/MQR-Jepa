"""Bounded JEPA readouts using chronological SO(4) writes and fixed support features.

The map is fixed before prequential scoring. Only finite-dimensional sufficient
statistics change across batches. No archive of past feature rows or labels
is needed to keep fitting the ridge readout.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch

from . import recording_memory as history

WIDTH = 256
MAX_PENDING = 128
JITTER = 1.e-6
PENALTY = .05
MODES = ("ring","flat","none","last","plane","sum","ema","fifo","no_error","no_jepa")
VARIANTS = ("swap","reset","reschedule")


def write(events: torch.Tensor, mode: str, intervention: str = "none") -> torch.Tensor:
    """Encode five earlier observations [B,5,D,3] as unit quaternion products or controls.

    Aging is attached to each event before rotation. The swap test therefore
    changes the group product order only, without moving the age of an event.
    """
    if (mode not in MODES or intervention not in ("none",*VARIANTS)
            or (intervention!="none" and mode!="ring") or events.ndim!=4
            or events.shape[1::2]!=(5,3) or not events.is_floating_point()):
        raise ValueError("Unknown memory or malformed history")
    if mode in ("none","ema","sum","fifo","last"):
        return history.encode(events,mode)
    raw = .35*events.tanh()
    if mode in ("no_error","no_jepa"):
        raw = raw*raw.new_tensor([1.,0.,1.])
    if intervention=="reschedule":
        raw = raw[:,[0,2,1,3,4]]
    if mode!="flat":
        raw = raw*raw.new_tensor([1/16,1/8,1/4,1/2,1.])[None,:,None,None]
    if mode=="plane":
        angles = torch.atan(raw).sum(1)
        return torch.stack((angles.cos(),angles.sin()),-1).flatten(1)
    if intervention=="swap":
        raw = raw[:,[0,2,1,3,4]]
    if intervention=="reset":
        raw = raw[:,-1:]
    q = events.new_zeros((len(events),events.shape[2],4))
    q[...,0] = 1.
    for x in raw.unbind(1):
        q = history.rotation(q,x)
    return q.flatten(1)


@dataclass(frozen=True)
class Chart:
    """Fixed support calibration for one readout. No standardization across test cases."""
    terms: tuple[history.Standardizer,...]
    mode: str
    center: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    state: history.Standardizer | None = None

    @classmethod
    def fit(cls, visible: history.Prefix, terms: tuple, mode: str) -> Chart:
        if (mode not in MODES or len(terms) not in (4,5) or (mode=="no_jepa" and len(terms)!=4)
                or any(x.ndim!=2 or len(x)!=len(visible.frames) for x in terms)):
            raise ValueError("Invalid features or history rule")
        use = [x for j,x in enumerate(terms) if j!=1 or mode!="no_jepa"]
        transforms = tuple(history.Standardizer.fit(x) for x in use)
        if mode=="none":
            return cls(transforms,mode)
        raw = visible.raw_events()
        avg = raw.mean((0,1))
        deviation = raw.std((0,1), correction=0).clamp_min(1.e-7)
        state = history.Standardizer.fit(write((raw-avg)/deviation,mode))
        return cls(transforms,mode,avg,deviation,state)

    def inputs(self, visible: history.Prefix, terms: tuple, intervention: str = "none") -> torch.Tensor:
        use = [x for j,x in enumerate(terms) if j!=1 or self.mode!="no_jepa"]
        if len(use)!=len(self.terms) or (intervention!="none" and self.mode!="ring"):
            raise ValueError("Inconsistent causal channel")
        pieces = [s.apply(x) for s,x in zip(self.terms,use,strict=True)]
        base = torch.cat(pieces,1)/sqrt(len(pieces))
        if self.mode=="none":
            return base
        raw = (visible.raw_events()-self.center)/self.scale
        state = self.state.apply(write(raw,self.mode,intervention))
        return torch.cat((sqrt(.85)*base,sqrt(.15)*state),dim=1)

    @property
    def nbytes(self) -> int:
        seq = [v for s in self.terms for v in (s.mean,s.scale)]
        if self.mode!="none":
            seq.extend([self.center,self.scale,self.state.mean,self.state.scale])
        return sum(x.numel()*x.element_size() for x in seq)


@dataclass(frozen=True)
class Dictionary:
    """Fixed Nyström anchors [M,D] and lower Cholesky factor [M,M]."""
    anchors: torch.Tensor
    lower: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor, locations: torch.Tensor) -> Dictionary:
        history._finite(x)
        if (x.ndim!=2 or locations.ndim!=1 or locations.dtype!=torch.long or x.device!=locations.device
                or len(locations)>WIDTH or not len(locations) or locations.min()<0
                or locations.max()>=len(x) or locations.unique().numel()!=len(locations)):
            raise ValueError("Expected distinct support anchors within capacity")
        z = x.index_select(0,locations).detach().clone()
        matrix = history.kernel(z,z)
        matrix.diagonal().add_(JITTER)
        return cls(z,torch.linalg.cholesky(matrix))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        history._finite(self.anchors,x)
        if x.ndim!=2 or x.size(1)!=self.anchors.size(1):
            raise ValueError("Changed landmark feature space")
        return torch.linalg.solve_triangular(self.lower,history.kernel(self.anchors,x),upper=False).T

    @property
    def nbytes(self) -> int:
        return (self.anchors.numel()+self.lower.numel())*self.anchors.element_size()


class BoundedRidge:
    """One fixed-width output head. Predict a batch before admitting its own labels.

    Coefficients are computed on demand. The optional independent sham heads,
    frozen controls and output log belong to the experiment, not this learner.
    """
    @torch.no_grad()
    def __init__(self, features: torch.Tensor, targets: torch.Tensor):
        history._finite(features,targets)
        if (features.ndim!=2 or targets.ndim!=2 or len(features)!=len(targets)
                or features.shape[1]>WIDTH):
            raise ValueError("Invalid support batch or basis")
        self.center = targets.mean(0)
        self.gram = features.T@features
        self.gram.diagonal().add_(PENALTY)
        self.cross = features.T@(targets-self.center)
        self.rows = len(features)
        self.round = 0
        self.pending = None

    @torch.no_grad()
    def coefficients(self) -> torch.Tensor:
        return torch.cholesky_solve(self.cross,torch.linalg.cholesky(self.gram))

    @torch.no_grad()
    def submit(self, step: int, features: torch.Tensor, **counterfactuals: torch.Tensor) -> dict:
        if (self.pending is not None or step!=self.round or features.ndim!=2 or len(features)>MAX_PENDING
                or features.size(1)!=len(self.gram) or not set(counterfactuals).issubset(VARIANTS)
                or any(x.shape!=features.shape for x in counterfactuals.values())):
            raise ValueError("Stale prediction or incorrect coordinates")
        history._finite(self.gram,features,*counterfactuals.values())
        coef = self.coefficients()
        self.pending = features.detach().clone()
        return {k:x@coef+self.center for k,x in dict(online=features,**counterfactuals).items()}

    @torch.no_grad()
    def reveal(self, step: int, targets: torch.Tensor) -> None:
        if (self.pending is None or step!=self.round or
                targets.shape!=(len(self.pending),len(self.center))):
            raise ValueError("No matching unscored batch")
        history._finite(self.gram,targets)
        x = self.pending
        gram = self.gram+x.T@x
        cross = self.cross+x.T@(targets-self.center)
        if not (torch.isfinite(gram).all() and torch.isfinite(cross).all()):
            raise FloatingPointError("Overflow in sufficient statistics")
        self.gram,self.cross = gram,cross
        self.pending = None
        self.rows += len(x)
        self.round += 1

    @property
    def nbytes(self) -> int:
        """Resident numeric tensors between decisions. No stored coefficients or past batches."""
        return sum(x.numel()*x.element_size() for x in (self.center,self.gram,self.cross))

    @property
    def pending_bytes(self) -> int:
        return 0 if self.pending is None else self.pending.numel()*self.pending.element_size()

"""Bidirectional retrieval from five completed JEPA transitions.

Each sample has a fresh local ridge problem. The episode stream updates a
separate readout only after the whole batch is committed. Its kernel matrix
grows with the number of examples, independently of the five local slots.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import NamedTuple

import torch

from .recording_memory import Prefix, REGULARIZATION, Standardizer, kernel
from .temporal_trust import trace


FITS = ("ring", "none", "latest", "single", "sum", "lag", "swap", "no_jepa", "unmeasured")
MODES = (*FITS, "off", "reorder", "reset", "frozen", "absolute")
GAIN = .1


def _check(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


def _validate(ref: torch.Tensor, *values: torch.Tensor) -> None:
    _check(all(x.device == ref.device and x.dtype == torch.float64 and x.numel()
               and x.isfinite().all() for x in (ref,*values)), "Expected finite, co-located FP64 inputs")


class Events(NamedTuple):
    actions: torch.Tensor
    actual: torch.Tensor
    forecast: torch.Tensor


def events(history: Prefix) -> Events:
    """Return ordered [B,5,10], [B,5,D], [B,5,D] increments. No query may enter here."""
    _validate(history.frames,history.past,history.forecasts)
    return Events(history.past.reshape(len(history.frames),5,10),history.frames.diff(dim=1),
                  history.forecasts-history.frames[:,:5])


def _normal(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x/torch.maximum(scale,x.norm(dim=-1,keepdim=True)/3.)


@dataclass(frozen=True)
class Units:
    action: torch.Tensor
    actual: torch.Tensor
    forecast: torch.Tensor

    @classmethod
    def fit(cls, prefix: Prefix) -> Units:
        """Estimate scalar lengths using only pre-query calibration histories."""
        return cls(*(x.square().sum(-1).mean().sqrt().clamp_min(1.e-10) for x in events(prefix)))

    def encode(self, prefix: Prefix) -> Events:
        return Events(*(_normal(x,s) for x,s in zip(events(prefix),(self.action,self.actual,self.forecast))))


def _keys(x: torch.Tensor, mode: str) -> torch.Tensor:
    kind = mode if mode in ("sum","swap","lag") else "ring"
    h = trace(x/sqrt(5.),kind)
    # Center at the unexcited unit pole. Never transport a camera intercept.
    return torch.cat((h[:,:,:-1],h[:,:,-1:]-1.),dim=-1)


def local_read(source: torch.Tensor, query: torch.Tensor, content: tuple[torch.Tensor,...],
               mode: str) -> tuple[torch.Tensor,...]:
    """Five measured pairs per row. Return Hᵀ(I+HHᵀ)⁻¹Y evaluated at the final query key."""
    _validate(source,query,*content)
    _check(mode in FITS and mode!="none" and source.ndim==3 and source.shape[1]==5
           and source.shape==query.shape and len(content)>0
           and all(x.ndim==3 and x.shape[:2]==source.shape[:2] for x in content),
           "Expected five matching support and query events")
    if mode=="single":
        source = torch.cat((torch.zeros_like(source[:,:4]),source[:,4:]),1)
        content = tuple(torch.cat((torch.zeros_like(v[:,:4]),v[:,4:]),1) for v in content)
    h = _keys(source,mode)
    q = _keys(query,"ring" if mode=="swap" else mode)[:,-1:]
    if mode in ("latest","single"):
        h = h[:,-1:]
    gram = h@h.transpose(1,2) + torch.eye(h.size(1),dtype=h.dtype,device=h.device)
    alpha = torch.linalg.solve(gram,h@q.transpose(1,2)).transpose(1,2)
    return tuple((alpha@v.cumsum(1)[:,-h.size(1):])[:,0] for v in content)


def policy_evidence(prefix: Prefix, goal: torch.Tensor, units: Units, mode: str) -> tuple:
    """Predict commands from a target image. No future command or rollout is accepted."""
    _validate(prefix.frames,goal)
    current = prefix.frames[:,-1]
    _check(goal.shape==current.shape,"Expected one target per history")
    u,v,p = units.encode(prefix)
    query = _normal(((goal-current)/5.)[:,None],units.actual).expand_as(v)
    values = (u,) if mode in ("no_jepa","unmeasured") else (u,p-v)
    return local_read(p if mode=="unmeasured" else v,query,values,mode)


def forecast_evidence(prefix: Prefix, executed: torch.Tensor, rollout: torch.Tensor,
                      units: Units, mode: str) -> tuple:
    """Forecast a visual change given [B,25,2] requests and their causal [B,5,D] rollout."""
    _validate(prefix.frames,executed,rollout)
    _check(executed.shape==prefix.past.shape and rollout.shape==prefix.forecasts.shape,
           "Missing executed blocks or conditional rollout")
    u,v,p = units.encode(prefix)
    actions = _normal(executed.reshape_as(u),units.action)
    changes = torch.cat((prefix.frames[:,5:],rollout),1).diff(dim=1)
    predicted = _normal(changes,units.forecast)
    def joint(a,b):
        return a if mode=="no_jepa" else torch.cat((a,b),dim=2)/sqrt(2.)
    return local_read(joint(u,p),joint(actions,predicted),(p if mode=="unmeasured" else v,),mode)


def _pack(cols: tuple, scales: tuple) -> torch.Tensor:
    _check(len(cols)==len(scales)>0, "Missing feature group")
    return torch.cat([s.apply(x) for s,x in zip(scales,cols)],dim=1)/sqrt(len(cols))


class _Readout:
    """Block Cholesky update for a sum of the direct kernel and a linear memory kernel."""

    def __init__(self, direct: torch.Tensor, evidence: tuple, labels: torch.Tensor):
        _validate(direct,labels,*evidence)
        _check(len(direct)==len(labels) and labels.ndim==2, "Mismatched support labels")
        self.scales = tuple(Standardizer.fit(x) for x in evidence)
        self.x = direct
        self.m = self.transform(evidence)
        self.center = labels.mean(0)
        self.y = labels-self.center
        self.r = self.factor(self.gram(direct,self.m))
        self.beta = torch.cholesky_solve(self.y,self.r)
        self.initial = self.beta.clone()
        self.pending = None

    def transform(self, evidence: tuple) -> torch.Tensor:
        if not self.scales:
            _check(not evidence,"No memory expected")
            return self.x[:,:0]
        return _pack(evidence,self.scales)

    @staticmethod
    def factor(a: torch.Tensor) -> torch.Tensor:
        a.diagonal().add_(REGULARIZATION)
        return torch.linalg.cholesky(a)

    def gram(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return kernel(x,self.x) + GAIN*(h@self.m.T)

    def evaluate(self, x: torch.Tensor, evidence: tuple, probes: dict) -> dict:
        _check(self.pending is None,"Update the submitted block before taking another")
        m = self.transform(evidence) if self.scales else x[:,:0]
        cross = self.gram(x,m)
        result = dict(online=cross@self.beta+self.center)
        if probes:
            result["frozen"] = cross[:,:len(self.initial)]@self.initial+self.center
            result["off"] = kernel(x,self.x)@self.beta+self.center
            for name,terms in probes.items():
                result[name] = self.gram(x,self.transform(terms))@self.beta+self.center
        self.pending = x,m,cross
        return result

    def update(self, label: torch.Tensor) -> None:
        _check(self.pending is not None, "Nothing to update")
        x,m,cross = self.pending
        _validate(x,label)
        _check(label.shape==(len(x),self.y.size(1)), "Wrong target block")
        q = torch.linalg.solve_triangular(self.r,cross.T,upper=False).T
        t = self.factor(kernel(x,x)+GAIN*(m@m.T)-q@q.T)
        self.r = torch.cat((torch.cat((self.r,torch.zeros_like(q.T)),1),torch.cat((q,t),1)),0)
        self.x = torch.cat((self.x,x))
        self.m = torch.cat((self.m,m))
        self.y = torch.cat((self.y,label-self.center))
        self.beta = torch.cholesky_solve(self.y,self.r)
        self.pending = None

    @property
    def nbytes(self) -> int:
        state = [self.x,self.m,self.center,self.y,self.r,self.beta,self.initial]
        state.extend(v for s in self.scales for v in (s.mean,s.scale))
        if self.pending is not None:
            state.extend(self.pending)
        return sum(t.numel()*t.element_size() for t in state)


class AssociationHead:
    """A single independent policy or prediction head, updated after the whole block.

    Inputs use double precision; labels have shape [B,50] (policy, bounded
    for fitting only) or [B,D] (vision, absolute next observation).
    """

    def __init__(self, kind: str, prefix: Prefix, query: tuple, targets: torch.Tensor):
        _check(kind in ("policy","f25"),"Unknown head")
        self.kind = kind
        self.units = Units.fit(prefix)
        terms = self._terms(prefix,query)
        self.scales = tuple(Standardizer.fit(x) for x in terms)
        x = _pack(terms,self.scales)
        current = prefix.frames[:,5]
        self.width = 50 if kind=="policy" else current.size(1)
        _check(targets.shape==(len(current),self.width),"Invalid support")
        self.readouts = {}
        for mode in (*FITS,"absolute"):
            y = targets if kind=="policy" or mode=="absolute" else targets-current
            self.readouts[mode] = _Readout(x,self._memory(prefix,query,mode),y)
        self.index = 0
        self.current = None

    def _terms(self, prefix: Prefix, query: tuple) -> tuple:
        _check(len(query)==(1 if self.kind=="policy" else 2), "Wrong query information")
        _validate(prefix.frames,*query)
        if self.kind=="policy":
            return prefix.policy(query[0])
        actions,rollout = query
        _check(actions.shape==prefix.past.shape and rollout.shape==prefix.forecasts.shape,
               "Expected exactly 25 actions and five causal predictions")
        return prefix.prediction(actions,rollout[:,-1])

    def _memory(self, prefix: Prefix, query: tuple, mode: str) -> tuple:
        if mode in ("none","absolute"):
            return ()
        if self.kind=="policy":
            return policy_evidence(prefix,*query,self.units,mode)
        return forecast_evidence(prefix,*query,self.units,mode)

    def submit(self, index: int, prefix: Prefix, *query: torch.Tensor) -> dict[str,torch.Tensor]:
        """Submit every intervention without reading any outcome from this batch."""
        _check(self.index==index and self.current is None,"Stale, duplicate or unclosed block")
        x = _pack(self._terms(prefix,query),self.scales)
        memory = {k:self._memory(prefix,query,k) for k in self.readouts}
        results = {}
        for mode,reader in self.readouts.items():
            probes = dict(reorder=memory["swap"],reset=memory["single"]) if mode=="ring" else {}
            y = reader.evaluate(x,memory[mode],probes)
            for k,v in y.items():
                key = mode if k=="online" else k
                results[key] = v+prefix.frames[:,5] if self.kind=="f25" and key!="absolute" else v
        self.current = prefix.frames[:,5].clone()
        return {k:results[k] for k in MODES}

    def reveal(self, index: int, targets: torch.Tensor) -> None:
        """Update once with the just submitted rows, leaving earlier outputs immutable."""
        _check(self.index==index and self.current is not None, "Missing or repeated reveal")
        _validate(self.current,targets)
        _check(targets.shape==(len(self.current),self.width),"Misaligned outcome")
        for mode,reader in self.readouts.items():
            y = targets if self.kind=="policy" or mode=="absolute" else targets-self.current
            reader.update(y)
        self.current = None
        self.index += 1

    @property
    def primary_bytes(self) -> int:
        scales = sum(s.mean.numel()+s.scale.numel() for s in self.scales)
        return self.readouts["ring"].nbytes + 8*(3+scales)

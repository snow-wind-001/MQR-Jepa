"""Predict action-dependent native success after one measured JEPA innovation.

This is an optional readout. No weights of the upstream actor or encoder change.
The readout weights use earlier labelled simulator runs. The within-episode
update uses one image and the forecast of the action sequence actually issued.
"""
from __future__ import annotations

from math import sqrt
from typing import NamedTuple

import torch
from torch import nn

from . import directional_memory as nominal
from .zero_fusion import apply_cyclic_givens

KINDS = ("ring", "static", "constant", "plane", "sum", "last", "gru", "fifo", "commands", "history")
TESTS = ("frozen", "negative", "swap", "reset", "mismatch")
WIDTH = 16
FLOOR = .01
MARGIN = .01


class Events(NamedTuple):
    """Nominal Direct features [N,5,4D+12] and full candidate deltas [N,A,5,5D]."""
    base: torch.Tensor
    delta: torch.Tensor


class Support(NamedTuple):
    """Features for the five issued blocks, plus seven basis-independent innovation statistics."""
    issued: torch.Tensor
    evidence: torch.Tensor


class Response(NamedTuple):
    probability: torch.Tensor
    initial: torch.Tensor
    beta: torch.Tensor
    adjustment: torch.Tensor


def evidence(end: torch.Tensor, observed: torch.Tensor, goal: torch.Tensor,
             predicted: torch.Tensor) -> torch.Tensor:
    """Project e=z25-p5 on the new goal and five nominal increments, in one JEPA coordinate frame."""
    if (end.ndim!=2 or observed.shape!=goal.shape or end.shape!=goal.shape
            or predicted.shape!=(len(end),5,end.size(1)) or not end.size(1)
            or not end.is_floating_point() or any(t.device!=end.device or t.dtype!=end.dtype
                or not torch.isfinite(t).all() for t in (end,observed,goal,predicted))):
        raise ValueError("Need aligned [N,Z] images and [N,5,Z] forecasts")
    diff = observed-end
    path = torch.cat((observed[:,None],predicted),1)
    basis = torch.cat(((goal-observed)[:,None],path.diff(dim=1)),1)
    energy = diff.square().mean(-1,keepdim=True)
    scale = ((energy+FLOOR)*(basis.square().mean(-1)+FLOOR)).sqrt()
    return torch.cat(((basis*diff[:,None]).mean(-1)/scale,energy.log1p()),-1)


def events(start: torch.Tensor, goal: torch.Tensor, path: torch.Tensor, history: torch.Tensor,
           requests: torch.Tensor) -> Events:
    """Use only the nominal world rollout, together with the proposed standardized [N,A,5,5D] commands."""
    if (requests.ndim!=4 or not requests.size(1) or requests.shape[0]!=len(start)
            or history.ndim!=3 or requests.shape[2:]!=(5,5*history.size(2))
            or not torch.isfinite(requests).all()):
        raise ValueError("Malformed command alternatives")
    x = nominal.features(start,goal,path,requests[:,0],history)
    return Events(x,(requests-requests[:,:1])/nominal.AMPLITUDE)


def similarity(key: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Fit a ridge map on one support slot. The returned [N,A] coefficients multiply its innovation."""
    if key.ndim!=2 or queries.ndim!=3 or queries.shape[::2]!=key.shape or not key.size(1):
        raise ValueError("Expected aligned support and candidate states")
    return (key[:,None]*queries).sum(-1)/(key.size(-1)+key.square().sum(-1,keepdim=True))


def initial(events: torch.Tensor) -> torch.Tensor:
    h = torch.zeros_like(events[:,0])
    h[:,::2] = sqrt(2.)
    return h


def rotate(h: torch.Tensor, code: torch.Tensor, plane: bool) -> torch.Tensor:
    """Apply the interleaved rotation, or two rotations of the very same pairs."""
    left,right = (.65*code).chunk(2,dim=-1)
    if plane:
        left,right = left+right,torch.zeros_like(right)
    return apply_cyclic_givens(h,left,right)


class ReturnMemory(nn.Module):
    """Five-block value estimator with a separate factored write per trajectory.

    All state is passed by value. A query never updates the support of any
    other candidate or episode. No slot identity or elapsed time is needed.
    """
    def __init__(self, kind: str, d: int):
        super().__init__()
        if kind not in KINDS or d not in (2,5):
            raise ValueError("Unknown return model or action width")
        self.kind, self.d = kind,d
        f = 4*d+nominal.VISUAL
        self.register_buffer("mean",torch.zeros(f))
        self.register_buffer("scale",torch.ones(f))
        if kind=="history":
            self.cache = nn.Linear(5*(f+5*d),WIDTH)
        else:
            self.event = nn.Linear(f,WIDTH)
            self.alternative = nn.Linear(5*d,WIDTH,bias=False)
            self.interaction = nn.Linear(f,WIDTH)
            if kind=="gru":
                self.gru = nn.GRUCell(WIDTH,WIDTH)
            if kind=="fifo":
                self.cache = nn.Linear(5*WIDTH,WIDTH)
        self.value = nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,1))
        if kind not in ("commands","static"):
            self.read = nn.Linear(WIDTH,7)

    @torch.no_grad()
    def standardize(self, x: torch.Tensor) -> None:
        """Fit on nominal training features only, never incorporating a held-out episode."""
        if (x.ndim!=3 or x.shape[1:]!=(5,self.mean.numel()) or not len(x)
                or not torch.isfinite(x).all()):
            raise ValueError("Invalid nominal fit features")
        self.mean.copy_(x.mean((0,1)))
        self.scale.copy_(x.std((0,1),unbiased=False).clamp_min(.025))

    def encode(self, x: torch.Tensor, delta: torch.Tensor, change: str = "keep") -> torch.Tensor:
        """Return terminal state increments [N,A,16]. Only support writes can be intervened on."""
        n,a = delta.shape[:2]
        if (x.shape!=(n,5,len(self.mean)) or delta.shape!=(n,a,5,5*self.d) or not a
                or change not in ("keep","reset","swap","mismatch")):
            raise ValueError("Misaligned nominal and action paths")
        x = ((x-self.mean)/self.scale).clamp(-5.,5.)
        if self.kind=="commands":
            x = torch.cat((x[...,:4*self.d],torch.zeros_like(x[...,4*self.d:])),2)
        if change=="mismatch":
            x = torch.cat((x[:,[0,2,1,3,4],:4*self.d],x[:,:,4*self.d:]),2)
        if self.kind=="history":
            features = torch.cat((x[:,None].expand(-1,a,-1,-1),delta),3)
            return torch.tanh(self.cache(features.flatten(2)))
        event = self.event(x)[:,None]
        interaction = 1.+self.interaction(x)[:,None].tanh()
        code = (event+self.alternative(delta)*interaction).tanh().reshape(n*a,5,WIDTH)
        if self.kind=="fifo":
            h = torch.tanh(self.cache(code.flatten(1)))
        elif self.kind=="last":
            h = code[:,-1]
        elif self.kind=="sum":
            h = code.sum(1)/sqrt(5.)
        elif self.kind=="gru":
            h = torch.zeros_like(code[:,0])
            for u in code.unbind(1):
                h = self.gru(u,h)
        else:
            origin = initial(code)
            h = origin
            for i in ((0,2,1,3,4) if change=="swap" else range(5)):
                h = rotate(origin if change=="reset" else h,code[:,i],self.kind=="plane")
            h = h-origin
        return h.reshape(n,a,WIDTH)

    def forward(self, query: Events, support: Support | None = None, change: str = "keep") -> Response:
        if change!="keep" and (self.kind!="ring" or change not in TESTS):
            raise ValueError("Interventions apply only to the fixed primary model")
        if support is not None and (support.issued.shape!=query.base.shape
                or support.evidence.shape!=(len(query.base),7)):
            raise ValueError("Each query requires its own support")
        h = self.encode(*query)
        logits = self.value(h).squeeze(-1)
        beta = torch.zeros_like(logits)
        adjustment = torch.zeros_like(logits)
        if support is not None and change!="frozen" and self.kind not in ("commands","static"):
            if self.kind in ("constant","history"):
                beta = beta + (.5 if self.kind=="constant" else 1.)
            else:
                delta = torch.zeros_like(query.delta[:,:1])
                mode = change if change in ("swap","reset","mismatch") else "keep"
                key = self.encode(support.issued,delta,mode)[:,0]
                beta = similarity(key,h)
            evidence = support.evidence
            if change=="negative":
                # Reverse the innovation vector; its measured length is unchanged.
                evidence = torch.cat((-evidence[:,:6],evidence[:,6:]),-1)
            correction = (self.read(h).tanh()*evidence[:,None]).sum(-1)
            adjustment = beta*correction
        return Response((logits+adjustment).sigmoid(),logits.sigmoid(),beta,adjustment)


def loss(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Brier score plus candidate-versus-nominal first differences over all five labelled plans."""
    if p.shape!=y.shape or p.ndim!=2 or p.size(1)!=5:
        raise ValueError("Expected the same five hypotheses and observed outcomes")
    if not p.numel():
        return p.sum()
    e = p-y.to(p)
    return e.square().mean()+2.*(e[:,1:]-e[:,:1]).square().mean()


def select(p: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    """Select at most one revision using [seed,source,candidate] values; ties favour the earlier slot."""
    if (p.ndim!=3 or p.size(-1)!=5 or p.size(0)!=3 or not torch.isfinite(p).all()
            or ((p<0.)|(p>1.)).any() or not p.is_floating_point()):
        raise ValueError("Three complete probability predictions are required")
    if not p.size(1):
        return p.new_empty(0,dtype=torch.long),p.new_empty(0,5)
    gains = p[:,:,1:]-p[:,:,:1]
    utility = gains.mean(0)-gains.std(0,unbiased=False)-MARGIN
    scores = torch.cat((torch.zeros_like(utility[:,:1]),utility),1)
    return scores.argmax(-1),scores

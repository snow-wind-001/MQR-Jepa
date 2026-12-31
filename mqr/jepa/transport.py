"""Past-only orthogonal transport of JEPA motions with a paired online response.

All examples are rows. A visual displacement is in the camera frame, or in
a per-window frame transported by the five completed JEPA predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .recording_memory import Prefix, Standardizer

FITS = ("ring", "none", "last", "swap", "sum", "persistence")
EXTRA = ("separate", "none_separate", "off", "reorder", "frozen", "prior")
MODES = FITS + EXTRA
WIDTH = 50
FLOOR = 1.e-10


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _finite(*values: torch.Tensor) -> None:
    _check(all(a.dtype == torch.float64 and a.numel() > 0 and a.device == values[0].device
               and torch.isfinite(a).all() for a in values), "Expected finite FP64 tensors on one device")


def _dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left*right).sum(-1, keepdim=True)


def _area2(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (_dot(p,p)*_dot(v,v)-_dot(p,v).square()).clamp_min(0.)


def rotate(x: torch.Tensor, p: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply a rank-two special orthogonal update to [batch,dim] rows or [batch,n,dim]."""
    _check(p.ndim == 2 and v.shape == p.shape and x.ndim in (2,3) and
           x.shape[0] == p.shape[0] and x.shape[-1] == p.shape[1], "Mismatched rotation axes")
    if x.ndim == 3:
        p,v = p[:,None],v[:,None]
    r = (1.+_area2(p,v)).sqrt()

    def skew(y):
        return v*_dot(p,y)-p*_dot(v,y)

    a = skew(x)
    return x + (-a if inverse else a)/r + skew(a)/(r*(1.+r))


def pooled(x: torch.Tensor, p: torch.Tensor, v: torch.Tensor, inverse: bool) -> torch.Tensor:
    """Apply exp(sum log(R_i)) via a basis with at most ten columns."""
    length = _area2(p,v).sqrt()
    weight = torch.where(length>0., length.atan()/length.clamp_min(1.e-150), torch.ones_like(length))
    basis, factor = torch.linalg.qr(torch.cat((p,v),1).transpose(1,2), mode="reduced")
    n = p.shape[1]
    d = (factor[:,:,n:]*weight.transpose(1,2))@factor[:,:,:n].transpose(1,2)
    skew = d-d.transpose(1,2)
    q = torch.matrix_exp(-skew if inverse else skew)
    y = x[:,None] if x.ndim==2 else x
    coords = y@basis
    z = y+(coords@q.transpose(1,2)-coords)@basis.transpose(1,2)
    return z[:,0] if x.ndim==2 else z


class Events(NamedTuple):
    """Five normalized and completed predictor/observation increments, [B,5,D]."""
    forecast: torch.Tensor
    actual: torch.Tensor

    def apply(self, x: torch.Tensor, mode: str = "ring", *, inverse: bool = False) -> torch.Tensor:
        p,v = self
        _finite(p,v,x)
        _check(p.ndim==3 and p.shape==v.shape and p.shape[1]==5 and x.ndim in (2,3)
               and x.shape[0]==len(p) and x.shape[-1]==p.shape[2], "Expected five completed transitions")
        if mode=="none":
            return x
        if mode=="sum":
            return pooled(x,p,v,inverse)
        _check(mode in FITS or mode=="reverse", "Unregistered memory intervention")
        ids = (0,1,2,3,4)
        if mode=="last":
            ids = (4,)
        elif mode=="swap":
            ids = (0,2,1,3,4)
        elif mode=="reverse":
            ids = ids[::-1]
        elif mode=="persistence":
            p = torch.cat((torch.zeros_like(v[:,:1]),v[:,:4]),1)
        for i in ids[::-1] if inverse else ids:
            x = rotate(x,p[:,i],v[:,i],inverse)
        return x


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.square().sum(-1).mean().sqrt().clamp_min(FLOOR)


def _context(prefix: Prefix) -> tuple:
    return (prefix.frames[:,-1], prefix.past[:,-5:].flatten(1), prefix.past[:,-1],
            prefix.frames[:,-1]-prefix.frames[:,-2])


def _clip(u: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    peak = u.norm(dim=2).amax(dim=1)
    return u*(cap/peak.clamp_min(cap))[:,None,None]


class Inputs(NamedTuple):
    x: torch.Tensor
    events: Events
    current: torch.Tensor


@dataclass(frozen=True)
class Scales:
    context: tuple[Standardizer,...]
    command: torch.Tensor
    change: torch.Tensor
    prediction: torch.Tensor
    observed: torch.Tensor
    cap: torch.Tensor

    @classmethod
    def fit(cls, prefix: Prefix, u: torch.Tensor, target: torch.Tensor) -> Scales:
        """Freeze all units on the support block only."""
        _finite(prefix.frames,prefix.forecasts,prefix.past,u,target)
        _check(u.shape==prefix.past.shape and target.shape==prefix.frames[:,-1].shape,
               "Wrong calibration rows")
        peaks = u.norm(dim=2).amax(dim=1)
        mid = peaks.quantile(.5)
        cap = (mid+6.*1.4826*(peaks-mid).abs().quantile(.5)).clamp_min(FLOOR)
        return cls(tuple(Standardizer.fit(term) for term in _context(prefix)),
                   _norm(_clip(u,cap).flatten(1)), _norm(target-prefix.frames[:,-1]),
                   _norm(prefix.forecasts-prefix.frames[:,:-1]),_norm(prefix.frames.diff(dim=1)),cap)

    def encode(self, prefix: Prefix) -> Inputs:
        _finite(prefix.frames,prefix.forecasts,prefix.past,self.command)
        z = prefix.frames
        _check(z.shape[-1]==len(self.context[0].mean), "Changed encoder")
        terms = [s.apply(term) for s,term in zip(self.context,_context(prefix),strict=True)]
        features = torch.cat([z.new_ones(len(z),1),*terms],1)
        events = Events((prefix.forecasts-z[:,:-1])/self.prediction, z.diff(dim=1)/self.observed)
        return Inputs(features,events,z[:,-1].clone())

    def tensors(self) -> tuple:
        return (*[t for term in self.context for t in (term.mean,term.scale)],
                self.command,self.change,self.prediction,self.observed,self.cap)


class Head(NamedTuple):
    mean: torch.Tensor
    forward: torch.Tensor
    backward: torch.Tensor


def response(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Solve AW + WB = 2C using two symmetric positive definite eigensystems."""
    _finite(a,b,c)
    _check(c.ndim==2 and a.shape==(len(c),len(c)) and b.shape==(c.size(1),c.size(1))
           and torch.allclose(a,a.T,rtol=0.,atol=1.e-10)
           and torch.allclose(b,b.T,rtol=0.,atol=1.e-10), "Expected two symmetric covariances")
    left,u = torch.linalg.eigh(a)
    right,v = torch.linalg.eigh(b)
    _check(left[0]>0. and right[0]>0., "Need a positive ridge on both sides")
    w = u@((2.*(u.T@c@v))/(left[:,None]+right[None,:]))@v.T
    _check((a@w+w@b-2.*c).norm() <= 1.e-9*(1.+c.norm()), "Sylvester equation residual too large")
    return w


def regress(gram: torch.Tensor, context: int, separate: bool = False) -> Head:
    """Use only the prefix Gram of [context, normalized 50 commands, aligned visual change]."""
    _finite(gram)
    _check(gram.ndim==2 and gram.size(0)==gram.size(1)>context+WIDTH and context>0
           and torch.allclose(gram,gram.T,rtol=0.,atol=1.e-9), "Bad sufficient statistic")
    eye = torch.eye(len(gram),device=gram.device,dtype=gram.dtype)
    xy = gram[:context,context:]
    mean = torch.linalg.solve((gram+eye)[:context,:context],xy)
    # Residual cross-products, excluding the penalty paid by the contextual means.
    block = (gram+eye)[context:,context:]-xy.T@mean-mean.T@mean
    block = .5*(block+block.T)
    a,b,c = block[:WIDTH,:WIDTH],block[WIDTH:,WIDTH:],block[:WIDTH,WIDTH:]
    if separate:
        return Head(mean,torch.linalg.solve(a,c),torch.linalg.solve(b,c.T))
    w = response(a,b,c)
    return Head(mean,w,w.T)


def statistic(data: Inputs, u: torch.Tensor, terminal: torch.Tensor, units: Scales, mode: str) -> torch.Tensor:
    """Sufficient statistic constructed only after both predictions have been committed."""
    _finite(data.current,u,terminal)
    _check(u.shape==(len(data.current),25,2) and terminal.shape==data.current.shape and mode in FITS,
           "Incomplete exposure or unknown fit")
    y = data.events.apply((terminal-data.current)/units.change,mode,inverse=True)
    a = _clip(u,units.cap).flatten(1)/units.command
    row = torch.cat((data.x,a,y),1)
    return row.T@row


def aliases(name: str) -> tuple[str,str]:
    """Separate the parameter snapshot from the rotation used for this prediction."""
    _check(name in MODES,"Unknown response head")
    frame = {"off":"none","reorder":"swap","separate":"ring","none_separate":"none",
             "frozen":"ring","prior":"ring"}.get(name,name)
    return ("ring" if name in ("off","reorder","prior") else name),frame


class Transport:
    """Fixed-size learner. Each batch must submit inverse, then forward, before learning."""

    @torch.no_grad()
    def __init__(self, prefix: Prefix, commands: torch.Tensor, terminal: torch.Tensor):
        self.units = Scales.fit(prefix,commands,terminal)
        data = self.units.encode(prefix)
        self.rows = len(data.x)
        self.nx = data.x.shape[1]
        self.grams = {k:statistic(data,commands,terminal,self.units,k) for k in FITS}
        self.heads = self._fit()
        self.heads["frozen"] = self.heads["ring"]
        self.batch = 0
        self.pending: Inputs | None = None
        self.executed: torch.Tensor | None = None

    def _fit(self) -> dict[str, Head]:
        params = {k:regress(self.grams[k],self.nx) for k in FITS}
        for name,key in (("separate","ring"),("none_separate","none")):
            params[name] = regress(self.grams[key],self.nx,True)
        return params

    @property
    def nbytes(self) -> dict:
        """Numbers for just the main model. The reverse cross map shares the forward tensor."""
        def size(*values):
            return sum(x.numel()*x.element_size() for x in values)
        head = self.heads["ring"]
        return dict(support_scales=size(*self.units.tensors()),gram=size(self.grams["ring"]),
                    coefficients=size(head.mean,head.forward),
                    event_bytes_per_row=10*head.forward.size(1)*head.forward.element_size())

    @torch.no_grad()
    def plan(self, index: int, prefix: Prefix, goal: torch.Tensor) -> dict[str,torch.Tensor]:
        """Return proposed [B,25,2] actions. Do not retain the goal or proposals."""
        _check(self.batch==index and self.pending is None and self.executed is None,"Bad inverse order")
        data = self.units.encode(prefix)
        _finite(data.current,goal)
        _check(data.current.shape==goal.shape,"Goal mismatch")
        output = {}
        for key in MODES:
            name,frame = aliases(key)
            head = self.heads[name]
            a,b = (data.x@head.mean).split([WIDTH,data.current.size(1)],dim=1)
            if key!="prior":
                y = data.events.apply((goal-data.current)/self.units.change,frame,inverse=True)
                a = a+(y-b)@head.backward
            output[key] = (a*self.units.command).reshape(-1,25,2)
        _finite(*output.values())
        self.pending = data
        return output

    @torch.no_grad()
    def predict(self, index: int, commands: torch.Tensor) -> dict[str,torch.Tensor]:
        """Forecast [B,D] under actual, unclipped 25-step commands. No goal input."""
        data = self.pending
        _check(index==self.batch and data is not None and self.executed is None, "Bad forward order")
        _finite(data.current, commands)
        _check(commands.shape==(len(data.current),25,2), "Missing actual sequence")
        output = {}
        u = commands.flatten(1)/self.units.command
        for key in MODES:
            name,frame = aliases(key)
            head = self.heads[name]
            a,b = (data.x@head.mean).split([WIDTH,data.current.size(1)],dim=1)
            if key!="prior":
                b = b+(u-a)@head.forward
            output[key] = data.current+self.units.change*data.events.apply(b,frame)
        _finite(*output.values())
        self.executed = commands.clone()
        return output

    @torch.no_grad()
    def update(self, index: int, terminal: torch.Tensor) -> None:
        """Apply one complete batch after the terminal observation is released."""
        _check(index==self.batch and self.pending is not None and self.executed is not None,
               "Both submissions must precede update")
        delta = {k:statistic(self.pending,self.executed,terminal,self.units,k) for k in FITS}
        self.grams = {k:self.grams[k]+dx for k,dx in delta.items()}
        self.heads = {**self._fit(),"frozen":self.heads["frozen"]}
        self.rows += len(terminal)
        self.batch += 1
        self.pending = self.executed = None

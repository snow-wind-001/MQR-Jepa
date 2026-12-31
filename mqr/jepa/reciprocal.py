"""A two-column orthogonal memory shared by observation prediction and command inference.

Rows are examples. Joint regression uses a fixed-size sufficient statistic. Only
the prefix and a desired visual code are inputs to the inverse controller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .recording_memory import Prefix, Standardizer

MODES = ("ring", "none", "sum", "ema", "last", "swap", "observed", "forecast")
INTERVENTIONS = ("off", "reorder", "frozen")
COMMANDS = 25
WIDTH = 2*COMMANDS


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _require(*tensors: torch.Tensor) -> None:
    _check(all(t.dtype == torch.float64 and t.device == tensors[0].device and
               t.numel() and torch.isfinite(t).all() for t in tensors), "Require finite FP64 data on one device")


def _magnitude(x: torch.Tensor) -> torch.Tensor:
    return x.square().sum(-1).mean().sqrt().clamp_min(1.e-10)


def _unit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / torch.where(length > 0, length, torch.ones_like(length)), length


def write(state: torch.Tensor, response: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """Apply one rank-two rotation to [B,D+2,2] without a [B,D+2,D+2] matrix."""
    _check(response.ndim == 2 and response.shape[1] > 0 and command.shape == (len(response),2)
           and state.shape == (len(response),response.shape[1]+2,2), "Mismatched response and action")
    _require(state,response,command)
    v, a = _unit(response)
    u, b = _unit(command)
    angle = torch.atan(a*b)
    c, s = angle.cos(), angle.sin()
    top, bottom = state[:,:-2], state[:,-2:]
    y = (v[:,:,None]*top).sum(1)
    x = (u[:,:,None]*bottom).sum(1)
    z = top + v[:,:,None]*((c-1.)*y+s*x)[:,None]
    motor = bottom + u[:,:,None]*((c-1.)*x-s*y)[:,None]
    return torch.cat((z,motor),dim=1)


def memory(visual: torch.Tensor, motor: torch.Tensor, mode: str) -> tuple[torch.Tensor,torch.Tensor]:
    """Return [B,D,2] cross block and maximum two-column Gram error (zero for non-ring controls)."""
    _check(mode in MODES and visual.ndim==3 and visual.shape[1]==5 and
           motor.shape==(len(visual),5,2), "Expected five chronological events")
    _require(visual,motor)
    n,_,d = visual.shape
    eye = torch.eye(2,dtype=visual.dtype,device=visual.device)
    h = torch.cat((visual.new_zeros(n,d,2),eye.expand(n,2,2)),1)
    if mode == "none":
        return h[:,:-2], visual.new_zeros(())
    if mode in ("sum","ema","last"):
        y = h[:,:-2].clone()
        for i in range(4 if mode=="last" else 0,5):
            y = (.5 if mode=="ema" else 1.)*y + write(h,visual[:,i],motor[:,i])[:,:-2]
        return y,visual.new_zeros(())
    for i in ((0,2,1,3,4) if mode=="swap" else range(5)):
        h = write(h,visual[:,i],motor[:,i])
    gram = (h.transpose(-1,-2)@h-eye).abs().max()
    return h[:,:-2].contiguous(),gram


def _past(prefix: Prefix) -> tuple[torch.Tensor,...]:
    return prefix.frames[:,-1],prefix.past[:,-5:].flatten(1),prefix.past[:,-1]


def _response(prefix: Prefix, mode: str) -> tuple[torch.Tensor,torch.Tensor]:
    action = prefix.past.reshape(-1,5,5,2).sum(2)
    if mode=="observed":
        return prefix.frames.diff(dim=1),action
    if mode=="forecast":
        return prefix.forecasts-prefix.frames[:,:-1],action
    return prefix.frames[:,1:]-prefix.forecasts,action


class Input(NamedTuple):
    context: torch.Tensor
    h: torch.Tensor
    current: torch.Tensor


@dataclass(frozen=True)
class Units:
    """Support-only scales and the deployed motion units."""
    terms: tuple[Standardizer,...]
    mean: torch.Tensor
    visual: torch.Tensor
    motor: torch.Tensor
    action: torch.Tensor
    change: torch.Tensor
    cap: torch.Tensor
    mode: str

    @classmethod
    def support(cls, prefix: Prefix, commands: torch.Tensor, target: torch.Tensor, mode: str) -> Units:
        _check(mode in MODES and commands.shape==prefix.past.shape and
               target.shape==prefix.frames[:,-1].shape, "Invalid calibration support")
        _require(prefix.frames,commands,target)
        terms = tuple(Standardizer.fit(t) for t in _past(prefix))
        peak = commands.norm(dim=-1).amax(1)
        center = peak.quantile(.5)
        cap = (center+6.*1.4826*(peak-center).abs().quantile(.5)).clamp_min(1.e-10)
        clipped = commands*(cap/peak.clamp_min(cap))[:,None,None]
        observations, actions = _response(prefix,mode)
        mean = observations.mean((0,1))
        return cls(terms,mean,_magnitude(observations-mean),_magnitude(actions),
                   _magnitude(clipped.flatten(1)),_magnitude(target-prefix.frames[:,-1]),cap,mode)

    def describe(self, prefix: Prefix, intervention: str = "keep") -> tuple[Input,torch.Tensor]:
        _check(intervention=="keep" or (self.mode=="ring" and intervention in ("off","reorder")),
               "Intervention is only defined on the main model")
        _require(prefix.frames, prefix.past, prefix.forecasts, self.mean)
        visual,motor = _response(prefix,self.mode)
        _check(visual.shape[2:]==self.mean.shape, "A different visual width")
        current = prefix.frames[:,-1]
        x = [current.new_ones((len(current),1))]
        x.extend(s.apply(t) for s,t in zip(self.terms,_past(prefix),strict=True))
        mode = {"off":"none","reorder":"swap"}.get(intervention,self.mode)
        h,err = memory((visual-self.mean)/self.visual,motor/self.motor,mode)
        return Input(torch.cat(x,1),h,current),err

    def actions(self, commands: torch.Tensor, training: bool) -> torch.Tensor:
        _check(commands.ndim==3 and commands.shape[1:]==(25,2), "One full command sequence required")
        _require(commands,self.action)
        if training:
            peak = commands.norm(dim=-1).amax(1)
            commands = commands*(self.cap/peak.clamp_min(self.cap))[:,None,None]
        return commands.flatten(1)/self.action

    @property
    def nbytes(self) -> int:
        data = [t for s in self.terms for t in (s.mean,s.scale)]
        return 8*(sum(t.numel() for t in data)+self.mean.numel()+5)


def _eye(a: torch.Tensor) -> torch.Tensor:
    return torch.eye(a.shape[-1],dtype=a.dtype,device=a.device)


def _spd(a: torch.Tensor) -> torch.Tensor:
    return (a+a.mT)*.5


def _regular(cov: torch.Tensor) -> torch.Tensor:
    return .5*_spd(cov)+(.5*cov.diagonal().mean()+1.e-6)*_eye(cov)


def _precision(cov: torch.Tensor) -> torch.Tensor:
    factor, flag = torch.linalg.cholesky_ex(cov)
    _check(not flag.item(), "Invalid residual covariance")
    return _spd(torch.cholesky_inverse(factor))


class Parameters(NamedTuple):
    action: torch.Tensor        # context → conditional prior, [c,50]
    mapping: torch.Tensor       # context,action → visual response, [c+50,d]
    gain: torch.Tensor          # response gain fitted from images only
    action_precision: torch.Tensor
    image_precision: torch.Tensor

    @property
    def nbytes(self) -> int:
        return 8*sum(v.numel() for v in self)


def fit(gram: torch.Tensor, rows: int, d: int) -> Parameters:
    """Estimate a shared forward/inverse linear Gaussian model from [x,U,y,H S U]."""
    c = d+13
    k = c+WIDTH
    _check(type(rows) is int and rows>0 and d>0 and gram.shape==(k+2*d,k+2*d),
           "Incomplete response statistics")
    _require(gram)
    _check(torch.allclose(gram,gram.T,atol=1.e-10,rtol=1.e-12) and (gram.diagonal()>=0).all()
           and abs(gram[0,0]-rows)<=1.e-8, "Invalid intercept count or moments")
    g = _spd(gram)
    a = torch.linalg.solve(g[:c,:c]+_eye(g[:c,:c]),g[:c,c:k])
    yy, hh = slice(k,k+d),slice(k+d,None)
    ridge = g[:k,:k]+_eye(g[:k,:k])
    left,right = torch.linalg.solve(ridge,g[:k,k:]).split(d,1)
    cross = g[hh,yy].trace()-(g[:k,hh]*left).sum()
    denom = 1.+g[hh,hh].trace()-(g[:k,hh]*right).sum()
    _check(denom>0, "Nonpositive response Schur complement")
    alpha = cross/denom
    b = left-alpha*right
    # Estimate residual covariance from the unpenalized observations.
    au = torch.cat((-a,_eye(g[c:k,c:k])),0)
    bv = torch.cat((-b,_eye(g[yy,yy]),-alpha*_eye(g[yy,yy])),0)
    uvar = _regular((au.T@g[:k,:k]@au)/rows)
    yvar = _regular((bv.T@g@bv)/rows)
    result = Parameters(a,b,alpha,_precision(uvar),_precision(yvar))
    _require(*result)
    return result


def _cross(data: Input, action: torch.Tensor) -> torch.Tensor:
    u = action.reshape(-1,25,2).sum(1)/5.
    return (data.h*u[:,None]).sum(-1)


def observe(data: Input, action: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gram for already revealed observations, independent of stream length."""
    _check(action.shape==(len(data.context),WIDTH) and y.shape==data.current.shape
           and data.h.shape==(*y.shape,2), "Different observation lengths")
    _require(data.context,action,y,data.h)
    matrix = torch.cat((data.context,action,y,_cross(data,action)),dim=1)
    return matrix.T@matrix


def infer(p: Parameters, x: Input, displacement: torch.Tensor) -> torch.Tensor:
    """Compute the posterior mean in command space [N,50]. No future command input."""
    _check(displacement.shape==x.current.shape, "One desired endpoint per plan")
    _require(x.context,displacement)
    prior = x.context@p.action
    mapping = p.mapping[-WIDTH:] + p.gain*x.h.transpose(1,2).repeat(1,25,1)/5.
    predicted = x.context@p.mapping[:-WIDTH] + (prior[:,None]@mapping).squeeze(1)
    weighted = mapping@p.image_precision
    precision = _spd(p.action_precision+weighted@mapping.mT)
    rhs = weighted@(displacement-predicted).unsqueeze(2)
    return prior+torch.linalg.solve(precision,rhs).squeeze(-1)


def forecast(p: Parameters, x: Input, action: torch.Tensor) -> torch.Tensor:
    _check(action.shape==(len(x.context),WIDTH), "Wrong future action length")
    _require(x.context,action)
    return torch.cat((x.context,action),1)@p.mapping+p.gain*_cross(x,action)


class Response:
    """One fixed camera, one frozen encoder. Plan → forecast → update in that order."""

    @torch.no_grad()
    def __init__(self, prefix: Prefix, commands: torch.Tensor, target: torch.Tensor, mode: str = "ring"):
        self.units = Units.support(prefix,commands,target,mode)
        data,err = self.units.describe(prefix)
        _check(err<=1.e-12, "Lost column orthogonality in calibration")
        self._d = target.shape[1]
        self.rows = len(target)
        self.gram = observe(data,self.units.actions(commands,True),(target-data.current)/self.units.change)
        self.params = fit(self.gram,self.rows,self._d)
        self.batch = 0
        self._first = None
        self._second = None
        self._training_h = None

    @property
    def nbytes(self) -> dict[str,int]:
        return dict(units=self.units.nbytes,statistic=8*self.gram.numel(),solution=self.params.nbytes,
                    columns_per_window=8*2*(self._d+2))

    @torch.no_grad()
    def plan(self, batch: int, prefix: Prefix, goal: torch.Tensor, *, change: str = "keep") -> tuple:
        """Return [B,25,2] physical proposals, prior, and maximum column error. Do not call a robot."""
        _check(self._first is None and type(batch) is int and batch==self.batch, "Plan out of order")
        x,err = self.units.describe(prefix,change)
        _check(len(x.current)<=128 and err<=1.e-12 and goal.shape==x.current.shape, "Invalid planning data")
        _require(goal, x.current)
        training = x.h
        if change != "keep":
            raw, other = self.units.describe(prefix)
            _check(other <= 1.e-12, "Lost column orthogonality in update features")
            training, err = raw.h, torch.maximum(err,other)
        u = infer(self.params,x,(goal-x.current)/self.units.change)
        prior = x.context@self.params.action
        _require(u,prior)
        self._first = Input(*(v.clone() for v in x))
        self._training_h = self._first.h if change == "keep" else training.clone()
        return (u*self.units.action).reshape(-1,25,2), (prior*self.units.action).reshape(-1,25,2),err

    @torch.no_grad()
    def predict(self, batch: int, commands: torch.Tensor) -> torch.Tensor:
        """Return [B,D] forecast using the prior context plus only now-available actions."""
        _check(type(batch) is int and batch==self.batch and self._first is not None and self._second is None,
               "Missing commitment or duplicate forecast")
        x = self._first
        a = self.units.actions(commands,False)
        result = x.current+self.units.change*forecast(self.params,x,a)
        _require(result)
        self._second = self.units.actions(commands,True).clone()
        return result

    @torch.no_grad()
    def update(self, batch: int, actual: torch.Tensor, *, learn: bool = True) -> None:
        """Use the observed endpoint once. Intervened predictions must train on the unaltered prefix."""
        _check(type(batch) is int and batch==self.batch and self._second is not None
               and type(learn) is bool, "Missing forecast before update")
        x = self._first._replace(h=self._training_h)
        _check(actual.shape==x.current.shape,"Wrong observed endpoint")
        _require(actual,x.current)
        if learn:
            gram = self.gram+observe(x,self._second,(actual-x.current)/self.units.change)
            params = fit(gram,self.rows+len(actual),self._d)
            self.gram,self.params = gram,params
            self.rows += len(actual)
        self.batch += 1
        self._first = self._second = self._training_h = None

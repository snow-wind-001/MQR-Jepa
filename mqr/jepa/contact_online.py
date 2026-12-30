"""Batched online calibration of a frozen JEPA-conditioned contact forecast.

Each output is a residual in the initial object's image frame. Only own executed
paths and detectable t25 observations may update the sufficient statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn

from . import contact_path as cp
from .contact_schedule import Plan
from .zero_fusion import apply_cyclic_givens

WIDTH = cp.od.STATE_DIM
BASIC = ("bias", "current", "last", "sum", "ema", "fifo", "gru", "single")
EXTENDED = ("double", "swap", "plane", "area", "duplicate", "normalized")
CHALLENGERS = {"grow":"double", "restart":"single", "grow_area":"area", "grow_copy":"duplicate"}
GATED = (*CHALLENGERS, "preallocated")
ARMS = ("frozen", *BASIC, *EXTENDED, "once", "mismatch", *GATED)
DIM = {"bias":1, "current":5, "fifo":5+5*WIDTH,
       **{k:5+WIDTH for k in ("last","sum","ema","gru","single")},
       **{k:5+2*WIDTH for k in EXTENDED}}


def even(h: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent [B,2K] pairs by [B,K] angles."""
    x,y = h[:,0::2],h[:,1::2]
    c,s = angle.cos(),angle.sin()
    return torch.stack((x*c-y*s,x*s+y*c),dim=-1).flatten(1)


def loop(q: torch.Tensor, initial: torch.Tensor, plane: bool = False) -> torch.Tensor:
    """Close [B,T,D] by appending the initial vertex. Return [B,D] after the last edge.

    A palindromic split makes the negative edge exactly the inverse map in
    real arithmetic. A commuting control sees zero net angle on every plane.
    """
    if (q.ndim!=3 or q.size(1)<2 or q.size(2)%2 or q.size(2)==0 or not q.is_floating_point()
            or initial.shape!=(len(q),q.size(2)) or q.device!=initial.device or q.dtype!=initial.dtype):
        raise ValueError("Expected aligned even-dimensional vertices and initial states")
    h = initial
    for edge in (q.roll(-1,1)-q).unbind(1):
        e,o = edge.chunk(2,dim=-1)
        h = even(h,e+o) if plane else even(apply_cyclic_givens(h,.5*e,o),.5*e)
    return h


def signed_area(q: torch.Tensor) -> torch.Tensor:
    """Oriented polygon area of each adjacent cyclic channel pair in [B,T,D]."""
    v = q-q[:,:1]
    w = v.roll(-1,1)
    return .5*(v*w.roll(-1,2)-w*v.roll(-1,2)).sum(1)


class Encoding(NamedTuple):
    pose: torch.Tensor              # [B,4] frozen endpoint
    q: torch.Tensor                 # [B,5,48] same ordered input codes
    history: torch.Tensor           # [B,48] terminal state of original ring
    initial: torch.Tensor           # [B,48] unmodified initial state
    gru: torch.Tensor | None        # alternate frozen recurrent features


def encode(net: cp.od.ObjectDynamics, geom: torch.Tensor, dz: torch.Tensor,
           gru: cp.od.ObjectDynamics | None = None) -> Encoding:
    """Evaluate the original object forecast at a specified physical command path."""
    if net.mode != "ring" or net.training or (gru is not None and (gru.mode!="gru" or gru.training)):
        raise ValueError("Incorrect contact feature sources")
    value = net(geom,dz)
    alt = None if gru is None else gru(geom,dz).state[:,-1]
    return Encoding(value.pose[:,-1],value.q,value.state[:,-1],net.initial.expand(len(geom),-1),alt)


def features(x: Encoding, kind: str) -> torch.Tensor:
    """All five codes belong to the same action path. The common forecast already contains a ring."""
    if kind not in DIM:
        raise ValueError("Unknown online readout")
    constant = torch.ones_like(x.pose[:,:1])
    if kind == "bias":
        return constant
    shared = torch.cat((constant,x.pose*.5),1)
    if kind == "current":
        return shared
    q = x.q
    if kind=="fifo":
        return torch.cat((shared,q.flatten(1)/math.sqrt(5*WIDTH)),1)
    if kind=="last":
        h = q[:,-1]
    elif kind=="sum":
        h = q.mean(1)
    elif kind=="ema":
        h = (q*q.new_tensor([1.,2.,4.,8.,16.])[None,:,None]).sum(1)/31.
    elif kind=="gru":
        if x.gru is None:
            raise ValueError("Missing independent GRU")
        h = x.gru
    else:
        h = x.history-x.initial
    if kind in EXTENDED:
        if kind=="swap":
            q = q[:,[0,2,1,3,4]]
        if kind in ("duplicate","normalized"):
            if kind=="normalized":
                h = h/math.sqrt(2.)
            other = h
        else:
            other = signed_area(q) if kind=="area" else loop(q,x.initial,kind=="plane")-x.initial
        h = torch.cat((h,other),1)
    return torch.cat((shared,h/math.sqrt(WIDTH)),1)


@dataclass(frozen=True)
class Readout:
    kind: str
    weight: torch.Tensor

    def __post_init__(self) -> None:
        if self.kind not in DIM or self.weight.shape != (DIM[self.kind],4) or self.weight.requires_grad:
            raise ValueError("Incorrect frozen residual shape")

    def __call__(self, data: Encoding) -> torch.Tensor:
        return data.pose + features(data,self.kind)@self.weight


class Ridge:
    """Zero-centred ridge fit with identity precision. No replay buffer is retained."""

    def __init__(self, kind: str, device: torch.device | str):
        self.kind = kind
        self.gram = torch.eye(DIM[kind],dtype=torch.double,device=device)
        self.rhs = self.gram.new_zeros((DIM[kind],4))
        self.weight = torch.zeros_like(self.rhs)
        self.count = 0

    @torch.no_grad()
    def add(self, rows: torch.Tensor, target: torch.Tensor) -> None:
        if (rows.shape!=(len(target),len(self.gram)) or target.shape!=(len(rows),4)
                or any(v.dtype!=torch.double or v.device!=self.gram.device or not torch.isfinite(v).all()
                       for v in (rows,target))):
            raise ValueError("Invalid observed rows")
        if not len(rows):
            return
        gram = self.gram + rows.T@rows
        rhs = self.rhs + rows.T@target
        weight = torch.linalg.solve(gram,rhs)
        if not torch.isfinite(weight).all():
            raise ArithmeticError("Invalid posterior")
        self.gram,self.rhs,self.weight = gram,rhs,weight
        self.count += len(rows)

    def snapshot(self) -> Readout:
        # Updates replace all arrays rather than mutating a submitted policy.
        return Readout(self.kind,self.weight)

    def storage(self) -> int:
        return sum(t.numel()*t.element_size() for t in (self.gram,self.rhs,self.weight))


@dataclass(frozen=True)
class Proposal:
    """A single-use submission made before seeing outcomes for this batch."""
    data: Encoding
    base: torch.Tensor
    candidate: torch.Tensor | None
    deployed: torch.Tensor
    selected: str


class Stream:
    """One independent, ordered sequence of simultaneous episodes for one policy and weight."""

    def __init__(self, name: str, device: torch.device | str):
        if name not in ARMS:
            raise ValueError("Unexpected stream")
        self.name = name
        kind = ("single" if name in GATED else "bias" if name=="frozen" else
                "double" if name in ("once","mismatch") else name)
        self.base = Ridge(kind,device)
        self.candidate = Ridge("double",device) if name=="preallocated" else None
        self.streak = 0
        self.batches = 0
        self.pending: Proposal | None = None

    def snapshot(self) -> Readout:
        live = self.candidate if self.candidate is not None and self.streak>=2 else self.base
        return live.snapshot()

    def storage(self) -> int:
        return self.base.storage()+(self.candidate.storage() if self.candidate is not None else 0)

    @property
    def active(self) -> bool:
        return self.candidate is not None and self.streak>=2

    @torch.no_grad()
    def submit(self, data: Encoding) -> Proposal:
        if self.pending is not None or len(data.q)==0:
            raise RuntimeError("Empty or repeated forecast before delivery")
        base = self.base.snapshot()(data)
        other = self.candidate.snapshot()(data) if self.candidate is not None else None
        live = other if other is not None and self.streak>=2 else base
        if not torch.isfinite(live).all():
            raise ValueError("Nonfinite forecast")
        self.pending = Proposal(data,base,other,live,self.snapshot().kind)
        return self.pending

    @torch.no_grad()
    def observe(self, submitted: Proposal, truth: torch.Tensor, valid: torch.Tensor) -> dict:
        """Update after the batch. A new candidate cannot score itself on its creation data."""
        if self.pending is None or self.pending is not submitted:
            raise RuntimeError("Stale, foreign or repeated submission")
        if (truth.shape!=submitted.deployed.shape or truth.dtype!=torch.double
                or valid.shape!=truth.shape[:1] or valid.dtype!=torch.bool
                or truth.device!=self.base.gram.device or valid.device!=truth.device
                or not torch.isfinite(truth[valid]).all()):
            raise ValueError("Bad issued-path labels")
        x = submitted.data
        n = int(valid.sum())
        residual = truth[valid]-x.pose[valid]
        error = truth[valid]-submitted.base[valid]
        def spread(values: torch.Tensor) -> float:
            if not n:
                return 0.
            shift = values[:,:2]
            return float((shift-shift.mean(0)).square().mean().sqrt()*16.)
        uncertainty = spread(error)
        original = spread(residual)
        active = self.active
        made = (self.name in CHALLENGERS and self.candidate is None and n>=4
                and min(uncertainty,original)>1.)
        if made:
            self.candidate = Ridge(CHALLENGERS[self.name],truth.device)
        delta = None
        if submitted.candidate is not None and n>=4:
            other = (truth[valid]-submitted.candidate[valid]).square().mean()
            delta = float(torch.minimum(error.square().mean(),residual.square().mean())-other)
            self.streak = self.streak+1 if delta>1.e-12 else 0
        if self.name=="mismatch":
            residual = residual.roll(1,0)
        if self.name!="frozen" and (self.name!="once" or self.batches==0):
            self.base.add(features(x,self.base.kind)[valid],residual)
        if self.candidate is not None:
            self.candidate.add(features(x,self.candidate.kind)[valid],residual)
        self.batches += 1
        self.pending = None
        return dict(batch=self.batches, valid=n, selected=submitted.selected, next=self.snapshot().kind,
                    active=active, active_next=self.active,
                    created=made, streak=self.streak, spread_pixels=uncertainty, frozen_pixels=original,
                    mse_advantage=delta,
                    observations=self.base.count, candidate_observations=(
                        self.candidate.count if self.candidate is not None else None), bytes=self.storage())


def geometry(plan: Plan, commands: torch.Tensor, motion: cp.od.Motion) -> tuple[torch.Tensor,torch.Tensor]:
    """Compute geometry for the supplied physical commands while keeping nominal context unchanged."""
    if commands.shape!=plan.nominal.shape or commands.dtype!=torch.float32 or not torch.isfinite(commands).all():
        raise ValueError("Expected the rounded physical plan")
    coordinates = cp.od.trajectory(plan.image.double(),plan.previous[:,-1].double(),commands.double(),motion)
    return cp.od.geometry(coordinates),cp.od.increments(plan.initial,plan.path).double()


def labels(plan: Plan, slots: torch.Tensor, measured: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    """Only genuinely replanning slots have a t25 observation. All others stay outside the fit."""
    if (slots.ndim!=1 or slots.dtype!=torch.long or slots.device!=plan.image.device
            or (slots<0).any() or (slots>=len(plan.nominal)).any() or (slots[1:]<=slots[:-1]).any()
            or measured.shape!=(len(slots),2,9) or measured.device!=slots.device):
        raise ValueError("Invalid surviving slots")
    y = plan.image.new_zeros((len(plan.nominal),4),dtype=torch.double)
    valid = torch.zeros(len(y),dtype=torch.bool,device=y.device)
    if len(slots):
        target,usable = cp.od.target(plan.image[slots].double(),measured[:,None].double())
        y[slots],valid[slots] = target[:,0],usable[:,0]
    return y,valid


class Calibrated(nn.Module):
    """Differentiable forecast with readout coefficients held fixed for the entire incoming batch."""

    def __init__(self, net: cp.od.ObjectDynamics, readout: Readout, gru: cp.od.ObjectDynamics | None = None):
        super().__init__()
        self.net = net
        self.gru = gru if readout.kind=="gru" else None
        self.kind = readout.kind
        self.register_buffer("coefficient",readout.weight)
        if net.training or net.mode!="ring" or (self.kind=="gru" and self.gru is None) or any(
                p.requires_grad or p.dtype!=torch.double for p in self.parameters()):
            raise ValueError("Requires a frozen double precision contact model")
        self.eval()

    @property
    def image(self) -> nn.Linear:
        return self.net.image

    def forward(self, physical: torch.Tensor, dz: torch.Tensor, method: str = "keep",
                start: torch.Tensor | None = None) -> cp.od.Forecast:
        if method!="keep":
            raise ValueError("Use only registered feature interventions")
        raw = self.net(physical,dz)
        alt = self.gru(physical,dz).state[:,-1] if self.gru is not None else None
        x = Encoding(raw.pose[:,-1],raw.q,raw.state[:,-1],self.net.initial.expand(len(dz),-1),alt)
        end = Readout(self.kind,self.coefficient)(x)
        return cp.od.Forecast(torch.cat((raw.pose[:,:-1],end[:,None]),1),raw.state,raw.q)


@torch.no_grad()
def act(plan: Plan, motion: cp.od.Motion, reader: Calibrated) -> tuple:
    """Derive B with the current readout, then forecast using that B's own physical trajectory."""
    dz = cp.od.increments(plan.initial,plan.path)
    lin = cp.linearize(reader,plan.image,plan.goal,plan.previous[:,-1],plan.nominal,
                       plan.initial,dz,motion,plan.limit)
    adjustment = cp.adjust(lin,plan.nominal,plan.actuator(motion),plan.limit)
    issued = cp.combine(plan.nominal,adjustment.command)
    g,c = geometry(plan,issued,motion)
    code = encode(reader.net,g,c,reader.gru)
    return issued,code,lin,adjustment

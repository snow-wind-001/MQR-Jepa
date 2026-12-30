"""Causal, dual-timescale SO(4) history for contiguous 25-step UR5 observations.

The old history is updated once per observed event, retains no target image,
and is reset by an external start-of-episode signal. Commands used to query
a forecast, goals and regression targets are never written to this state.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import torch

from . import compact_recording as compact

history = compact.history
LONG = ("carry", "clock", "prior_sum", "prior_ema", "no_surprise")
VARIANTS = ("erase", "swap", "recent")
WIDTH = 356


def neutral(v: torch.Tensor, mode: str) -> torch.Tensor:
    """Initialize a slow state for [B,5,D,3] normalized past events."""
    if v.ndim != 4 or v.shape[1::2] != (5, 3) or not v.numel() or mode not in LONG:
        raise ValueError("Expected five observed events per row")
    if mode in ("prior_sum", "prior_ema"):
        return torch.zeros_like(v[:, 0])
    q = v.new_zeros((*v[:, 0].shape[:2], 4))
    q[..., 0] = 1.
    return q


def consume(old: torch.Tensor, v: torch.Tensor, mode: str = "carry",
            intervention: str = "none") -> tuple[torch.Tensor, torch.Tensor]:
    """Read fast memory from the entry state and advance the separate slow state.

    v is the bounded, normalized past signal, shape [B,5,D,3]. For carry the
    entry and returned slow states are both [B,D,4]. No tensor is updated in place.
    """
    if (mode not in LONG or intervention not in ("none", *VARIANTS)
            or intervention != "none" and mode != "carry"
            or v.ndim != 4 or v.shape[1::2] != (5, 3) or not v.numel()
            or old.shape != (len(v), v.size(2), 3 if mode in ("prior_sum", "prior_ema") else 4)
            or old.dtype != v.dtype or old.device != v.device or not v.is_floating_point()):
        raise ValueError("Unaligned state and observations")
    q = old
    if mode in ("prior_sum", "prior_ema"):
        q = torch.cat((torch.ones_like(old[..., :1]), old), -1)
        q = q / q.norm(dim=2, keepdim=True)
    elif intervention == "erase":
        q = neutral(v, mode)
    for j, x in enumerate(v.unbind(1)):
        q = history.rotation(q, x*(2.**(j-4)))
    slow = neutral(v, mode) if intervention=="recent" else old
    if intervention=="swap":
        v = v[:, [0, 2, 1, 3, 4]]
    if mode=="clock":
        update = torch.zeros_like(v)
        update[..., 0] = .1
    elif mode=="no_surprise":
        update = v*v.new_tensor((1., 0., 1.))/sqrt(5.)
    else:
        update = v/sqrt(5.)
    for x in update.unbind(1):
        if mode in ("prior_sum", "prior_ema"):
            slow = slow*(.8 if mode=="prior_ema" else 1.) + x
        else:
            slow = history.rotation(slow, x)
    return q, slow


def scan(v: torch.Tensor, reset: Sequence[bool], mode: str = "carry",
         intervention: str = "none") -> torch.Tensor:
    """Evaluate independent episodes in parallel. Only prior rows enter each output."""
    history._finite(v)
    if v.ndim!=4 or v.shape[1::2]!=(5,3) or len(reset)!=len(v) or not reset[0] or any(
            type(x) is not bool for x in reset):
        raise ValueError("Require a start flag for each chronological row")
    starts = [j for j, x in enumerate(reset) if x]
    positions = []
    for i, end in zip(starts, starts[1:]+[len(v)], strict=True):
        for offset in range(end-i):
            if offset == len(positions):
                positions.append([])
            positions[offset].append(i+offset)
    output = v.new_empty((len(v), v.size(2), 4))
    state = neutral(v[starts], mode)
    for j, ids in enumerate(positions):
        if j:
            # Drop completed episodes without transferring state between slots.
            live = [k for k,i in enumerate(positions[j-1]) if i+1<len(reset) and not reset[i+1]]
            state = state[live]
        q, state = consume(state, v[ids], mode, intervention)
        output[ids] = q
    if not (output.norm(dim=-1)-1.).abs().max() < 1.e-10:
        raise FloatingPointError("Non-unit quaternion")
    return output.flatten(1)


@dataclass(frozen=True)
class Chart:
    """Fixed direct and history scaling for a single task, camera and weight."""
    base: compact.Chart
    mode: str

    @staticmethod
    def _signal(visible: history.Prefix, avg: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return .35*torch.tanh((visible.raw_events()-avg)/scale)

    @classmethod
    def fit(cls, visible: history.Prefix, terms: tuple, flags: list[bool],
            mode: str) -> Chart:
        if mode in ("none", "ema", "fast"):
            return cls(compact.Chart.fit(visible, terms, "ring" if mode=="fast" else mode), mode)
        if mode not in LONG or len(terms) not in (4,5) or any(
                x.ndim!=2 or len(x)!=len(visible.frames) for x in terms):
            raise ValueError("Unknown history encoding")
        standard = tuple(history.Standardizer.fit(x) for x in terms)
        raw = visible.raw_events()
        avg = raw.mean((0, 1))
        scale = raw.std((0, 1), correction=0).clamp_min(1.e-7)
        state = history.Standardizer.fit(scan(cls._signal(visible, avg, scale), flags, mode))
        return cls(compact.Chart(standard, mode, avg, scale, state), mode)

    def inputs(self, visible: history.Prefix, terms: tuple, flags: list[bool],
               intervention: str = "none") -> torch.Tensor:
        if self.mode not in LONG:
            if intervention != "none":
                raise ValueError("Not a continuous memory")
            return self.base.inputs(visible, terms)
        if len(terms)!=len(self.base.terms) or any(
                x.ndim!=2 or len(x)!=len(visible.frames) for x in terms):
            raise ValueError("Inconsistent input rows")
        v = self._signal(visible, self.base.center, self.base.scale)
        state = self.base.state.apply(scan(v, flags, self.mode, intervention))
        direct = torch.cat([s.apply(x) for s,x in zip(self.base.terms, terms, strict=True)], 1)
        return torch.cat((sqrt(.85/len(terms))*direct, sqrt(.15)*state), 1)

    @property
    def state_bytes(self) -> int:
        if self.mode not in LONG:
            return 0
        size = self.base.center
        return size.size(0)*(3 if self.mode in ("prior_sum", "prior_ema") else 4)*size.element_size()


def dictionary(support: torch.Tensor, ids: torch.Tensor) -> compact.Dictionary:
    """Fit even when the matched byte budget allows more than 256 landmarks."""
    history._finite(support)
    if (support.ndim != 2 or ids.ndim!=1 or not 1 <= len(ids) <= WIDTH or ids.dtype!=torch.long
            or ids.device!=support.device or ids.min() < 0 or ids.max() >= len(support)
            or ids.unique().numel()!=len(ids)):
        raise ValueError("Invalid support landmarks")
    anchors = support.index_select(0, ids).detach()
    covariance = history.kernel(anchors, anchors)
    covariance.diagonal().add_(compact.JITTER)
    return compact.Dictionary(anchors, torch.linalg.cholesky(covariance))


class Readout(compact.BoundedRidge):
    """Same equations and 128-row pending bound, with an explicit wider ceiling."""
    @torch.no_grad()
    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        history._finite(features, labels)
        if (features.ndim!=2 or labels.ndim!=2 or len(features)!=len(labels)
                or not 1 <= features.size(1) <= WIDTH):
            raise ValueError("Invalid readout geometry")
        self.center = labels.mean(0)
        self.gram = features.T@features
        self.gram.diagonal().add_(compact.PENALTY)
        self.cross = features.T@(labels-self.center)
        self.rows = len(features)
        self.round = 0
        self.pending = None

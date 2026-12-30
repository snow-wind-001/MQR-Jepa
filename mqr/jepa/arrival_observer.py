"""Forecast the missing visual content of a PushT plan, then read the measured innovation.

The observer has no parameter update in the middle of a solve. It receives
projected features and the CLS tensor already used by the upstream projector.
Training and evaluation must supply their own action scales.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn

from .zero_fusion import apply_cyclic_givens

MEMORIES = ("ring", "last", "commuting", "sum", "fifo", "gru")
ISOLATED = ("forecast_only", "raw_only", "neither")
MODES = (*MEMORIES, "instant", "z_only", "commands", "no_aux", *ISOLATED)
METHODS = ("keep", "reset", "swap", "current", "uncalibrated", "no_error", "no_memory",
           "no_past_error", "no_both", "fixed", "no_r_error", "no_r_prediction")


def ridge(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """No intercept. Penalty = .01 times mean squared column length."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or min(x.shape) < 1:
        raise ValueError("Expected [N,D] and [N,K] arrays")
    gram = x.T @ x
    strength = gram.diagonal().mean()*.01
    if not bool(torch.isfinite(strength) & (strength > 0)):
        raise ValueError("Empty or non-finite calibration")
    gram.diagonal().add_(strength)
    return torch.linalg.solve(gram, x.T @ y)


def relative(u: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Sum in physical units divided by the two fixed training standard deviations."""
    if u.ndim != 3 or u.shape[-1] != 10 or mean.shape != (2,) or std.shape != (2,):
        raise ValueError("Expected five two-axis relative commands per block")
    return (u.reshape(len(u), u.size(1), 5, 2)+mean/std).sum(2)


def from_physical(plan: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Express issued physical commands in an observer's training coordinates."""
    if (plan.shape != (len(plan), 25, 2) or mean.shape != (2,) or std.shape != (2,)
            or not bool(torch.isfinite(plan).all() & torch.isfinite(mean).all()
                        & torch.isfinite(std).all() & (std > 0).all())):
        raise ValueError("Expected 25 issued physical commands and a valid training scale")
    return ((plan-mean)/std).reshape(len(plan), 5, 10)


class Coordinates(nn.Module):
    """Store the frozen CLS regression and three inverse maps for the same action totals."""

    def __init__(self, width: int = 192):
        super().__init__()
        if width < 1:
            raise ValueError("Positive channel count required")
        self.width = width
        for k, shape in dict(center_z=width, center_cls=width, project=(width, width),
                             scale_z=(), scale_cls=(), scale_r=(), mean=2, std=2,
                             joint=(width*2, 2), z_only=(width, 2), cls_only=(width, 2)).items():
            self.register_buffer(k, torch.zeros(shape))

    @classmethod
    @torch.no_grad()
    def fit(cls, z: torch.Tensor, c: torch.Tensor, u: torch.Tensor,
            mean: torch.Tensor, std: torch.Tensor) -> Coordinates:
        """Fit on full training sources [B,11,D] and [B,10,10]. No states or success labels."""
        if (z.ndim != 3 or z.shape != c.shape or z.size(1) != 11 or u.shape != (len(z), 10, 10)
                or std.shape != (2,) or mean.shape != (2,) or not bool((std > 0).all())
                or any(t.device != z.device or not torch.isfinite(t).all() for t in (z, c, u, mean, std))):
            raise ValueError("Invalid training clips or action scale")
        z, c, u, mean, std = (a.double() for a in (z, c, u, mean, std))
        width = z.size(-1)
        result = cls(width).to(z)
        result.mean.copy_(mean)
        result.std.copy_(std)
        result.center_z.copy_(z.mean((0, 1)))
        result.center_cls.copy_(c.mean((0, 1)))
        zc, cc = z-result.center_z, c-result.center_cls
        result.project.copy_(ridge(zc.flatten(0, 1), cc.flatten(0, 1)))
        residual = cc - zc @ result.project
        for x, scale in ((zc, result.scale_z), (cc, result.scale_cls), (residual, result.scale_r)):
            scale.copy_(x.square().mean().sqrt())
            if not bool(torch.isfinite(scale) & (scale > 1.e-12)):
                raise ValueError("Cannot normalize collapsed input")
        states = result.represent(z, c)
        raw_cls = cc/result.scale_cls
        sums = relative(u, mean, std)
        target = torch.cat([sums[:, t:t+5].cumsum(1) for t in (0, 5)]).flatten(0, 1)
        for features, mapping in ((states, result.joint), (states[..., :width], result.z_only),
                                  (raw_cls, result.cls_only)):
            diff = torch.cat([features[:, t+1:t+6]-features[:, t:t+1] for t in (0, 5)])
            mapping.copy_(ridge(diff.flatten(0, 1), target))
        return result

    def represent(self, z: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        """Concatenate normalized z and the equally scaled CLS regression residual."""
        if z.shape != cls.shape or z.shape[-1] != self.width:
            raise ValueError("Mismatched image and CLS coordinates")
        x = z-self.center_z
        r = cls-self.center_cls-x @ self.project
        return torch.cat((x/self.scale_z, r/self.scale_r), -1)

    def mapping(self, mode: str) -> torch.Tensor:
        if mode == "z_only":
            return torch.cat([self.z_only, torch.zeros_like(self.z_only)])
        return self.joint


class Forecast(NamedTuple):
    """Causal [B,5,*] history. baseline contains JEPA z with the initial r held fixed."""
    baseline: torch.Tensor
    correction: torch.Tensor
    memory: torch.Tensor
    states: torch.Tensor

    @property
    def predicted(self) -> torch.Tensor:
        return self.baseline+self.correction


@dataclass(frozen=True)
class Boundary:
    """All row-local inputs saved before receiving a new observation."""
    estimate: torch.Tensor
    code: torch.Tensor
    initial: torch.Tensor
    executed: torch.Tensor

    def select(self, indices: torch.Tensor) -> Boundary:
        if (indices.ndim != 1 or indices.dtype != torch.long
                or len(indices) != len(torch.unique(indices)) or bool((indices < 0).any())):
            raise ValueError("Invalid or repeated active rows")
        return Boundary(*(x.index_select(0, indices) for x in (
            self.estimate, self.code, self.initial, self.executed)))


class Decision(NamedTuple):
    total: torch.Tensor
    nominal: torch.Tensor
    increment: torch.Tensor
    error: torch.Tensor
    past_error: torch.Tensor


class ArrivalObserver(nn.Module):
    """Ordered prediction and inverse command readout in normalized training coordinates."""

    def __init__(self, mode: str = "ring", width: int = 192, dim: int = 32):
        super().__init__()
        if mode not in MODES or width < 1 or dim < 2 or dim % 2:
            raise ValueError("Unknown observer or incompatible channel widths")
        self.mode, self.width, self.dim = mode, width, dim
        self.encoder = nn.Linear(width+10, dim)
        self.observation = nn.Linear(dim, 2*width)
        self.read = nn.Linear(4*width+dim+12, 48)
        self.output = nn.Linear(48, 2, bias=False)
        nn.init.zeros_(self.observation.weight)
        nn.init.zeros_(self.observation.bias)
        nn.init.zeros_(self.output.weight)
        initial = torch.zeros(dim)
        if mode == "gru":
            self.cell = nn.GRUCell(dim, dim)
        elif mode not in ("sum", "fifo"):
            initial[::2] = math.sqrt(2.)
        self.register_buffer("initial", initial)

    def write(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """One write. The weighted FIFO is formed from its full prefix in forecast()."""
        if self.mode == "sum":
            return h+q
        if self.mode == "gru":
            return self.cell(q, h)
        if self.mode == "fifo":
            raise ValueError("FIFO needs its causal prefix")
        even, odd = (.5*q).chunk(2, -1)
        if self.mode == "commuting":
            even, odd = even+odd, torch.zeros_like(odd)
        return apply_cyclic_givens(h, even, odd)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Keep identical tensor widths in the control that receives no CLS residual."""
        if self.mode == "z_only":
            z, r = x.chunk(2, -1)
            return torch.cat((z, torch.zeros_like(r)), -1)
        return x

    def forecast(self, x0: torch.Tensor, imagined: torch.Tensor, u: torch.Tensor,
                 method: str = "keep") -> Forecast:
        """Use only normalized [z0,r0], five normalized predicted z and five known commands."""
        if (method not in METHODS or x0.shape != (len(u), 2*self.width)
                or imagined.shape != (len(u), 5, self.width) or u.shape != (len(u), 5, 10)):
            raise ValueError("An ordered five-block prefix is required")
        z, r = self.features(x0).chunk(2, -1)
        dz = imagined-torch.cat((z[:, None], imagined[:, :-1]), dim=1)
        if self.mode == "commands":
            dz = torch.zeros_like(dz)
        codes = torch.tanh(self.encoder(torch.cat((3*dz, u), -1)))
        origin = self.initial.expand(len(x0), -1)
        before = origin
        memory, states = [], []
        for j, q in enumerate(codes.unbind(1)):
            if self.mode == "fifo":
                keys = codes[:, :j+1]
                weights = torch.arange(1, j+2, dtype=q.dtype, device=q.device)
                h = (keys*weights[None, :, None]).sum(1)/weights.norm()
            elif method == "swap" and j == 2:
                h = self.write(self.write(states[0], q), codes[:, 1])
            else:
                h = self.write(origin if self.mode == "last" or method == "reset" else before, q)
            memory.append(q if method == "current" else q+.5*(h-origin))
            states.append(h)
            before = h
        b = torch.stack(memory, 1)
        baseline = torch.cat((imagined, r[:, None].expand(-1, 5, -1)), -1)
        adjustment = self.features(self.observation(b))
        return Forecast(baseline, adjustment, b, torch.stack(states, 1))

    def boundary(self, coordinates: Coordinates, x0: torch.Tensor, prediction: Forecast,
                 u: torch.Tensor, method: str = "keep") -> Boundary:
        """Create the between-solve state without access to new observations."""
        if method not in METHODS or u.shape != (len(x0), 5, 10):
            raise ValueError("Incorrect history")
        raw = self.mode == "raw_only" or method == "uncalibrated"
        estimate = prediction.baseline if raw else prediction.predicted
        if method == "no_r_prediction":
            estimate = torch.cat((estimate[..., :self.width], prediction.baseline[..., self.width:]), -1)
        total = relative(u, coordinates.mean, coordinates.std).sum(1)
        return Boundary(estimate[:, -1].clone(), prediction.memory[:, -1].clone(),
                        self.features(x0).clone(), total)

    def arrive(self, coordinates: Coordinates, history: Boundary, measured: torch.Tensor,
               goal: torch.Tensor, previous: torch.Tensor, method: str = "keep") -> Decision:
        """Current measurement and goal arrive only after the forecast has been committed."""
        if (method not in METHODS or measured.shape != (len(goal), 2*self.width)
                or goal.shape != measured.shape or history.estimate.shape != measured.shape
                or history.initial.shape != measured.shape or history.code.shape != (len(goal), self.dim)
                or previous.shape != (len(goal), 10) or history.executed.shape != (len(goal), 2)):
            raise ValueError("Unaligned sensor inputs")
        current = self.features(measured)
        d = self.features(goal)-current
        mapping = coordinates.mapping(self.mode)
        base = d @ mapping
        e = current-history.estimate
        v = history.executed-(current-history.initial) @ mapping
        b = history.code
        if self.mode in ISOLATED:
            b = torch.zeros_like(b)
            e = torch.zeros_like(e) if self.mode == "neither" else e.detach()
        if self.mode == "instant" or method in ("no_error", "no_both"):
            e = torch.zeros_like(e)
        if method == "no_r_error":
            e = torch.cat((e[:, :self.width], torch.zeros_like(e[:, self.width:])), -1)
        if self.mode == "instant" or method in ("no_memory", "no_both"):
            b = torch.zeros_like(b)
        if self.mode == "instant" or method == "no_past_error":
            v = torch.zeros_like(v)
        inputs = torch.cat((d, e, b, v/5., previous), -1)
        increment = 5.*torch.tanh(self.output(torch.tanh(self.read(inputs))))
        if method == "fixed":
            increment = torch.zeros_like(increment)
        return Decision(base+increment, base, increment, e, v)

    @torch.no_grad()
    def folded(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Remove the explicit forecast head from the joint command readout algebraically.

        Applies to the full unmasked ring only. Feed the resulting layer the raw
        measured residual and the same b, v, displacement and preceding commands.
        """
        if self.mode != "ring":
            raise ValueError("Folding requires both paths of the joint readout")
        w = self.read.weight.double().clone()
        width = 2*self.width
        we = w[:, width:2*width]
        w[:, 2*width:2*width+self.dim] -= we @ self.observation.weight.double()
        return w, self.read.bias.double()-we @ self.observation.bias.double()


def revise(plan: torch.Tensor, desired: torch.Tensor, train_std: torch.Tensor,
           limit: float) -> torch.Tensor:
    """[B,25,2] physical plan, with a linearly increasing and norm-clipped change."""
    if (plan.shape != (len(plan), 25, 2) or desired.shape != (len(plan), 2)
            or train_std.shape != (2,) or not math.isfinite(limit) or limit <= 0
            or not bool((train_std > 0).all()) or not bool(torch.isfinite(desired).all())):
        raise ValueError("Invalid physical plan adjustment")
    delta = desired.double()*train_std.double()-plan.double().sum(1)
    ramp = torch.arange(1, 26, device=plan.device, dtype=torch.double)/325.
    step = delta[:, None]*ramp[None, :, None]
    gain = (limit/step.norm(dim=2, keepdim=True).clamp_min(1.e-24)).clamp_max(1.)
    return (plan.double()+step*gain).to(plan)

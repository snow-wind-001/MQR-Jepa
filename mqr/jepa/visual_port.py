"""Learn a Reacher command memory from frozen JEPA codes without inertial labels.

The motor memory is a compression of an orthogonal input/output transformation.
Its retained two coordinates contract. A distinct, ordered orthogonal state is
used to transfer a single visual feedback observation to past forecast keys.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn

from . import temporal_trust as time

VARIANTS = ("ring", "endpoint", "recent", "none", "constant", "axis", "scalar", "gru", "add")
INTERVENTIONS = ("offline", "swap", "sum", "time", "terminal", "last", "clear", "blind")
HORIZONS = (1, 3, 5)


class History(NamedTuple):
    """Only observations available at replanning, with no future or goal fields."""
    start: torch.Tensor       # [B,192]
    measured: torch.Tensor    # [B,192]
    forecast: torch.Tensor    # [B,5,192], including the anticipated terminal
    issued: torch.Tensor      # [B,25,2], before actuator clipping

    def validate(self) -> None:
        b = len(self.start)
        if (not b or self.start.shape != (b, 192) or self.measured.shape != (b, 192)
                or self.forecast.shape != (b, 5, 192) or self.issued.shape != (b, 25, 2)
                or not self.start.is_floating_point() or any(t.device != self.start.device
                   or t.dtype != self.start.dtype or not t.isfinite().all() for t in self)):
            raise ValueError("Need two observed codes, five predicted codes and 25 issued commands")


class Features(NamedTuple):
    """Independent per-episode motor inputs, spectral predictors and feedback weights."""
    measured: torch.Tensor
    forecast: torch.Tensor
    issued: torch.Tensor
    beta: torch.Tensor

    def select(self, rows: torch.Tensor) -> Features:
        return Features(*(t[rows] for t in self))


class Memory(NamedTuple):
    """Summed command estimate, raw spectral logits for five blocks and the current code."""
    residual: torch.Tensor
    path: torch.Tensor
    current: torch.Tensor


def coefficients(history: History, kind: str = "ring") -> torch.Tensor:
    """One minimum-norm update using only a realized endpoint in this episode."""
    history.validate()
    b = len(history.start)
    progress = torch.arange(1, 6, device=history.start.device, dtype=torch.float64)/5.
    if kind == "time":
        return progress[:4].expand(b, 4).to(history.start)
    if kind == "offline":
        return history.start.new_zeros(b, 4)
    if kind not in ("ring", "swap", "sum"):
        raise ValueError("Unknown feedback key")
    z = torch.cat((history.start[:, None], history.forecast), 1).double().diff(dim=1)
    commands = history.issued.double().clamp(-1., 1.).reshape(b, 5, 5, 2).mean(2)
    q = torch.cat((z/math.sqrt(384.), commands/2.), -1)
    h = time.trace(q, kind)
    pole = torch.zeros_like(h[:, :1])
    pole[:, :, -1] = 1.
    keys = h-pole
    last = keys[:, -1:]
    strength = (keys[:, :-1]*last).sum(-1)+progress[:4]
    return (strength/(1.+last.square().sum(-1))).clamp(-1., 1.).to(history.start)


def features(history: History, mode: str = "ring") -> Features:
    """Prepare the memory inputs; physical saturation never modifies the JEPA predictions."""
    if mode not in ("ring", *INTERVENTIONS):
        raise ValueError("Unknown memory intervention")
    key = mode if mode in ("time", "offline", "sum", "swap") else "ring"
    beta = coefficients(history, key)
    return Features(history.measured, history.forecast, history.issued.clamp(-1., 1.), beta)


def axes(logits: torch.Tensor, kind: str = "ring") -> tuple[torch.Tensor, torch.Tensor]:
    """Return eigenvalues [...,2] and orthonormal eigenvectors [...,2,2]."""
    if logits.shape[-1] != 3 or kind not in VARIANTS:
        raise ValueError("Expected two spectral logits and an axis angle")
    d = .025+.95*torch.sigmoid(logits[..., :2])
    angle = (math.pi/2.)*torch.tanh(logits[..., 2])
    if kind == "scalar":
        d = d[..., :1].expand_as(d)
    if kind in ("axis", "scalar"):
        angle = torch.zeros_like(angle)
    c, s = angle.cos(), angle.sin()
    r = torch.stack((c, -s, s, c), -1).reshape(*c.shape, 2, 2)
    return d, r


def port(d: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocks of the orthogonal map [[D,B],[-B,D]], for diagnostics."""
    other = (1.-d.square()).sqrt()
    return tuple((r*v.unsqueeze(-2)) @ r.transpose(-1, -2) for v in (d, other))


def propagate(logits: torch.Tensor, issued: torch.Tensor, kind: str) -> torch.Tensor:
    """Collapse ten native half-steps into one affine map for each five-command block.

    In an eigen-direction with retention d and incoming state s, two
    substeps give d²*s + (d+d²)*u/2. Varying eigenvectors across blocks
    still matters, so the five affine maps are composed in temporal order.
    """
    if logits.shape != (len(issued), 5, 3) or issued.shape != (len(logits), 25, 2):
        raise ValueError("Need five spectral estimates and 25 paired commands")
    d, r = axes(logits, kind)
    a = d.square()
    a2 = a.square()
    powers = torch.stack((a2.square(), a2*a, a2, a, torch.ones_like(a)), -2)
    u = issued.clamp(-1., 1.).reshape(len(d), 5, 5, 2)
    inject = ((u @ r)*powers).sum(-2)*((d+a)*.5)
    change = (r @ inject.unsqueeze(-1)).squeeze(-1)
    transfer = (r*(a2.square()*a).unsqueeze(-2)) @ r.transpose(-1, -2)
    state = change[:, 0]
    for j in range(1, 5):
        state = (transfer[:, j] @ state.unsqueeze(-1)).squeeze(-1)+change[:, j]
    return state


def effective(residual: torch.Tensor, current: torch.Tensor, command: torch.Tensor,
              kind: str) -> torch.Tensor:
    """Command-equivalent displacements at 1/3/5 steps under a local constant spectrum."""
    if command.shape != (len(residual), 5, 2) or residual.shape != (len(current), 2):
        raise ValueError("Need an initial residual and five future motor pairs")
    d, r = axes(current, kind)
    s0 = (residual[:, None] @ r).squeeze(1)
    u = command.clamp(-1., 1.) @ r
    v, total = s0, torch.zeros_like(s0)
    steps = []
    for i, item in enumerate(u.unbind(1), 1):
        v = d.square()*v+.5*(d+d.square())*item
        total = total+item
        if i in HORIZONS:
            steps.append(total+s0-v)
    return torch.stack(steps, 1) @ r.transpose(-1, -2)


def offset(residual: torch.Tensor) -> torch.Tensor:
    """Positive for forward prediction. For cancellation on the controller use the negative."""
    if residual.shape != (len(residual), 2) or not torch.isfinite(residual).all():
        raise ValueError("Nonfinite or invalid residual")
    step = residual/5.
    return step/torch.maximum(torch.ones_like(step[:, :1]), step.norm(dim=1, keepdim=True)/.12)


class Observer(nn.Module):
    """Fit the state-dependent port using future visual change as the only target."""

    def __init__(self, kind: str = "ring") -> None:
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError("Unknown estimator")
        self.kind = kind
        self.register_buffer("center", torch.zeros(192))
        self.register_buffer("rms", torch.ones(()))
        self.register_buffer("change_scale", torch.ones(3))
        self.spectrum = nn.Sequential(nn.Linear(192, 48), nn.SiLU(), nn.Linear(48, 3))
        self.local = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.read = nn.Linear(96*5, 192, bias=False)
        with torch.no_grad():
            self.spectrum[-1].weight.mul_(.1)
            self.spectrum[-1].bias.copy_(torch.tensor([.45, -.45, 0.]))
        if kind == "gru":
            self.cell = nn.GRUCell(13, 16)
            self.hidden_to_command = nn.Linear(16, 2)
        elif kind == "add":
            self.add = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, 2))

    def estimate(self, x: Features, mode: str = "ring") -> Memory:
        """Read only the measured endpoint, earlier predictions and already issued commands."""
        if mode not in ("ring", *INTERVENTIONS) or (mode != "ring" and self.kind != "ring"):
            raise ValueError("Same-weight interventions are for the main model")
        n, kind = len(x.measured), self.kind
        frames = torch.cat((x.forecast, x.measured[:, None]), 1)
        values = (frames-self.center)/self.rms
        if kind == "constant":
            values = torch.zeros_like(values)
        params = self.spectrum(values)
        now = params[:, -1]
        correction = (now-params[:, 4])[:, None]*x.beta[..., None]
        path = torch.cat((params[:, :4]+correction, now[:, None]), 1)
        if mode == "blind":
            path = params[:, :5]
        if kind in ("endpoint", "recent") or mode in ("terminal", "last"):
            path = now[:, None].expand(n, 5, 3)
        commands = x.issued.clamp(-1., 1.)
        if kind == "recent" or mode == "last":
            commands = torch.cat((torch.zeros_like(commands[:, :20]), commands[:, 20:]), 1)
        if kind == "none" or mode == "clear":
            state = torch.zeros_like(now[:, :2])
        elif kind in ("gru", "add"):
            inputs = torch.cat((path, commands.reshape(n, 5, 10)), -1)
            if kind == "add":
                state = self.add(inputs).sum(1)
            else:
                h = x.measured.new_zeros(n, 16)
                for event in inputs.unbind(1):
                    h = self.cell(event, h)
                state = self.hidden_to_command(h)
        else:
            state = propagate(path, commands, kind)
        return Memory(state, path, now)

    def predict(self, x: Features, state: Memory, u: torch.Tensor) -> torch.Tensor:
        """Use a shared local quadratic readout with zero change at zero displacement."""
        delta = effective(state.residual, state.current, u, self.kind)
        dx, dy = delta.unbind(-1)
        basis = torch.stack((dx, dy, dx.square(), dx*dy, dy.square()), -1)
        features = self.local((x.measured-self.center)/self.rms)
        y = self.read((features[:, None, None]*basis[..., None]).flatten(2))
        # The displacement already varies with the horizon. A common output
        # scale keeps the visual Jacobian in the same units for every prefix.
        return x.measured[:, None]+y*self.change_scale[1]

    def forward(self, x: Features, u: torch.Tensor, mode: str = "ring") -> tuple[Memory, torch.Tensor]:
        """The estimate precedes the forecast and is independent of the future command input."""
        state = self.estimate(x, mode)
        return state, self.predict(x, state, u)

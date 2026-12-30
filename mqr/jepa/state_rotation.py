"""State-dependent orthogonal writes and prediction in a moving object frame."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from . import object_dynamics as od
from .zero_fusion import apply_cyclic_givens

CELLS = ("ring", "plane", "sum", "gru", "open", "last", "tangent")
MODES = tuple(scope+"_"+cell for scope in ("global", "local") for cell in CELLS) + (
    "path_ring", "path_gru")
INTERVENTIONS = ("keep", "reset", "swap", "current", "no_dream")


def tangent_rotation(h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Rotate nonzero rows [B,D] in the plane of h and the tangent part of delta."""
    if h.ndim != 2 or delta.shape != h.shape or not h.is_floating_point():
        raise ValueError("Expected a batch of real vector updates")
    norm2 = h.square().sum(-1, keepdim=True)
    nonzero = norm2 > torch.finfo(h.dtype).tiny
    radius2 = torch.where(nonzero, norm2, 1.)
    v = delta - h * ((h * delta).sum(-1, keepdim=True) / radius2)
    b = v.square().sum(-1, keepdim=True) / (4. * radius2)
    return torch.where(nonzero, ((1. - b) * h + v) / (1. + b), h)


def directed(value: torch.Tensor) -> torch.Tensor:
    """Normalize the final axis with a unit fallback for an undefined angle."""
    length = value.norm(dim=-1, keepdim=True)
    return torch.where(length > 1.e-8, value / length.clamp_min(1.e-8), value.new_tensor([1., 0.]))


def in_body(geometry: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Map [B,22] pusher geometry to the predicted [B,4] current object pose."""
    n = len(geometry)
    if geometry.shape != (n, 22) or pose.shape != (n, 4):
        raise ValueError("Expected one pusher block and one object pose per row")
    axis = pose[:, 2:] + pose.new_tensor([1., 0.])
    positions = geometry[:, :12].reshape(n, 6, 2) - .5 * pose[:, None, :2]
    steps = geometry[:, 12:].reshape(n, 5, 2)
    return od.local(torch.cat((positions, steps), dim=1), axis).flatten(1)


def compose(pose: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
    """Compose a local displacement and direction increment with the prior predicted pose."""
    if pose.ndim != 2 or pose.shape[1] != 4 or pose.shape != increment.shape:
        raise ValueError("Expected [B,4] poses")
    unit = pose.new_tensor([1., 0.])
    conjugate = (pose[:, 2:] + unit) * pose.new_tensor([1., -1.])
    shift = pose[:, :2] + od.local(increment[:, :2], conjugate)
    axis = od.local(directed(increment[:, 2:] + unit), conjugate)
    return torch.cat((shift, directed(axis) - unit), dim=-1)


class StateRotation(od.ObjectDynamics):
    """A 48-coordinate recurrence with exactly the previous GRU parameter shapes.

    For a fixed row each rotation is orthogonal. The gates depend on h, so the
    full derivative of the state transition is generally not an isometry.
    """

    def __init__(self, variant: str, rms: float = 1.):
        if variant not in MODES:
            raise ValueError("Unknown state-dependent update")
        super().__init__("gru", rms)
        self.variant = variant
        self.scope, self.kind = variant.split("_")
        self.orthogonal = self.kind not in ("gru", "sum")
        if self.orthogonal:
            self.initial[::2] = math.sqrt(2.)

    def write(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Write one [B,48] code, reading the previous state before changing it."""
        if self.kind == "gru":
            return self.cell(q, h)
        context = h - self.initial
        if self.kind == "tangent":
            proposal = self.cell(q, context)
            return tangent_rotation(h, proposal - context)
        a = F.linear(q, self.cell.weight_ih, self.cell.bias_ih)
        feedback = q if self.kind == "open" else context
        b = F.linear(feedback, self.cell.weight_hh, self.cell.bias_hh)
        ir, iz, iv = a.chunk(3, dim=-1)
        jr, jz, jv = b.chunk(3, dim=-1)
        candidate = torch.tanh(q + iv + torch.sigmoid(ir + jr) * jv)
        angle = .5 * torch.sigmoid(iz + jz) * candidate
        if self.kind == "sum":
            return h + angle
        even, odd = angle.chunk(2, dim=-1)
        if self.kind == "plane":
            even, odd = even + odd, torch.zeros_like(odd)
        return apply_cyclic_givens(h, even, odd)

    def forward(self, physical: torch.Tensor, dz: torch.Tensor, method: str = "keep",
                start: torch.Tensor | None = None) -> od.Forecast:
        """Predict five relative poses from [B,5,22] commands and [B,5,192] JEPA differences."""
        if (method not in INTERVENTIONS or physical.shape != (len(dz), 5, 22)
                or dz.shape != (len(dz), 5, od.OBS_DIM) or physical.device != dz.device
                or physical.dtype != dz.dtype or not len(dz)):
            raise ValueError("Invalid physical and JEPA histories")
        if self.scope == "global":
            if self.kind == "last":
                if method != "keep":
                    raise ValueError("Independently trained reset uses the standard input")
                method = "reset"
            return super().forward(physical, dz, method, start)
        if self.scope == "path" or method == "no_dream":
            dz = torch.zeros_like(dz)
        if self.kind == "last" and method != "keep":
            raise ValueError("Independently trained reset uses the standard input")
        projected = torch.tanh(self.image(dz / self.rms))
        origin = self.initial.expand(len(dz), -1)
        h = origin
        pose = physical.new_zeros((len(physical), 4))
        poses, states, codes = [], [], []
        for i in range(5):
            path = in_body(physical[:, i], pose)
            q = torch.tanh(self.angle(F.silu(self.input(torch.cat((path, projected[:, i]), -1)))))
            if self.kind == "last" or method == "reset":
                h = self.write(origin, q)
            elif method == "swap" and i == 2:
                h = self.write(self.write(states[0], q), codes[1])
            else:
                h = self.write(h, q)
            history = h - origin if method != "current" else torch.zeros_like(h)
            output = self.output(F.silu(self.read(torch.cat((q, history), -1))))
            pose = compose(pose, output)
            poses.append(pose)
            states.append(h)
            codes.append(q)
        return od.Forecast(torch.stack(poses, 1), torch.stack(states, 1), torch.stack(codes, 1))

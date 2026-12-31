"""Condition five-block visual forecasts on a moving object and orthogonal memory.

One observation and a candidate provide all the state needed for an unroll.
No temporal supervision, neighboring candidate or target image is used at
inference. A feedback object can be created only from an observed endpoint.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import object_dynamics as od
from . import state_rotation as sr
from .patch_motion import Motion

VARIANTS = {"ring": "local_ring", "plain": "local_ring", "pose": "local_ring",
            "path": "path_ring", "plane": "local_plane", "sum": "local_sum",
            "last": "local_last", "gru": "local_gru"}
ABLATIONS = ("current", "reset", "swap", "no_dream")
ONLINE = ("none", "joint", "visual", "memory", "constant")


class Inputs(NamedTuple):
    """One row per independent candidate. Start [B,192], rollout [B,5,192]."""
    start: torch.Tensor
    rollout: torch.Tensor
    geometry: torch.Tensor  # [B,5,22] in the first frame's axes

    def select(self, rows: torch.Tensor) -> Inputs:
        return Inputs(*(t.index_select(0, rows) for t in self))


class Targets(NamedTuple):
    """Outcomes for training only. Validity refers to the 4D image pose."""
    codes: torch.Tensor
    pose: torch.Tensor
    valid: torch.Tensor

    def select(self, rows: torch.Tensor) -> Targets:
        return Targets(*(t.index_select(0, rows) for t in self))


class Forecast(NamedTuple):
    """Predicted relative pose, corrected code and history relative to its origin."""
    pose: torch.Tensor
    codes: torch.Tensor
    memory: torch.Tensor


def as_image(pose: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Embed a visual pose [B,6] in the existing two-region observer interface."""
    n = len(pose)
    if pose.shape != (n, 6) or valid.shape != (n,) or valid.dtype != torch.bool:
        raise ValueError("Expected a pair of centres, orientation and validity")
    regions = pose.new_zeros(n, 2, 9)
    regions[:, :, :2] = pose[:, :4].reshape(-1, 2, 2)
    regions[:, 1, 4:6] = pose[:, 4:]
    regions[:, :, 7] = valid[:, None]
    regions[:, 1, 8] = valid
    return regions


def candidate(start: torch.Tensor, initial: torch.Tensor, previous: torch.Tensor,
              actions: torch.Tensor, forecast: torch.Tensor, response: Motion) -> Inputs:
    """Build a self-contained input, with no access to any other window."""
    n = len(actions)
    if start.shape != (n, 192) or forecast.shape != (n, 5, 192):
        raise ValueError("Expected one visual start and five conditional predictions")
    path = od.trajectory(initial, previous, actions, response)
    g = torch.where(od.observed(initial)[:, None, None], od.geometry(path), 0.)
    return Inputs(start, forecast, g.to(dtype=start.dtype))


def response_fit(measured: torch.Tensor, physical: torch.Tensor) -> Motion:
    """Fit lag and slope on five horizons from starts with a logged preceding action."""
    n = len(measured)
    if not n or measured.shape != (n, 10, 2, 9) or physical.shape != (n, 45, 2):
        raise ValueError("Ten frames and forty-five commands required")
    x = measured[:, :, 0].double()
    u = physical.double()
    a = torch.arange(1, 5, device=x.device)[:, None]
    b = a+torch.arange(1, 6, device=x.device)
    pos = u.cumsum(1)
    total = pos[:, 5*b-1]-pos[:, 5*a-1]
    edge = u[:, 5*a-1]-u[:, 5*b-1]
    mask = (x[:, a, 7] > 0) & (x[:, b, 7] > 0)
    features = torch.stack((total, edge), -1)[mask].reshape(-1, 2)
    delta = (x[:, b, :2]-x[:, a, :2])[mask].reshape(-1)
    gram = features.T @ features
    if (len(delta) < 3 or not torch.isfinite(gram).all() or not torch.isfinite(delta).all()
            or not torch.linalg.cond(gram) < 1.e10):
        raise ValueError("Unidentifiable pusher response")
    return Motion(*torch.linalg.solve(gram, features.T @ delta).tolist())


class ScenePredictor(nn.Module):
    """48D observation memory with a shared object and visual prediction readout."""

    def __init__(self, variant: str, world_rms: float, error_rms: torch.Tensor) -> None:
        super().__init__()
        if (variant not in VARIANTS or error_rms.shape != (5,) or not torch.isfinite(error_rms).all()
                or (error_rms <= 0).any()):
            raise ValueError("Unknown model or invalid training-only scales")
        self.variant = variant
        self.core = sr.StateRotation(VARIANTS[variant], world_rms)
        self.register_buffer("scale", error_rms.detach().clone().float())
        self.register_buffer("axis", torch.tensor((1., 0.)))
        self.register_buffer("mirror", torch.tensor((1., -1.)))
        self.repair = nn.Sequential(nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 192))
        nn.init.zeros_(self.repair[-1].weight)
        nn.init.zeros_(self.repair[-1].bias)

    def compose(self, pose: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        """Object motion composition in the rotating frame, with safe zero fallback."""
        def unit(v):
            length = v.norm(dim=-1, keepdim=True)
            return torch.where(length > 1.e-8, v/length.clamp_min(1.e-8), self.axis)
        inv = (pose[:, 2:]+self.axis)*self.mirror
        p = pose[:, :2] + od.local(change[:, :2], inv)
        angle = unit(od.local(unit(self.axis+change[:, 2:]), inv))
        return torch.cat((p, angle-self.axis), dim=-1)

    def forward(self, x: Inputs, mode: str = "keep") -> Forecast:
        """Predict at each prefix. Swapping writes two and three affects prefix three onward."""
        if (not len(x.start) or x.geometry.shape != (len(x.start), 5, 22)
                or mode not in ("keep", *ABLATIONS) or mode != "keep" and self.variant != "ring"):
            raise ValueError("Unexpected candidate or intervention")
        core = self.core
        delta = od.increments(x.start, x.rollout)
        if self.variant == "path" or mode == "no_dream":
            delta = torch.zeros_like(delta)
        visual = torch.tanh(core.image(delta/core.rms))
        start = h = core.initial.expand(len(delta), -1)
        pose = delta.new_zeros((len(delta), 4))
        codes, states, observations = [], [], []
        for i, (frame, image) in enumerate(zip(x.geometry.unbind(1), visual.unbind(1), strict=True)):
            parts = frame.reshape(-1, 11, 2)
            paths = torch.cat((parts[:, :6]-.5*pose[:, None, :2], parts[:, 6:]), 1)
            g = od.local(paths, self.axis+pose[:, 2:]).flatten(1)
            q = torch.tanh(core.angle(F.silu(core.input(torch.cat((g, image), dim=-1)))))
            if mode == "swap" and i == 2:
                h = core.write(core.write(states[0], q), codes[1])
            else:
                h = core.write(start if mode == "reset" or self.variant == "last" else h, q)
            extra = torch.zeros_like(h) if mode == "current" else h-start
            p = core.output(F.silu(core.read(torch.cat((q, extra), -1))))
            pose = self.compose(pose, p)
            codes.append(q)
            states.append(h)
            observations.append(pose)
        memory = torch.stack(states, 1)-start[:, None]
        if mode == "current":
            memory = torch.zeros_like(memory)
        correction = self.repair(torch.cat((torch.stack(codes, 1), memory, visual), dim=-1))
        return Forecast(torch.stack(observations, 1), x.rollout+correction*self.scale[:, None], memory)


def structure(predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """Compare centered change Gram matrices across samples, never across horizons."""
    def gram(x):
        a = (x-x.mean(0, keepdim=True)).transpose(0, 1)
        return (a @ a.transpose(1, 2))/a.size(-1)
    a, b = gram(predicted), gram(actual)
    return ((a-b).square().mean((1, 2))/b.square().mean((1, 2)).clamp_min(1.e-8)).mean()


def training_loss(net: ScenePredictor, x: Inputs, y: Targets) -> torch.Tensor:
    """Total and three separate training losses. Missing images carry no pose target."""
    out = net(x)
    error = torch.where(y.valid[..., None], out.pose-y.pose, 0.)
    elem = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.25, reduction="none").mean(-1)
    pose = (elem.sum(0)/y.valid.sum(0).clamp_min(1)).mean()
    mse = ((out.codes-y.codes)/net.scale[:, None]).square().mean()
    relation = structure(out.codes-x.start[:, None], y.codes-x.start[:, None])
    loss = pose + (0. if net.variant == "pose" else .25)*mse
    loss = loss + (0. if net.variant in ("pose", "plain") else .10)*relation
    return torch.stack((loss, pose, mse, relation))


class Feedback(NamedTuple):
    """One realized transition only. All three tensors are detached and owned by the row."""
    visual: torch.Tensor
    memory: torch.Tensor
    residual: torch.Tensor


def record(start: torch.Tensor, out: Forecast, observed: torch.Tensor, blocks: int) -> Feedback:
    """Commit one completed prefix; no terminal goal or unexecuted tail is read."""
    if (type(blocks) is not int or not 1 <= blocks <= 5 or start.shape != observed.shape
            or start.shape != (len(start), 192) or out.codes.shape != (len(start), 5, 192)
            or out.memory.shape != (len(start), 5, 48)):
        raise ValueError("Provide aligned visual endpoints and a completed prefix")
    y = out.codes[:, blocks-1]
    return Feedback(*[v.detach().clone() for v in (y-start, out.memory[:, blocks-1], observed-y)])


def apply(feedback: Feedback, start: torch.Tensor, out: Forecast, mode: str) -> torch.Tensor:
    """Use a regularized one-example update with keys of unit norm.

    A single row can be shared explicitly across its own 300 candidate plans.
    A normalized nonzero key has unit ridge penalty. A zero
    feature supplies zero evidence in that block.
    """
    n = len(start)
    if (mode not in ONLINE or start.shape != (n, 192) or out.codes.shape != (n, 5, 192)
            or out.memory.shape != (n, 5, 48) or feedback.visual.shape != (n, 192)
            or feedback.memory.shape != (n, 48) or feedback.residual.shape != (n, 192)):
        raise ValueError("Expected one feedback per query row")
    if mode == "none":
        return out.codes
    def cosine(v, z):
        return (F.normalize(v, dim=-1, eps=1.e-8)[:, None]*F.normalize(z, dim=-1, eps=1.e-8)).sum(-1)
    if mode == "constant":
        factor = torch.ones_like(out.codes[..., 0])
    elif mode == "visual":
        factor = cosine(feedback.visual, out.codes-start[:, None])
    elif mode == "memory":
        factor = cosine(feedback.memory, out.memory)
    else:
        factor = .5*(cosine(feedback.visual, out.codes-start[:, None])+cosine(feedback.memory, out.memory))
    return out.codes + .5*factor.clamp(-1., 1.)[..., None]*feedback.residual[:, None]

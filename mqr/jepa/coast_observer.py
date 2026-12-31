"""Use an observed camera endpoint to read a history of nominal JEPA forecasts.

The visual and motor calibration below is for the fixed-view two-link Reacher.
A rotation of a state and an external port implements a variable damping filter.
The retained state alone is contractive, not norm preserving.
"""
from __future__ import annotations

from math import sqrt
from typing import NamedTuple

import numpy as np
import torch

from .coast import cancel_impulse
from .orthogonal_innovation import Path
from .temporal_trust import events, trace

METHODS = ("ring", "swap", "sum", "lag", "command", "time", "start", "end", "mean", "ema", "recent")
LAWS = ("residual", "full")


def extent(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a bend cosine and visibility per [B,224,224,3] RGB, without joint labels."""
    if images.ndim != 4 or images.shape[1:] != (224, 224, 3) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 Reacher images")
    mask = images[..., 0].astype(np.int16)-images[..., 2] > 94
    x = np.arange(224)-111.5
    r2 = np.square(x[:, None])+np.square(x[None, :])
    n = mask.sum((1, 2))
    moment = (mask*r2).sum((1, 2))/np.maximum(1, n)
    bend = np.clip(2*moment/(47.5**2)-5/3, -1., 1.)
    return bend, (64 <= n) & (n <= 2048)


def smooth(path: Path, observed: torch.Tensor, bend: torch.Tensor, method: str) -> torch.Tensor:
    """Return [B,6] posture knots using one endpoint update at the second decision.

    The [B,2] bend measurements come from the first and current camera frame.
    The final forecast is replaced with the real measurement, never the goal.
    """
    if (method not in METHODS or path.start.size(1) != 192 or path.command.size(2) != 10
            or observed.shape != path.start.shape or observed.dtype != path.start.dtype
            or bend.shape != (len(observed), 2) or bend.dtype != torch.float64
            or observed.device != path.start.device or bend.device != observed.device):
        raise ValueError("Expected aligned source features, observations and paired bend measurements")
    batch = len(observed)
    initial, end = bend.split(1, -1)
    if method in ("start", "end", "mean", "ema", "recent"):
        fixed = initial if method == "start" else end
        if method in ("mean", "ema"):
            fixed = torch.zeros_like(fixed)
        return fixed.expand(batch, 6)
    progress = torch.arange(1, 5, device=bend.device, dtype=bend.dtype)[None]/5
    if method != "time":
        corrected = torch.cat((path.prediction[:, :4], observed[:, None]), dim=1)
        q = events(Path(path.start, corrected, path.command))
        if method == "command":
            q = q[..., -2:]
        h = trace(q, "ring" if method == "command" else method)
        pole = torch.zeros_like(h[:, :1])
        pole[:, :, -1] = 1.
        prefix = h-pole
        last = prefix[:, -1:]
        progress = (progress+(prefix[:, :4]*last).sum(-1))/(1.+last.square().sum(-1))
    middle = initial+(end-initial)*progress.clamp(0., 1.)
    return torch.cat((initial, middle, end), 1)


def inverse2(matrix: torch.Tensor) -> torch.Tensor:
    """Inverse of a batch of symmetric positive definite 2 by 2 matrices."""
    a, c, b = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]
    determinant = a*b-c*c
    return torch.stack((b, -c, -c, a), -1).reshape_as(matrix)/determinant[..., None, None]


def ports(c: torch.Tensor, *, ema: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct commuting symmetric D and B for a rotation [[D,B],[-B,D]]."""
    if c.dtype != torch.float64 or not c.isfinite().all() or (c.abs() > 1.).any():
        raise ValueError("Expected finite cosine in double precision")
    eye = torch.eye(2, dtype=c.dtype, device=c.device)
    if ema:
        return tuple((eye*sqrt(v)).expand(*c.shape, 2, 2) for v in (.8, .2))
    cross = .000189+.000274*c
    m = torch.stack((.000598+2*cross, cross, cross, torch.full_like(c, .000189)), -1)
    # Integrator damping .01 times the native .02 s substep.
    d = eye-.0002*inverse2(m.reshape(*c.shape, 2, 2)+.0002*eye)
    a = eye-d @ d
    det = a[..., 0, 0]*a[..., 1, 1]-a[..., 0, 1].square()
    root = det.sqrt()[..., None, None]
    tr = a.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    b = (a+root*eye)/(tr+2*root).sqrt()
    return d, b


class Momentum(NamedTuple):
    """Full, recent and their difference in summed physical request units."""
    full: torch.Tensor
    recent: torch.Tensor
    residual: torch.Tensor
    energy_error: torch.Tensor


def propagate(knots: torch.Tensor, history: torch.Tensor, actions: torch.Tensor,
              method: str) -> Momentum:
    """Two-state observer over five prior and 25 issued physical requests per row."""
    if (method not in METHODS or knots.shape != (len(knots), 6) or knots.dtype != torch.float64
            or history.shape != (len(knots), 5, 2) or actions.shape != (len(knots), 25, 2)
            or any(x.device != knots.device or not x.is_floating_point() or not x.isfinite().all()
                   for x in (history, actions))):
        raise ValueError("Expected paired posture knots and real action histories")
    r = (torch.arange(10, device=knots.device, dtype=knots.dtype)+.5)/10
    mids = knots[:, :-1, None]+knots.diff(dim=1)[..., None]*r
    poses = torch.cat((knots[:, :1].expand(-1, 10), mids.flatten(1)), dim=1)
    u = torch.cat((history, actions), dim=1).double().clamp(-1., 1.).repeat_interleave(2, 1)
    if method == "recent":
        u[:, :50] = 0.
    d, b = ports(poses, ema=method == "ema")
    x = (inverse2(b) @ d @ (u[..., None]*.5))
    state = knots.new_zeros((len(knots), 2, 2))
    errors = []
    for i in range(60):
        if i == 50:
            # The second column starts with zero velocity immediately before request 21.
            state = torch.stack((state[:, :, 0], torch.zeros_like(state[:, :, 0])), dim=-1)
        incoming = x[:, i].expand_as(state)
        future = d[:, i] @ state + b[:, i] @ incoming
        outgoing = d[:, i] @ incoming - b[:, i] @ state
        error = (future.square()+outgoing.square()-state.square()-incoming.square()).sum(1)
        errors.append(error.abs().amax(1))
        state = future
    full, recent = state.unbind(-1)
    return Momentum(full, recent, full-recent, torch.stack(errors, 1).amax(1))


def revise(queue: np.ndarray, result: Momentum, visible: np.ndarray, law: str) -> np.ndarray:
    """Preserve the unmodified [B,25,2] nominal plan if either camera measurement is unavailable."""
    if law not in LAWS or visible.shape != (len(queue),) or visible.dtype != np.bool_:
        raise ValueError("Unknown correction or camera mask")
    s = (result.residual if law == "residual" else result.full).detach().cpu().numpy()
    return cancel_impulse(queue, np.where(visible[:, None], s, 0.))

"""One-episode residual learning on two frozen JEPA proposals.

Only the first plan has had a chance to affect the environment. The ten
imagined increments supply a local linear model, never ten measurements.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from .orthogonal_innovation import Path
from .temporal_trust import events, trace

HYBRID = ("write_sum", "write_swap", "write_lag")
METHODS = ("ring", "frozen", "negative", "no_content", "swap", "sum",
           "instant", "lag", "constant", "command", *HYBRID)
RIDGE = .1
TIE = 1.e-12


class Review(NamedTuple):
    choice: torch.Tensor
    risk: torch.Tensor
    confidence: torch.Tensor
    condition: torch.Tensor
    beta: torch.Tensor
    correction: torch.Tensor
    variance: torch.Tensor
    prediction: torch.Tensor


def prefix(path: Path, mode: str) -> torch.Tensor:
    """Unit history [N,5,H] just before each command block. The pole precedes block one."""
    if mode not in METHODS:
        raise ValueError("Unknown memory")
    q = events(path)
    if mode == "command":
        q = q[..., path.start.size(1):]
    kind = "ring" if mode in ("command", "frozen", "negative", "no_content", *HYBRID) else mode
    h = trace(q, kind)
    pole = torch.zeros_like(h[:, :1])
    pole[:, :, -1] = 1.
    return torch.cat((pole, h[:, :-1]), dim=1)


def confidence(c: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Content and latent triples [N,3,F], ordered as start, goal, observation."""
    if (any(v.ndim != 3 or v.size(1) != 3 or not v.numel() or not v.is_floating_point()
            for v in (c, z)) or len(c) != len(z) or c.device != z.device):
        raise ValueError("Expected aligned visual triples")

    def progress(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, g, y = v.double().unbind(1)
        d = g-x
        size = d.square().sum(1)
        return ((y-x)*d).sum(1)/size.clamp_min(1.e-20), size > 1.e-20

    a, valid = progress(c)
    b, allowed = progress(z)
    return torch.where(valid & allowed, (1.+4.*(a-b).square()).reciprocal(), 0.)


def decide(risk: torch.Tensor) -> torch.Tensor:
    """First option within the declared tolerance of the minimum, Direct first."""
    if risk.ndim != 2 or risk.size(1) != 5 or not len(risk) or not torch.isfinite(risk).all():
        raise ValueError("Expected five finite risks")
    return (risk <= risk.amin(1, keepdim=True)+TIE).int().argmax(1)


@torch.no_grad()
def evaluate(first: Path, second: Path, goals: torch.Tensor, codes: torch.Tensor,
             requests: torch.Tensor, mode: str = "ring") -> Review:
    """Predict five suffixes from two nominal paths, two goals [N,2,Z] and RGB codes [N,3,C].

    requests [N,5,5,5*A] contains the original command and four alternatives.
    The first plan must have completed all 25 controls without an early hit.
    """
    n, d = first.start.shape
    width = first.command.size(2)
    values = (first.start, first.prediction, first.command, second.start, second.prediction,
              second.command, goals, codes, requests)
    if (first.start.shape != second.start.shape or second.command.shape != first.command.shape
            or requests.shape != (n, 5, 5, width) or goals.shape != (n, 2, d)
            or any(v.device != first.start.device or not v.is_floating_point()
                   or not torch.isfinite(v).all() for v in values)
            or not torch.equal(requests[:, 0], second.command)):
        raise ValueError("Inconsistent nominal plans, goals or candidate commands")

    h = torch.cat([prefix(p, mode) for p in (first, second)], 1)
    u = torch.cat((first.command, second.command), 1).double()
    y = torch.cat([torch.cat((p.start[:, None], p.prediction), 1).double().diff(dim=1)
                   for p in (first, second)], 1)
    context = (1.+h @ h.mT)/(2.*width)
    gram = (u @ u.mT)*context
    a = gram + RIDGE*torch.eye(10, dtype=u.dtype, device=u.device)
    # Cross products of cumulative alternative-minus-nominal keys with nominal rows.
    delta = requests.double()-u[:, None, 5:]
    cross = ((delta @ u.mT[:, None])*context[:, None, 5:]).cumsum(dim=2)
    pair = (delta @ delta.mT)*context[:, None, 5:, 5:]
    norm2 = pair.cumsum(-1).cumsum(-2).diagonal(dim1=-2, dim2=-1)
    factors = torch.linalg.solve(a, torch.cat((y, cross.flatten(1, 2).mT), dim=-1))
    nominal = factors[:, :, :d]
    coeff = factors[:, :, d:].mT.reshape_as(cross)
    var = (norm2 - (cross*coeff).sum(-1)).clamp_min(0.)
    var = var*((nominal*y).mean((1, 2)))[:, None, None]
    base = second.prediction[:, None].double()+cross @ nominal[:, None]

    # One measured residual. Only the cumulative first-plan key is a support example.
    if mode in HYBRID:
        key = torch.cat([prefix(p, mode[6:]) for p in (first, second)], 1)
        relation = (1.+key @ key.mT)/(2.*width)
        gram = (u @ u.mT)*relation
        cross = ((delta @ u.mT[:, None])*relation[:, None, 5:]).cumsum(dim=2)
    dot = gram[:, 5:, :5].sum(-1).cumsum(1)[:, None]+cross[..., :5].sum(-1)
    beta = dot/(1.+gram[:, :5, :5].sum((1, 2)))[:, None, None]
    c = confidence(codes, torch.stack((first.start, goals[:, 0], second.start), 1))
    if mode == "frozen":
        c = torch.zeros_like(c)
    elif mode == "no_content":
        c = torch.ones_like(c)
    sign = -1 if mode == "negative" else 1
    e = second.start.double()-first.prediction[:, -1].double()
    raw = (sign*c[:, None, None]*beta)[..., None]*e[:, None, None]
    bound = .5*(goals[:, 1].double()-second.start.double()).norm(dim=-1)
    size = raw.norm(dim=-1)
    scale = (bound[:, None, None]/size.clamp_min(1.e-30)).clamp_max(1.)
    correction = raw*scale[..., None]
    prediction = base + correction
    mse = (prediction-goals[:, 1, None, None].double()).square().mean(-1)
    risk = ((mse+var)[..., 2:]*mse.new_tensor([.4, .35, .25])).sum(-1)
    eigen = torch.linalg.eigvalsh(a)
    result = Review(decide(risk), risk, c, eigen[:, -1]/eigen[:, 0], beta,
                    correction.norm(dim=-1), var, prediction)
    if any(not x.isfinite().all() for x in result):
        raise FloatingPointError("Nonfinite single-episode update")
    return result

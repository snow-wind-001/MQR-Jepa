"""Swap visual feedback keys independently of the downstream command memory."""
from __future__ import annotations

import math

import torch

from . import visual_port as port

KEYS = ("offline", "time", "sum", "swap", "instant", "full", "lag", "decay")
VARIANTS = {name: ("ring", name) for name in KEYS}
VARIANTS.update({kind+"_"+key: (kind, key) for kind in ("gru", "add") for key in ("offline", "time")})


def events(history: port.History) -> torch.Tensor:
    """Return the same five pre-measurement innovations [B,5,194] as the main controller."""
    history.validate()
    change = torch.cat((history.start[:, None], history.forecast), 1).double().diff(dim=1)
    command = history.issued.double().clamp(-1., 1.).reshape(-1, 5, 5, 2).mean(2)
    return torch.cat((change/math.sqrt(384.), command/2.), -1)


def prefixes(q: torch.Tensor, kind: str) -> torch.Tensor:
    """Construct normalized keys for successive prefixes, before applying the progress term."""
    if q.ndim != 3 or q.shape[1] != 5 or not q.is_floating_point() or not q.isfinite().all():
        raise ValueError("Expected a finite five-block history")
    if kind in ("sum", "instant", "full", "lag", "swap", "ring"):
        return port.time.trace(q, kind)
    if kind != "decay":
        raise ValueError("Unknown finite-memory key")
    state = torch.zeros_like(q[:, 0])
    history = []
    for t in q.unbind(1):
        state = .5*state+t
        history.append(state)
    x = torch.cat((torch.stack(history, 1), torch.ones_like(q[:, :, :1])), -1)
    return x/x.norm(dim=-1, keepdim=True)


def features(history: port.History, key: str) -> port.Features:
    """Each key sees only past requests, forecasts, and the same two camera codes."""
    if key in ("offline", "time", "sum", "swap", "ring"):
        return port.features(history, key)
    h = prefixes(events(history), key)
    pole = torch.zeros_like(h[:, :1])
    pole[:, :, -1] = 1.
    h = h-pole
    t = torch.arange(1, 5, device=h.device, dtype=h.dtype)/5.
    correlation = (h[:, :4]*h[:, 4:]).sum(-1)
    beta = ((t+correlation)/(1.+h[:, -1].square().sum(-1, keepdim=True))).clamp(-1., 1.)
    return port.Features(history.measured, history.forecast, history.issued.clamp(-1., 1.),
                         beta.to(history.measured))

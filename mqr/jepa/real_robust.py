"""Support-only leverage control for offline UR5 command shape experiments."""
from __future__ import annotations

import torch

from .arrival_memory import aligned
from .real_shape import Context, centered, pairs

METHODS = ("ring", "swap", "sum", "ema", "last", "fifo", "pool")
TREATMENTS = ("plain", "robust", "permuted", "balanced", "endpoint", "both", "crossfit")


def influence(commands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute segment weights [N] and threshold from past [N,T,2] physical commands."""
    if commands.ndim != 3 or commands.shape[-1] != 2:
        raise ValueError("Expected command windows")
    aligned(commands)
    peak = commands.double().norm(dim=2).amax(1)
    m = peak.quantile(.5)
    limit = m + (6.*1.4826)*(peak-m).abs().quantile(.5)
    if limit <= 0.:
        raise ValueError("Unsupported stationary scale")
    return (limit/peak.clamp_min(limit)).pow(4), limit


def weighted(x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """One or multiple diagonal-weight ridge fits. [N,F],[N,P],[M,N] to [M,F,P]."""
    if (x.ndim != 2 or y.ndim != 2 or weights.ndim != 2 or len(y) != len(x) or
            weights.shape[1] != len(x) or (weights < 0.).any() or (weights.sum(1) <= 0.).any()):
        raise ValueError("Invalid design or weights")
    aligned(x, y, weights)
    left = x.T[None]*weights[:, None]
    gram = left@x
    gram = gram+torch.diag_embed(.01*gram.diagonal(dim1=1, dim2=2))
    active = gram.diagonal(dim1=1, dim2=2) != 0.
    gram = gram+torch.diag_embed((~active).to(x))
    return torch.linalg.solve(gram, left@y)


def features(context: Context, method: str) -> torch.Tensor:
    """Match an eight-column rotation head with the mean and energy of the same history."""
    if method != "pool":
        return context.features(method)
    past = context.history[:, :4]
    return torch.cat((context.features("last"), past.mean(1), past.square().sum((1,2))[:,None]), 1)


def training_weights(episode: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Append all episode-removal controls without changing any issued plans."""
    groups, inverse, counts = torch.unique(episode, sorted=True, return_inverse=True, return_counts=True)
    index = torch.randperm(len(w), generator=torch.Generator().manual_seed(74349)).to(w.device)
    one = torch.ones_like(w)
    base = torch.stack((one, w, w[index], one/counts[inverse], one, w, w))
    return torch.cat((base, (groups[:,None] != episode[None]).to(w)), 0), groups


@torch.no_grad()
def fit(ids: torch.Tensor, change: torch.Tensor, commands: torch.Tensor, endpoint: torch.Tensor,
        scale: float) -> dict[str, torch.Tensor]:
    """Train all shape heads on prior disjoint command segments with causal context only."""
    if (change.ndim != 2 or commands.shape != (len(change),25,2) or len(ids) != len(change)
            or ids.device != change.device or change.dtype != torch.float64 or endpoint.shape != (change.shape[1],2)):
        raise ValueError("Wrong support rows")
    aligned(change, commands, endpoint)
    pos = pairs(ids)
    past = commands[pos-1, -5:]
    y = commands[pos]
    ep = ids[:, 0]
    endpoint_w, threshold0 = influence(commands)
    w, threshold = influence(torch.cat((past, y), 1))
    all_w, groups = training_weights(ep[pos], w)
    split = torch.arange(4, device=ep.device)[:,None] != (ep%4)[None]
    end_weights = torch.cat((w.new_ones(1, len(ep)), endpoint_w[None], split.to(w)))
    maps = weighted(change, commands.sum(1), end_weights)
    if (maps[0]-endpoint).abs().max() > 1.e-9:
        raise ValueError("Wrong frozen endpoint")
    cross = torch.bmm(change[pos,None], maps[2+ep[pos]%4]).squeeze(1)/25.
    real = Context(change[pos], past, y.mean(1), scale)
    oof = Context(change[pos], past, cross, scale)
    out = dict(weights=all_w, groups=groups, endpoint_w=endpoint_w, thresholds=torch.stack((threshold0,threshold)),
               endpoint=endpoint, robust_endpoint=maps[1], cross=cross)
    residual = centered(y).flatten(1)
    for name in METHODS:
        bank = weighted(features(real, name), residual, all_w)
        bank[TREATMENTS.index("crossfit")] = weighted(features(oof, name), residual, w[None])[0]
        out[name] = bank
    return out


@torch.no_grad()
def infer(heads: dict[str, torch.Tensor], change: torch.Tensor, history: torch.Tensor,
          scale: float) -> dict[str, torch.Tensor]:
    """Return plans [T,B,25,2] for the main treatments and episode-removal controls."""
    a = change@heads["endpoint"]/25.
    b = change@heads["robust_endpoint"]/25.
    c, r = Context(change, history, a, scale), Context(change, history, b, scale)
    start, end = TREATMENTS.index("endpoint"), TREATMENTS.index("both")+1
    outputs = {}
    n = len(heads["weights"])
    velocity = a[None,:,None].expand(n,-1,25,-1).clone()
    velocity[start:end] = b[None,:,None]
    for name in METHODS:
        z, w = features(c,name), heads[name]
        result = z@w
        result[start:end] = features(r,name)@w[start:end]
        outputs[name] = velocity+centered(result.reshape(-1,25,2)).reshape_as(velocity)
    return outputs

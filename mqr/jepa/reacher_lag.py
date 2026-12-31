"""Compare possible actuator responses with one later image, before the next plan."""
from __future__ import annotations

import torch

GRID = (0., .5, .8)
HISTORIES = ("full", "integral", "swap", "recent")
METHODS = (*HISTORIES, "endpoint", "direction")


def branches(requests: torch.Tensor, poles: tuple[float, ...] = GRID) -> torch.Tensor:
    """Map [N,T,2] requests to [N,K,T,2] forces with K orthogonal scalar ports.

    The unused output of each port is discarded. The retained output has
    exactly the same transfer function as a unit-gain exponential smoother.
    """
    if (requests.ndim != 3 or requests.size(-1) != 2 or not requests.numel()
            or not requests.is_floating_point() or not torch.isfinite(requests).all()
            or not poles or not all(0. <= p < 1. for p in poles)):
        raise ValueError("Need finite two-axis commands and stable poles")
    p = torch.tensor(poles, device=requests.device, dtype=torch.float64)[None, :, None]
    gain = (1.-p.square()).sqrt()
    h = p.new_zeros((len(requests), len(poles), 2))
    result = []
    for command in requests.double().clamp(-1., 1.).unbind(1):
        h = p*h+gain*command[:, None]
        result.append(h)
    return torch.stack(result, 2)*((1.-p)/(1.+p)).sqrt().unsqueeze(2)


def histories(requests: torch.Tensor) -> torch.Tensor:
    """Return [N,4,K,25,2] for full, impulse-matched, swapped and five-step hypotheses."""
    if requests.ndim != 3 or requests.shape[1:] != (25, 2):
        raise ValueError("Expected a complete 25-step physical request queue")
    x = branches(requests)
    compact = x.mean(2, keepdim=True).expand_as(x)
    swapped = torch.cat((x[:, :, :5], x[:, :, 10:15], x[:, :, 5:10], x[:, :, 15:]), 2)
    recent = torch.cat((x[:, :1, :20].expand(-1, len(GRID), -1, -1), branches(requests[:, 20:])), 2)
    return torch.stack((x, compact, swapped, recent), 1)


def predict(model: torch.nn.Module, initial: torch.Tensor, forces: torch.Tensor,
            scale: torch.Tensor) -> torch.Tensor:
    """Predict [N,F,K,192] endpoints using frozen LeWM, without an observed endpoint or goal."""
    if (forces.ndim != 5 or not forces.numel() or forces.shape[-2:] != (25, 2)
            or initial.shape != (len(forces), 192) or initial.dtype != torch.float32
            or scale.shape != (2, 2) or not (scale[1] > 0.).all()
            or any(v.device != initial.device or not torch.isfinite(v).all() for v in (initial, forces, scale))
            or model.training):
        raise ValueError("Expected a frozen model, initial codes and finite action histories")
    n, f, k = forces.shape[:3]
    x = ((forces.double()-scale[0])/scale[1]).float().reshape(-1, 1, 5, 10)
    z = initial[:, None, None, :].expand(n, f, k, 192).reshape(-1, 192)
    predictions = []
    for u, h in zip(x.split(128), z.split(128), strict=True):
        inp = dict(pixels=h.new_zeros(len(h), 1, 1, 1), emb=h[:, None, None])
        predictions.append(model.rollout(inp, u)["predicted_emb"][:, 0, -1])
    return torch.cat(predictions).reshape(n, f, k, 192)


def scores(initial: torch.Tensor, forecasts: torch.Tensor, measured: torch.Tensor,
           prototypes: torch.Tensor) -> torch.Tensor:
    """Score one observed endpoint per row. No action outcomes or sibling branches are inputs."""
    n = len(initial)
    if (not n or initial.shape != (n, 192) or measured.shape != initial.shape
            or forecasts.shape != (n, len(HISTORIES), len(GRID), 192)
            or prototypes.shape != (len(GRID), 192)
            or any(x.device != initial.device or not x.is_floating_point() or not torch.isfinite(x).all()
                   for x in (initial, forecasts, measured, prototypes))):
        raise ValueError("Malformed pair of observed and predicted codes")
    x, y, p = initial.double(), measured.double(), forecasts.double()
    costs = (p-y[:, None, None]).square().mean(-1)
    endpoint = (prototypes.double()[None]-y[:, None]).square().mean(-1)
    a, b = p[:, 0]-x[:, None], (y-x)[:, None]
    angle = 1.-(a*b).sum(-1)/(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1.e-12)
    return torch.cat((costs, endpoint[:, None], angle[:, None]), 1)

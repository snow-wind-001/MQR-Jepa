"""Learn a signed motion coordinate from actual images and executed relative commands."""
from __future__ import annotations

import torch

from .arrival_memory import aligned


def displacements(start: torch.Tensor, observed: torch.Tensor, commands: torch.Tensor,
                  reached: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Extract all reached pairs. Shapes [B,D], [B,K,D], [B,K,T,A] and Boolean [B,K]."""
    if (start.ndim != 2 or observed.ndim != 3 or commands.ndim != 4 or
            not observed.shape[1] or observed[:, 0].shape != start.shape or
            commands.shape[:2] != observed.shape[:2] or not min(commands.shape[2:]) or
            reached.shape != observed.shape[:2] or reached.dtype != torch.bool or
            not all(t.device == start.device for t in (reached, observed, commands)) or
            (reached[:, 1:] & ~reached[:, :-1]).any()):
        raise ValueError("Expected aligned, prefix-closed measured intervals")
    aligned(start)
    if observed.dtype != start.dtype or commands.dtype != start.dtype:
        raise ValueError("Mismatched precision")
    if reached.any():
        aligned(start, observed[reached], commands[reached])
    k = observed.shape[1]
    left, right = torch.triu_indices(k+1, k+1, offset=1, device=start.device)
    row, pair = torch.where(reached[:, right-1])
    i, j = left[pair], right[pair]
    z = torch.cat((start[:, None], observed), dim=1)
    act = torch.where(reached[:, :, None, None], commands, 0.).double().sum(dim=2).cumsum(dim=1)
    c = torch.cat((torch.zeros_like(act[:, :1]), act), dim=1)
    return row, i, j, z[row, j].double()-z[row, i].double(), c[row, j]-c[row, i]


def balanced_signs(n: int, seed: int, device: torch.device | str) -> torch.Tensor:
    """Assign an equal number of positive and negative orientations by source, not pair."""
    if n < 2 or n % 2:
        raise ValueError("The random-sign control needs an even number of sources")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return (2*(perm % 2)-1).to(device=device, dtype=torch.float64)


def secant(w: torch.Tensor, previous: torch.Tensor, actual: torch.Tensor, query: torch.Tensor,
           mode: str = "online") -> torch.Tensor:
    """Read [N,D] through W [D,A], using only the previous observed displacement and issued sum."""
    if (w.ndim != 2 or previous.ndim != 2 or previous.shape != query.shape or
            actual.shape != (len(previous), w.shape[1]) or w.shape[0] != previous.shape[1]):
        raise ValueError("Expected a matched prior transition per query")
    aligned(w, previous, actual, query)
    raw = query@w
    if mode == "frozen":
        return raw
    if mode not in ("online", "reverse", "mismatch"):
        raise ValueError("Unknown history ablation")
    direction = previous.roll(previous.shape[-1]//2, -1) if mode == "mismatch" else previous
    residual = (-actual if mode == "reverse" else actual)-previous@w
    denominator = 2.*direction.square().sum(1, keepdim=True)
    factor = (direction*query).sum(1, keepdim=True)/denominator.clamp_min(1.e-24)
    return raw+factor*residual

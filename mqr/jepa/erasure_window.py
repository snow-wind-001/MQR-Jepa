"""Three-frame LeWM predictor used as a matched observer control."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .erasure_memory import Prefix, VISUAL

COMPONENTS = ("action_encoder", "predictor", "pred_proj")


def components(model: nn.Module) -> nn.ModuleDict:
    """Return references only to the trainable part of the public LeWM release."""
    return nn.ModuleDict({key: getattr(model, key) for key in COMPONENTS})


def windows(src: torch.Tensor) -> torch.Tensor:
    """Extract the eight overlapping length-three windows from [B,10,D]."""
    if src.ndim != 3 or src.size(1) != 10:
        raise ValueError("Expected ten input frames")
    return src.unfold(1, 3, 1).transpose(-1, -2).reshape(-1, 3, src.shape[-1])


def batches(z: torch.Tensor, blocks: torch.Tensor, full: torch.Tensor,
            blank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked inputs, executed controls and clean targets, all on the same clock."""
    if (z.shape != (len(full), 11, VISUAL) or blocks.shape != (len(full), 10, 5, 2)
            or full.shape != (len(z),) or full.dtype != torch.bool or blank.shape != (1, VISUAL)):
        raise ValueError("Unaligned training clips")
    seen = (torch.arange(10, device=z.device) < 2)[None, :] | full[:, None]
    return (windows(torch.where(seen.unsqueeze(-1), z[:, :-1], blank)),
            windows(blocks.flatten(2)), windows(z[:, 1:]))


def objective(model: nn.Module, z: torch.Tensor, blocks: torch.Tensor, full: torch.Tensor,
              blank: torch.Tensor) -> torch.Tensor:
    x, u, target = batches(z, blocks, full, blank)
    estimate = model.predict(x, model.action_encoder(u))
    return F.mse_loss(estimate.float(), target.detach())


def estimate(model: nn.Module, prefix: Prefix, *, rollout: bool) -> torch.Tensor:
    """Last-observation forecast [B,192] from a two-frame anchor then erased inputs.

    In rollout mode, every slot from frame 2 onward is a prediction. In window
    mode a slot receives exactly its observed image, including any erasure.
    """
    z, u = prefix
    n = u.size(1)
    if (n < 2 or z.shape != (len(u), n+1, VISUAL) or u.shape[2:] != (5, 2)
            or model.training):
        raise ValueError("Expected a frozen predictor, observed prefix and past actions")
    if not rollout:
        start = max(0, n-3)
        return model.predict(z[:, start:n], model.action_encoder(u[:, start:].flatten(2)))[:, -1]
    context = z[:, :2]
    for end in range(2, n+1):
        command = u[:, max(0, end-3):end].flatten(2)
        x = model.predict(context, model.action_encoder(command))[:, -1:]
        context = torch.cat((context[:, -2:], x), 1)
    return x[:, 0]

"""Source-only population statistics for the two projections in an INTACT RGB model."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn

LAYERS = {"z": "projector.net.1", "p": "pred_proj.net.1"}
# A P estimate is conditional on which projector produced its training input.
MODES = {"base": ("old_z", "old_p"), "z": ("new_z", "old_p"),
         "p": ("old_z", "p_given_old"), "cross": ("new_z", "p_given_old"),
         "both": ("new_z", "p_given_new")}
FIELDS = ("running_mean", "running_var")


def projections(model: nn.Module) -> dict[str, nn.BatchNorm1d]:
    """Require a frozen evaluation model, including dropout and functional attention."""
    layers = {name: layer for name, layer in model.named_modules()
              if isinstance(layer, nn.modules.batchnorm._BatchNorm)}
    if (set(layers) != set(LAYERS.values()) or any(m.training for m in model.modules())
            or any(p.requires_grad for p in model.parameters())
            or any(type(m) is not nn.BatchNorm1d or not m.track_running_stats
                   or m.running_mean.dtype != torch.float32 for m in layers.values())):
        raise ValueError("Expected a fully frozen two-projection INTACT model")
    return {k: layers[name] for k, name in LAYERS.items()}


class Population:
    """Combine unequal [rows, channels] batches with a centered FP64 variance update."""

    def __init__(self, width: int, device: torch.device | str) -> None:
        if width < 1:
            raise ValueError("Invalid projection width")
        self.n = 0
        self.mean = torch.zeros(width, device=device, dtype=torch.float64)
        self.m2 = torch.zeros_like(self.mean)

    def add(self, x: torch.Tensor) -> None:
        if (x.ndim != 2 or not len(x) or x.shape[1] != len(self.mean) or x.dtype != torch.float32
                or x.device != self.mean.device or x.requires_grad):
            raise ValueError("Expected frozen FP32 projection inputs [rows, channels]")
        batch = x.double()
        center = batch.mean(0)
        delta = center - self.mean
        total = self.n + len(x)
        self.m2.add_((batch - center).square().sum(0)).add_(delta.square(), alpha=self.n * len(x) / total)
        self.mean.add_(delta, alpha=len(x) / total)
        self.n = total

    def finish(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n != rows or rows <= 0 or not torch.isfinite(self.mean).all() or not torch.isfinite(self.m2).all():
            raise ValueError("Incomplete or nonfinite calibration distribution")
        return self.mean.float(), (self.m2 / rows).float()


@contextmanager
def setting(model: nn.Module, stats: dict[str, torch.Tensor], mode: str) -> Iterator[None]:
    """Temporarily replace only designated means and variances. Restore on every exit."""
    layers = projections(model)
    if mode not in MODES:
        raise ValueError("Unknown normalization condition")
    changes = []
    for (k, layer), key in zip(layers.items(), MODES[mode], strict=True):
        if key == "old_" + k:
            continue
        for field in FIELDS:
            buffer = getattr(layer, field)
            value = stats[key + "." + field]
            if (buffer.shape != value.shape or value.dtype != buffer.dtype or value.requires_grad
                    or not torch.isfinite(value).all() or (field == "running_var" and (value < 0).any())):
                raise ValueError("Invalid deployment moments")
            changes.append((buffer, buffer.clone(), value))
    try:
        for buffer, _, value in changes:
            buffer.copy_(value)
        yield
    finally:
        for buffer, original, _ in changes:
            buffer.copy_(original)


@torch.no_grad()
def estimate(model: nn.Module, h: torch.Tensor, u: torch.Tensor, adjacent,
             batch: int = 32) -> dict[str, torch.Tensor]:
    """Fit projector and prediction BN on registered [N,8,D] CLS and [N,8,A] commands."""
    layers = projections(model)
    if (h.ndim != 3 or u.ndim != 3 or h.shape[:2] != u.shape[:2] or h.shape[1] != 8 or not len(h)
            or h.device != u.device or h.dtype != torch.float32 or u.dtype != torch.float32
            or batch < 1 or len(h) % batch or not torch.isfinite(h).all() or not torch.isfinite(u).all()):
        raise ValueError("Invalid calibration clips")
    result = {}

    def observe(k, key, rows, collect):
        acc = Population(layers[k].num_features, h.device)
        handle = layers[k].register_forward_pre_hook(lambda _, args: acc.add(args[0]))
        try:
            for i in range(0, len(h), batch):
                collect(h[i:i + batch], u[i:i + batch])
        finally:
            handle.remove()
        for label, value in zip(FIELDS, acc.finish(len(h) * rows), strict=True):
            result[key + "." + label] = value

    def predict(x, commands):
        z = model.projector(x.flatten(0, 1)).reshape_as(x)
        adjacent(model, z, model.action_encoder(commands), 3)

    observe("z", "new_z", 8, lambda x, _: model.projector(x.flatten(0, 1)))
    observe("p", "p_given_old", 15, predict)
    with setting(model, result, "z"):
        observe("p", "p_given_new", 15, predict)
    return result

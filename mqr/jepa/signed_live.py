"""One signed actuator readout on the frozen Direct solver, with optional cross-plan memory."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .arrival_memory import Path
from .signed_control import Correction, MEMORIES, distribute, key, similarity

CONTROLS = {"signed_"+m: Correction(m, 15) for m in
            (*MEMORIES, "fixed", "mirror", "predicted", "opposite")}
CONTROLS.update(signed_random=Correction("fixed", 15, mapping="random_sign"),
                signed_last=Correction("ring", 5), signed_last_fixed=Correction("fixed", 5))


def family(cfg: Correction) -> str | None:
    if cfg.mode in MEMORIES:
        return cfg.mode
    if cfg.mode in ("opposite", "mirror"):
        return "ring"
    if cfg.mode in ("fixed", "predicted"):
        return None
    raise ValueError("Unknown live correction")


@dataclass(frozen=True)
class Record:
    """Per-slot first-plan start [B,D], integrated issued actions [B,2] and key [B,H]."""
    origin: torch.Tensor
    total: torch.Tensor
    match: torch.Tensor

    def select(self, slots: list[int]) -> Record:
        if not slots or sorted(set(slots)) != slots or slots[0] < 0 or slots[-1] >= len(self.origin):
            raise ValueError("Unknown or repeated slot")
        return Record(self.origin[slots], self.total[slots], self.match[slots])

    @property
    def nbytes(self) -> int:
        return sum(x.element_size()*x.numel() for x in (self.origin, self.total, self.match))


def remember(path: Path, physical: torch.Tensor, cfg: Correction) -> Record | None:
    mode = family(cfg)
    if mode is None:
        return None
    if physical.shape != (len(path.start), 25, 2) or physical.device != path.start.device:
        raise ValueError("Unpaired command history")
    match = key(path, mode)
    if cfg.mode == "mirror":
        # Reflect the signed action coordinates only. Norms, all within-plan
        # dot products, first commanded motion and the actual observation stay fixed.
        d = path.start.shape[1]
        match = torch.cat((match[:, :d], -match[:, d:]), dim=1)
    return Record(path.start.clone(), physical.double().sum(1), match.clone())


@torch.no_grad()
def revise(path: Path, target: torch.Tensor, physical: torch.Tensor, weight: torch.Tensor,
           limit: float, cfg: Correction, previous: Record | None) -> tuple[torch.Tensor, dict]:
    """Apply a signed revision to the existing plan. No physical response is sampled here."""
    n, d = path.start.shape
    fam = family(cfg)
    if (target.shape != (n, d) or physical.shape != (n, 25, 2) or weight.shape != (d, 2)
            or weight.dtype != torch.float64 or cfg.gain != 1. or (fam is None) != (previous is None)
            or not all(torch.isfinite(v).all() for v in (weight, target, physical))):
        raise ValueError("Invalid signed readout or unexpected historical input")
    if cfg.mode == "predicted":
        error = (target.double()-path.endpoint.double())@weight
    else:
        error = (target.double()-path.start.double())@weight-physical.double().sum(1)
    match = error.new_zeros((n, 1))
    innovation = torch.zeros_like(error)
    if previous is not None:
        if previous.origin.shape != target.shape or previous.total.shape != (n, 2):
            raise ValueError("Inconsistent prior transitions")
        match = similarity(previous.match.double(), key(path, fam).double())
        innovation = previous.total-(path.start.double()-previous.origin.double())@weight
    requested = error+.5*match*innovation
    if cfg.mode == "opposite":
        requested = -requested
    revised = distribute(physical, requested, limit, cfg.tail)
    stats = dict(requested=requested.tolist(), score=match[:, 0].tolist(), innovation=innovation.tolist(),
                 calibrated_slots=n if previous is not None else 0,
                 effective_history=int(((match*innovation).norm(dim=1) > 0).sum()))
    return revised, stats


def physical_commands(nominal: np.ndarray, stats: np.ndarray) -> np.ndarray:
    """Replicate the checkpoint's sklearn inverse transform, with two float32 roundings."""
    if (nominal.dtype != np.float32 or nominal.ndim != 3 or nominal.shape[1:] != (5, 10) or
            stats.shape != (2, 2) or not np.isfinite(stats).all() or (stats[1] <= 0).any()):
        raise ValueError("Unexpected command scale")
    raw = nominal.reshape(-1, 25, 2).copy()
    raw *= stats[1]
    raw += stats[0]
    return raw


def encode_tail(nominal: np.ndarray, physical: np.ndarray, stats: np.ndarray,
                tail: int) -> tuple[np.ndarray, float]:
    """Change only the adjusted suffix. An unmodified entry must never incur a rounding trip."""
    old = physical_commands(nominal, stats)
    if (not 1 <= tail <= 25 or physical.shape != old.shape or physical.dtype != old.dtype or
            not np.array_equal(physical[:, :-tail], old[:, :-tail]) or not np.isfinite(physical).all()):
        raise ValueError("Invalid tail update")
    x = physical.copy()
    x -= stats[0]
    x /= stats[1]
    result = np.where(physical == old, nominal.reshape(old.shape), x).reshape(nominal.shape)
    actual = physical_commands(result, stats)
    return result, float(np.abs(actual-physical).max())

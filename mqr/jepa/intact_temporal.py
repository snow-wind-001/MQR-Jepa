"""A causal calibration of one visual displacement, plus time-weighted controls.

The first Direct plan stays unchanged. The second plan can read one realized
error and the first imagined path. Memory slots never share their feedback.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from .intact_progress import ProgressConfig, ProgressMixin
from .intact_ring import PathMemory, PlaneUpdate

WEIGHTED = ("temporal_recent", "temporal_early", "temporal_scaled_recent")
SCALED = ("temporal_scaled_ring", "temporal_scaled_recent", "temporal_magnitude")
MODES = tuple(dict.fromkeys(WEIGHTED + SCALED))


def versions() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {f: sha256((root/f).read_bytes()).hexdigest() for f in (
        "mqr/jepa/intact_temporal.py", "experiments/mqr_jepa_intact_temporal.py",
        "analysis/mqr_jepa_temporal_protocol.md", "mqr/jepa/intact_progress.py",
        "mqr/jepa/intact_ring.py", "experiments/mqr_jepa_intact_reset.py")}


@dataclass(frozen=True)
class TemporalConfig:
    mode: str
    gain: float
    harmonic: float
    sources: dict[str, str]
    max_angle: float = 1.05

    def __post_init__(self) -> None:
        if self.mode not in MODES or (self.gain, self.harmonic, self.max_angle) != (.5, .75, 1.05):
            raise ValueError("Unknown temporal mode or nonstandard calibration")


@dataclass
class WeightedPath(PathMemory):
    """Linear temporal weights applied after normalizing each single write."""

    recent: bool

    def write_block(self, delta: torch.Tensor, mode: str, index: int, horizon: int) -> None:
        if mode != "path_sum" or horizon != 5 or not 0 <= index < horizon or delta.shape != self.h.shape:
            raise ValueError("Expected five ordered displacements [B,D]")
        # Use the same pending slot and addition order as the sum control.
        def add(x: torch.Tensor, step: int) -> None:
            length = torch.sqrt(self.scale.square() + x.square().sum(1, keepdim=True))
            self.h = self.h + (step+1 if self.recent else horizon-step) * (x/length)
        if index == 1:
            self.pending.copy_(delta)
        else:
            if index == 2:
                add(self.pending, 1)
                self.pending.zero_()
            add(delta, index)

    def select(self, indices: torch.Tensor) -> WeightedPath:
        result = super().select(indices)
        return WeightedPath(**vars(result), recent=self.recent)


@dataclass
class AxialMap:
    """A = Q [I+(g−1)uuᵀ]. The inverse must apply the two factors in reverse order."""

    plane: PlaneUpdate
    scale: torch.Tensor
    only_magnitude: bool

    @staticmethod
    def gain(direction: torch.Tensor, error: torch.Tensor, enabled: torch.Tensor) -> torch.Tensor:
        """Map the observed length ratio to [1/sqrt(2), sqrt(2)], or one when unexcited."""
        if (direction.ndim != 2 or direction.shape != error.shape or enabled.shape != direction[:, :1].shape
                or enabled.dtype != torch.bool):
            raise ValueError("Expected two [B,D] tensors and one boolean [B,1] gate")
        length = direction.norm(dim=1, keepdim=True)
        ratio = (direction+error).norm(dim=1, keepdim=True) / length.clamp_min(1.e-6)
        valid = enabled & (length > 1.e-6) & (error.norm(dim=1, keepdim=True) > 1.e-6)
        return torch.where(valid, ratio.clamp(.5, 2.).sqrt(), 1.)

    def rotate(self, x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
        """Apply the forward or inverse linear transformation to each [B,D] row."""
        p = self.plane
        if inverse and not self.only_magnitude:
            x = p.rotate(x, inverse=True)
        g = self.scale.reciprocal() if inverse else self.scale
        scaled = x+(g-1.)*(p.u*x).sum(-1, keepdim=True)*p.u
        return scaled if inverse or self.only_magnitude else p.rotate(scaled)


class TemporalMixin(ProgressMixin):
    """Use the existing progress gate, solver and predicted trajectory without new encoder calls."""

    def reset_ring(self, cfg: TemporalConfig) -> None:
        if not isinstance(cfg, TemporalConfig):
            raise ValueError("Invalid temporal configuration")
        self.temporal = cfg.mode
        parent = "progress_sum" if self.temporal in WEIGHTED else "progress_ring"
        super().reset_ring(ProgressConfig(parent, cfg.gain, cfg.harmonic))

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        first = self._block == 0
        fit = first and self._trace is not None and self.temporal in SCALED
        if fit:
            direction = self._path.blend(self._trace.endpoint-self._trace.initial, self.ring_config.harmonic)
        raw = super().goal_intent(current, goal, steps_remaining)
        if first and self.temporal in WEIGHTED:
            self._path = WeightedPath(**vars(self._path), recent=self.temporal != "temporal_early")
        if not fit:
            return raw
        # The parent has fitted Q but has not run the actor yet. Its prediction
        # hook invokes rotate() on the same map. Recompute this first intent from
        # the unmodified displacement without running the actor or encoder again.
        plane = self._update
        scale = AxialMap.gain(direction, plane.innovation, self._use)
        only = self.temporal == "temporal_magnitude"
        self._update = AxialMap(plane, scale, only)
        angle = torch.zeros_like(plane.angle) if only else plane.angle
        self._log.update(
            rotation_angle=angle.flatten().tolist(),
            axial_scale=scale.flatten().tolist(),
            nonzero_updates=int(((angle > 1.e-6) | ((scale-1.).abs() > 1.e-6)).sum()),
        )
        displacement = goal-current
        adjusted = torch.where(self._use, self._update.rotate(displacement, inverse=True), displacement)
        self._log["rotation_trace"][-1][1] = adjusted.tolist()
        return adjusted

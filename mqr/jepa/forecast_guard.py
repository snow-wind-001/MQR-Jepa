"""Reject first-plan rotations dominated by the remaining goal.

This adds a causal decision to the frozen Direct progress adapter. The
underlying path encoder, actor, predictor and the search budget are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .intact_progress import ProgressConfig, ProgressMixin, gate
from .intact_ring import DirectRingMixin

MODES = ("guard_ring", "guard_swap", "guard_sum", "guard_endpoint")


def sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = ("mqr/jepa/forecast_guard.py", "mqr/jepa/intact_progress.py", "mqr/jepa/intact_ring.py")
    return {p: sha256((root/p).read_bytes()).hexdigest() for p in names}


@dataclass(frozen=True)
class GuardConfig:
    """Use identical rotations, including the fixed cap and default gain."""

    mode: str
    gain: float = .5
    harmonic: float = .75
    max_angle: float = 1.05
    sources: dict[str, str] = field(default_factory=sources)

    def __post_init__(self) -> None:
        if self.mode not in MODES or (self.gain, self.harmonic, self.max_angle) != (.5, .75, 1.05):
            raise ValueError("Expected a registered guard comparison")

    def progress(self) -> ProgressConfig:
        return ProgressConfig(self.mode.replace("guard_", "progress_"), self.gain, self.harmonic)


def supported(predicted: torch.Tensor, observed: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return [B,1] where p is strictly closer to observation q than goal g in [B,D]."""
    if (predicted.ndim != 2 or min(predicted.shape) == 0 or observed.shape != predicted.shape
            or goal.shape != predicted.shape or not predicted.is_floating_point()
            or any(x.dtype != predicted.dtype or x.device != predicted.device for x in (observed, goal))):
        raise ValueError("Use aligned floating [B,D] forecasts, observations and goals")
    actual = (predicted-observed).square().sum(1, keepdim=True)
    desired = (predicted-goal).square().sum(1, keepdim=True)
    if not (torch.isfinite(actual).all() and torch.isfinite(desired).all()):
        raise ValueError("Non-finite prediction discrepancy")
    return actual < desired


class ForecastGuardMixin(ProgressMixin):
    """Choose Direct or a progress rotation per live slot, using only the completed first forecast."""

    def reset_ring(self, cfg: GuardConfig) -> None:
        if not isinstance(cfg, GuardConfig):
            raise ValueError("A separate guard configuration is required")
        super().reset_ring(cfg.progress())

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        replan = self._block == 0 and self._trace is not None
        if replan:
            progress = gate(self._trace.initial, current, goal)
            evidence = supported(self._trace.endpoint, current, goal)
            self._use = progress & evidence
            self._log.update(eligible=progress.flatten().tolist(), supported=evidence.flatten().tolist(),
                             admitted=self._use.flatten().tolist())
        # Let the common implementation fit a plane and rotate neither intent nor
        # predictor yet. ProgressMixin.rollout_one_step uses this same selected mask.
        intent = DirectRingMixin.goal_intent(self, current, goal, steps_remaining)
        if self._update is None:
            return intent
        if replan:
            self._update.angle = torch.where(self._use, self._update.angle, 0.)
            self._log.update(rotation_angle=self._update.angle.flatten().tolist(),
                             nonzero_updates=int((self._update.angle > 1.e-6).sum()), rotation_trace=[])
        adjusted = torch.where(self._use, self._update.rotate(intent, inverse=True), intent)
        self._log["rotation_trace"].append([intent.tolist(), adjusted.tolist()])
        return adjusted

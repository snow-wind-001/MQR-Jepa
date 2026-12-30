"""Single-variable controls for using a JEPA forecast at the second Direct solve."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .forecast_guard import sources, supported
from .intact_progress import ProgressConfig, ProgressMixin, gate
from .intact_ring import DirectRingMixin, PlaneUpdate

MODES = ("guard_static", "guard_goal_error")


def versions() -> dict[str, str]:
    return dict(sources(), **{"mqr/jepa/forecast_controls.py": sha256(Path(__file__).read_bytes()).hexdigest()})


@dataclass(frozen=True)
class ControlConfig:
    """Keep the actual predicted displacement history for both controlled comparisons."""

    mode: str
    gain: float = .5
    harmonic: float = .75
    max_angle: float = 1.05
    sources: dict[str, str] = field(default_factory=versions)

    def __post_init__(self) -> None:
        if self.mode not in MODES or (self.gain, self.harmonic, self.max_angle) != (.5, .75, 1.05):
            raise ValueError("Use one of the fixed diagnostic controls")


class ForecastControlMixin(ProgressMixin):
    """Perturb the admittance test or the plane residual, keeping the other unchanged."""

    def reset_ring(self, cfg: ControlConfig) -> None:
        if not isinstance(cfg, ControlConfig):
            raise ValueError("Expected a control configuration")
        self._diagnostic = cfg.mode
        super().reset_ring(ProgressConfig("progress_ring"))

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        replan = self._block == 0 and self._trace is not None
        if replan:
            prior, memory = self._trace, self._path
            predicted = prior.initial if self._diagnostic == "guard_static" else prior.endpoint
            progress = gate(prior.initial, current, goal)
            evidence = supported(predicted, current, goal)
            self._use = progress & evidence
            self._log.update(eligible=progress.flatten().tolist(), supported=evidence.flatten().tolist(),
                             admitted=self._use.flatten().tolist())
        intent = DirectRingMixin.goal_intent(self, current, goal, steps_remaining)
        if self._update is None:
            return intent
        if replan:
            if self._diagnostic == "guard_goal_error":
                # Keep the measured error in the common diagnostic above. Only
                # the plane uses q-g instead of q-p. No model is evaluated here.
                proxy = prior.endpoint + (current-goal)
                self._update = PlaneUpdate.estimate(prior, proxy, self.ring_config, path=memory)
            self._update.angle = torch.where(self._use, self._update.angle, 0.)
            self._log.update(rotation_angle=self._update.angle.flatten().tolist(),
                             nonzero_updates=int((self._update.angle > 1.e-6).sum()), rotation_trace=[])
        adjusted = torch.where(self._use, self._update.rotate(intent, inverse=True), intent)
        self._log["rotation_trace"].append([intent.tolist(), adjusted.tolist()])
        return adjusted

"""Adjust one actor input at t=25 using a single episode's projected path.

The actor gets an attenuated copy of the previous action embedding. The
predictor still sees the real actions and the ordinary model context. No
feedback is carried across independent environments or rollouts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .intact_ring import DirectRingMixin, PathMemory, PlanTrace, RingConfig

MODES = ("retention_ring", "retention_swap", "retention_sum", "retention_last",
         "retention_endpoint", "retention_observed", "retention_error", "retention_fixed",
         "retention_reverse")


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {p:sha256((root/p).read_bytes()).hexdigest()
            for p in ("mqr/jepa/intact_retention.py", "experiments/mqr_jepa_intact_retention.py")}


@dataclass(frozen=True)
class RetentionConfig:
    """At most gain times the norm of the previous embedding can be changed."""
    mode: str
    gain: float = .5
    sources: dict = field(default_factory=source_hashes)

    def __post_init__(self) -> None:
        if self.mode not in MODES or not 0 <= self.gain <= 1:
            raise ValueError("Invalid actor history control or gain")

    @property
    def write_mode(self) -> str:
        variant = self.mode.removeprefix("retention_")
        return "path_" + variant if variant in ("swap", "sum", "last") else "path_ring"


def factor(cfg: RetentionConfig, trace: PlanTrace, path: PathMemory,
           current: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return [B,1] scaling of the first replan history feature from [B,D] inputs."""
    if current.ndim != 2 or any(t.shape != current.shape for t in
                               (goal, trace.initial, trace.endpoint, path.h)):
        raise ValueError("History and current batches must agree")
    direction = path.h
    if cfg.mode == "retention_observed":
        direction = current - trace.initial
    elif cfg.mode == "retention_endpoint":
        direction = trace.endpoint - trace.initial
    elif cfg.mode == "retention_error":
        direction = trace.endpoint - current
    remaining = goal - current
    if not (torch.isfinite(remaining).all() and torch.isfinite(direction).all()):
        raise ValueError("Nonfinite direction")
    size = remaining.norm(dim=-1, keepdim=True)
    if cfg.mode == "retention_fixed":
        coefficient = .5 * (size > 1e-6).to(size)
    else:
        length = direction.norm(dim=-1, keepdim=True)
        cosine = ((direction * remaining).sum(-1, keepdim=True)
                  / (length * size).clamp_min(1e-12)).clamp(-1., 1.)
        coefficient = torch.where((size > 1e-6) & (length > 1e-6), .5 * (1. - cosine), 0.)
    return 1. + (cfg.gain if cfg.mode == "retention_reverse" else -cfg.gain) * coefficient


class RetentionMixin(DirectRingMixin):
    """Collect the standard five rotations and intervene only in the t=25 actor."""

    def reset_ring(self, cfg: RetentionConfig) -> None:
        if not isinstance(cfg, RetentionConfig):
            raise ValueError("Expected RetentionConfig")
        super().reset_ring(RingConfig(cfg.write_mode, gain=0.))
        self.retention_config = cfg
        self._retention = None

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        if self._block == 0 and self._trace is not None:
            self._retention = factor(self.retention_config, self._trace, self._path, current, goal)
            self._log["online_updates"] = len(current) if self.retention_config.gain else 0
        return super().goal_intent(current, goal, steps_remaining)

    def _actor_input(self, actor: torch.nn.Module, inputs: tuple) -> tuple | None:
        if self._block != 0 or self._retention is None:
            return None
        if "factor" in self._log or len(inputs) != 3:
            raise RuntimeError("Unexpected actor signature or repeated intervention")
        state, intent, history = inputs
        if (history.ndim != 2 or self._retention.shape != (len(history), 1)
                or not torch.isfinite(history).all()):
            raise ValueError("Invalid previous action embedding")
        adjusted = self._retention * history
        self._log.update(factor=self._retention.flatten().tolist(), before=history.tolist(),
                         after=adjusted.tolist(), nonzero_updates=int((adjusted != history).any(1).sum()),
                         actor_block=self._block)
        return state, intent, adjusted

    def get_action(self, info: dict, horizon: int = 1, prefix_actions=None) -> torch.Tensor:
        if len(self.ring_log) >= 2 or horizon != 5:
            raise ValueError("Expected the E1 two-plan budget")
        handle = self.intent_actor.register_forward_pre_hook(self._actor_input)
        try:
            plan = super().get_action(info, horizon=horizon, prefix_actions=prefix_actions)
            if self._retention is not None:
                item = self.ring_log[-1]
                if "factor" not in item:
                    raise RuntimeError("Actor did not receive history adjustment")
                item["coefficient_bytes"] = self._retention.element_size() * len(self._retention)
                item["forecast_bytes"] += item["coefficient_bytes"]
            return plan
        finally:
            handle.remove()
            self._retention = None

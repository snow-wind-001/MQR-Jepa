"""Gate a causal path rotation using measured progress from the first solve."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .intact_ring import DirectRingMixin, RingConfig

MODES = ("progress_ring", "progress_swap", "progress_sum", "progress_last",
         "progress_endpoint", "progress_always")


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {p: sha256((root / p).read_bytes()).hexdigest() for p in
            ("mqr/jepa/intact_progress.py", "experiments/mqr_jepa_intact_progress.py")}


@dataclass(frozen=True)
class ProgressConfig:
    """Use no more than one five-block forecast and its realized endpoint."""
    mode: str
    gain: float = .5
    harmonic: float = .75
    max_angle: float = 1.05
    sources: dict = field(default_factory=source_hashes)

    def __post_init__(self) -> None:
        if self.mode not in MODES or self.max_angle != 1.05:
            raise ValueError("Unexpected progress variant or rotation cap")
        self.internal()

    def internal(self) -> RingConfig:
        """Let the base fit the plane. Apply it here only to selected rows."""
        suffix = self.mode.removeprefix("progress_")
        write = {"endpoint": "endpoint", "always": "path_ring"}.get(suffix, "path_" + suffix)
        return RingConfig(write, self.gain, self.harmonic, self.max_angle, steer_intent=False)


def gate(initial: torch.Tensor, current: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return [B,1] mask for real progress of less than one fifth, from [B,D] states."""
    if initial.ndim != 2 or current.shape != initial.shape or goal.shape != initial.shape:
        raise ValueError("Expected aligned [B,D] observed embeddings")
    distance = (goal - initial).norm(dim=1, keepdim=True)
    remaining = (goal - current).norm(dim=1, keepdim=True)
    if not (torch.isfinite(distance).all() and torch.isfinite(remaining).all()):
        raise ValueError("Nonfinite observed distance")
    return (distance > 1.e-6) & (remaining > .8 * distance)


class ProgressMixin(DirectRingMixin):
    """Preserve the entire upstream branch exactly whenever progress is adequate."""

    def reset_ring(self, cfg: ProgressConfig) -> None:
        if not isinstance(cfg, ProgressConfig):
            raise ValueError("Expected a progress configuration")
        super().reset_ring(cfg.internal())
        self._always = cfg.mode == "progress_always"
        self._use = None

    def get_action(self, info: dict, horizon: int = 1, prefix_actions=None) -> torch.Tensor:
        if horizon != 5 or len(self.ring_log) >= 2:
            raise ValueError("Only two five-block E1 plans are supported")
        try:
            return super().get_action(info, horizon, prefix_actions)
        finally:
            self._use = None

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        replan = self._block == 0 and self._trace is not None
        if replan:
            # The base method starts a fresh trace, so measure real progress first.
            eligible = gate(self._trace.initial, current, goal)
            self._log["eligible"] = eligible.flatten().tolist()
            self._use = torch.ones_like(eligible) if self._always else eligible
            self._log["admitted"] = self._use.flatten().tolist()
        intent = super().goal_intent(current, goal, steps_remaining)
        if self._update is None:
            return intent
        if replan:
            self._update.angle = torch.where(self._use, self._update.angle, 0.)
            self._log["rotation_angle"] = self._update.angle.flatten().tolist()
            self._log["nonzero_updates"] = int((self._update.angle > 1.e-6).sum())
            self._log["rotation_trace"] = []
        adjusted = torch.where(self._use, self._update.rotate(intent, inverse=True), intent)
        self._log["rotation_trace"].append([intent.tolist(), adjusted.tolist()])
        return adjusted

    def rollout_one_step(self, embedding_history: torch.Tensor, action: torch.Tensor,
                         action_history: torch.Tensor, history_size: int
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._update is None:
            return super().rollout_one_step(embedding_history, action, action_history, history_size)
        # Request the real upstream prediction once, before the generic rotation.
        # A zero angle alone is insufficient: z + (prediction - z) may round.
        embedding, actions = super(DirectRingMixin, self).rollout_one_step(
            embedding_history, action, action_history, history_size)
        z, raw = embedding_history[:, -1], embedding[:, -1]
        pred = torch.where(self._use, z + self._update.rotate(raw - z), raw)
        self._log["rotation_trace"][-1].extend([raw.tolist(), pred.tolist()])
        cfg = self.ring_config
        if self._path is not None:
            self._path.write_block(pred - self._trace.endpoint, cfg.mode, self._block, self._horizon)
        self._trace.write(pred, action, self._horizon, cfg.mode)
        self._block += 1
        return torch.cat([embedding[:, :-1], pred[:, None]], dim=1), actions

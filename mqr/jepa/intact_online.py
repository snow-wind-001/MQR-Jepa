"""Delayed, batch-causal learning of E1 endpoint residuals.

The original E1 solver gets one possible update per episode. This module is
for a separate development stream with completed earlier batches. A target
is the encoded image after executing that episode's own first 25 commands.
Neither expert control labels nor success labels enter the regression.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

from .intact_ring import PATH_MODES, PathMemory


def plan_features(z: torch.Tensor, goal: torch.Tensor, predicted: torch.Tensor,
                  blocks: torch.Tensor) -> dict[str, torch.Tensor]:
    """Form all regressors from the first solve, before seeing any actual next image.

    Inputs are [B,D], [B,D], [B,5,D] and [B,5,A]. Each nonconstant
    feature vector has unit norm. The common intercept is penalized.
    """
    if (z.ndim != 2 or z.shape != goal.shape or predicted.shape != (len(z), 5, z.shape[1])
            or blocks.ndim != 3 or blocks.shape[:2] != predicted.shape[:2]):
        raise ValueError("Expected a five-block E1 rollout")
    steps = torch.cat([z[:, None], predicted], 1).diff(dim=1)
    action = blocks.flatten(1)
    unit = lambda x: F.normalize(x, dim=1, eps=1e-10)
    features = {
        "start": z,
        "goal_gap": goal - z,
        "endpoint": predicted[:, -1] - z,
        "actions": action,
        "start_goal_actions": torch.cat([unit(z), unit(goal - z), unit(action)], dim=1),
        "ordered_cache": steps.flatten(1),
    }
    for mode in PATH_MODES:
        path = PathMemory.start(z, goal, 5)
        for t, delta in enumerate(steps.unbind(1)):
            path.write_block(delta, mode, t, 5)
        features[mode] = path.h
    bias = torch.ones_like(z[:, :1])
    return {k: torch.cat([bias, unit(v)], 1) for k, v in features.items()}


@dataclass
class BlockRidge:
    """Square-root online regression, one orthogonal factorization per completed batch."""

    r: torch.Tensor
    rhs: torch.Tensor
    count: int = 0

    @classmethod
    def start(cls, x: torch.Tensor, outputs: int, ridge: float = 1.) -> BlockRidge:
        if (not math.isfinite(ridge) or ridge <= 0. or outputs <= 0 or x.ndim != 2
                or x.shape[1] <= 0 or not x.is_floating_point()):
            raise ValueError("Invalid ridge problem")
        width = x.shape[1]
        r = math.sqrt(ridge) * torch.eye(width, device=x.device, dtype=x.dtype)
        return cls(r, x.new_zeros(width, outputs))

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.r.size(0):
            raise ValueError("Changed feature dimension")
        if not self.count:
            return x.new_zeros(len(x), self.rhs.shape[1])
        return torch.linalg.solve_triangular(self.r, x, left=False, upper=True) @ self.rhs

    @torch.no_grad()
    def observe(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if x.shape != (len(y), self.r.size(0)) or y.shape != (len(x), self.rhs.shape[1]):
            raise ValueError("Expected matching feature and completed target rows")
        if not len(x):
            return
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Nonfinite support data")
        q, r = torch.linalg.qr(torch.cat((self.r, x), 0), mode="reduced")
        rhs = q.T @ torch.cat((self.rhs, y), 0)
        self.r, self.rhs = r, rhs
        self.count += len(x)

    def nbytes(self) -> int:
        return sum(t.element_size() * t.numel() for t in (self.r, self.rhs))


class CompletedBatchMemory:
    """Score all slots before allowing any current-batch observations to be written.

    Call once per independent (task, weight, actuator) stream. Episode IDs
    are used only for exclusion, not passed to any readout.
    """

    def __init__(self) -> None:
        self._models: dict[str, BlockRidge] = {}
        self._seen: set[int] = set()
        self._pending = None
        self._last_finish = -1
        self.count = 0
        self._total = None
        self._goal_fit = None

    @torch.no_grad()
    def predict(self, episode_ids: list[int], started: int, z: torch.Tensor, goal: torch.Tensor,
                forecast: torch.Tensor, blocks: torch.Tensor) -> tuple[dict, list[int]]:
        """Predict all endpoints from the same earlier support. Return eligible row indices."""
        if self._pending is not None or started <= self._last_finish:
            raise ValueError("Same-batch or overlapping rollouts are not prior experience")
        if len(episode_ids) != len(z) or len(episode_ids) != len(set(episode_ids)):
            raise ValueError("Development batches require one start per original episode")
        keep = [i for i, e in enumerate(episode_ids) if e not in self._seen]
        feats = plan_features(z, goal, forecast, blocks)
        if not self._models:
            self._models = {k: BlockRidge.start(x, z.size(1)) for k, x in feats.items()}
            self._total = torch.zeros_like(z[0])
            self._goal_fit = z.new_zeros(2)
        baseline = forecast[:, -1]
        predictions = {name: baseline + self._models[name].predict(x) for name, x in feats.items()}
        # The goal is available at t=0. Estimate just one interpolation coefficient
        # from previous batches to control for systematic bias towards that goal.
        gap = goal - baseline
        alpha = (self._goal_fit[0] / self._goal_fit[1].clamp_min(1e-12)).clamp(0, 1)
        predictions.update(frozen=baseline, history_mean=baseline + self._total / max(1, self.count),
                           persistence=z, expert_goal=goal, goal_interpolation=baseline + alpha * gap)
        self._pending = (started, tuple(episode_ids), set(keep), feats, baseline.clone(), gap)
        return predictions, keep

    @torch.no_grad()
    def finish(self, finished: int, live_slots: list[int], observed: torch.Tensor) -> int:
        """Commit z25 residuals only for unseen original episodes in the replanned subset."""
        if self._pending is None:
            raise ValueError("Predict the batch before committing it")
        started, episodes, keep, feats, baseline, gap = self._pending
        if (finished < started or len(set(live_slots)) != len(live_slots)
                or not all(0 <= i < len(episodes) for i in live_slots)
                or observed.shape != (len(live_slots), baseline.shape[1])
                or not torch.isfinite(observed).all()):
            raise ValueError("Invalid completion time, live slots or endpoint targets")
        matched = [j for j, i in enumerate(live_slots) if i in keep]
        slots = [live_slots[j] for j in matched]
        if slots:
            y = observed[matched] - baseline[slots]
            for name, model in self._models.items():
                model.observe(feats[name][slots], y)
            self._total += y.sum(0)
            self._goal_fit += torch.stack([(gap[slots] * y).sum(), gap[slots].square().sum()])
            self.count += len(slots)
        self._seen.update(episodes)
        self._pending = None
        self._last_finish = finished
        return len(slots)

    def readout_bytes(self) -> dict[str, int]:
        return {k: m.nbytes() for k, m in self._models.items()}

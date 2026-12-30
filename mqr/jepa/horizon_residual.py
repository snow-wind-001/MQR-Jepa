"""Direct-horizon online residual regression with delayed, out-of-sample scores.

Each horizon has one ridge model and a bounded scalar coefficient. The
coefficients use only prediction errors of already completed windows. A
correction is applied once at the predicted endpoint and never fed back
recursively. Each batch row owns a separate fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .online_transport import OrthogonalLeastSquares


@dataclass
class PendingPrediction:
    """A proposal fixed at the origin, before any target from that window exists."""

    features: torch.Tensor
    correction: torch.Tensor
    weight: torch.Tensor


class EndpointResidual:
    """Online direct residual for one horizon. Accepts [B,F] features and [B,D] targets."""

    def __init__(self, x: torch.Tensor, d: int, ridge: float = 1.):
        self.fit = OrthogonalLeastSquares(x, d, ridge=ridge)
        self.cross = x.new_zeros(len(x))
        self.energy = x.new_zeros(len(x))
        self.baseline = x.new_zeros(len(x))

    def weight(self) -> torch.Tensor:
        # A prior energy equal to one average past baseline error discourages
        # large updates based on a single very small correction.
        prior = self.baseline / self.fit.count.clamp_min(1)
        return (self.cross / (self.energy + prior).clamp_min(1e-10)).clamp(0., 1.)

    def forecast(self, x: torch.Tensor) -> PendingPrediction:
        return PendingPrediction(x.detach().clone(), self.fit.predict(x), self.weight())

    @torch.no_grad()
    def settle(self, origin: PendingPrediction, residual: torch.Tensor, live: torch.Tensor) -> None:
        """Record the *old* prediction error before incorporating the newly completed example."""
        if not live.any():
            return
        older = origin.correction[live]
        error = residual[live]
        self.fit.observe(origin.features, residual, live)
        self.cross[live] += (older * error).sum(dim=-1)
        self.energy[live] += older.square().sum(dim=-1)
        self.baseline[live] += error.square().sum(dim=-1)


@torch.no_grad()
def matched_horizons(model, z: torch.Tensor, m: torch.Tensor, commands: torch.Tensor, valid: torch.Tensor,
                     *, feature: str = "ring", horizons: tuple[int, ...] = (1, 3, 5)) -> dict:
    """Compare identical recorded controls at identical origins with fixed origin memory.

    z [B,T+1,D], m [B,T,M], commands [B,T,A] in source coordinates, valid [B,T].
    For feedback-generated commands this is retrospective, action-conditioned
    scoring. Only pre-sampled commands provide an open-loop prediction test.
    """
    from .online_transport import residual_features

    b, steps = valid.shape
    if (not horizons or min(horizons) < 1 or max(horizons) > steps or 1 not in horizons
            or len(set(horizons)) != len(horizons)):
        raise ValueError("Include horizon 1 and choose distinct positive lengths within the stream")
    if (z.shape[:2] != (b, steps+1) or m.shape[:2] != valid.shape or commands.shape[:2] != valid.shape
            or valid.dtype != torch.bool or (valid[:, 1:] & ~valid[:, :-1]).any()):
        raise ValueError("Need prefix-valid trajectories and aligned observations")
    features = residual_features(feature, z[:, 0], m[:, 0], commands[:, 0])
    estimators = {h: EndpointResidual(features, z.shape[-1]) for h in horizons}
    queue = {}
    sums = {h: z.new_zeros(b, 7) for h in horizons}
    for t in range(steps):
        x = residual_features(feature, z[:, t], m[:, t], commands[:, t])
        raw, recursive = z[:, t], z[:, t]
        for h in range(1, min(max(horizons), steps - t) + 1):
            a = commands[:, t+h-1]
            raw = model.predict_next(raw, m[:, t], a)
            y = residual_features(feature, recursive, m[:, t], a)
            recursive = model.predict_next(recursive, m[:, t], a) + estimators[1].fit.predict(y)
            if h in estimators:
                frozen = estimators[h].forecast(x)
                queue[t+h, h] = (frozen, raw, recursive, z[:, t])
        # Windows ending at t+1 are unavailable to any forecast at t.
        live = valid[:, t]
        for h, estimator in estimators.items():
            if (t+1, h) not in queue:
                continue
            origin, raw, recursive, current = queue.pop((t+1, h))
            truth = z[:, t+1]
            direct = raw + origin.correction
            scaled = raw + origin.correction * origin.weight.unsqueeze(-1)
            sums[h][live, 0] += 1
            for j, pred in enumerate((current, raw, recursive, direct, scaled), start=1):
                sums[h][live, j] += (pred[live] - truth[live]).square().mean(-1)
            sums[h][live, 6] += origin.weight[live]
            estimator.settle(origin, truth - raw, live)
    return {str(h): x for h, x in sums.items()}

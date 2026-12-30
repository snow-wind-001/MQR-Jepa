"""Source-only conditioning and held-out probes for the state-based MQR world model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .route_a_p1_bidirectional import (
    BidirectionalMQRJEPAWorldModel, OnlineEpisodeRecord, collate_episode_records,
)


@dataclass(frozen=True)
class SourceScale:
    """Affine sensor calibration fitted on real source control observations only."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, records: Sequence[OnlineEpisodeRecord], floor: float = 0.05) -> SourceScale:
        if floor <= 0 or not np.isfinite(floor):
            raise ValueError("A positive scale floor is required")
        x = np.concatenate([r.obs_seq[r.control_start:-1] for r in records]).astype(np.float64)
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("At least two finite control states are required")
        mean, std = x.mean(0), x.std(0)
        # A constant source channel provides no estimate of deployment scale.
        return cls(mean.astype(np.float32), np.where(std < 1e-8, 1., np.maximum(std, floor)).astype(np.float32))

    def transform(self, obs: np.ndarray) -> np.ndarray:
        return (obs - self.mean) / self.scale

    def transform_record(self, record: OnlineEpisodeRecord) -> OnlineEpisodeRecord:
        return replace(
            record, obs_seq=self.transform(record.obs_seq), goal_obs=self.transform(record.goal_obs),
            candidate_goal_obs=(None if record.candidate_goal_obs is None
                                else self.transform(record.candidate_goal_obs)),
        )

    @torch.no_grad()
    def fold_into(self, first: nn.Linear) -> None:
        """Absorb (x-mean)/scale into the first layer, keeping all downstream APIs unchanged."""
        if first.bias is None or first.in_features != self.mean.size:
            raise ValueError("Need a biased linear input layer matching the sensor dimension")
        first.weight.div_(torch.as_tensor(self.scale).to(first.weight))
        first.bias.sub_(first.weight @ torch.as_tensor(self.mean).to(first.weight))


def ridge_scores(train: tuple[torch.Tensor, torch.Tensor],
                 test: tuple[torch.Tensor, torch.Tensor], penalty: float = 0.001) -> dict:
    """Fit on source rows, report error against the source-mean predictor on unseen trajectories."""
    x, y = (a.double() for a in train)
    u, v = (a.double() for a in test)
    mx, my = x.mean(0), y.mean(0)
    sx = x.std(0, correction=0).clamp_min(1e-6)
    x, u = (x - mx) / sx, (u - mx) / sx
    gram = (x.T @ x) / len(x)
    gram.diagonal().add_(penalty)
    weights = torch.linalg.solve(gram, x.T @ (y - my) / len(x))
    pred = u @ weights + my
    sse = (pred - v).square().sum(0)
    null = (v - my).square().sum(0)
    if not bool((null > 1e-10).all()):
        raise ValueError("Degenerate probe target")
    return {"n_train": len(x), "n_eval": len(u), "mse": float((pred - v).square().mean()),
            "r2": float(1. - sse.sum() / null.sum()),
            "r2_per_dimension": (1. - sse / null).tolist()}


@torch.no_grad()
def control_probes(
    model: BidirectionalMQRJEPAWorldModel, train: Sequence[OnlineEpisodeRecord],
    test: Sequence[OnlineEpisodeRecord],
) -> dict[str, dict]:
    """Compare Z and (Z,M) on identical observed control frames and future action windows.

    Body targets here are the first eight public position and velocity channels
    of the P1 partial-state observation. All readouts are diagnostic only.
    """
    if model.training:
        raise ValueError("Probe the frozen evaluation model")
    def features(records):
        batch = collate_episode_records(records, device=model.device)
        obs, actions = batch["obs_seq"], batch["act_seq"]
        seq = model.forward_sequence(obs, actions)
        z, m = seq["z_seq"][:, :-1], seq["m_seq"][:, :-1]
        masks = batch["control_mask"].bool()
        data = {"body_z": (z[masks], obs[:, :-1, :8][masks])}
        goals = model.encode(batch["goal_obs"])[1].unsqueeze(1).expand_as(z)
        expert = batch["expert_mask"].bool()
        for name, state in (("z", z), ("zm", torch.cat([z, m], -1))):
            data[f"expert_action_{name}"] = (torch.cat([state, goals], -1)[expert], actions[expert])
            for h in (1, 3, 5):
                keep = masks.unfold(1, h, 1).all(-1)
                window = actions.unfold(1, h, 1).flatten(2)
                x = torch.cat([state[:, :window.shape[1]], window], -1)[keep]
                # Predict motion, not absolute coordinate level, so copying position cannot pass.
                dx = (obs[:, h:, :8] - obs[:, :-h, :8])[keep]
                data[f"motion_{h}_{name}"] = (x, dx)
        return data
    support, query = features(train), features(test)
    return {key: ridge_scores(support[key], query[key]) for key in support}

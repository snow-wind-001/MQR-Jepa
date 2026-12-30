"""Counterfactuals outside the three-frame context of a five-write visual memory."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .predictor_fusion import PredictorFusion
from .predictor_history import Prefix

CONDITIONS = ("own", "support", "support_images", "support_actions", "other", "reverse", "repeat",
              "mean", "nearest")


@dataclass(frozen=True)
class Early:
    """Exactly three historical image-command pairs [B,3,D], [B,3,A]."""
    z: torch.Tensor
    actions: torch.Tensor

    def __post_init__(self) -> None:
        if (self.z.ndim != 3 or self.actions.ndim != 3 or self.z.size(1) != 3 or not len(self.z)
                or self.z.shape[:2] != self.actions.shape[:2]
                or self.z.device != self.actions.device or self.z.dtype != self.actions.dtype
                or not torch.is_floating_point(self.z) or not torch.isfinite(self.z).all()
                or not torch.isfinite(self.actions).all()):
            raise ValueError("An alternative history needs three complete image and command pairs")


def replace_early(observed: Prefix, donor: Early, method: str) -> Prefix:
    """Change only writes 0..2. Keep z[3:6], u[3:5] and the five-write clock fixed."""
    if (method not in CONDITIONS or observed.actions.size(1) != 5
            or observed.z[:, :3].shape != donor.z.shape
            or observed.actions[:, :3].shape != donor.actions.shape
            or donor.z.device != observed.z.device or donor.z.dtype != observed.z.dtype):
        raise ValueError("Mismatched observed or donor history")

    def change(x: torch.Tensor, alt: torch.Tensor, retain: str) -> torch.Tensor:
        if method == "own" or method == retain:
            early = x[:, :3]
        elif method == "reverse":
            early = x[:, :3].flip(1)
        elif method == "repeat":
            early = x[:, 4:5].expand(-1, 3, -1)
        else:
            early = alt
        return torch.cat((early, x[:, 3:]), dim=1)

    return Prefix(change(observed.z, donor.z, "support_actions"),
                  change(observed.actions, donor.actions, "support_images"))


def trace(net: PredictorFusion, x: Prefix) -> torch.Tensor:
    """Return [B,2,D] hidden states after writes three and five. No targets are read."""
    if x.actions.size(1) != 5 or net.mode != "ring":
        raise ValueError("Expected a five-write orthogonal ring")
    state = net.initial_state(len(x.z))
    rows = []
    for k in range(5):
        _, state = net.head.step(x.z[:, k], x.actions[:, k], state)
        if k in (2, 4):
            rows.append(state.h)
    return torch.stack(rows, 1)

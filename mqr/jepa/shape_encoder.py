"""Deploy training-only appearance statistics in the original INTACT image slot."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Mapping

import numpy as np
import torch

from . import shape_lift as lift
from .protected_rgb import CosineEncoder


def choose(scores: Mapping[str, dict]) -> str | None:
    """Apply the registered readout gate, preferring the invertible low-frequency branch."""
    rows = scores["rows"]
    decisions = scores["decisions"]
    qualified = []
    for name in ("low_full", "raw_full"):
        delta = {key: float(rows[name][key]) - float(rows["code"][key])
                 for key in ("pusher", "object", "yaw", "geometry")}
        if not np.isfinite(list(delta.values())).all():
            raise ValueError("Nonfinite readout measurement")
        good = (delta["yaw"] <= -.10 and delta["geometry"] < 0.
                and max(delta["pusher"], delta["object"]) <= .02)
        if decisions[name] is not good:
            raise ValueError("Inconsistent shape selection")
        if good:
            qualified.append(name)
    return qualified[0] if qualified else None


class ShapeEncoder(CosineEncoder):
    """Fixed label-free RGB features. One current [B,3,224,224] input, no temporal state."""

    VIEWS = ("low_full", "raw_full", "rotated")

    def __init__(self, calibration: Mapping[str, np.ndarray], mean: tuple, std: tuple, view: str):
        if view not in self.VIEWS:
            raise ValueError("No registered RGB representation")
        super().__init__(calibration["center"], calibration["scale"], mean, std)
        self._view = view
        # All three front ends store the same calibration. Bind the representation
        # to the tensor checkpoint too, including when loaded through a parent.
        self.register_buffer("view_id", torch.tensor([self.VIEWS.index(view)], dtype=torch.int64))
        chart = lift.Charts.build(torch.device("cpu"))
        for key, value in zip(("rotation", "series", "grid"), chart, strict=True):
            self.register_buffer(key, value)
        active = np.asarray(calibration["active"])
        if active.dtype != np.bool_ or active.shape != (lift.SIDE, lift.SIDE) or not active.any():
            raise ValueError("Require the training activity mask")
        self.register_buffer("active", torch.tensor(active))
        for key in ("centers", "low_mean", "low_scale", "raw_mean", "raw_scale"):
            value = np.asarray(calibration[key])
            shape = (lift.CHANNELS + 1, 3) if key == "centers" else (lift.CHANNELS, 16)
            if (value.shape != shape or not np.isfinite(value).all()
                    or (key.endswith("_scale") and value.min() <= 0)):
                raise ValueError("Invalid appearance calibration")
            self.register_buffer(key, torch.tensor(value, dtype=torch.float64))

    @property
    def view(self) -> str:
        return self._view

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        expected = self.VIEWS.index(self.view)
        code = state_dict.get(prefix + "view_id")
        if (not isinstance(code, torch.Tensor) or code.dtype != torch.int64 or
                code.shape != (1,) or code.item() != expected):
            raise RuntimeError(f"Shape checkpoint does not specify {self.view}")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def chart(self) -> lift.ShapeCode:
        """Collect device-local nontrainable buffers. Never refit on evaluation pixels."""
        chart = lift.Charts(self.rotation, self.series, self.grid)
        appearance = lift.Appearance(self.centers, self.active)
        return lift.ShapeCode(chart, appearance, self.center, self.denominator,
                              lift.Normalization(self.low_mean, self.low_scale),
                              lift.Normalization(self.raw_mean, self.raw_scale))

    def forward(self, pixels: torch.Tensor, **kwargs) -> SimpleNamespace:
        base = super().forward(pixels).last_hidden_state[:, 0]
        with torch.autocast(pixels.device.type, enabled=False):
            params = self.chart()
            if self.view == "rotated":
                code = params.chart.rotate(base.double())
            else:
                grid = None
                if self.view == "raw_full":
                    rgb = ((pixels*self.std + self.mean)*255.).round().byte()
                    grid = lift.shrink(rgb.permute(0, 2, 3, 1))
                code = params.encode(base.double(), grid)
        return SimpleNamespace(last_hidden_state=code.float()[:, None])

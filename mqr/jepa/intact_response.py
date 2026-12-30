"""Two-parameter online calibration of actual E1 visual displacement errors.

The readout is identical for different history writers. Each horizon has a
private learner that must issue a whole batch of predictions before seeing any
of that batch's outcomes. No environment class, task ID, success or hindsight
command enters these updates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .intact_frame import FrameConfig, advance


WRITERS = ("ring", "swap", "sum", "ema", "last")
ARMS = ("frozen", "longitudinal", "transverse", *WRITERS)


def response_axes(path: torch.Tensor, physical: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build [B,D] directions from [B,H+1,D] latents and [B,H,5,2] commands.

    For the visible frame U, A=2 U J U^T / ||U||_F^2 is skew with operator
    norm 2*s1*s2/(s1^2+s2^2) <= 1. A single rank-one write gives A=0.
    """
    if (path.ndim != 3 or path.shape[1] not in (2, 4, 6) or not path.is_floating_point()
            or physical.shape != (len(path), path.shape[1]-1, 5, 2)
            or path.dtype != physical.dtype or path.device != physical.device
            or not torch.isfinite(path).all() or not torch.isfinite(physical).all()):
        raise ValueError("Expected a finite joint trajectory on one device")
    x = path[:, -1] - path[:, 0]
    delta = path.diff(dim=1)
    commands = physical.mean(2)
    out = {}
    for kind in WRITERS:
        cfg = FrameConfig("frame_"+kind)
        frame = path.new_zeros(len(path), path.shape[2]+2, 2)
        frame[:, -2:] = torch.eye(2, device=path.device, dtype=path.dtype)
        indices = list(range(delta.shape[1]))
        if kind == "swap" and len(indices) > 1:
            indices[1], indices[2] = indices[2], indices[1]
        for i in indices:
            frame = advance(frame, delta[:, i], commands[:, i], cfg)
        u, v = frame[:, :-2].unbind(-1)
        energy = (u.square() + v.square()).sum(-1, keepdim=True)
        jx = (u*x).sum(-1, keepdim=True)*v - (v*x).sum(-1, keepdim=True)*u
        f = torch.where(energy > 1e-10, 2*jx/energy.clamp_min(1e-10), 0.)
        # Avoid forming estimates from roundoff at rank one.
        small = f.norm(dim=-1, keepdim=True) <= 1e-7*x.norm(dim=-1, keepdim=True)
        out[kind] = torch.where(small, 0., f)
    return out


@dataclass(frozen=True)
class ResponseConfig:
    retention: float = .5
    ridge: float = .05

    def __post_init__(self) -> None:
        if not 0 <= self.retention <= 1 or not math.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("Invalid discount or regularization")


class OnlineResponse:
    """Discounted least squares with disjoint longitudinal and transverse axes.

    A full prediction uses just two fitted scalars. Keep sufficient statistics
    for the shared first coefficient and one second coefficient per control.
    The target is the *actual* encoded image under the original actions.
    """

    def __init__(self, cfg: ResponseConfig | None = None):
        self.config = cfg or ResponseConfig()
        self._pending = None
        self._stats = None
        self.completed = 0

    def coefficients(self) -> dict[str, float]:
        keys = ("longitudinal", *WRITERS)
        if self._stats is None:
            return {k: 0. for k in keys}
        numer, denom = self._stats.unbind(0)
        fit = numer/(denom + self.config.ridge * denom[:1]).clamp_min(1e-12)
        fit = fit.clamp(-1., 1.)
        fit[0] = fit[0].clamp(-.5, .5)
        return dict(zip(keys, fit.tolist()))

    @torch.no_grad()
    def predict(self, path: torch.Tensor, physical: torch.Tensor) -> dict[str, torch.Tensor]:
        """Commit forecasts for *all* rows before observing the availability mask."""
        if self._pending is not None:
            raise RuntimeError("Complete the last batch before forecasting")
        directions = response_axes(path, physical)
        p = path[:, -1].clone()
        x = p - path[:, 0]
        fit = self.coefficients()
        along = fit["longitudinal"]*x
        out = {"frozen":p.clone(), "longitudinal":p+along,
               "transverse":p+fit["ring"]*directions["ring"]}
        for name, f in directions.items():
            out[name] = p + along + fit[name]*f
        self._pending = p, torch.stack([x, *directions.values()])
        return out

    @torch.no_grad()
    def complete(self, live: torch.Tensor, actual: torch.Tensor) -> None:
        """Commit new targets [len(live),D] using unique original row indices."""
        if self._pending is None:
            raise RuntimeError("Forecast all slots before observing the targets")
        p, axes = self._pending
        if (live.ndim != 1 or live.dtype != torch.long or len(live.unique()) != len(live)
                or live.device != p.device or actual.device != p.device or actual.dtype != p.dtype
                or (live < 0).any() or (live >= len(p)).any()
                or actual.shape != (len(live), p.size(1)) or not torch.isfinite(actual).all()):
            raise ValueError("Invalid actuator slots or observations")
        if len(live):
            error = actual - p.index_select(0, live)
            observed = axes.index_select(1, live)
            update = torch.stack([(observed*error).sum((1, 2)), observed.square().sum((1, 2))])
            if self._stats is None:
                self._stats = update
            else:
                self._stats = self.config.retention*self._stats + update
        self._pending = None
        self.completed += 1

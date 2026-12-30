"""Within-episode self-calibration from a public actuator excitation.

For each completed physical transition, compare its realized displacement
with a frozen JEPA counterfactual in which the dominant actuator is idle.
Estimate one signed response per input axis. Only a diagonal gain can change
the neural policy. P1 has public goal-relative channels in the observation.
By default the evaluator relabels these to a fixed source-relative goal.
The estimator never receives simulator parameters, rewards or expert actions.
In P1 the probe ends before fixture recentering.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .route_a_p1_bidirectional import BidirectionalMQRJEPAWorldModel


@dataclass(frozen=True)
class ProbeSignals:
    """One entry for each real probe transition. Shapes [B,T,D], [B,T,A]."""

    action: torch.Tensor
    velocity: torch.Tensor
    dz: torch.Tensor
    observed: torch.Tensor
    prediction: torch.Tensor
    idle: torch.Tensor
    prediction_no_m: torch.Tensor
    idle_no_m: torch.Tensor

    def select(self, index: slice | torch.Tensor) -> ProbeSignals:
        return ProbeSignals(*(v[index] for v in vars(self).values()))

    @property
    def axis(self) -> torch.Tensor:
        """One dominant actuator per transition, zero for completely idle commands."""
        a = self.action
        return F.one_hot(a.abs().argmax(-1), a.size(-1)).to(a) * (a.abs().amax(-1, keepdim=True) > 0)


@torch.no_grad()
def measure_probe(
    model: BidirectionalMQRJEPAWorldModel, obs: torch.Tensor, actions: torch.Tensor
) -> ProbeSignals:
    """Project a completed [B,T+1,D] trial with [B,T,2] known applied actions.

    The reference P1 sensor protocol uses channels 2:4 for pusher velocity.
    The JEPA and latent methods never use these channels separately.
    """
    if model.training or obs.ndim != 3 or actions.ndim != 3 or obs.shape[:2] != (
        actions.size(0), actions.size(1) + 1
    ) or actions.size(-1) != 2 or actions.size(1) < 2 or obs.size(-1) != model.cfg.obs_dim:
        raise ValueError("Expected an evaluation model and a complete two-actuator trial")
    if not torch.isfinite(obs).all() or not torch.isfinite(actions).all():
        raise ValueError("Nonfinite trial")
    seq = model.forward_sequence(obs, actions)
    z, m = seq["z_seq"][:, :-1], seq["m_seq"][:, :-1]
    obs_next = seq["z_seq"][:, 1:]
    idle = actions.scatter(-1, actions.abs().argmax(-1, keepdim=True), 0.)
    return ProbeSignals(
        actions, obs[..., 2:4], obs_next - z, obs_next,
        model.predict_next(z, m, actions), model.predict_next(z, m, idle),
        model.predict_next(z, torch.zeros_like(m), actions), model.predict_next(z, torch.zeros_like(m), idle),
    )


def integrate_evidence(x: torch.Tensor, memory: str) -> torch.Tensor:
    """Reduce [B,T,N] sufficient statistics using a DC channel and two quadratures.

    The SO(2) state transition preserves the norm between writes. Its readout
    is a cosine-weighted sum with greater weight on early contact impulses.
    This fixed linear memory can also be evaluated by a streaming weighted sum.
    """
    if x.ndim != 3 or x.shape[1] < 2:
        raise ValueError("Need at least two transitions [B,T,N]")
    if memory == "sum":
        return x.sum(1)
    if memory == "ema":
        y = torch.zeros_like(x[:, 0])
        for row in x.unbind(1):
            y = .5 * y + row
        return y
    if memory not in ("ring", "reverse", "cosine"):
        raise ValueError(f"Unknown evidence memory {memory}")
    omega = math.pi / (x.shape[1] - 1)
    if memory == "cosine":
        w = 1 + torch.cos(torch.arange(x.size(1), device=x.device, dtype=x.dtype) * omega)
        return torch.einsum("t,btn->bn", w, x)
    c, s = math.cos(omega), math.sin(omega)
    dc = re = im = torch.zeros_like(x[:, 0])
    for row in x.unbind(1):
        dc, re, im = dc + row, c * re - s * im + row, s * re + c * im
    return dc - re if memory == "ring" else dc + re


@dataclass(frozen=True)
class ResponseConfig:
    """All inference choices are shared across source and shifted environments."""

    signal: str = "jepa"
    memory: str = "ring"
    exponent: float = 2.
    deadband: float = .30
    min_gain: float = .16
    max_gain: float = 2.6

    def __post_init__(self) -> None:
        if self.signal not in ("jepa", "no_m", "latent", "velocity", "frame4", "shuffle"):
            raise ValueError(f"Unknown measurement {self.signal}")
        if self.memory not in ("ring", "sum", "reverse", "cosine", "ema", "positive"):
            raise ValueError(f"Unknown memory {self.memory}")
        if not (0 < self.exponent <= 4 and 0 <= self.deadband < 1 and
                0 < self.min_gain <= 1 <= self.max_gain <= 10):
            raise ValueError("Invalid response bounds")


def _response(
    signals: ProbeSignals, cfg: ResponseConfig, latent_axis: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed [B,2] normal equation solutions and excitation energies."""
    a, axes = signals.action, signals.axis
    if cfg.signal == "frame4":
        if a.size(1) < 4:
            raise ValueError("Single-frame diagnostic needs four commands")
        v = signals.velocity[:, 4]
        return v, torch.ones_like(v)
    if cfg.signal == "velocity":
        # Apply the same signed least-squares reduction to raw accelerations.
        y = signals.velocity.diff(dim=1)
        num, den = a * y, a.square()
    elif cfg.signal == "latent":
        if latent_axis is None:
            raise ValueError("Latent projection needs a source direction")
        num = (signals.dz @ latent_axis.T) * a
        den = a.square() * latent_axis.square().sum(-1)
    else:
        if cfg.signal == "no_m":
            prediction, idle = signals.prediction_no_m, signals.idle_no_m
        else:
            prediction, idle = signals.prediction, signals.idle
        d = prediction - idle
        if cfg.signal == "shuffle":
            # Rotate the already completed sequence within its own trial.
            d = d.roll(max(1, a.size(1) // 2), 1)
        num = ((signals.observed - idle) * d).sum(-1, keepdim=True)
        den = d.square().sum(-1, keepdim=True)
    if cfg.memory == "positive":
        axes = axes * (a > 0)
    terms = torch.cat((axes * num, axes * den), -1)
    num, den = integrate_evidence(terms, "sum" if cfg.memory == "positive" else cfg.memory).chunk(2, -1)
    return num / den.clamp_min(1e-6), den


@dataclass(frozen=True)
class ResponseEstimate:
    """[B,2] source-equivalent actuation and bounded, possibly nonlinear control gains."""

    ratio: torch.Tensor
    gain: torch.Tensor
    enabled: torch.Tensor

    def apply(self, proposal: torch.Tensor) -> torch.Tensor:
        if proposal.shape != self.gain.shape:
            raise ValueError("One response estimate per two-dimensional control proposal required")
        return (proposal * self.gain).clamp(-1, 1)


@dataclass(frozen=True)
class SourceResponse:
    """Small source reference. No per-target training set, regime index or task boundary."""

    cfg: ResponseConfig
    center: torch.Tensor
    spread: torch.Tensor
    latent_axis: torch.Tensor | None = None

    @classmethod
    def fit(cls, source: ProbeSignals, cfg: ResponseConfig) -> SourceResponse:
        if source.action.shape[0] < 2:
            raise ValueError("Multiple independent reference trials required")
        directions = None
        if cfg.signal == "latent":
            x = source.action * source.axis
            directions = torch.einsum("bta,btd->ad", x, source.dz) / x.square().sum((0, 1))[:, None].clamp_min(1e-6)
        raw, energy = _response(source, cfg, directions)
        if not torch.isfinite(raw).all() or bool((energy < 1e-6).any()):
            raise ValueError("Source probe did not excite all response axes")
        center = raw.mean(0)
        sd = raw.std(dim=0)
        return cls(cfg, center, sd, directions)

    def estimate(self, trial: ProbeSignals) -> ResponseEstimate:
        """One-pass update at the end of the real excitation, before any navigation observation."""
        response, energy = _response(trial, self.cfg, self.latent_axis)
        cfg = self.cfg
        valid = (self.center.abs() > 1e-5) & (energy > 1e-6) & response.isfinite()
        ratio = torch.where(valid, response / self.center, 1.)
        # Guard the nominal policy against sensor noise and small response fluctuations.
        threshold = (3 * self.spread / self.center.abs().clamp_min(1e-6)).clamp_min(cfg.deadband)
        enabled = valid & ((ratio - 1).abs() > threshold)
        sign = torch.where(ratio < -cfg.deadband, -1., 1.)
        magnitude = ratio.abs().clamp_min(.01).pow(-cfg.exponent).clamp(cfg.min_gain, cfg.max_gain)
        # A confident sign reversal is identifiable even when its magnitude is uncertain.
        gain = torch.where(enabled, torch.where(sign < 0, sign, magnitude), 1.)
        return ResponseEstimate(torch.where(enabled, ratio, 1.), gain, enabled)

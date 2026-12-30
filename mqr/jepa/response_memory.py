"""Estimate two actuator responses from the standard P1 tap without target labels.

The source model supplies action directions in latent space. Pull their dual
basis back through the encoder at *nominal* probe states. This yields a small
linear sensor map at each command, without running the predictor on shifted
states. Only changes of measured sensors enter the deployed filter. This is
a local approximation with a fixed excitation schedule, not a general inverse
dynamics model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .probe_adapt import ResponseConfig, ResponseEstimate, measure_probe
from .route_a_p1_bidirectional import BidirectionalMQRJEPAWorldModel


@dataclass(frozen=True)
class ResponseBasis:
    """Cached source projections [T,D] for a schedule [T,A] with one dominant axis per step."""

    schedule: torch.Tensor
    mask: torch.Tensor
    weights: torch.Tensor
    source_impulses: torch.Tensor
    singular_values: torch.Tensor

    @classmethod
    def fit(cls, model: BidirectionalMQRJEPAWorldModel, obs: torch.Tensor,
            actions: torch.Tensor, *, direction: str = "jepa", signed: bool = False) -> ResponseBasis:
        """Fit only from nominal trials [N,T+1,D] and repeated public commands [N,T,A]."""
        if model.training or len(obs) < 2 or not torch.equal(actions, actions[:1].expand_as(actions)):
            raise ValueError("Expected a frozen world model and a shared nominal excitation")
        signals = measure_probe(model, obs, actions)
        schedule = actions[0].clone()
        mask = signals.axis[0] * (schedule.sign() if signed else (schedule > 0).to(schedule))
        if (mask.abs().sum(dim=0) == 0).any():
            raise ValueError("The scheduled tap must excite each axis")
        if direction == "velocity":
            # Explicit sensor contrast. No JEPA forecasts are used for this baseline.
            weights = torch.zeros_like(obs[0, :-1])
            weights[:, 2:4] = mask
            singular = torch.ones(mask.size(1), device=obs.device, dtype=obs.dtype)
        else:
            if direction in ("jepa", "swap"):
                innovation = signals.prediction - signals.idle
            elif direction == "no_m":
                innovation = signals.prediction_no_m - signals.idle_no_m
            elif direction == "empirical":
                innovation = signals.dz
            else:
                raise ValueError(f"Unknown source direction {direction!r}")
            # Each row is a nominal impulse in the direction of a single actuator.
            basis = mask.T @ innovation.mean(dim=0)
            singular = torch.linalg.svdvals(basis)
            if not torch.isfinite(singular).all() or singular[-1] <= .005 * singular[0]:
                raise ValueError("The probe cannot resolve distinct actuator directions")
            # D^+ yields coordinates in the actuator basis, even when predictions
            # for the two axes are not orthogonal. The swap is a negative control.
            dual = torch.linalg.pinv(basis, rtol=.005).T
            if direction == "swap":
                dual = dual.flip(0)
            with torch.enable_grad():
                anchors = obs[:, :-1].detach().mean(0).requires_grad_()
                z = model.encode(anchors)[1]
                weights = torch.autograd.grad(z, anchors, grad_outputs=mask @ dual)[0].detach()
        impulses = ((obs.diff(dim=1) * weights).sum(-1, keepdim=True) * mask.abs()).detach()
        return cls(schedule, mask, weights, impulses, singular)

    def compile(self, memory: str, config: ResponseConfig | None = None) -> TangentResponse:
        """Reduce nominal trials to a reference and spread. Keep no example data at deployment."""
        if memory not in ("sum", "ring", "cosine", "reverse", "ema", "first"):
            raise ValueError(f"Unknown memory {memory!r}")
        seen = self.mask.abs().cumsum(dim=0)
        length = seen[-1].clamp_min(1)
        phase = torch.where(length > 1, math.pi / (length - 1).clamp_min(1), 0.)
        # No clock advance for unexcited axes. Ignore silent/retraction steps when unsigned.
        unit = self.mask.abs()
        if memory in ("ring", "cosine", "reverse") and (length < 2).any():
            raise ValueError("Harmonic calibration requires at least two pulses per axis")
        if memory == "first":
            unit = unit * (seen == 1)
        elif memory in ("cosine", "reverse"):
            sign = 1 if memory == "cosine" else -1
            unit = unit * (1 + sign * torch.cos(phase * (seen - 1)))
        self_weight = unit.unsqueeze(-1) * self.weights[:, None, :]
        c, s = torch.cos(phase), torch.sin(phase)
        co = torch.where(self.mask.abs() > 0, c, 1.)
        si = torch.where(self.mask.abs() > 0, s, 0.)
        if memory != "ring":
            co = torch.where(self.mask.abs() > 0, 0.5 if memory == "ema" else 1., 1.)
            si = torch.zeros_like(si)
        # Fit the guard with exactly the same causal filter as at deployment.
        x = self.source_impulses * unit
        trace = HarmonicTrace.empty(x[:, 0])
        for i in range(x.shape[1]):
            trace = trace.step(x[:, i], co[i], si[i])
        value = trace.read(memory)
        return TangentResponse(self.schedule, self_weight, co, si, value.mean(0), value.std(0),
                               config or ResponseConfig(), memory)


@dataclass(frozen=True)
class HarmonicTrace:
    """DC and rotating channels, each [B,A]. A silent input does not advance the phase."""

    dc: torch.Tensor
    real: torch.Tensor
    imag: torch.Tensor

    @classmethod
    def empty(cls, shape_like: torch.Tensor) -> HarmonicTrace:
        x = torch.zeros_like(shape_like)
        return cls(x, x, x)

    def step(self, pulse: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> HarmonicTrace:
        return HarmonicTrace(self.dc + pulse, self.real * c - self.imag * s + pulse,
                             self.real * s + self.imag * c)

    def read(self, mode: str) -> torch.Tensor:
        if mode == "ema":
            return self.real
        return self.dc - self.real if mode == "ring" else self.dc


@dataclass(frozen=True)
class TangentResponse:
    """A source-calibrated deployment filter, with no access to task IDs or expert actions."""

    schedule: torch.Tensor
    weights: torch.Tensor
    cosine: torch.Tensor
    sine: torch.Tensor
    center: torch.Tensor
    spread: torch.Tensor
    config: ResponseConfig
    memory: str

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values() if torch.is_tensor(t))

    def update(self, state: HarmonicTrace, index: int, prev: torch.Tensor, command: torch.Tensor,
               obs: torch.Tensor) -> HarmonicTrace:
        """Consume a *completed* transition. State tensors are per-episode and never shared."""
        if not 0 <= index < len(self.schedule) or command.shape != state.dc.shape or not torch.equal(
            command, self.schedule[index].expand_as(command)
        ):
            raise ValueError("The actual tap differs from the reference command")
        if obs.shape != prev.shape or obs.shape != (len(command), self.weights.shape[-1]):
            raise ValueError("A sensor observation [B,D] is required")
        pulse = ((obs - prev)[:, None] * self.weights[index]).sum(-1)
        if not torch.isfinite(pulse).all():
            raise ValueError("A completed sensor transition must be finite")
        return state.step(pulse, self.cosine[index], self.sine[index])

    def read(self, state: HarmonicTrace) -> ResponseEstimate:
        """Convert signed relative impulse to the same bounded gain used by SourceResponse."""
        x, cfg = state.read(self.memory), self.config
        use = (self.center.abs() > 1e-5) & torch.isfinite(x)
        ratio = torch.where(use, x / self.center, 1.)
        floor = (3 * self.spread / self.center.abs().clamp_min(1e-6)).clamp_min(cfg.deadband)
        enable = use & ((ratio - 1).abs() > floor)
        strength = ratio.abs().clamp_min(.01).pow(-cfg.exponent).clamp(cfg.min_gain, cfg.max_gain)
        gain = torch.where(enable, torch.where(ratio < -cfg.deadband, -1., strength), 1.)
        return ResponseEstimate(torch.where(enable, ratio, 1.), gain, enable)

    @torch.no_grad()
    def estimate(self, obs: torch.Tensor, actions: torch.Tensor) -> ResponseEstimate:
        if obs.ndim != 3 or obs.shape[1] != len(self.schedule) + 1 or actions.ndim != 3 or (
            actions.shape[0] != obs.shape[0] or actions.shape[1:] != self.schedule.shape
        ):
            raise ValueError("Expected the completed tap [B,T+1,D] with its [B,T,A] commands")
        state = HarmonicTrace.empty(actions[:, 0])
        for i in range(len(self.schedule)):
            state = self.update(state, i, obs[:, i], actions[:, i], obs[:, i+1])
        return self.read(state)

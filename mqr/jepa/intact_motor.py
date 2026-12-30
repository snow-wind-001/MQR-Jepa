"""Online actuator calibration using compressed *imagined* JEPA transitions.

The planner supplies paired command blocks and latent displacements. A DC
component and one rotating harmonic retain three temporal projections of
both signals. The next real image gives ONE endpoint innovation. Project it
through the small paired secant system to estimate a command discrepancy.
This approximation assumes a local response which is stable across plans.
It does not identify an arbitrary inverse dynamics map from one observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
from torch import nn


MOTOR_MODES = ("motor_ring", "motor_reverse", "motor_cache", "motor_additive", "motor_mean",
               "motor_random")


@lru_cache(maxsize=8)
def random_contrasts(horizon: int) -> torch.Tensor:
    """Two fixed orthonormal columns perpendicular to DC. No data or global RNG access."""
    rng = torch.Generator(device="cpu").manual_seed(814739)
    x = torch.randn(horizon, 2, generator=rng, dtype=torch.float64, device="cpu")
    q, r = torch.linalg.qr(x - x.mean(0))
    return q * r.diagonal().sign()


@dataclass
class MotorTrace:
    """Per-slot sufficient statistics of [latent increment, command] pairs over a plan."""

    mode: str
    latent_dim: int
    horizon: int
    moments: torch.Tensor
    raw_energy: torch.Tensor
    count: int = 0

    @classmethod
    def start(cls, z: torch.Tensor, action: torch.Tensor, horizon: int, mode: str) -> MotorTrace:
        if (mode not in MOTOR_MODES or horizon < 3 or z.ndim != 2 or action.ndim != 2
                or len(z) != len(action) or not z.is_floating_point()):
            raise ValueError("Need aligned [B,D] and [B,A] arrays and a horizon of at least three")
        width = 1 if mode == "motor_mean" else horizon if mode == "motor_cache" else 3
        return cls(mode, z.shape[1], horizon, z.new_zeros(len(z), width, z.shape[1]+action.shape[1]),
                   z.new_zeros(len(z)))

    def select(self, indices: torch.Tensor) -> MotorTrace:
        return MotorTrace(self.mode, self.latent_dim, self.horizon, self.moments.index_select(0, indices),
                          self.raw_energy.index_select(0, indices), self.count)

    @torch.no_grad()
    def write(self, delta: torch.Tensor, command: torch.Tensor) -> None:
        """Rotate by one period per plan then add the new paired sample."""
        row = torch.cat([delta, command], -1)
        if (self.count >= self.horizon or row.shape != self.moments[:, 0].shape
                or delta.shape[1] != self.latent_dim):
            raise ValueError("Unexpected command block or dimension")
        self.raw_energy.add_(delta.square().sum(-1))
        if self.mode == "motor_cache":
            self.moments[:, self.count] = row
        else:
            self.moments[:, 0] += row
            if self.mode == "motor_random":
                weights = random_contrasts(self.horizon)[self.count].to(row)
                self.moments[:, 1:] += weights[None, :, None] * row[:, None]
            elif self.mode != "motor_mean":
                omega = 2*math.pi / self.horizon
                c, s = math.cos(omega), math.sin(omega)
                x, y = self.moments[:, 1].clone(), self.moments[:, 2].clone()
                self.moments[:, 1] = c*x - s*y + row
                self.moments[:, 2] = s*x + c*y
        self.count += 1

    def basis(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [B,K,D] increments and [B,K,A] controls in the same temporal basis.

        Cache uses K=H and is invariant to any joint permutation of the
        pairs. The ring uses K=3. In the negative control only commands are
        reversed in time, breaking their pairing with imagined increments.
        """
        if self.count != self.horizon:
            raise RuntimeError("The complete plan must precede a real update")
        x = self.moments.clone()
        if self.mode != "motor_cache":
            x[:, 0] /= math.sqrt(self.horizon)
            if self.mode != "motor_random":
                x[:, 1:] *= math.sqrt(2./self.horizon)
        z, a = x[:, :, :self.latent_dim], x[:, :, self.latent_dim:]
        if self.mode == "motor_reverse":
            phase = 2 * math.pi * (self.horizon-1) / self.horizon
            c, s = math.cos(phase), math.sin(phase)
            real, imag = a[:, 1].clone(), a[:, 2].clone()
            a[:, 1], a[:, 2] = c*real + s*imag, s*real - c*imag
        return z, a

    def estimate(self, innovation: torch.Tensor, ridge: float = .05) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return action mean, estimated discrepancy and in-sample fraction of innovation energy fit."""
        z, a = self.basis()
        if ridge <= 0 or innovation.shape != z[:, 0].shape or not torch.isfinite(innovation).all():
            raise ValueError("A finite innovation and positive ridge penalty are required")
        mean = a.mean(1) if self.mode == "motor_cache" else a[:, 0] / math.sqrt(self.horizon)
        gram = z @ z.transpose(1, 2)
        # Keep the penalty fixed across the full cache, compressed bases and
        # the DC-only control, even when they retain different energy.
        scale = self.raw_energy.clamp_min(1e-8) / self.horizon
        eye = torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
        rhs = z @ innovation.unsqueeze(2)
        coeff = torch.linalg.solve(gram + ridge * scale[:, None, None] * eye, rhs)
        reconstruction = (z.transpose(1, 2) @ coeff).squeeze(-1)
        projected = (a.transpose(1, 2) @ coeff).squeeze(-1) / self.horizon
        energy = innovation.square().sum(-1)
        error = (innovation - reconstruction).square().sum(-1)
        explained = ((energy-error)/energy.clamp_min(1e-10)).clamp(0., 1.)
        return mean, projected, explained

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.moments, self.raw_energy))


class CalibratedActor(nn.Module):
    """Keep the frozen actor and transform its output *before* the original JEPA rollout."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor
        self.action_dim = actor.action_dim
        self.clear()

    def clear(self) -> None:
        self.rotation = None
        self.bias: torch.Tensor | None = None

    def action_mean(self, z: torch.Tensor, intent: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        command = self.actor.action_mean(z, intent, previous)
        if self.rotation is not None:
            return self.rotation.rotate(command, inverse=True)
        if self.bias is not None:
            correction = self.bias
            limit = .35 * command.norm(dim=-1, keepdim=True)
            factor = (limit / correction.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
            return command - factor * correction
        return command

"""Per-episode online JEPA prediction residuals and trust-limited action feedback.

An upper triangular square-root least squares state stores completed samples
via Givens rotations. Its readout predicts *latent* residuals conditioned on
the current policy's features. Local action derivatives of the frozen model
then map that prediction back to motor space. The online least squares fit
has the same solution as ridge on the same feature rows. It does not by
itself imply a unique advantage of orthogonal recurrence.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .route_a_p1_bidirectional import BidirectionalMQRJEPAWorldModel


class OrthogonalLeastSquares:
    """Independent online ridge fits per batch element, using [B,F] inputs and [B,D] targets."""

    def __init__(self, x: torch.Tensor, target_dim: int, *, ridge: float = 1.):
        if x.ndim != 2 or min(x.shape) <= 0 or target_dim < 1 or not x.is_floating_point():
            raise ValueError("Expected a batch of floating-point features and a positive output size")
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Require a finite positive ridge coefficient")
        b, p = x.shape
        self.r = (math.sqrt(ridge) * torch.eye(p, device=x.device, dtype=x.dtype)).repeat(b, 1, 1)
        self.rhs = x.new_zeros(b, p, target_dim)
        self.count = torch.zeros(b, device=x.device, dtype=torch.long)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B,D] predictions from earlier samples only."""
        if x.shape != self.r.shape[:2]:
            raise ValueError("Feature shape changed")
        left = torch.linalg.solve_triangular(self.r, x.unsqueeze(1), upper=True, left=False)
        return (left @ self.rhs).squeeze(1)

    @torch.no_grad()
    def observe(self, x: torch.Tensor, y: torch.Tensor, live: torch.Tensor) -> None:
        """Fold one [B,F+D] row into the QR factors. Dead slots remain byte-identical."""
        if x.shape != self.r.shape[:2] or y.shape != self.rhs[:, 0].shape or live.shape != self.count.shape:
            raise ValueError("Mismatched sample dimensions")
        if live.dtype != torch.bool or not (torch.isfinite(x[live]).all() and torch.isfinite(y[live]).all()):
            raise ValueError("Invalid live samples or masks")
        if not live.any():
            return
        block = torch.cat([self.r[live], self.rhs[live]], dim=-1)
        row = torch.cat([x[live], y[live]], dim=-1)
        p = x.shape[1]
        for j in range(p):
            a, b = block[:, j, j:j+1], row[:, j:j+1]
            radius = torch.hypot(a, b)
            c, s = a / radius, b / radius
            old, new = block[:, j, j:], row[:, j:]
            carry = -s * old + c * new
            block[:, j, j:] = c * old + s * new
            row[:, j:] = carry
        self.r[live], self.rhs[live] = block[:, :, :p], block[:, :, p:]
        self.count += live.to(torch.long)

    def nbytes(self) -> int:
        return sum(t.element_size() * t.numel() for t in (self.r, self.rhs, self.count))


@dataclass(frozen=True)
class FeedbackConfig:
    """All gains and regularization settings are dimensionless."""

    feature: str = "ring"
    strength: float = .5
    trust_radius: float = .15
    ridge: float = 1.
    slope_penalty: float = .1
    guard: bool = True
    sign_history: bool = True

    def __post_init__(self):
        if self.feature not in ("bias", "action", "state", "ring", "both"):
            raise ValueError("Unknown residual feature")
        if not (0 <= self.strength <= 2 and 0 < self.trust_radius <= 1 and
                0 < self.slope_penalty <= 10 and 0 < self.ridge <= 100):
            raise ValueError("Invalid feedback parameters")


def residual_features(mode: str, z: torch.Tensor, memory: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Feature inputs are all known at proposal time. No future sensor reading is used."""
    parts = [torch.ones_like(action[:, :1])]
    if mode != "bias":
        parts.append(action)
    if mode in ("state", "both"):
        parts.append(F.normalize(z, dim=-1, eps=1e-6))
    if mode in ("ring", "both"):
        parts.append(F.normalize(memory, dim=-1, eps=1e-6))
    if mode not in ("state", "ring", "both", "action", "bias"):
        raise ValueError(mode)
    return torch.cat(parts, -1)


def action_jacobian(model: BidirectionalMQRJEPAWorldModel, z: torch.Tensor, m: torch.Tensor,
                    action: torch.Tensor, step: float = .05) -> torch.Tensor:
    """Frozen-model local response [B,D,A], with one-sided differences near the actuator bound."""
    if action.ndim != 2 or not 0 < step <= 1:
        raise ValueError("Expect [B,A] commands and a positive finite increment")
    n = action.size(1)
    dx = torch.eye(n, device=z.device, dtype=z.dtype) * step
    up = (action[:, None] + dx).clamp(-1, 1)
    down = (action[:, None] - dx).clamp(-1, 1)
    width = torch.diagonal(up - down, dim1=1, dim2=2).clamp_min(1e-6)
    u = torch.cat([up, down], dim=1)
    y = model.predict_next(z[:, None].expand(-1, 2*n, -1), m[:, None].expand(-1, 2*n, -1), u)
    return ((y[:, :n] - y[:, n:]) / width[..., None]).transpose(1, 2)


def compensate(slope: torch.Tensor, drift: torch.Tensor, cfg: FeedbackConfig) -> torch.Tensor:
    """Damped least-squares inverse of the local action sensitivity, with a per-command norm cap."""
    transpose = slope.transpose(1, 2)
    gram = transpose @ slope
    scale = gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-6)
    penalty = torch.eye(slope.size(-1), device=slope.device, dtype=slope.dtype) * cfg.slope_penalty
    correction = -torch.linalg.solve(gram + scale[:, None, None] * penalty, transpose @ drift[..., None])
    du = cfg.strength * correction.squeeze(-1)
    return du / (du.norm(dim=-1, keepdim=True) / cfg.trust_radius).clamp_min(1.)


class OnlineTransport:
    """Finite-memory forward correction. Call propose, then observe once with each real transition."""

    def __init__(self, model: BidirectionalMQRJEPAWorldModel, gain: torch.Tensor, cfg: FeedbackConfig):
        if model.training or gain.ndim != 2 or gain.shape[1] != model.cfg.action_dim:
            raise ValueError("Expected an evaluation model and one signed gain per actuator")
        if not torch.isfinite(gain).all() or (gain.abs() < 1e-6).any():
            raise ValueError("Non-invertible gain")
        self.model, self.gain, self.cfg = model, gain.detach().clone(), cfg
        self.ls: OrthogonalLeastSquares | None = None
        self.pending = None
        self.score = gain.new_zeros(gain.size(0))
        self.exposure = (gain != 1.).any(-1)

    def history(self, executed: torch.Tensor) -> torch.Tensor:
        """Express the last executed command in the source orientation, retaining actuator limits."""
        return executed * self.gain.sign() if self.cfg.sign_history else executed

    @torch.no_grad()
    def propose(self, z: torch.Tensor, memory: torch.Tensor, proposal: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if self.pending is not None:
            raise RuntimeError("Observe the previous command before proposing another")
        if proposal.shape != self.gain.shape:
            raise ValueError("Changed actuator dimensions")
        cfg = self.cfg
        x = residual_features(cfg.feature, z, memory, proposal)
        if self.ls is None:
            self.ls = OrthogonalLeastSquares(x, z.size(-1), ridge=cfg.ridge)
        drift = self.ls.predict(x)
        enabled = self.exposure & (self.ls.count > 0)
        if cfg.guard:
            enabled &= (self.score > 0) & (self.ls.count >= 2)
        du = torch.zeros_like(proposal)
        if cfg.strength and enabled.any():
            slope = action_jacobian(self.model, z, memory, proposal)
            du = torch.where(enabled[:, None], compensate(slope, drift, cfg), 0.)
        command = ((proposal + du).clamp(-1., 1.) * self.gain).clamp(-1., 1.)
        # Compute both errors for the command that was actually applied, including saturation.
        u = (command / self.gain).clamp(-1., 1.)
        x = residual_features(cfg.feature, z, memory, u)
        pred = self.model.predict_next(z, memory, u)
        self.pending = (x, pred, self.ls.predict(x))
        return command, {"correction": du, "enabled": enabled, "raw_prediction": pred,
                         "prediction": pred + self.pending[2]}

    @torch.no_grad()
    def observe(self, next_z: torch.Tensor, live: torch.Tensor) -> dict:
        if self.pending is None:
            raise RuntimeError("Missing proposed command")
        x, pred, drift = self.pending
        residual = next_z - pred
        prior = residual.square().mean(-1)
        adjusted = (residual - drift).square().mean(-1)
        self.ls.observe(x, residual, live)
        # Pre-update validation on the same transitions as the uncorrected predictor.
        self.score = torch.where(live, self.score + prior - adjusted, self.score)
        self.pending = None
        return {"raw_mse": prior, "online_mse": adjusted}

"""Transfer learned endpoint residuals to norm-limited closed-loop actions.

A horizon-h residual is fit only when the complete h-step window has arrived.
A new action uses no future controls. Its local Jacobian assumes a constant
command for h steps. Only the first motor command is executed. To update the
regressor we instead condition on the sequence of *actually executed* commands.
The fit stays local to the current episode.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .horizon_residual import EndpointResidual, PendingPrediction
from .online_transport import FeedbackConfig, compensate, residual_features


@dataclass(frozen=True)
class DeferredConfig:
    feature: str = "ring"
    horizons: tuple[int, ...] = (1, 3, 5)
    bound: str = "cap"
    strength: float = .5

    def __post_init__(self) -> None:
        if (self.feature not in ("ring", "state", "action", "bias", "both")
                or self.horizons not in ((1,), (1, 3, 5)) or self.bound not in ("none", "cap", "rotate")
                or not 0 <= self.strength <= 1):
            raise ValueError("Unknown residual feature, horizon, bound or feedback strength")


def bound_action(base: torch.Tensor, raw: torch.Tensor, mode: str, fraction: float = .35) -> torch.Tensor:
    """Guard [B,A] physical commands by relative change and the Direct command norm.

    'rotate' keeps the exact original norm unless an actuator saturates.
    'cap' also permits a reduction. No motion can be injected into a zero
    proposal in either guarded mode. This is not a bound on physical speed.
    """
    if mode not in ("cap", "rotate", "none") or not 0 < fraction < 1 or base.shape != raw.shape:
        raise ValueError("Bad command bound")
    if mode == "none":
        return raw.clamp(-1., 1.)
    norm = base.norm(dim=-1, keepdim=True)
    diff = raw - base
    # For rotation the angular chord is bounded after renormalization.
    limit = fraction * norm * ((1 - .25 * fraction**2)**.5 if mode == "rotate" else 1.)
    trial = base + diff * (limit / diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
    length = trial.norm(dim=-1, keepdim=True)
    scale = norm / length.clamp_min(1e-12)
    if mode == "cap":
        scale = scale.clamp_max(1.)
    return torch.where(norm > 1e-10, trial * scale, base).clamp(-1., 1.)


def block_jacobians(model, z: torch.Tensor, m: torch.Tensor, u: torch.Tensor,
                    horizons: tuple[int, ...], step: float = .05) -> dict[int, torch.Tensor]:
    """dP^h/d(held u), [B,D,A] for each h, with memory fixed at the decision point."""
    d = u.size(1)
    delta = torch.eye(d, device=u.device, dtype=u.dtype) * step
    pos = (u[:, None] + delta).clamp(-1., 1.)
    neg = (u[:, None] - delta).clamp(-1., 1.)
    width = (pos-neg).diagonal(dim1=1, dim2=2).clamp_min(1e-6)
    commands = torch.cat([pos, neg], 1)
    mem = m[:, None].expand(-1, 2*d, -1)
    latent = z[:, None].expand(-1, 2*d, -1)
    result = {}
    for h in range(1, max(horizons)+1):
        latent = model.predict_next(latent, mem, commands)
        if h in horizons:
            result[h] = ((latent[:, :d] - latent[:, d:]) / width[..., None]).transpose(1, 2)
    return result


@dataclass
class _Window:
    memory: torch.Tensor
    prediction: torch.Tensor
    corrections: dict[int, PendingPrediction]
    age: int = 0


class DeferredController:
    """Causal per-slot controller. The live mask must be prefix-valid over time."""

    def __init__(self, model, gain: torch.Tensor, config: DeferredConfig):
        if model.training or gain.ndim != 2 or not torch.isfinite(gain).all() or (gain.abs() < 1e-5).any():
            raise ValueError("Need a frozen model and an invertible response estimate")
        self.model = model
        self.gain = gain.detach().clone()
        self.cfg = config
        self.fit: dict[int, EndpointResidual] = {}
        self.windows: list[_Window] = []
        self.scores = {h: gain.new_zeros(len(gain), 4) for h in config.horizons}
        self.alive = torch.ones(len(gain), device=gain.device, dtype=torch.bool)
        self.waiting = False
        self.steps = 0

    @torch.no_grad()
    def propose(self, z: torch.Tensor, memory: torch.Tensor, proposal: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return bounded motor commands and diagnostics before the next observation exists."""
        if self.waiting:
            raise RuntimeError("A proposed command is still pending")
        if proposal.shape != self.gain.shape or not torch.isfinite(proposal).all():
            raise ValueError("Invalid Direct proposal")
        cfg = self.cfg
        physical = (proposal * self.gain).clamp(-1., 1.)
        u = (physical / self.gain).clamp(-1., 1.)
        x = residual_features(cfg.feature, z, memory, u)
        if not self.fit:
            self.fit = {h: EndpointResidual(x, z.size(-1)) for h in cfg.horizons}
        weights = torch.stack([self.fit[h].weight() for h in cfg.horizons], 1)
        allowed = (self.gain != 1.).any(1) & (weights > 0).any(1) & self.alive
        command = physical
        if cfg.strength > 0 and allowed.any():
            jac = block_jacobians(self.model, z, memory, u, cfg.horizons)
            slope, drift = [], []
            for j, h in enumerate(cfg.horizons):
                # Put each horizon on a comparable scale before stacking the linear systems.
                scale = jac[h].square().mean((1, 2)).sqrt().clamp_min(1e-5)
                slope.append(jac[h] / scale[:, None, None])
                drift.append(self.fit[h].fit.predict(x) * (weights[:, j] / scale)[:, None])
            delta = compensate(torch.cat(slope, dim=1), torch.cat(drift, dim=1),
                               FeedbackConfig(feature=cfg.feature, strength=cfg.strength))
            raw = ((u + delta).clamp(-1., 1.) * self.gain).clamp(-1., 1.)
            candidate = bound_action(physical, raw, cfg.bound)
            command = torch.where(allowed[:, None], candidate, physical)
        actual = (command / self.gain).clamp(-1., 1.)
        applied = residual_features(cfg.feature, z, memory, actual)
        origins = {h: estimator.forecast(applied) for h, estimator in self.fit.items()}
        self.windows.append(_Window(memory.clone(), z.clone(), origins))
        for window in self.windows:
            window.prediction = self.model.predict_next(window.prediction, window.memory, actual)
            window.age += 1
        self.waiting = True
        return command, {"base": physical, "weights": weights, "eligible": allowed,
                         "change": (command-physical).norm(dim=-1)}

    @torch.no_grad()
    def observe(self, observed: torch.Tensor, live: torch.Tensor) -> None:
        """Settle previous forecasts. Episode i must not re-enter after its terminal step."""
        if not self.waiting:
            raise RuntimeError("An action must precede a transition")
        if (live.dtype != torch.bool or live.shape != self.alive.shape or (live & ~self.alive).any()
                or observed.shape != self.windows[-1].prediction.shape or not torch.isfinite(observed[live]).all()):
            raise ValueError("Invalid observation or reactivated slot")
        self.alive = live.clone()
        for window in self.windows:
            h = window.age
            if h in self.fit:
                origin = window.corrections.pop(h)
                error = observed - window.prediction
                updated = error - origin.correction * origin.weight[:, None]
                self.scores[h][live, 0] += 1
                self.scores[h][live, 1] += error[live].square().mean(-1)
                self.scores[h][live, 2] += updated[live].square().mean(-1)
                self.scores[h][live, 3] += origin.weight[live]
                self.fit[h].settle(origin, error, live)
        self.windows = [w for w in self.windows if w.corrections]
        self.waiting = False
        self.steps += 1

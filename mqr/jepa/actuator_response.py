"""Causal multi-horizon motion prediction from logged planar requests, without a pose input."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .motor_memory import Basis, FLOAT, givens

LAGS = (1, 5, 15, 25)
KINDS = ("static", "ring1", "ring3", "ema", "recent3", "all")
WIDTH = {"static": 0, "ring1": 1, "ring3": 3, "ema": 3, "recent3": 3, "all": 25}
RULES = (("scalar", "static", False), ("plain", "static", False), ("plain_ring", "ring3", False),
         *((k, k, True) for k in KINDS))
METHODS = tuple(f"{k}_{mode}" for k, _, _ in RULES for mode in ("fixed", "online")) + (
    "command", "zero", "reset", "swap", "muted")


def finite(x: torch.Tensor) -> None:
    if x.dtype != FLOAT or x.ndim != 3 or x.shape[-1] != 2 or not torch.isfinite(x).all():
        raise ValueError("Expected finite FP64 planar values [episode, time, 2]")


@dataclass(frozen=True)
class Commands:
    """One padded batch of logged requests without the terminal row of each episode."""
    u: torch.Tensor
    lengths: torch.Tensor

    def __post_init__(self):
        finite(self.u)
        if (self.lengths.shape != (len(self.u),) or self.lengths.dtype != torch.long or not len(self.u)
                or self.u.device != self.lengths.device or (self.lengths < 1).any()
                or int(self.lengths.max()) != self.u.shape[1] or (self.u[~self.mask()] != 0).any()):
            raise ValueError("Invalid lengths or nonzero padding")

    def mask(self, horizon: int = 1) -> torch.Tensor:
        if horizon not in LAGS:
            raise ValueError("Unknown horizon")
        t = torch.arange(self.u.shape[1], device=self.u.device)
        return t + horizon <= self.lengths[:, None]


def cutoff(x: Commands) -> torch.Tensor:
    """Fit once on prior requests. The threshold never depends on deployment data."""
    q = x.u[x.mask()].norm(dim=-1)
    med = torch.quantile(q, .5)
    tau = med + (6 * 1.4826) * torch.quantile((q - med).abs(), .5)
    if tau <= 0 or not torch.isfinite(tau):
        raise ValueError("Unsupported command scale")
    return tau


def influence(x: Commands, limit: torch.Tensor) -> torch.Tensor:
    """A causal 26-command maximum, including the current command."""
    if limit.ndim != 0 or not torch.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid support scale")
    lengths = x.u.norm(dim=-1)
    a = torch.nn.functional.pad(lengths, (25, 0)).unfold(1, 26, 1).amax(-1)
    return (limit / a.clamp_min(limit)).pow(4) * x.mask()


def past(x: torch.Tensor, kind: str) -> torch.Tensor:
    """State immediately before the current sample, [B,T,K,2]."""
    finite(x)
    if kind not in WIDTH:
        raise ValueError("Unknown command filter")
    k = WIDTH[kind]
    if not k:
        return x.new_zeros(*x.shape[:2], 0, 2)
    if kind in ("recent3", "all"):
        prior = torch.nn.functional.pad(x, (0, 0, k, 0))[:, :-1]
        return prior.unfold(1, k, 1).flip(-1).transpose(-1, -2)
    state = x.new_zeros(len(x), k, 2)
    poles = x.new_tensor([.25, .5, .875])[:, None]
    values = []
    for u in x.unbind(1):
        values.append(state)
        if kind == "ema":
            state = poles * state + (1 - poles.square()).sqrt() * u[:, None]
        else:
            state, _ = givens(state, u)
    return torch.stack(values, dim=1)


def rows(u: torch.Tensor, kind: str) -> torch.Tensor:
    return torch.cat((u, past(u, kind).flatten(2)), dim=-1)


def cumulative(delta: torch.Tensor) -> dict[int, torch.Tensor]:
    """Sum only the commands from each origin through its own requested horizon."""
    padded = torch.nn.functional.pad(delta, (0, 0, 0, max(LAGS)-1))
    return {h: padded[:, :delta.shape[1]+h-1].unfold(1, h, 1).sum(-1) for h in LAGS}


def interventions(x: Commands, design: torch.Tensor, w: torch.Tensor) -> dict:
    """Unchanged coefficients, isolating earlier requests from known future commands."""
    if design.shape != (*x.u.shape[:2], 8) or w.shape != (8, 2):
        raise ValueError("Expected three planar memory channels")
    basis = Basis("ring3", x.u.device)
    eye = torch.eye(3, device=x.u.device, dtype=FLOAT)
    # h[t] = A h[t-1] + b u[t-1]. Exchanging the two earlier inputs changes only h[t].
    diff = torch.nn.functional.pad(x.u[:, 1:-1] - x.u[:, :-2], (0, 0, 2, 0))[:, :x.u.shape[1]]
    change = (basis.a @ basis.b - basis.b)[:, None] * diff[:, :, None]
    original = design[..., 2:].reshape(*x.u.shape[:2], 3, 2)
    expected = cumulative(design @ w)
    result = {"muted": cumulative(x.u @ w[:2]), "reset": {}, "swap": {}}
    for h in LAGS:
        forward = eye + basis.advance[:h-1].sum(0)
        for name, offset in (("reset", -original), ("swap", change)):
            result[name][h] = expected[h] + (forward @ offset).flatten(2) @ w[2:]
    return result


class LeastSquares:
    """Sufficient statistics for a zero-intercept response, with no target replay."""

    def __init__(self, dim: int, device: torch.device):
        self.gram = torch.zeros(dim, dim, dtype=FLOAT, device=device)
        self.cross = self.gram.new_zeros(dim, 2)

    def add(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> None:
        left = x.T * weight
        self.gram.add_(left @ x)
        self.cross.add_(left @ y)

    def head(self, scalar: bool) -> torch.Tensor:
        diag = self.gram.diagonal()
        if (diag <= 0).any():
            raise ValueError("Unexcited command channel")
        if scalar:
            gain = self.cross.trace() / (1.001 * self.gram.trace())
            return gain * torch.eye(2, dtype=FLOAT, device=self.gram.device)
        return torch.linalg.solve(self.gram + .001 * diag.diag(), self.cross)


class Response:
    """Support initialization followed by alternating prediction and batched reveal."""

    def __init__(self, x: Commands, y: torch.Tensor):
        self.limit = cutoff(x)
        self.fits = {tag: LeastSquares(2 + 2 * WIDTH[kind], x.u.device) for tag, kind, _ in RULES}
        self.support = self._fit(x, y)
        self.fixed = self.weights()
        self.pending: Commands | None = None

    def _fit(self, x: Commands, y: torch.Tensor) -> dict:
        finite(y)
        mask = x.mask()
        if y.shape != x.u.shape or y.device != x.u.device or (y[~mask] != 0).any():
            raise ValueError("Incomplete response")
        weight = influence(x, self.limit)[mask]
        plain = torch.ones_like(weight)
        for kind in KINDS:
            inputs = rows(x.u, kind)[mask]
            for tag, key, robust in RULES:
                if key == kind:
                    self.fits[tag].add(inputs, y[mask], weight if robust else plain)
        return dict(rows=int(mask.sum()), downweighted=int((weight < 1).sum()), threshold=float(self.limit))

    def weights(self) -> dict:
        return {k: v.head(k == "scalar") for k, v in self.fits.items()}

    @torch.no_grad()
    def predict(self, x: Commands) -> dict:
        """Commit all forecasts for a new batch before receiving any sensor values."""
        if self.pending is not None:
            raise RuntimeError("Must close the previous batch before issuing another")
        weights = self.weights()
        result = {"command": cumulative(x.u), "zero": cumulative(torch.zeros_like(x.u))}
        for kind in KINDS:
            inputs = rows(x.u, kind)
            for tag, key, _ in RULES:
                if key == kind:
                    result[tag + "_fixed"] = cumulative(inputs @ self.fixed[tag])
                    result[tag + "_online"] = cumulative(inputs @ weights[tag])
            if kind == "ring3":
                result.update(interventions(x, inputs, weights[kind]))
        self.pending = Commands(x.u.clone(), x.lengths.clone())
        return {name: {h: v[x.mask(h)] for h, v in result[name].items()} for name in METHODS}

    @torch.no_grad()
    def reveal(self, y: torch.Tensor) -> dict:
        if self.pending is None:
            raise RuntimeError("Cannot learn before predictions")
        record = self._fit(self.pending, y)
        self.pending = None
        return record

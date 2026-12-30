"""Causal command response with shared multi-horizon heads and prequential order selection."""
from __future__ import annotations

from collections import deque
import math

import torch

from . import actuator_response as previous
from .actuator_response import Commands, FLOAT, LAGS, LeastSquares

WIDTH = {**previous.WIDTH, "ema1": 1, "recent1": 1}
BASES = ("static", "ring1", "ring3")
OBJECTIVES = ("one", "multi")
FITS = {f"{loss}_{kind}": (loss, kind) for loss in OBJECTIVES
        for kind in (BASES if loss == "one" else WIDTH)}
ANCHORED = {key + "_anchor": (loss + "_static", key)
            for key, (loss, kind) in FITS.items() if kind in BASES[1:]}
TAGS = (*FITS, *ANCHORED)
TIERS = tuple("multi_" + k + "_online" for k in BASES)
PRIMARY = TIERS[1]
METHODS = tuple(k + "_" + mode for k in TAGS for mode in ("fixed", "online")) + (
    "reset", "swap", "gain_only", "adaptive")


def trajectory(u: torch.Tensor, kind: str) -> torch.Tensor:
    """s[0] through s[T], shape [B,T+1,2K]. s[t] uses only u[:t]."""
    if kind not in WIDTH:
        raise ValueError("Unknown response basis")
    previous.finite(u)
    padded = torch.nn.functional.pad(u, (0, 0, 0, 1))
    if kind == "recent1":
        return torch.nn.functional.pad(u, (0, 0, 1, 0))
    if kind == "ema1":
        state = u.new_zeros(len(u), 2)
        values = [state]
        for sample in u.unbind(1):
            state = .5 * state + math.sqrt(.75) * sample
            values.append(state)
        return torch.stack(values, 1)
    return previous.past(padded, kind).flatten(2)


def window_weight(x: Commands, limit: torch.Tensor, h: int) -> torch.Tensor:
    """Include all past 25 commands and every command in the requested window."""
    valid = x.mask(h)[:, :x.u.shape[1] + 1 - h]
    if (h > x.u.shape[1] or limit.ndim or not torch.isfinite(limit) or limit <= 0
            or limit.device != x.u.device):
        raise ValueError("Invalid response window or threshold")
    amp = torch.nn.functional.pad(x.u.norm(dim=-1), (25, 0))
    peak = amp.unfold(1, 25 + h, 1).amax(-1)
    return (limit / peak.clamp_min(limit)).pow(4) * valid


def features(x: Commands, states: torch.Tensor, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return only valid rows [sum(u), s_end - s_start] and their binary time mask."""
    valid = x.mask(h)[:, :x.u.shape[1] + 1 - h]
    if (h > x.u.shape[1] or states.ndim != 3 or states.shape[:2] != (len(x.u), x.u.shape[1]+1)
            or states.device != x.u.device or states.dtype != FLOAT):
        raise ValueError("Mismatched command history")
    totals = x.u.unfold(1, h, 1).sum(-1)
    return torch.cat((totals, states[:, h:] - states[:, :-h]), -1)[valid], valid


def constrained(fit: LeastSquares, gain: torch.Tensor) -> torch.Tensor:
    """Hold the current G fixed for *all* prior rows, even after G has changed."""
    a = fit.gram[2:, 2:]
    b = fit.cross[2:] - fit.gram[2:, :2] @ gain
    return torch.cat((gain, torch.linalg.solve(a + .001 * a.diagonal().diag(), b)))


def intervene(x: Commands, states: torch.Tensor, h: int, design: torch.Tensor, valid: torch.Tensor,
              weights: torch.Tensor) -> dict[str, torch.Tensor]:
    """Only change the initial condition of the 45-degree single-state filter."""
    if states.shape[2] != 2 or weights.shape != (4, 2):
        raise ValueError("Interventions require one state")
    a = math.sqrt(.5)
    prior = states[:, :-h]
    difference = torch.nn.functional.pad(x.u[:, 1:] - x.u[:, :-1], (0, 0, 2, 0))[:, :prior.shape[1]]
    swap = (a*a - a) * difference[valid]
    result = {"gain_only": design[:, :2] @ weights[:2]}
    for name, shift in (("reset", -prior[valid]), ("swap", swap)):
        contribution = design[:, 2:] + (a**h - 1.) * shift
        result[name] = result["gain_only"] + contribution @ weights[2:]
    return result


class Order:
    """Switch at most one rung using three *completed* blocks of pre-update losses."""

    def __init__(self) -> None:
        self.index = 0
        self.recent: deque[list[float]] = deque(maxlen=3)

    def reveal(self, losses: list[float]) -> None:
        if len(losses) != 3 or any(not math.isfinite(y) or y < 0 for y in losses):
            raise ValueError("Expected three finite, nonnegative block losses")
        self.recent.append(losses.copy())
        if len(self.recent) != 3:
            return
        i = self.index
        for j in (i-1, i+1):
            if 0 <= j < 3 and all(r[j] < r[i] and r[j] <= .99*r[i] for r in self.recent):
                self.index = j
                break

    def record(self) -> dict:
        return dict(index=self.index, recent=[x.copy() for x in self.recent])


def _targets(x: Commands, y: torch.Tensor) -> dict[int, torch.Tensor]:
    previous.finite(y)
    if (y.shape != x.u.shape or y.device != x.u.device or (y[~x.mask()] != 0).any()
            or x.lengths.min() < max(LAGS)):
        raise ValueError("Each episode needs a measured response and at least 25 valid requests")
    return {h: v[x.mask(h)] for h, v in previous.cumulative(y).items()}


class MultiHorizon:
    """Weighted linear response, with cumulative moments and no replay of past episodes."""

    def __init__(self, x: Commands, y: torch.Tensor) -> None:
        self.limit = previous.cutoff(x)
        self.fits = {k: LeastSquares(2 + 2*WIDTH[kind], x.u.device) for k, (_, kind) in FITS.items()}
        self.support = self._update(x, _targets(x, y))
        self.fixed = self.weights()
        self.orders = {h: Order() for h in LAGS}
        self.pending: tuple[Commands, dict] | None = None

    def _update(self, x: Commands, target: dict[int, torch.Tensor]) -> dict:
        weights = {h: window_weight(x, self.limit, h) for h in LAGS}
        report = {}
        for kind in WIDTH:
            states = trajectory(x.u, kind)
            for h in LAGS:
                a, valid = features(x, states, h)
                w = weights[h][valid]
                self.fits["multi_" + kind].add(a, target[h], w/h)
                if h == 1 and kind in BASES:
                    self.fits["one_" + kind].add(a, target[1], w)
                if kind == "static":
                    report[str(h)] = dict(rows=len(w), downweighted=int((w < 1).sum()))
        return dict(windows=report, threshold=float(self.limit))

    def weights(self) -> dict[str, torch.Tensor]:
        heads = {k: fit.head(False) for k, fit in self.fits.items()}
        for name, (gain, source) in ANCHORED.items():
            heads[name] = constrained(self.fits[source], heads[gain])
        return heads

    def record(self) -> dict:
        return {str(h): order.record() for h, order in self.orders.items()}

    @torch.no_grad()
    def predict(self, x: Commands) -> dict:
        """Submit [number of valid windows, 2] displacement forecasts without reading labels."""
        if self.pending is not None:
            raise RuntimeError("A response is already pending")
        if x.u.device != self.limit.device or x.lengths.min() < max(LAGS):
            raise ValueError("Mismatched or short command batch")
        live = self.weights()
        predictions = {k: {} for k in METHODS}
        for kind in WIDTH:
            states = trajectory(x.u, kind)
            for h in LAGS:
                a, valid = features(x, states, h)
                for key in TAGS:
                    if FITS[ANCHORED[key][1] if key in ANCHORED else key][1] == kind:
                        predictions[key + "_fixed"][h] = a @ self.fixed[key]
                        predictions[key + "_online"][h] = a @ live[key]
                if kind == "ring1":
                    for name, forecast in intervene(x, states, h, a, valid, live["multi_ring1"]).items():
                        predictions[name][h] = forecast
        for h in LAGS:
            predictions["adaptive"][h] = predictions[TIERS[self.orders[h].index]][h].clone()
        # Decisions use the values committed here even if a caller later mutates the returned tensors.
        shadow = {h: torch.stack([predictions[k][h] for k in TIERS]) for h in LAGS}
        self.pending = Commands(x.u.clone(), x.lengths.clone()), shadow
        return predictions

    @torch.no_grad()
    def reveal(self, y: torch.Tensor) -> dict:
        if self.pending is None:
            raise RuntimeError("Cannot learn from an uncommitted batch")
        x, shadow = self.pending
        target = _targets(x, y)
        losses = {}
        for h in LAGS:
            sizes = (x.lengths + 1 - h).tolist()
            error = (shadow[h] - target[h]).square().mean(-1)
            means = torch.stack([block.mean(-1) for block in torch.split(error, sizes, dim=1)])
            losses[str(h)] = means.mean(0).tolist()
        report = self._update(x, target)
        for h in LAGS:
            self.orders[h].reveal(losses[str(h)])
        self.pending = None
        return dict(**report, losses=losses, order=self.record())

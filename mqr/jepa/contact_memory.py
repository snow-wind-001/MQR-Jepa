"""Causal, source-regularized calibration of arrival states for a frozen actor.

A short ordered window contains measured one-step innovations. Arrival
regressions are initialized on demonstrations and can only be updated by
the actual future observation after the corresponding command horizon.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .delay_observer import MAX_DELAY, linear_next
from .delay_start import Executor, Reference
from .neural_push import NeuralPush, mirror

MODES = ("ring", "frozen", "no_jepa", "current", "no_error", "sum", "recent", "swap",
         "shared", "latent_only", "body", "jepa")
WINDOW = 4
WIDTH = 5
REGIMES = MAX_DELAY*2


def residual_ring(window: torch.Tensor, scale: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read [B,4,D] oldest-first residuals using planar rotations with a shared axis.

    Each rotation on (h,s) has sin(theta)*u = error/hypot(scale, ||error||).
    An empty history is represented by zeros and has exactly identity writes.
    """
    if (window.ndim != 3 or window.size(1) != WINDOW or scale.numel() != 1
            or not torch.isfinite(scale).all() or scale.item() <= 0 or mode not in MODES):
        raise ValueError("Require [B,4,D] residuals and a positive scale")
    h = torch.zeros_like(window[:, 0])
    s = torch.ones_like(h[:, :1])
    for j in ((0, 2, 1, 3) if mode == "swap" else range(WINDOW)):
        e = window[:, j]
        den = (scale.square()+e.square().sum(-1, keepdim=True)).sqrt()
        p = e / den
        if mode in ("sum", "recent"):
            h = h + p * (1. if mode == "sum" else (j+1)/(30.**.5))
        else:
            cos = scale/den
            inner = (h*p).sum(-1, keepdim=True)
            h, s = h + (s-inner/(1.+cos))*p, cos*s-inner
    return h*scale, s


def design(z: torch.Tensor, body: torch.Tensor, latent: torch.Tensor, change: torch.Tensor,
           errors: torch.Tensor, length: torch.Tensor, scale: torch.Tensor, mode: str) -> torch.Tensor:
    """Return [B,D,5] candidate directions, with structural ablations before fitting."""
    trend = residual_ring(errors, scale, mode)[0]
    flat = torch.zeros_like(z)
    displacement = body-z
    jepa = latent-body
    last = errors[:, -1]
    if mode == "latent_only":
        displacement, jepa, last, trend = latent-z, flat, flat, flat
    elif mode == "no_jepa":
        jepa = flat
    elif mode == "current":
        trend = flat
    elif mode == "no_error":
        last, trend = flat, flat
    k = length[:, None]
    return torch.stack([displacement, jepa, k*change, k*last, k*trend], dim=-1)


def bucket(length: torch.Tensor, moved: torch.Tensor, mode: str) -> torch.Tensor:
    """Zero-horizon rows bypass lookup. Their placeholder index is never updated."""
    group = torch.zeros_like(moved) if mode == "shared" else moved
    return (length-1).clamp_min(0)+group.long()*MAX_DELAY


def reference_stats(f: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Regularized sufficient statistics for [N,D,5] features and [N,D] target."""
    if f.ndim != 3 or f.shape[:2] != y.shape or f.size(-1) != WIDTH:
        raise ValueError("Expected a matched target per source row")
    gram = torch.zeros(WIDTH, WIDTH, device=f.device, dtype=torch.float64)
    rhs = torch.zeros(WIDTH, device=f.device, dtype=torch.float64)
    if len(f):
        x = f.double().reshape(-1, WIDTH)
        gram = x.T@x/len(f)
        rhs = x.T@y.flatten().double()/len(f)
    penalty = .1*gram.diag().mean().clamp_min(1.e-5)
    gram.diagonal().add_(penalty)
    rhs[0] += penalty
    return 8*gram, 8*rhs


@dataclass(frozen=True)
class Prior:
    """Small source normal equations per horizon and visible stage."""
    mode: str
    scale: torch.Tensor
    gram: torch.Tensor
    rhs: torch.Tensor
    counts: torch.Tensor

    def cpu(self) -> "Prior":
        return Prior(self.mode, *(x.cpu() for x in (self.scale, self.gram, self.rhs, self.counts)))

    @property
    def bytes(self) -> int:
        return sum(v.numel()*v.element_size() for v in (self.scale, self.gram, self.rhs))


def history_indices(initial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify which of the four preceding transitions belong to this trajectory."""
    if initial.ndim != 1 or initial.dtype != torch.bool or len(initial) == 0 or not initial[0]:
        raise ValueError("First transition must begin an episode")
    ids = torch.arange(len(initial), device=initial.device)
    begin = torch.cummax(ids*initial, 0).values
    prev = ids[:, None]-torch.arange(WINDOW, 0, -1, device=ids.device)
    return prev.clamp_min(0), prev >= begin[:, None]


@torch.inference_mode()
def fit(model: NeuralPush, ref: Reference, samples: dict) -> dict[str, Prior]:
    """Fit from complete demonstration trajectories only, without simulator labels."""
    x, y, u = samples["current"], samples["future"], samples["actions"]
    initial = ~samples["history"]
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the source model")
    ids, valid = history_indices(initial)
    z, actual = model.encode(x), model.encode(y)
    error = actual-model.encode(linear_next(ref.body, x, u))
    scale = error.square().sum(1).mean().sqrt().clamp_min(1.e-5)
    window = torch.where(valid[:, :, None], error[ids], 0.)
    delta = torch.where(initial[:, None], 0., z-z.roll(1, 0))
    episode = initial.long().cumsum(0)-1
    shifted = (x[:, 4:6]-x[initial][episode, 4:6]).norm(dim=1) > .001
    moved = torch.zeros_like(shifted)
    for value in range(int(episode[-1])+1):
        group = episode == value
        moved[group] = shifted[group].long().cummax(0).values.bool()
    base = torch.arange(len(x), device=x.device)
    pairs = []
    latent, physical = z, x
    for k in range(1, MAX_DELAY+1):
        end = base+k-1
        keep = (end < len(x)) & (episode[base] == episode[end.clamp_max(len(x)-1)])
        base, end = base[keep], end[keep]
        latent = latent[keep]+model.increment(latent[keep], u[end])
        physical = linear_next(ref.body, physical[keep], u[end])
        pairs.append((base, torch.full_like(base, k), model.encode(physical), latent, actual[end]-z[base]))
    idx, length, b, j, target = [torch.cat(a, 0) for a in zip(*pairs, strict=True)]
    priors = {}
    for mode in MODES:
        if mode in ("body", "jepa"):
            continue
        features = design(z[idx], b, j, delta[idx], window[idx], length, scale, mode)
        groups = bucket(length, moved[idx], mode)
        gram, rhs = [], []
        for g in range(REGIMES):
            use = groups == g
            a, c = reference_stats(features[use], target[use])
            gram.append(a)
            rhs.append(c)
        priors[mode] = Prior(mode, scale, torch.stack(gram), torch.stack(rhs),
                             torch.bincount(groups, minlength=REGIMES))
    return priors


@dataclass
class _Ticket:
    horizon: torch.Tensor
    group: torch.Tensor
    features: torch.Tensor
    start: torch.Tensor
    prediction: torch.Tensor
    age: int = 0


class PendingFits:
    """Row-local sufficient statistics. No update until a real target arrives."""

    def __init__(self, n: int, prior: Prior):
        if n < 1 or prior.gram.shape != (REGIMES, WIDTH, WIDTH) or prior.rhs.shape != (REGIMES, WIDTH):
            raise ValueError("Invalid local response statistics")
        self.online = prior.mode != "frozen"
        self.mode = prior.mode
        self.gram = prior.gram.repeat(n, 1, 1, 1)
        self.rhs = prior.rhs.repeat(n, 1, 1)
        self.index = torch.arange(n, device=prior.gram.device)
        self.tickets: list[_Ticket] = []
        self.issued = False

    @property
    def state_bytes(self) -> int:
        return sum(v.numel()*v.element_size() for v in (self.gram, self.rhs))//len(self.index)

    @property
    def pending_bytes(self) -> int:
        return sum(v.numel()*v.element_size() for ticket in self.tickets for v in vars(ticket).values()
                   if isinstance(v, torch.Tensor))//len(self.index)

    def commit(self, z: torch.Tensor, f: torch.Tensor, length: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
        """Predict [B,D] from frozen [B,D,5] directions and prior visible outcomes."""
        if self.issued or f.shape != (*z.shape, WIDTH) or len(z) != len(self.index):
            raise ValueError("Invalid or repeated prediction")
        if (length.shape != self.index.shape or torch.any((length < 0) | (length > MAX_DELAY))
                or moved.shape != length.shape or moved.dtype != torch.bool):
            raise ValueError("Invalid response horizon")
        g = bucket(length, moved, self.mode)
        a, b = self.gram[self.index, g], self.rhs[self.index, g]
        coeff = torch.linalg.solve(a, b.unsqueeze(-1)).to(z)
        pred = torch.where(length[:, None] > 0, z+(f@coeff).squeeze(-1), z)
        if torch.any(length > 0):
            self.tickets.append(_Ticket(length.clone(), g, f.clone(), z.clone(), pred.clone()))
        self.issued = True
        return pred

    def advance(self, actual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update solely with newly measurable intervals. Return per-row loss sum and count."""
        if not self.issued or len(actual) != len(self.index):
            raise ValueError("Commit before observing")
        error = actual.new_zeros(len(actual))
        count = torch.zeros_like(self.index)
        remain = []
        for item in self.tickets:
            item.age += 1
            take = self.index[item.horizon == item.age]
            if len(take):
                g = item.group[take]
                err = actual[take]-item.prediction[take]
                error[take] += err.square().mean(1)
                count[take] += 1
                if self.online:
                    f = item.features[take].double()
                    y = (actual[take]-item.start[take]).double()
                    self.gram[take, g] += f.mT@f
                    self.rhs[take, g] += (f.mT@y[:, :, None]).squeeze(-1)
            if torch.any(item.horizon > item.age):
                remain.append(item)
        self.tickets = remain
        self.issued = False
        return error, count


class ContactExecutor(Executor):
    """Keep the immutable upstream policy. Calibrate only the arrival representation."""

    def __init__(self, model: NeuralPush, ref: Reference, side: torch.Tensor, prior: Prior,
                 *, known: int | None = None):
        super().__init__(model, ref, side, "blind_jepa" if known is None else "warm_jepa", known=known)
        self.stats = PendingFits(len(side), prior)
        self.scale = prior.scale
        self.mode = prior.mode
        self.start = None
        self.moved = torch.zeros(len(side), dtype=torch.bool, device=side.device)
        self.residuals = side.new_zeros(len(side), WINDOW, model.propose[0].in_features)
        self.peak_pending = 0
        self.latest_sse = self.latest_count = None

    def _arrive(self, z: torch.Tensor, body: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        if self.start is None:
            self.start = body[:, 4:6].clone()
        self.moved |= (body[:, 4:6]-self.start).norm(dim=1) > .001
        self._observed = body.clone()
        self._old = self.history.data.clone()
        forecast = super()._arrive(z, body, lag)
        arrival = body
        pending = self.history.pending(lag)
        for j in range(int(lag.max())):
            nxt = linear_next(self.ref.body, arrival, pending[:, j])
            arrival = torch.where(lag[:, None] > j, nxt, arrival)
            self.linear_rows += len(z)
        basis = self.model.encode(arrival)
        self.encodes += 1
        change = torch.zeros_like(z) if self.last_z is None else z-self.last_z
        f = design(z, basis, forecast, change, self.residuals, lag, self.scale, self.mode)
        result = self.stats.commit(z, f, lag, self.moved)
        self.peak_pending = max(self.peak_pending, self.stats.pending_bytes)
        return result

    @torch.no_grad()
    def observe(self, body: torch.Tensor) -> torch.Tensor:
        # Candidate 0 is the command just committed, 1..5 are its predecessors.
        error = super().observe(body)
        actual = self.model.encode(mirror(body, self.side))
        self.latest_sse, self.latest_count = self.stats.advance(actual)
        candidates = torch.cat([self.history.data[:, :1], self._old], dim=1)
        command = candidates[self.stats.index, self.estimate()]
        one = linear_next(self.ref.body, self._observed, command)
        innovation = actual - self.model.encode(one)
        self.residuals = torch.cat([self.residuals[:, 1:], innovation[:, None]], 1)
        self.encodes += 2
        self.linear_rows += len(body)
        return error

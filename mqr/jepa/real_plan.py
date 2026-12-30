"""Condition a robust temporal command readout on goal-directed JEPA rollouts."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .arrival_memory import aligned
from .real_robust import influence, weighted
from .real_shape import centered, pairs

PRIMARY = "multi_ring"
BASE = "fifo"
ORIGINAL = "frozen"
OVERRIDES = ("swap", "reset", "off")


def describe(start: torch.Tensor, goal: torch.Tensor, frames: torch.Tensor,
             actions: torch.Tensor) -> torch.Tensor:
    """Five standardized command means and two visual scalars per block, [B,5,4]."""
    if (start.ndim != 2 or start.shape != goal.shape or actions.shape != (len(start), 5, 10)
            or frames.shape != (len(start), 5, start.shape[-1])):
        raise ValueError("Expected a start, goal and five image/command pairs per example")
    aligned(start, goal, frames, actions)
    q = (goal-start)[:, None]
    p = frames-start[:, None]
    u = torch.diff(torch.cat((start[:, None], frames), 1), dim=1)
    progress = 2.*(q*p).sum(2)/(q.square()+p.square()).sum(2).clamp_min(1.e-12)
    speed = u.norm(dim=2)
    ratio = speed/(speed+q.norm(dim=2)).clamp_min(1.e-12)
    return torch.cat((actions.reshape(len(start), 5, 5, 2).mean(2),
                      progress[:, :, None], ratio[:, :, None]), 2)


def variants(paths: dict[str, torch.Tensor], history: torch.Tensor,
             measured: torch.Tensor) -> dict[str, torch.Tensor]:
    """Controls receive the same visible prefix. Its last five commands are in the base."""
    n = len(history)
    if (not {PRIMARY, ORIGINAL, *OVERRIDES} <= paths.keys() or history.shape != (n, 25, 2)
            or any(v.shape != (n, 5, 4) for v in (*paths.values(), measured))):
        raise ValueError("Missing plan, history, or counterfactual")
    aligned(history, measured, *paths.values())
    x = paths[PRIMARY]
    return dict({k: a.flatten(1) for k, a in paths.items()},
                actor=x[:, :, :2].flatten(1), visual=x[:, :, 2:].flatten(1),
                average=x.mean(1), final=x[:, -1], commands=history[:, :20].flatten(1),
                measured=measured.flatten(1))


def design(velocity: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
    """Baseline intercept, average velocity and five past 2-D commands [B,13]."""
    if velocity.shape != (len(past), 2) or past.shape != (len(past), 5, 2):
        raise ValueError("Invalid FIFO context")
    aligned(velocity, past)
    return torch.cat((torch.ones_like(velocity[:, :1]), velocity, past.flatten(1)), 1)


@dataclass(frozen=True)
class Adjustment:
    """Residualize new features against the common support design before fitting."""
    remove: torch.Tensor
    predict: torch.Tensor

    def apply(self, x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        return (extra-x@self.remove)@self.predict


def residuals(x: torch.Tensor, weights: torch.Tensor, error: torch.Tensor,
              extra: dict[str, torch.Tensor]) -> dict[str, Adjustment]:
    """Project onto the weighted design, fit a unit diagonal relative penalty."""
    if (x.ndim != 2 or weights.shape != (len(x),) or (weights <= 0.).any() or x.dtype != torch.float64
            or error.ndim != 2 or len(error) != len(x) or not extra
            or any(t.ndim != 2 or len(t) != len(x) for t in extra.values())):
        raise ValueError("Expected aligned, positive support weights")
    aligned(x, weights, error, *extra.values())
    root = weights.sqrt()[:, None]
    project = torch.linalg.pinv(root*x, rtol=1.e-12)
    sizes = [v.shape[1] for v in extra.values()]
    z = torch.cat(list(extra.values()), dim=1)
    remove = project@(root*z)
    residual = root*(z-x@remove)
    # A duplicate input has exactly zero information after residualization.
    active = residual.norm(dim=0) > 1.e-10*(root*z).norm(dim=0)
    residual = torch.where(active, residual, 0.)
    models = {}
    for k, r, a in zip(extra, residual.split(sizes, 1), remove.split(sizes, 1), strict=True):
        gram = r.T@r
        diag = gram.diagonal()
        gram = gram+torch.diag(torch.where(diag > 0., diag, 1.))
        models[k] = Adjustment(a, torch.linalg.solve(gram, r.T@(root*error)))
    return models


@dataclass(frozen=True)
class Readout:
    endpoint: torch.Tensor
    baseline: torch.Tensor
    increments: dict[str, Adjustment]

    def infer(self, change: torch.Tensor, past: torch.Tensor,
              extra: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply a frozen readout. No continuation commands or unmeasured frames."""
        if set(extra) != set(self.increments) or not {PRIMARY, *OVERRIDES} <= extra.keys():
            raise ValueError("Unexpected features for deployed heads")
        aligned(self.endpoint, self.baseline, change, past, *extra.values())
        v = change@self.endpoint/25.
        x = design(v, past)
        base = v[:, None]+centered((x@self.baseline).reshape(-1, 25, 2))
        out = {BASE: base}
        for k, head in self.increments.items():
            d = head.apply(x, extra[k])
            out[k] = base+centered(d.reshape_as(base))
        for k in OVERRIDES:
            d = self.increments[PRIMARY].apply(x, extra[k])
            out["test_"+k] = base+centered(d.reshape_as(base))
        return out


def train(starts: torch.Tensor, change: torch.Tensor, labels: torch.Tensor,
          extra: dict[str, torch.Tensor]) -> Readout:
    """Fit a completed prefix. Extra features cover only rows with within-episode history."""
    if (labels.shape != (len(starts), 25, 2) or len(change) != len(starts)
            or change.ndim != 2 or change.dtype != torch.float64 or starts.device != labels.device):
        raise ValueError("Misaligned conditioning examples")
    aligned(change, labels, *extra.values())
    i = pairs(starts)
    if any(len(a) != len(i) for a in extra.values()):
        raise ValueError("Unobserved or missing history features")
    ew, _ = influence(labels)
    total = weighted(change, labels.sum(1), ew[None])[0]
    past, target = labels[i-1, -5:], labels[i]
    w, _ = influence(torch.cat((past, target), 1))
    x = design(target.mean(1), past)
    y = centered(target).flatten(1)
    base = weighted(x, y, w[None])[0]
    return Readout(total, base, residuals(x, w, y-x@base, extra))


def admit(past: list[dict[str, float]]) -> bool:
    """Require five completed evaluations after the initial 20 episodes."""
    if len(past) < 10:
        return False
    recent = past[-5:]
    for key in (BASE, ORIGINAL):
        if (sum(d[PRIMARY] for d in recent) > .99*sum(d[key] for d in recent)
                or sum(d[PRIMARY] < d[key] for d in recent) < 4):
            return False
    return True

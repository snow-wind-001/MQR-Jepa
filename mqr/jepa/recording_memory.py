"""Bounded online readouts for goal plans and action-conditioned visual estimates."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch

HORIZONS = (5, 15, 25)
MEMORIES = ("ring", "none", "last", "plane", "sum", "ema", "fifo", "no_error", "no_motion",
            "commands", "no_jepa")
REGULARIZATION = .05


def _finite(*fields: torch.Tensor) -> None:
    if any(x.device != fields[0].device or x.dtype != torch.float64 or not x.numel()
           or not torch.isfinite(x).all() for x in fields):
        raise ValueError("Require finite float64 observations on one device")


def rotation(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Left multiply unit quaternions [B,D,4] by normalized (1,v) in SO(4)."""
    if q.ndim != 3 or q.shape[-1] != 4 or q[..., 1:].shape != v.shape:
        raise ValueError("Expected quaternion and rotation coordinates")
    scalar, axis = q[..., :1], q[..., 1:]
    w = scalar - (v * axis).sum(-1, keepdim=True)
    xyz = axis + scalar * v + torch.linalg.cross(v, axis)
    return torch.cat((w, xyz), -1) / torch.sqrt(1. + v.square().sum(-1, keepdim=True))


def encode(events: torch.Tensor, method: str) -> torch.Tensor:
    """Turn [B,5,D,3] observed increments, errors and commands into one code per window."""
    if method not in MEMORIES or events.ndim != 4 or events.shape[1::2] != (5, 3):
        raise ValueError("Unknown memory or event length")
    if method == "none":
        return events.new_empty((len(events), 0))
    x = .35 * torch.tanh(events)
    if method == "fifo":
        return x.flatten(1)
    if method == "ema":
        decay = x.new_tensor([.5**j for j in range(4, -1, -1)])
        return (x * decay[None, :, None, None]).sum(1).flatten(1)
    if method == "sum":
        return x.sum(1).flatten(1)
    if method == "plane":
        phase = torch.atan(x).sum(1)
        return torch.stack((phase.cos(), phase.sin()), -1).flatten(1)
    if method in ("no_error", "no_motion", "commands", "no_jepa"):
        x = x * x.new_tensor([method not in ("no_motion", "commands"),
                              method == "no_motion", True])
    h = x.new_zeros((len(x), x.shape[2], 4))
    h[..., 0] = 1.
    for v in (x[:, -1:] if method == "last" else x).unbind(1):
        h = rotation(h, v)
    return h.flatten(1)


@dataclass(frozen=True)
class Standardizer:
    """Support-only center and scalar scale. Bound row length without using batch statistics."""

    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor) -> "Standardizer":
        if x.ndim != 2 or not len(x):
            raise ValueError("Expected a support feature matrix")
        mean = x.mean(0)
        return cls(mean, (x - mean).square().sum(1).mean().sqrt().clamp_min(1.e-10))

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) / self.scale
        return z / (z.norm(dim=-1, keepdim=True) / 3.).clamp_min(1.)


@dataclass(frozen=True)
class Prefix:
    """Six visible frame codes, five already issued blocks, and five past one-step forecasts."""

    frames: torch.Tensor
    past: torch.Tensor
    forecasts: torch.Tensor

    def __post_init__(self) -> None:
        n = len(self.frames)
        if (self.frames.ndim != 3 or self.frames.shape[1] != 6
                or self.past.shape != (n, 25, 2) or self.forecasts.shape != self.frames[:, 1:].shape):
            raise ValueError("Only the first 25 steps may be exposed")
        _finite(self.frames, self.past, self.forecasts)

    def raw_events(self) -> torch.Tensor:
        """Use each of the ten commands' coordinates cyclically across latent channels."""
        ids = torch.arange(self.frames.shape[-1], device=self.frames.device) % 10
        u = self.past.reshape(len(self.frames), 5, 10)[..., ids]
        return torch.stack((self.frames.diff(dim=1), self.frames[:, 1:] - self.forecasts, u), -1)

    def policy(self, goal: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Inputs for imitation. A future control or a command-conditioned rollout is not accepted."""
        if goal.shape != self.frames[:, 5].shape:
            raise ValueError("One goal image per example")
        _finite(self.frames, goal)
        z = self.frames[:, 5]
        return z, goal, goal - z, self.past[:, -5:].flatten(1), self.past[:, -1]

    def prediction(self, commands: torch.Tensor, model: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Inputs for a single visual horizon. Only accept commands up to that horizon."""
        z = self.frames[:, 5]
        if (commands.ndim != 3 or commands.shape[1] not in HORIZONS
                or commands.shape[::2] != (len(z), 2) or model.shape != z.shape):
            raise ValueError("One current image, command prefix and causal rollout required")
        _finite(self.frames, commands, model)
        return z, model - z, commands.sum(1), commands.flatten(1)


@dataclass(frozen=True)
class Support:
    """Fit transforms once, prior to all online rounds. No fitted parameters depend on later batches."""

    event_mean: torch.Tensor
    event_std: torch.Tensor
    code: dict[str, Standardizer]
    terms: tuple[Standardizer, ...]

    @classmethod
    def fit(cls, data: Prefix, terms: tuple[torch.Tensor, ...]) -> "Support":
        raw = data.raw_events()
        center = raw.mean((0, 1))
        spread = raw.std((0, 1), correction=0).clamp_min(1.e-7)
        transformed = (raw - center) / spread
        result = {mode: Standardizer.fit(encode(transformed, mode)) for mode in MEMORIES if mode != "none"}
        return cls(center, spread, result, tuple(Standardizer.fit(x) for x in terms))

    def inputs(self, data: Prefix, terms: tuple[torch.Tensor, ...], method: str,
               intervention: str = "normal") -> torch.Tensor:
        """Give each history representation the same support-scale share of the kernel input."""
        if (method not in MEMORIES or len(terms) != len(self.terms) or len(terms) not in (4, 5)
                or intervention not in ("normal", "swap", "reset") or
                (intervention != "normal" and method != "ring")):
            raise ValueError("Invalid support, model or intervention")
        pieces = [s.apply(x) for s, x in zip(self.terms, terms)]
        if method == "no_jepa" and len(pieces) == 4:
            del pieces[1]
        base = torch.cat(pieces, 1) / sqrt(len(pieces))
        if method == "none":
            return base
        x = (data.raw_events() - self.event_mean) / self.event_std
        if intervention == "swap":
            x = x[:, [0, 2, 1, 3, 4]]
        code = encode(x, "last" if intervention == "reset" else method)
        state = self.code[method].apply(code)
        return torch.cat((sqrt(.85) * base, sqrt(.15) * state), 1)


def kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Positive definite regularization is added only at solve time."""
    dot = left @ right.T
    d2 = left.square().sum(1, keepdim=True) + right.square().sum(1) - 2. * dot
    return .5 * (dot + torch.exp(-.5 * d2.clamp_min(0.)))


def permute_targets(ids: torch.Tensor) -> torch.Tensor:
    """Return a one-to-one cyclic permutation with no same-episode pairs in a sorted batch."""
    if (ids.ndim != 1 or not len(ids) or ids.dtype != torch.long or (ids[1:] < ids[:-1]).any()):
        raise ValueError("Missing or unsorted episode labels")
    count = int(torch.unique_consecutive(ids, return_counts=True)[1].max())
    if 2 * count > len(ids):
        raise ValueError("Batch has a majority episode")
    return torch.arange(len(ids), device=ids.device).roll(count)


class StreamingKernel:
    """Online kernel ridge with Cholesky block appends.

    Each target vector has a fixed support offset. Track a second model with
    permuted new labels for the same kernel. Training examples are retained.
    """

    def __init__(self, support: torch.Tensor, target: torch.Tensor, change_control: bool = False) -> None:
        if support.ndim != 2 or target.ndim != 2 or len(support) != len(target):
            raise ValueError("Invalid support rows")
        _finite(support, target)
        self.center = target.mean(0)
        self.x = support.clone()
        self.copies = 3 if change_control else 2
        self.y = (target - self.center).repeat(1, self.copies)
        self.factor = self._factor(kernel(self.x, self.x))
        self.coefficients = torch.cholesky_solve(self.y, self.factor)
        self.support = len(self.x)
        self.initial = self.coefficients[:, :target.shape[1]].clone()
        self.round = 0
        self.pending = None

    @staticmethod
    def _factor(matrix: torch.Tensor) -> torch.Tensor:
        matrix.diagonal().add_(REGULARIZATION)
        return torch.linalg.cholesky(matrix)

    def submit(self, step: int, x: torch.Tensor, **counterfactuals: torch.Tensor) -> dict:
        """Submit one [B,D] feature batch before any labels can be revealed."""
        if (step != self.round or self.pending is not None or x.ndim != 2 or x.shape[1] != self.x.shape[1]
                or not {"swap", "reset"}.issuperset(counterfactuals)
                or any(t.shape != x.shape for t in counterfactuals.values())):
            raise ValueError("Stale, repeated or misaligned decision")
        _finite(self.x, x, *counterfactuals.values())
        cross = kernel(x, self.x)
        fit, wrong, *extra = (cross @ self.coefficients).chunk(self.copies, dim=1)
        frozen = cross[:, :self.support] @ self.initial
        self.pending = x.clone(), cross
        preds = dict(online=fit + self.center, wrong=wrong + self.center,
                     frozen=frozen + self.center, mean=frozen + self.center +
                     self.y[:, :len(self.center)].mean(0))
        if extra:
            preds["wrong_change"] = extra[0] + self.center
        for mode, altered in counterfactuals.items():
            preds[mode] = kernel(altered, self.x) @ self.coefficients[:, :len(self.center)] + self.center
        return preds

    def reveal(self, step: int, target: torch.Tensor, ids: torch.Tensor,
               current: torch.Tensor | None = None) -> None:
        """Append this batch once, after the complete decision. ids are used only for the sham update."""
        if (step != self.round or self.pending is None or target.shape != (len(self.pending[0]), len(self.center))
                or len(ids) != len(target) or ids.device != self.x.device
                or (current is not None) != (self.copies == 3)
                or (current is not None and current.shape != target.shape)):
            raise ValueError("Labels must match one pending batch")
        _finite(self.x, target)
        perm = permute_targets(ids)
        x, cross = self.pending
        left = torch.linalg.solve_triangular(self.factor, cross.T, upper=False).T
        diagonal = self._factor(kernel(x, x) - left @ left.T)
        new_factor = torch.cat((torch.nn.functional.pad(self.factor, (0, len(x))),
                                torch.cat((left, diagonal), dim=1)), dim=0)
        labels = [target, target[perm]]
        if current is not None:
            _finite(self.x, current)
            labels.append(current + (target - current)[perm])
        y = torch.cat((self.y, torch.cat(labels, 1) - self.center.repeat(self.copies)))
        coeff = torch.cholesky_solve(y, new_factor)
        if not torch.isfinite(coeff).all():
            raise FloatingPointError("Invalid readout update")
        self.factor, self.y, self.coefficients = new_factor, y, coeff
        self.x = torch.cat((self.x, x))
        self.pending = None
        self.round += 1

    def nbytes(self) -> int:
        """Persistent numeric state including control models, excluding temporary workspaces."""
        return sum(t.numel() * t.element_size() for t in vars(self).values() if isinstance(t, torch.Tensor))

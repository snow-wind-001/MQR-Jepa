"""Causal action-conditioned memory for calibrating a frozen visual forecast.

The controller only supplies a starting embedding, the ordered leading blocks
of its nominal rollout and, at the next solve, the preceding observed endpoint.
No goal, simulator state, completion indicator or future measurement is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

MODES = ("frozen", "hold", "scale", "endpoint", "last", "ring", "swap", "sum", "ema", "no_action",
         "no_feedback", "wrong_feedback", "endpoint_key", "fifo")


def aligned(*values: torch.Tensor) -> None:
    first = values[0]
    if (not first.is_floating_point() or not first.numel()
            or any(v.dtype != first.dtype or v.device != first.device or not torch.isfinite(v).all()
                   for v in values)):
        raise ValueError("Require finite, aligned floating tensors")


def rotate(h: torch.Tensor, s: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate [h,s] in the plane of x and the scalar axis, for h,x [B,D], s [B,1]."""
    if h.ndim != 2 or x.shape != h.shape or s.shape != (len(h), 1):
        raise ValueError("Malformed augmented state")
    c = torch.rsqrt(1. + x.square().sum(1, keepdim=True))
    v = x*c
    dot = (h*v).sum(1, keepdim=True)
    return h + (s - dot/(1.+c))*v, c*s-dot


def length(x: torch.Tensor) -> torch.Tensor:
    return x.norm(dim=-1, keepdim=True)


@dataclass(frozen=True)
class Path:
    """Nominal prefix only. Shapes [B,D], [B,K,D], [B,K,A] with 1 <= K <= 5."""

    start: torch.Tensor
    predicted: torch.Tensor
    issued: torch.Tensor

    def __post_init__(self) -> None:
        z, p, u = self.start, self.predicted, self.issued
        if (z.ndim != 2 or p.ndim != 3 or u.ndim != 3 or not 1 <= p.shape[1] <= 5
                or p.shape[:2] != u.shape[:2] or z.shape != p[:, 0].shape or u.shape[2] < 1):
            raise ValueError("Expected one aligned causal forecast prefix")
        aligned(z, p, u)

    @property
    def endpoint(self) -> torch.Tensor:
        return self.predicted[:, -1]

    @property
    def displacement(self) -> torch.Tensor:
        return self.endpoint-self.start

    @property
    def steps(self) -> torch.Tensor:
        return torch.diff(torch.cat((self.start[:, None], self.predicted), 1), dim=1)

    def state(self, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return augmented state. Interchange writes after the third block is known."""
        if mode not in MODES:
            raise ValueError("Unknown trajectory memory")
        u = self.issued
        if mode == "no_action":
            u = torch.zeros_like(u)
        x = torch.cat((self.steps/math.sqrt(self.start.shape[-1]), u/math.sqrt(u.shape[-1])), 2)
        h = torch.zeros_like(x[:, 0])
        s = torch.ones_like(h[:, :1])
        order = list(range(x.shape[1]))
        if mode == "swap" and len(order) >= 3:
            order[1], order[2] = order[2], order[1]
        for k in order:
            if mode in ("sum", "last", "ema"):
                step = x[:, k]*torch.rsqrt(1.+x[:, k].square().sum(1, keepdim=True))
                h = {"last": 0., "ema": .5, "sum": 1.}[mode]*h+step
            else:
                h, s = rotate(h, s, x[:, k])
        return h, s

    def memory(self, mode: str) -> torch.Tensor:
        """Return an endpoint-scaled visual direction; remove the command axes."""
        if mode in ("endpoint", "scale", "hold", "frozen"):
            return self.displacement
        if mode == "fifo":
            # Full, ordered five-block cache. Read the changes associated
            # with commands similar to the last one, including its own step.
            u = self.issued
            den = u.square().sum(2)+u[:, -1].square().sum(1, keepdim=True)
            weights = 2.*(u*u[:, -1:]).sum(2)/den.clamp_min(1.e-24)
            visual = (self.steps*weights[:, :, None]).sum(1)
        else:
            h, _ = self.state(mode)
            visual = h[:, :self.start.shape[1]]
        return visual*(length(self.displacement)/length(visual).clamp_min(1.e-12))


@dataclass(frozen=True)
class Prior:
    """Only the first-plan endpoint and query key persist across a real transition."""

    endpoint: torch.Tensor
    key: torch.Tensor
    mode: str

    @classmethod
    def store(cls, first: Path, mode: str) -> Prior:
        if first.predicted.shape[1] != 5 or mode not in MODES:
            raise ValueError("Require a completed first plan and a known method")
        key = first.memory("endpoint" if mode == "endpoint_key" else mode)
        return cls(first.endpoint.detach().clone(), key.detach().clone(), mode)

    def select(self, indices: torch.Tensor) -> Prior:
        return Prior(self.endpoint.index_select(0, indices), self.key.index_select(0, indices), self.mode)

    def features(self, path: Path, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key.shape != path.start.shape or self.endpoint.shape != path.start.shape:
            raise ValueError("Incorrect number of retained trajectories")
        aligned(path.start, self.endpoint, self.key)
        e = path.start-self.endpoint
        if self.mode == "wrong_feedback":
            e = e.roll(e.shape[-1]//2, dims=-1)
        q = path.displacement if self.mode == "endpoint_key" else memory
        scale = self.key.square().sum(1, keepdim=True) + q.square().sum(1, keepdim=True)
        cosine = 2.*(self.key*q).sum(1, keepdim=True)/scale.clamp_min(1.e-24)
        return e, cosine*e


def directions(path: Path, mode: str, previous: Prior | None = None) -> torch.Tensor:
    """Construct [B,P,D] correction vectors from a prefix, without observing its outcome."""
    if mode not in MODES or (previous is not None and previous.mode != mode):
        raise ValueError("Wrong history or readout method")
    if mode in ("frozen", "hold"):
        return path.start.new_zeros((len(path.start), 0, path.start.shape[1]))
    d = path.displacement
    if mode == "scale":
        return d[:, None]
    delta = path.steps
    # At k=1 all nonzero path readouts are the sole displacement. Don't
    # change effective regularization by adding it multiple times.
    k = delta.shape[1]
    vectors = [d, path.endpoint]
    if k > 1:
        vectors.append(delta[:, -1])
    memory = path.memory(mode)
    if mode == "fifo" and k > 2:
        # d, the last change and the first K-2 changes span the entire FIFO.
        vectors.extend(delta[:, :-2].unbind(1))
    if mode != "endpoint" and k > 1:
        vectors.append(memory)
    if previous is not None and mode != "no_feedback":
        vectors.extend(previous.features(path, memory))
    return torch.stack(vectors, dim=1)


class OnlineFit:
    """Streaming least-squares summary shared over the visual coordinates.

    Supports batched updates of the exact normal equations without retaining
    individual observations. Each update is for a fixed horizon and method.
    """

    def __init__(self, ridge: float = .05):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("A positive finite ridge coefficient is required")
        self.ridge = ridge
        self.gram: torch.Tensor | None = None
        self.rhs: torch.Tensor | None = None
        self.count = 0

    @property
    def nbytes(self) -> int:
        return 8 + sum(v.element_size()*v.numel() for v in (self.gram, self.rhs) if v is not None)

    @torch.no_grad()
    def observe(self, vectors: torch.Tensor, residual: torch.Tensor) -> None:
        if (vectors.ndim != 3 or not vectors.shape[1] or residual.shape != vectors[:, 0].shape):
            raise ValueError("Expected nonempty [B,P,D] directions and an observed [B,D] residual")
        aligned(vectors, residual)
        x = vectors.double().transpose(0, 1).reshape(vectors.shape[1], -1)
        y = residual.double().ravel()
        if self.gram is not None and (len(self.gram) != len(x) or self.gram.device != x.device):
            raise ValueError("Incompatible online statistics")
        g, b = x @ x.T, x @ y
        if not torch.isfinite(g).all() or not torch.isfinite(b).all():
            raise FloatingPointError("Nonfinite arrival update")
        self.gram = g if self.gram is None else self.gram + g
        self.rhs = b if self.rhs is None else self.rhs + b
        self.count += len(residual)

    def coefficients(self) -> torch.Tensor:
        if self.gram is None or self.rhs is None:
            raise ValueError("No observed arrivals")
        norm = self.gram.diagonal().sqrt()
        inv = torch.where(norm > 0., norm.reciprocal(), 0.)
        g = self.gram * inv[:, None]*inv[None, :]
        reg = self.ridge*torch.eye(len(g), device=g.device, dtype=g.dtype)
        return inv*torch.linalg.solve(g+reg, self.rhs*inv)

    def predict(self, path: Path, mode: str, previous: Prior | None = None) -> torch.Tensor:
        if mode not in MODES or (previous is not None and previous.mode != mode):
            raise ValueError("Incorrect method")
        if mode == "hold":
            return path.start
        if mode == "frozen" or not self.count:
            return path.endpoint
        return apply_readout(path.endpoint, directions(path, mode, previous), self.coefficients())


def apply_readout(endpoint: torch.Tensor, vectors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Apply a frozen linear readout on [B,P,D]; zero coefficients are an exact identity."""
    if (vectors.ndim != 3 or endpoint.shape != (len(vectors), vectors.shape[2])
            or weights.shape != (vectors.shape[1],)):
        raise ValueError("Incorrect readout width")
    return endpoint + (vectors*weights.to(endpoint)[None, :, None]).sum(1)


class CommandFit:
    """Predict arrival from observed starts and command blocks, without a JEPA rollout.

    Commands are still those chosen by Direct. This tests the extra information
    of imagined states given the commands, not removal of the original policy.
    """

    def __init__(self, ridge: float = .05):
        if not math.isfinite(ridge) or ridge <= 0.:
            raise ValueError("Expected positive ridge")
        self.ridge = ridge
        self.gram: torch.Tensor | None = None
        self.rhs: torch.Tensor | None = None
        self.count = 0

    @staticmethod
    def inputs(start: torch.Tensor, actions: torch.Tensor,
               previous: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        if (start.ndim != 2 or actions.ndim != 3 or len(start) != len(actions)
                or not 1 <= actions.shape[1] <= 5):
            raise ValueError("Expected [B,D] start and [B,K,A] command prefix")
        x = [torch.ones_like(start[:, :1]), start, actions.flatten(1)]
        if previous is not None:
            z, u = previous
            if z.shape != start.shape or u.shape != (len(start), 5, actions.shape[2]):
                raise ValueError("Mismatched prior commands")
            x.extend((z, u.flatten(1)))
        aligned(*x)
        return torch.cat(x, 1)

    @torch.no_grad()
    def observe(self, features: torch.Tensor, change: torch.Tensor) -> None:
        if features.ndim != 2 or change.ndim != 2 or len(features) != len(change):
            raise ValueError("Expected [B,F] and [B,D]")
        aligned(features, change)
        x, y = features.double(), change.double()
        gram, rhs = x.T @ x, x.T @ y
        if self.gram is None:
            self.gram, self.rhs = gram, rhs
        elif gram.shape != self.gram.shape or self.rhs is None or rhs.shape != self.rhs.shape:
            raise ValueError("Different command horizon")
        else:
            self.gram += gram
            self.rhs += rhs
        self.count += len(features)

    def coefficients(self) -> torch.Tensor:
        if self.gram is None or self.rhs is None:
            raise ValueError("Empty command regression")
        norm = self.gram.diagonal().sqrt()
        inv = torch.where(norm > 0., norm.reciprocal(), 0.)
        g = self.gram*inv[:, None]*inv[None, :]
        reg = self.ridge*torch.eye(len(g), device=g.device, dtype=g.dtype)
        return inv[:, None]*torch.linalg.solve(g+reg, self.rhs*inv[:, None])

    def predict(self, start: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if not self.count:
            return start
        return start + (features.double() @ self.coefficients()).to(start)

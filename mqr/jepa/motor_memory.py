"""Orthogonal action history, supervised only by a later visual displacement.

An episode has two planning boundaries. Between them the model retains a
running sum, last request and optional Givens states, never the future pose.
The second plan inverts the fitted *cumulative* response, carrying rather
than resetting its initial condition. All inputs use one physical action scale.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


WIDTH = {"total": 0, "static": 0, "ring1": 1, "ring3": 3, "ema": 3,
         "recent3": 4, "all": 25, "pole": 39}
HORIZON = 25
FLOAT = torch.float64


def _valid(x: torch.Tensor, shape: tuple, device: torch.device) -> None:
    if x.shape != shape or x.dtype != FLOAT or x.device != device or not torch.isfinite(x).all():
        raise ValueError("Incompatible or missing command values")


def givens(state: torch.Tensor, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One lossless cascade, [B,K,2] with [B,2] -> new states and transmitted signal."""
    if (state.ndim != 3 or state.size(1) < 1 or state.size(2) != 2 or sample.shape != state[:, 0].shape
            or not state.is_floating_point() or sample.dtype != state.dtype or sample.device != state.device):
        raise ValueError("Expected K two-axis states and one two-axis command")
    values = []
    a = math.sqrt(.5)
    for old in state.unbind(1):
        values.append(a * (old + sample))
        sample = a * (sample - old)
    return torch.stack(values, 1), sample


@dataclass(frozen=True)
class History:
    """Only these [B,2], [B,2], [B,K,2] values survive the first plan."""
    total: torch.Tensor
    last: torch.Tensor
    states: torch.Tensor
    kind: str

    @property
    def nbytes(self) -> int:
        stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                  for t in (self.total, self.last, self.states)}
        return sum(stores.values())

    def subset(self, indices: torch.Tensor) -> History:
        states = self.states[indices]
        last = states[:, 0] if self.kind in ("recent3", "all") else self.last[indices]
        return History(self.total[indices], last, states, self.kind)


class Basis:
    """One time-invariant filter for all slots of a frozen model, no episode labels."""

    def __init__(self, kind: str, device: torch.device | str):
        if kind not in WIDTH:
            raise ValueError("Unknown temporal response")
        self.kind = kind
        n = WIDTH[kind]
        eye = torch.eye(n, dtype=FLOAT, device=device)
        self.device = eye.device
        self.poles = torch.arange(39, device=device, dtype=FLOAT) / 40. if kind == "pole" else None
        self.a = torch.zeros_like(eye)
        self.b = eye.new_zeros(n)
        if kind.startswith("ring"):
            # Build the linear transition by applying the exact same rotations
            # to unit states and an impulse. Online ingestion uses givens directly.
            prior = torch.cat((eye, eye.new_zeros(1, n)), 0)
            u = eye.new_zeros(n+1, 2)
            u[-1, 0] = 1.
            out, _ = givens(prior[..., None].expand(-1, -1, 2), u)
            # For K=1 contiguous() alone leaves the complete test impulse allocation alive.
            self.a = out[:-1, :, 0].T.clone(memory_format=torch.contiguous_format)
            self.b = out[-1, :, 0].clone()
        elif kind == "ema":
            poles = eye.new_tensor([.25, .5, .875])
            self.a, self.b = poles.diag(), (1. - poles.square()).sqrt()
        elif kind == "pole":
            self.a, self.b = self.poles.diag(), 1. - self.poles
        elif n:
            self.a[1:] = eye[:-1]
            self.b[0] = 1.
        block, powers = eye, []
        for _ in range(HORIZON):
            powers.append(block)
            block = block @ self.a
        self.impulse = torch.stack(powers) @ self.b
        self.advance = torch.stack(powers[1:] + [block])

    @property
    def nbytes(self) -> int:
        """Fixed filter and path tables shared by all slots, excluding workspace."""
        return sum(v.untyped_storage().nbytes() for v in
                   (self.a, self.b, self.impulse, self.advance, self.poles) if v is not None)

    def ingest(self, x: torch.Tensor) -> History:
        """Streaming update over 25 chronological two-axis requests in standardized units."""
        _valid(x, (len(x), HORIZON, 2), self.device)
        h = x.new_zeros(len(x), len(self.b), 2)
        total = x.new_zeros(len(x), 2)
        for step in x.unbind(1):
            total = total + step
            if self.kind.startswith("ring"):
                h, _ = givens(h, step)
            elif len(self.b):
                h = self.a @ h + self.b[:, None] * step[:, None]
        last = h[:, 0] if self.kind in ("recent3", "all") else x[:, -1].clone()
        return History(total, last, h, self.kind)


def _ridge(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    t = x.transpose(-1, -2)
    return torch.linalg.solve(t @ x + torch.eye(x.size(-1), dtype=x.dtype, device=x.device), t @ y)


@dataclass(frozen=True)
class Readout:
    """Fitted correction. weight has shape [rows,2], or [2,2] for the pole model."""
    kind: str
    weight: torch.Tensor
    index: int = -1

    @property
    def nbytes(self) -> int:
        return self.weight.numel() * self.weight.element_size() + (8 if self.index >= 0 else 0)


@torch.no_grad()
def fit(history: History, target: torch.Tensor, boundary: float, basis: Basis, *,
        short: bool = False) -> Readout:
    """Regress displacement without the pre-reset velocity term, after the batch closed."""
    _valid(target, (len(history.total), 2), basis.device)
    if not len(target) or history.kind != basis.kind or not math.isfinite(boundary):
        raise ValueError("Missing or mismatched evidence")
    kind = "static" if short else basis.kind
    if kind == "pole":
        poles = basis.poles
        lag = poles / (1. - poles) + boundary
        x = history.total[None] - lag[:, None, None] * history.states.transpose(0, 1)
        w = _ridge(x, target[None] - x)
        loss = (x + x @ w - target[None]).square().sum((1, 2)) + w.square().sum((1, 2))
        j = int(loss.argmin())
        return Readout(kind, w[j].clone(), j)
    residual = target - history.total + boundary * history.last
    features = [history.total / 5.]
    if kind != "total":
        features.append(history.last)
    if kind not in ("total", "static"):
        h = history.states[:, 1:] if kind in ("all", "recent3") else history.states
        features.append(h.flatten(1))
    return Readout(kind, _ridge(torch.cat(features, 1), residual))


def maps(head: Readout, basis: Basis, boundary: float, muted: bool = False) -> tuple:
    """Express a learned displacement as total @ M + last @ L + flattened_state @ W."""
    if head.kind not in ("static", "total", basis.kind) or not math.isfinite(boundary):
        raise ValueError("Incompatible memory basis")
    w = head.weight
    dim = len(basis.b)
    rows = {"total": 2, "static": 4, "recent3": 10, "all": 52, "pole": 2}.get(head.kind, 4 + 2*dim)
    _valid(w, (rows, 2), basis.device)
    eye = torch.eye(2, device=w.device, dtype=w.dtype)
    state = w.new_zeros(dim, 2, 2)
    if head.kind == "pole":
        if head.index < 0 or head.index >= dim or muted:
            raise ValueError("Invalid pole")
        a = basis.poles[head.index]
        matrix = eye + w
        state[head.index] = -(a/(1.-a) + boundary) * matrix
        return matrix, torch.zeros_like(eye), state
    last = -boundary * eye
    if head.kind != "total":
        last = last + w[2:4]
    if not muted and head.kind not in ("total", "static"):
        offset = int(head.kind in ("all", "recent3"))
        state[offset:] = w[4:].reshape(-1, 2, 2)
    return eye + w[:2]/5., last, state


def predict(history: History, head: Readout | None, basis: Basis, boundary: float,
            *, muted: bool = False) -> torch.Tensor:
    """Predict prior to revealing the image. Add the common known boundary term separately."""
    if history.kind != basis.kind:
        raise ValueError("Mismatched observation and predictor")
    if head is None:
        return history.total - boundary * history.last
    total, last, memory = maps(head, basis, boundary, muted)
    return history.total @ total + history.last @ last + history.states.flatten(1) @ memory.reshape(-1, 2)


def _path(impulse: torch.Tensor) -> torch.Tensor:
    """Row-vector matrix [50,50] for all 25 inputs and cumulative two-axis outputs."""
    t = torch.arange(HORIZON, device=impulse.device)
    age = t[None] - t[:, None]
    values = torch.where((age >= 0)[..., None, None], impulse[age.clamp_min(0)], 0.)
    return values.transpose(1, 2).reshape(2*HORIZON, 2*HORIZON)


@torch.no_grad()
def revise(history: History, plan: torch.Tensor, head: Readout | None, basis: Basis, boundary: float,
           *, muted: bool = False, reset: bool = False) -> torch.Tensor:
    """Invert a learned response on [B,25,2], with unit ridge and a unit correction radius."""
    _valid(plan, (len(history.total), HORIZON, 2), basis.device)
    if history.kind != basis.kind or not math.isfinite(boundary):
        raise ValueError("Changed memory coordinates")
    if head is None or not len(plan):
        return plan.clone()
    total, last, memory = maps(head, basis, boundary, muted)
    kernel = total + (basis.impulse @ memory.reshape(len(basis.b), 4)).view(HORIZON, 2, 2)
    kernel[0] += last
    matrix = _path(kernel)
    carried = history.states.flatten(1) @ memory.reshape(-1, 2)
    coast = (basis.advance @ history.states[:, None]).flatten(2) @ memory.reshape(-1, 2)
    offset = -(history.last @ last)[:, None]
    if not reset:
        offset = offset + coast - carried[:, None]
    target = plan.cumsum(1) - boundary * (plan - history.last[:, None])
    error = (target - offset).flatten(1) - plan.flatten(1) @ matrix
    change = _ridge(matrix.T, error.T).T.reshape_as(plan)
    peak = change.norm(dim=2).amax(1).clamp_min(1.)
    revised = plan + change / peak[:, None, None]
    if not torch.isfinite(revised).all():
        raise FloatingPointError("Nonfinite inverse response")
    return revised

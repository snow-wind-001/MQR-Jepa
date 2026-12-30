"""Read one measured JEPA innovation with an ordered orthogonal trajectory key.

The only support pair is the first plan of the current episode and its
observed endpoint. A second nominal plan queries that pair once. The motor
step is a bounded VJP through the frozen predictor, never through the actor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .adjoint_control import correction

ARMS = ("ring", "adjoint", "constant", "negative", "sum", "last", "full",
        "vision", "command", "swap_first", "swap_second", "swap_both",
        "ring_grad", "sum_grad", "full_grad")


def rotate(h: torch.Tensor, s: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate [B,D]+[B,1] in the (q, scalar) plane by atan(||q||) per row."""
    if h.ndim != 2 or s.shape != (len(h), 1) or q.shape != h.shape:
        raise ValueError("Expected aligned [B,D], [B,1], [B,D] tensors")
    c = torch.rsqrt(1. + q.square().sum(1, keepdim=True))
    dot = (h*q).sum(1, keepdim=True)
    return h + (c*s - c.square()*dot/(1. + c))*q, c*(s - dot)


def encode(q: torch.Tensor, mode: str) -> torch.Tensor:
    """Encode [B,5,D] paths with a unit-ball-valued key; full uses 5D entries."""
    if q.ndim != 3 or q.shape[1] != 5 or not q.size(-1) or not torch.is_floating_point(q):
        raise ValueError("Expected five floating-point joint increments")
    if mode == "ring":
        h, s = q.new_zeros(len(q), q.size(-1)), q.new_ones(len(q), 1)
        for row in q.unbind(1):
            h, s = rotate(h, s, row)
        return h
    if mode == "sum":
        v = q.sum(1)
    elif mode == "last":
        v = q[:, -1]
    elif mode == "full":
        v = q.flatten(1)
    else:
        raise ValueError("Unknown key")
    return v*torch.rsqrt(1. + v.square().sum(1, keepdim=True))


@dataclass(frozen=True)
class Path:
    """An actor plan with start [B,D], forecasts [B,5,D] and standardized blocks [B,5,5*A]."""
    start: torch.Tensor
    prediction: torch.Tensor
    command: torch.Tensor

    def __post_init__(self) -> None:
        z, y, u = self.start, self.prediction, self.command
        if (z.ndim != 2 or not len(z) or not z.size(1) or y.shape != (len(z), 5, z.size(1))
                or u.ndim != 3 or u.shape[:2] != y.shape[:2] or not u.size(2) or u.size(2) % 5
                or not torch.is_floating_point(z)
                or any(t.dtype != z.dtype or t.device != z.device for t in (y, u))):
            raise ValueError("Expected one plan with five aligned blocks")

    def key(self, arm: str, first: bool) -> torch.Tensor:
        """No observed future targets enter the [B,D+A] trajectory key."""
        if arm not in ARMS or arm in ("constant", "adjoint"):
            raise ValueError("No trajectory key for this control")
        delta = torch.cat((self.start[:, None], self.prediction), 1).double().diff(dim=1)
        u = self.command.double().reshape(len(delta), 5, 5, -1).mean(2)
        x = delta/math.sqrt(delta.size(-1))
        a = u/math.sqrt(u.size(-1))
        q = (x if arm == "vision" else a if arm == "command" else torch.cat((x, a), -1))/math.sqrt(5.)
        if arm == "swap_both" or arm == ("swap_first" if first else "swap_second"):
            q = q[:, [0, 2, 1, 3, 4]]
        basis = arm.removesuffix("_grad")
        return encode(q, basis if basis in ("sum", "last", "full") else "ring")


@dataclass(frozen=True)
class Memory:
    """Frozen support. Rows retain only the initial query key and first forecast endpoint."""
    arm: str
    end: torch.Tensor
    key: torch.Tensor | None

    @property
    def nbytes(self) -> int:
        return sum(t.numel()*t.element_size() for t in (self.end, self.key) if t is not None)


@torch.no_grad()
def remember(first: Path, arm: str = "ring") -> Memory:
    """Keep a compact detached first-plan representation; adjoint uses no support."""
    if arm not in ARMS:
        raise ValueError("Unknown intervention")
    end = first.prediction[:, -1].detach().clone()
    if arm == "adjoint":
        return Memory(arm, end.new_empty(len(end), 0), None)
    key = None if arm == "constant" else first.key(arm, True)
    return Memory(arm, end, key)


@dataclass(frozen=True)
class Target:
    """The scalar kernel prediction, detached clipping factor and corrected terminal residual."""
    beta: torch.Tensor
    factor: torch.Tensor
    error: torch.Tensor


def terminal(memory: Memory, slots: list[int], second: Path, goal: torch.Tensor) -> Target:
    """Read one unbiased-by-intercept ridge fit per live slot, keeping rows independent."""
    arm, z = memory.arm, second.start
    if (arm not in ARMS or len(slots) != len(z) or slots != sorted(set(slots))
            or slots[0] < 0 or slots[-1] >= len(memory.end) or goal.shape != z.shape
            or goal.dtype != z.dtype or goal.device != z.device
            or memory.end.dtype != z.dtype or memory.end.device != z.device
            or memory.end.shape[1:] != ((0,) if arm == "adjoint" else z.shape[1:])):
        raise ValueError("Incorrect second solve or live slots")
    residual = second.prediction[:, -1]-goal.detach()
    if arm == "adjoint":
        return Target(z.new_zeros(len(z), dtype=torch.double), z.new_ones(len(z), dtype=torch.double), residual)
    delta = z.detach().double()-memory.end[slots].double()
    if arm == "constant":
        beta = delta.new_full((len(z),), .25)
    else:
        if memory.key is None or len(memory.key) != len(memory.end):
            raise ValueError("Missing first key")
        learn = arm.endswith("_grad")
        with torch.set_grad_enabled(learn and torch.is_grad_enabled()):
            query = second.key(arm, False)
            support = memory.key[slots]
            if support.shape != query.shape:
                raise ValueError("Incompatible path keys")
            beta = (support*query).sum(1)/(1. + support.square().sum(1))
            if arm == "negative":
                beta = -beta
    feedback = beta[:, None]*delta
    with torch.no_grad():
        norm = feedback.norm(dim=1)
        bound = .5*residual.double().norm(dim=1)
        factor = torch.where(norm > bound, bound/norm.clamp_min(1.e-30), 1.)
    return Target(beta, factor, residual+(factor[:, None]*feedback).to(residual))


@dataclass(frozen=True)
class Revision:
    """Per-slot diagnostics and standardized blocks [B,5,5*A] with a bit-identical prefix."""
    beta: torch.Tensor
    factor: torch.Tensor
    loss: torch.Tensor
    gradient: torch.Tensor
    step: torch.Tensor
    actions: torch.Tensor


def revise(memory: Memory, slots: list[int], second: Path, goal: torch.Tensor,
           leaves: list[torch.Tensor], *, retain_graph: bool = False) -> Revision:
    """Use a single reverse pass at the nominal actions; never differentiate the policy."""
    if (not torch.is_grad_enabled() or len(leaves) != 5 or not second.prediction.requires_grad
            or any(not t.is_leaf or not t.requires_grad or t.shape != second.command[:, 0].shape
                   for t in leaves) or len({id(t) for t in leaves}) != 5
            or not torch.equal(torch.stack(leaves, 1), second.command)):
        raise ValueError("Expected a frozen-predictor graph with five independent controls")
    target = terminal(memory, slots, second, goal)
    loss = .5*target.error.square().sum(1)
    g = torch.stack(torch.autograd.grad(loss.sum(), leaves, retain_graph=retain_graph), 1)
    with torch.no_grad():
        projected = g.clone()
        projected[:, :2] = 0.
        step = correction(projected, loss, "blocks")
        actions = second.command.detach().clone()
        actions[:, 2:] += step[:, 2:]
        if not (torch.isfinite(actions).all() and torch.isfinite(loss).all() and torch.isfinite(g).all()
                and (target.beta.abs() <= .5+1.e-12).all()):
            raise FloatingPointError("Non-finite or out-of-bound revision")
        return Revision(target.beta.detach(), target.factor, loss.detach(), g, step, actions)

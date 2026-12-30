"""Condition a JEPA action gradient on a sequence of orthogonal memory states.

The actor and the nominal JEPA stay fixed. A positive definite matrix on the
five block means transfers a terminal derivative between similar contexts.
Only one pre-update residual of the current episode is observed at replanning.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch

from .orthogonal_innovation import Path, rotate

MODES = ("none", "constant", "instant", "sum", "full", "lag", "swap", "ring")
FEEDBACK = ("off", "learn", "negative", "fixed")


def events(path: Path) -> torch.Tensor:
    """Five joint increments [B,5,D+A] from one nominal plan and its visual start."""
    x = torch.cat((path.start[:, None], path.prediction), 1).double().diff(dim=1)
    a = path.command.double().reshape(len(x), 5, 5, -1).mean(2)
    return torch.cat((x/math.sqrt(2*x.size(2)), a/math.sqrt(2*a.size(2))), -1)


def trace(q: torch.Tensor, mode: str = "ring") -> torch.Tensor:
    """Return prefix states [B,5,K] of unit norm. none gives the empty matrix."""
    if (q.ndim != 3 or not len(q) or q.size(1) != 5 or not q.size(2) or not q.is_floating_point()
            or mode not in MODES):
        raise ValueError("Expected five joint vector events")
    if mode == "none":
        return q[:, :, :0]
    if mode == "constant":
        return q.new_ones(len(q), 5, 1)
    if mode in ("instant", "sum", "full", "lag"):
        if mode == "sum":
            q = q.cumsum(1)
        if mode == "full":
            visible = torch.ones((5, 5), device=q.device, dtype=q.dtype).tril()
            q = (q[:, None]*visible[None, :, :, None]).flatten(2)
        if mode == "lag":
            # Align the newest event across rows, so Gram entries contain
            # cross-time content inner products, not just cumulative energy.
            t = torch.arange(5, device=q.device)
            index = t[:, None] - t[None]
            padded = torch.cat((q, torch.zeros_like(q[:, :1])), 1)
            q = padded[:, index.clamp_min(-1)].flatten(2)
        y = torch.cat((q, q.new_ones(len(q), 5, 1)), -1)
        return y / y.norm(dim=2, keepdim=True)
    h, s = torch.zeros_like(q[:, 0]), q.new_ones(len(q), 1)
    states = []
    for j, value in enumerate(q.unbind(1)):
        if mode == "swap" and j == 2:
            # Preserve the originally available prefix until both events exist.
            h, s = rotate(states[0][:, :-1], states[0][:, -1:], value)
            value = q[:, 1]
        h, s = rotate(h, s, value)
        states.append(torch.cat((h, s), 1))
    return torch.stack(states, 1)


@dataclass(frozen=True)
class Episode:
    """One stored nominal endpoint and the nonconstant part of the final memory key."""
    end: torch.Tensor
    key: torch.Tensor
    mode: str

    @classmethod
    @torch.no_grad()
    def store(cls, path: Path, mode: str = "ring") -> Episode:
        if mode not in MODES or mode in ("none", "constant"):
            raise ValueError("Need a nontrivial memory")
        h = trace(events(path), mode)
        return cls(path.prediction[:, -1].detach().clone(), h[:, -1, :-1].clone(), mode)

    @property
    def nbytes(self) -> int:
        return sum(x.numel()*x.element_size() for x in (self.end, self.key))

    @torch.no_grad()
    def read(self, path: Path, slots: list[int], error: torch.Tensor, feedback: str) -> tuple:
        """Fit one rank-one ridge map per live slot. Return the clipped value, beta and clip ratio."""
        if (feedback not in FEEDBACK or not slots or sorted(set(slots)) != slots
                or slots[0] < 0 or slots[-1] >= len(self.end) or len(slots) != len(path.start)
                or self.key.ndim != 2 or len(self.key) != len(self.end)
                or self.end.shape[1:] != path.start.shape[1:] or self.end.device != path.start.device
                or error.shape != path.start.shape or error.device != self.end.device):
            raise ValueError("Misaligned or duplicate readout")
        delta = path.start.double() - self.end[slots].double()
        key = self.key[slots]
        if feedback in ("learn", "negative"):
            query = trace(events(path), self.mode)[:, -1, :-1]
            if query.shape != key.shape:
                raise ValueError("Inconsistent event coordinates")
            beta = (key*query).sum(1)/(1.+key.square().sum(1))
            if feedback == "negative":
                beta = -beta
        else:
            beta = key.new_full((len(slots),), .25 if feedback == "fixed" else 0.)
        raw = beta[:, None]*delta
        radius = .5*error.double().norm(dim=1)
        size = raw.norm(dim=1)
        factor = torch.where(size > radius, radius / size.clamp_min(1.e-30), 1.)
        return (raw*factor[:, None]).to(error), beta, factor


class Update(NamedTuple):
    direction: torch.Tensor
    step: torch.Tensor
    work: torch.Tensor
    capped: torch.Tensor


@torch.no_grad()
def precondition(gradient: torch.Tensor, loss: torch.Tensor, states: torch.Tensor) -> Update:
    """Map [B,5,5*A] derivatives to descent directions under I + H Hᵀ.

    direction is the [B,5,A] block direction before applying the negative
    step size. step is the actual [B,5,5*A] increment in standardized units.
    """
    if (gradient.ndim != 3 or gradient.size(1) != 5 or not gradient.numel() or gradient.size(2) % 5
            or loss.shape != (len(gradient),) or states.ndim != 3 or states.shape[:2] != gradient.shape[:2]
            or not all(t.is_floating_point() and t.device == gradient.device for t in (gradient, loss, states))):
        raise ValueError("Unaligned loss, time features or gradient")
    g = gradient.double().reshape(len(gradient), 5, 5, -1)
    mean = g.mean(2)
    h = states.double()
    d = mean + (h @ h.transpose(1, 2)) @ mean if h.size(2) else mean
    spread = d[:, :, None].expand_as(g)
    raw = mean[:, :, None].expand_as(g)
    energy = raw.square().sum((1, 2, 3))
    work = (raw*spread).sum((1, 2, 3))
    peak = d.norm(dim=2).amax(1)
    target = .5*loss.double()/work.clamp_min(1.e-12)
    limit = .20/peak.clamp_min(1.e-12)
    active = (energy > 1.e-12) & (loss > 0)
    rate = torch.where(active, torch.minimum(target, limit), 0.)
    step = -rate[:, None, None]*spread.reshape_as(gradient)
    return Update(d, step.to(gradient), work, active & (target >= limit))


class Plan(NamedTuple):
    loss: torch.Tensor
    gradient: torch.Tensor
    step: torch.Tensor
    actions: torch.Tensor
    beta: torch.Tensor
    factor: torch.Tensor
    work: torch.Tensor
    capped: torch.Tensor


@torch.enable_grad()
def derivative(path: Path, goal: torch.Tensor, leaves: list[torch.Tensor],
               episode: Episode | None = None, slots: list[int] | None = None,
               feedback: str = "off", *, retain_graph: bool = False) -> tuple:
    """A single VJP, stopped at the proposals. The update uses no post-action outcomes."""
    if (len(leaves) != 5 or len({id(x) for x in leaves}) != 5 or torch.is_inference_mode_enabled()
            or not path.prediction.requires_grad or goal.shape != path.start.shape
            or goal.device != path.start.device or goal.dtype != path.start.dtype
            or any(not x.requires_grad or not x.is_leaf for x in leaves)
            or not torch.equal(torch.stack(leaves, 1), path.command)
            or (episode is None) != (slots is None) or feedback not in FEEDBACK):
        raise ValueError("Need a matching differentiable five-block forecast")
    e = path.prediction[:, -1]-goal.detach()
    if episode is None:
        if feedback != "off":
            raise ValueError("No observed transition for learning")
        beta = e.new_zeros(len(e), dtype=torch.double)
        factor = torch.ones_like(beta)
    else:
        result, beta, factor = episode.read(path, slots, e, feedback)
        e = e + result
    loss = .5*e.square().sum(1)
    grad = torch.stack(torch.autograd.grad(loss.sum(), leaves, retain_graph=retain_graph), 1)
    return loss.detach(), grad, beta, factor


@torch.no_grad()
def apply(path: Path, result: tuple, mode: str = "ring") -> Plan:
    """Apply one update from the matching derivative, with no optimizer or actor gradient."""
    loss, grad, beta, factor = result
    if grad.shape != path.command.shape:
        raise ValueError("Derivative has incorrect dimensions")
    update = precondition(grad, loss, trace(events(path), mode))
    actions = path.command.detach() + update.step
    if not (torch.isfinite(actions).all() and torch.isfinite(loss).all()
            and torch.isfinite(grad).all() and torch.isfinite(update.work).all()
            and (beta.abs() <= .5+1.e-12).all()):
        raise FloatingPointError("Invalid gradient, memory or step")
    return Plan(loss, grad, update.step, actions, beta, factor, update.work, update.capped)

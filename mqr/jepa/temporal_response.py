"""Two time-orthogonal action directions and a causal JEPA endpoint correction.

Five predicted visual increments and motor blocks form a trajectory. Retain
the time-varying part of its orthogonal prefix states separately from mean
motion. A pair of pullbacks through a single frozen proposal estimates the
two endpoint responses. No predictor is called on a revised action.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .temporal_trust import Path, events, trace

KEYS = ("instant", "sum", "lag", "swap", "ring")
METRICS = ("common", "plain", *KEYS)
FEEDBACK = ("off", "learn", "negative", "fixed", "nominal")


@dataclass(frozen=True)
class Variant:
    first: str
    second: str
    feedback: str = "off"
    read_key: str | None = None

    def __post_init__(self) -> None:
        allowed = ("direct", "drop", *METRICS)
        if (self.first not in allowed or self.second not in allowed or self.feedback not in FEEDBACK
                or self.feedback != "off" and (self.first not in (*KEYS, "drop") or self.second == "direct")
                or self.read_key is not None and (self.feedback == "off" or self.read_key not in KEYS)):
            raise ValueError("Incompatible response or feedback")

    @property
    def encoding(self) -> str:
        return self.read_key or ("ring" if self.first == "drop" else self.first)


VARIANTS = {
    "direct": Variant("direct", "direct"),
    "common": Variant("common", "common"),
    "plain": Variant("plain", "plain"),
    **{mode: Variant(mode, mode, "learn") for mode in KEYS},
    "first_ring": Variant("ring", "direct"),
    "ring_plain": Variant("ring", "plain"),
    "ring_feedback": Variant("ring", "plain", "learn"),
    "ring_off": Variant("ring", "ring"),
    "ring_nominal": Variant("ring", "ring", "nominal"),
    "ring_fixed": Variant("ring", "ring", "fixed"),
    "ring_negative": Variant("ring", "ring", "negative"),
    "drop": Variant("drop", "drop", "learn"),
    "ring_drop": Variant("ring", "drop", "learn"),
    **{f"ring_{key}key": Variant("ring", "ring", "learn", key) for key in ("sum", "lag", "swap")},
}


@torch.no_grad()
def centered(path: Path, mode: str) -> torch.Tensor:
    """Compute a frozen [B,5,K] trace with bounded Frobenius norm per slot."""
    if mode not in KEYS:
        raise ValueError("Expected an event representation")
    states = trace(events(path), mode)
    h = states - states.mean(1, keepdim=True)
    return h / h.norm(dim=(1, 2), keepdim=True).clamp_min(.25)


@torch.no_grad()
def directions(gradient: torch.Tensor, mode: str, key: torch.Tensor | None) -> torch.Tensor:
    """Return [B,5,5*A,2] unit or zero columns in standardized action space."""
    if (gradient.ndim != 3 or not gradient.numel() or gradient.size(1) != 5 or gradient.size(2) % 5
            or not gradient.is_floating_point() or mode not in METRICS or (mode in KEYS) != (key is not None)):
        raise ValueError("Expected a gradient and its matching time basis")
    g = gradient.double().reshape(len(gradient), 5, 5, -1)
    average = g.mean(2)
    common = average.mean(1, keepdim=True).expand_as(average)
    deviation = average - common
    if key is not None:
        if (key.ndim != 3 or key.shape[:2] != g.shape[:2] or not key.size(2)
                or key.dtype != torch.float64 or key.device != gradient.device):
            raise ValueError("Incompatible centered trace")
        deviation = (key @ key.transpose(1, 2)) @ deviation
    elif mode == "common":
        deviation = torch.zeros_like(common)
    basis = torch.stack((common, deviation), -1)[:, :, None].expand(*g.shape, 2)
    energy = basis.square().sum((1, 2, 3), keepdim=True)
    unit = torch.where(energy > 1.e-12, basis * energy.clamp_min(1.e-12).rsqrt(), 0.)
    return unit.reshape(*gradient.shape, 2).to(gradient)


class Solution(NamedTuple):
    step: torch.Tensor
    displacement: torch.Tensor
    weights: torch.Tensor
    shrink: torch.Tensor


@torch.no_grad()
def fit(error: torch.Tensor, basis: torch.Tensor, response: torch.Tensor, *,
        drop_temporal: bool = False) -> Solution:
    """Fit two ridge coefficients, uniformly scaling to a .2 per-command radius."""
    if (error.ndim != 2 or not error.numel() or basis.ndim != 4 or basis.shape[:2] != (len(error), 5)
            or basis.size(2) % 5 or not basis.size(2) or basis.size(3) != 2 or not error.is_floating_point()
            or response.shape != (*error.shape, 2)
            or any(t.device != error.device or t.dtype != error.dtype for t in (basis, response))):
        raise ValueError("Misaligned basis, endpoint error or directional derivative")
    y, e = response.double(), error.double()
    gram = y.transpose(1, 2) @ y
    ridge = (.5*y.square().sum((1, 2))).clamp_min(1.e-12)
    # Analytic SPD solve, even if one or both response columns vanish.
    a, b, c = gram[:, 0, 0]+ridge, gram[:, 0, 1], gram[:, 1, 1]+ridge
    u, v = -(e*y[:, :, 0]).sum(1), -(e*y[:, :, 1]).sum(1)
    w = torch.stack((c*u-b*v, a*v-b*u), 1)/(a*c-b.square())[:, None]
    direct = (basis.double()*w[:, None, None]).sum(-1)
    peak = direct.reshape(len(e), 25, -1).norm(dim=2).amax(1)
    shrink = .20/peak.clamp_min(.20)
    scaled = w*shrink[:, None]
    if drop_temporal:
        # Same estimated coefficients and same cap. Intervene only after the fit.
        scaled[:, 1] = 0.
    step = (basis.double()*scaled[:, None, None]).sum(-1).to(basis)
    displacement = (y*scaled[:, None]).sum(-1)
    return Solution(step, displacement, scaled, shrink)


class Plan(NamedTuple):
    actions: torch.Tensor
    gradient: torch.Tensor
    response: torch.Tensor
    step: torch.Tensor
    displacement: torch.Tensor
    weights: torch.Tensor
    shrink: torch.Tensor
    beta: torch.Tensor
    factor: torch.Tensor
    error: torch.Tensor


@dataclass(frozen=True)
class Episode:
    """One causally committed endpoint and [B,5,K] key for the next solve."""
    endpoint: torch.Tensor
    key: torch.Tensor
    mode: str
    nominal: bool

    @property
    def nbytes(self) -> int:
        return sum(x.element_size()*x.numel() for x in (self.key, self.endpoint))

    @classmethod
    @torch.no_grad()
    def store(cls, path: Path, plan: Plan, variant: Variant) -> Episode:
        if (variant.feedback == "off" or plan.displacement.shape != path.start.shape
                or not torch.equal(path.command+plan.step, plan.actions)):
            raise ValueError("Need a committed response plan with feedback")
        endpoint = path.prediction[:, -1].double().clone()
        nominal = variant.feedback == "nominal"
        if not nominal:
            endpoint += plan.displacement
        return cls(endpoint, centered(path, variant.encoding), variant.encoding, nominal)

    @torch.no_grad()
    def update(self, path: Path, slots: list[int], error: torch.Tensor, variant: Variant) -> tuple:
        """Apply one scalar ridge coefficient to this slot's own observed innovation."""
        if (self.mode != variant.encoding or variant.feedback == "off" or self.nominal != (variant.feedback == "nominal")
                or error.shape != path.start.shape or self.endpoint.device != error.device
                or self.endpoint.shape[1:] != error.shape[1:] or len(self.endpoint) != len(self.key)
                or sorted(set(slots)) != slots or len(slots) != len(error)
                or slots[0] < 0 or slots[-1] >= len(self.key)):
            raise ValueError("Missing, repeated or foreign observation")
        query = centered(path, self.mode)
        support = self.key[slots]
        if support.shape != query.shape:
            raise ValueError("Inconsistent time coordinates")
        beta = (support*query).sum((1, 2)) / (1. + support.square().sum((1, 2)))
        if variant.feedback == "fixed":
            beta = torch.full_like(beta, .25)
        elif variant.feedback == "negative":
            beta = -beta
        adjustment = (path.start.double()-self.endpoint[slots])*beta[:, None]
        limit = .5*error.double().norm(dim=1)
        size = adjustment.norm(dim=1)
        factor = torch.where(size > limit, limit/size.clamp_min(1.e-30), 1.)
        return error+(adjustment*factor[:, None]).to(error), beta, factor


@torch.enable_grad()
def decide(path: Path, goal: torch.Tensor, leaves: list[torch.Tensor], variant: Variant, *,
           previous: Episode | None = None, slots: list[int] | None = None,
           retain_graph: bool = False) -> Plan | None:
    """Use a VJP and two JVPs of its original graph. Actor proposals are leaves."""
    second = slots is not None
    mode = variant.second if second else variant.first
    if (second and (not slots or len(slots) != len(path.start)
                    or sorted(set(slots)) != slots or slots[0] < 0)
            or (previous is not None) != (second and variant.feedback != "off")):
        raise ValueError("Incorrect feedback or live slots")
    if mode == "direct":
        return None
    if (torch.is_inference_mode_enabled() or not path.prediction.requires_grad
            or len(leaves) != 5 or len({id(x) for x in leaves}) != 5
            or any(not x.requires_grad or not x.is_leaf for x in leaves)
            or goal.shape != path.start.shape or goal.dtype != path.start.dtype
            or goal.device != path.start.device or not torch.equal(torch.stack(leaves, 1), path.command)):
        raise ValueError("Need a differentiable proposal with five matching leaves")
    error = path.prediction[:, -1].detach()-goal.detach()
    if previous is not None:
        error, beta, factor = previous.update(path, slots, error, variant)
    else:
        beta = error.new_zeros(len(error), dtype=torch.double)
        factor = torch.ones_like(beta)
    # Independent cotangent. Differentiating J^T r w.r.t. r yields the
    # directional response J d without differentiating the chosen direction.
    r = error.detach().requires_grad_()
    backward = torch.autograd.grad(path.prediction[:, -1], leaves, r, create_graph=True)
    gradient = torch.stack([x.detach() for x in backward], 1)
    metric = "ring" if mode == "drop" else mode
    key = centered(path, metric) if metric in KEYS else None
    basis = directions(gradient, metric, key)
    columns = []
    for j, axis in enumerate(basis.unbind(-1)):
        effect, = torch.autograd.grad(backward, r, grad_outputs=axis.unbind(1),
                                      retain_graph=(j == 0 or retain_graph))
        columns.append(effect)
    response = torch.stack(columns, -1)
    result = fit(error, basis, response, drop_temporal=mode == "drop")
    actions = path.command.detach() + result.step
    plan = Plan(actions, gradient, response, *result, beta, factor, error)
    if not (torch.stack([x.isfinite().all() for x in plan]).all()
            and (beta.abs() <= .5 + 1.e-12).all()):
        raise FloatingPointError("Invalid response or causal readout")
    return plan

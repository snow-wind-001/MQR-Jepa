"""Causal, learned calibration of frozen PushT forecasts.

A controller may retain the preceding plan's summary and predicted endpoint.
No future observation, simulator state or stopping indicator enters this API.
The predictor sees the commands actually chosen by this branch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .trajectory_guard import TrajectoryGuard
from .zero_fusion import apply_cyclic_givens

MEMORIES = ("ring", "swap", "commuting", "sum", "last", "cache", "query_cache", "gru")
TRAINED = (*MEMORIES, "no_prior", "no_error", "error_only", "visual", "action", "commands")
ACTION_HEADS = ("action", "commands")


def rms(x: torch.Tensor) -> torch.Tensor:
    """Root mean square along the final coordinate, keeping that axis."""
    return x.norm(dim=-1, keepdim=True) / x.shape[-1]**.5


def cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(x, y, dim=-1, eps=1.e-7).unsqueeze(-1)


@dataclass(frozen=True)
class Plan:
    """A prefix, with [B,D] images, [B,T,D] forecasts and [B,T,10] commands."""

    start: torch.Tensor
    goal: torch.Tensor
    path: torch.Tensor
    commands: torch.Tensor

    def __post_init__(self) -> None:
        if (self.start.ndim != 2 or not self.start.numel() or self.start.shape != self.goal.shape
                or self.path.ndim != 3 or not 1 <= self.path.shape[1] <= 5
                or self.path[:, 0].shape != self.start.shape or self.commands.shape != (*self.path.shape[:2], 10)
                or not self.start.is_floating_point()
                or any(x.device != self.start.device or x.dtype != self.start.dtype
                       for x in (self.goal, self.path, self.commands))):
            raise ValueError("Expected aligned PushT plan tensors")

    def inputs(self, commands_only: bool = False) -> tuple[torch.Tensor, ...]:
        """No position code. Increment tokens all refer to the same fixed initial image."""
        z = self.start[:, None]
        target = self.goal[:, None] - z
        x = self.path - z if not commands_only else torch.zeros_like(self.path)
        change = torch.diff(x, dim=1, prepend=torch.zeros_like(z))
        u = self.commands
        speed = u.reshape(*u.shape[:2], 5, 2).norm(dim=-1)
        token = torch.cat((u, rms(change), cosine(change, z), cosine(change, target),
                           rms(target).expand_as(speed[:, :, :1]), rms(u),
                           speed.amax(dim=-1, keepdim=True)), dim=2)
        return token, x, change


class Prior(NamedTuple):
    """Actual tensors retained across the first physical segment."""

    state: torch.Tensor
    endpoint: torch.Tensor | None

    def select(self, slots: torch.Tensor) -> Prior:
        if slots.ndim != 1 or slots.dtype != torch.long:
            raise ValueError("Expected a vector of integer slot indices")
        return Prior(self.state.index_select(0, slots),
                     None if self.endpoint is None else self.endpoint.index_select(0, slots))

    @property
    def nbytes(self) -> int:
        return sum(t.numel()*t.element_size() for t in self if t is not None)


class Proposal(NamedTuple):
    forecast: torch.Tensor
    action_delta: torch.Tensor
    state: torch.Tensor


def protected(plan: Plan, proposal: torch.Tensor) -> torch.Tensor:
    """Apply the same sequential distance limit as at deployment."""
    if proposal.shape != plan.path.shape:
        raise ValueError("Wrong number of proposed endpoints")
    guard = TrajectoryGuard(.5)
    z = plan.start.double()
    out = []
    for raw, goal in zip(plan.path.unbind(1), proposal.unbind(1), strict=True):
        displacement = raw.double()-z
        x, _ = guard.step(displacement, goal.double()-z)
        # On a neutral proposal the extra subtraction and addition around z
        # need not round-trip in float64. Apply only the actual correction.
        out.append((raw.double()+(x-displacement)).to(raw))
    return torch.stack(out, dim=1)


class HistoryNetwork(nn.Module):
    """A 16-dimensional ring and an observation-conditioned ten-coefficient readout."""

    def __init__(self, method: str = "ring"):
        super().__init__()
        if method not in TRAINED:
            raise ValueError(f"Unknown history mechanism {method}")
        self.method = method
        if method == "gru":
            self.cell = nn.GRUCell(16, 8)
            self.expand = nn.Linear(8, 16)
            hidden = 17
        else:
            self.angles = nn.Linear(16, 16)
            hidden = 24
        self.readout = nn.Sequential(nn.Linear(56, hidden), nn.SiLU(), nn.Linear(hidden, 10))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer("initial", torch.tensor([1., 0., -1., 0.]*4))

    def states(self, tokens: torch.Tensor, swap: bool = False) -> torch.Tensor:
        """Each output [B,t,16] depends only on tokens up to t, including for exchange."""
        if tokens.ndim != 3 or not 1 <= tokens.shape[1] <= 5 or tokens.shape[2] != 16:
            raise ValueError("Provide one to five motion tokens")
        if swap and self.method != "ring":
            raise ValueError("Frozen weight exchange is defined only for the ring")
        if self.method == "gru":
            h = tokens.new_zeros((len(tokens), 8))
            states = []
            for x in tokens.unbind(1):
                h = self.cell(x, h)
                states.append(h)
            return self.expand(torch.stack(states, dim=1))
        values = torch.tanh(self.angles(tokens))
        if self.method == "last":
            return values
        if self.method == "sum":
            # CUDA's floating-point cumsum may be nondeterministic. Unroll
            # the five additions in the same order at training and test time.
            result = []
            acc = torch.zeros_like(values[:, 0])
            for i, value in enumerate(values.unbind(1), 1):
                acc = acc+value
                result.append(acc/i)
            return torch.stack(result, dim=1)
        if self.method in ("cache", "query_cache"):
            commands = F.normalize(tokens[:, :, :10], dim=-1)
            weights = commands @ commands.transpose(1, 2)
            masked = torch.ones_like(weights, dtype=torch.bool).triu(1)
            return (weights*2.).masked_fill(masked, -torch.inf).softmax(2) @ values

        def rotate(h: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
            even, odd = (.5*item).chunk(2, dim=1)
            if self.method == "commuting":
                # Both writes occur in the same disjoint coordinate planes.
                return apply_cyclic_givens(h, even+odd, torch.zeros_like(odd))
            return apply_cyclic_givens(h, even, odd)

        state = self.initial.expand(len(tokens), -1)
        states = []
        for i, item in enumerate(values.unbind(1)):
            if i == 2 and (self.method == "swap" or swap):
                # Recompute the third summary without retroactively editing the second one.
                state = rotate(rotate(states[0], item), values[:, 1])
            else:
                state = rotate(state, item)
            states.append(state)
        return torch.stack(states, dim=1)

    def retain(self, first: Plan, swap: bool = False) -> Prior | None:
        """At the first solve retain no measurements from the future."""
        if first.path.shape[1] != 5:
            raise ValueError("Incomplete initial plan")
        if self.method == "no_prior":
            return None
        tokens = first.inputs(self.method == "commands")[0]
        if self.method == "query_cache":
            key = tokens
        elif self.method == "error_only":
            key = first.start.new_empty((len(first.start), 0))
        else:
            key = self.states(tokens, swap)[:, -1].clone()
        endpoint = None if self.method in ("no_error", "commands") else first.path[:, -1].clone()
        return Prior(key, endpoint)

    def forward(self, plan: Plan, previous: Prior | None = None, *, swap: bool = False,
                guard: bool = False) -> Proposal:
        token, x, change = plan.inputs(self.method == "commands")
        h = self.states(token, swap)
        if previous is None:
            memory = torch.zeros_like(h)
            error = torch.zeros_like(plan.start)
        else:
            expected = {"query_cache": (5, 16), "error_only": (0,)}.get(self.method, (16,))
            if (self.method == "no_prior" or previous.state.shape != (len(h), *expected)
                    or (previous.endpoint is None) != (self.method in ("no_error", "commands"))
                    or (previous.endpoint is not None and previous.endpoint.shape != plan.start.shape)):
                raise ValueError("Unexpected preceding plan")
            if self.method == "query_cache":
                q = F.normalize(token[:, :, :10], dim=2)
                k = F.normalize(previous.state[:, :, :10], dim=2)
                weights = (2.*(q@k.transpose(1, 2))).softmax(2)
                memory = weights @ torch.tanh(self.angles(previous.state))
            elif self.method == "error_only":
                memory = torch.zeros_like(h)
            else:
                memory = previous.state[:, None].expand_as(h)
            error = (torch.zeros_like(plan.start) if previous.endpoint is None else
                     plan.start-previous.endpoint)
        z = plan.start[:, None]
        target = plan.goal[:, None] - z
        remain = target-x
        e = error[:, None].expand_as(x)
        ctx = torch.cat((h, memory, token, rms(x), rms(remain), cosine(x, target), rms(e),
                         cosine(x, e), cosine(change, e), cosine(change, x), cosine(change, remain)), dim=-1)
        coef = torch.tanh(self.readout(ctx))
        if self.method in ACTION_HEADS:
            return Proposal(plan.path, .2*coef, h)
        axes = torch.stack((x, change, z.expand_as(x), remain, e, z*x, z*change, z*remain,
                            x*remain, (x-change)*change), dim=2)
        axes = axes / rms(axes).clamp_min(.1)
        correction = .08*rms(x).clamp_max(1.)*(coef.unsqueeze(-1)*axes).sum(2)
        raw = plan.path + correction
        return Proposal(protected(plan, raw) if guard else raw, torch.zeros_like(plan.commands), h)


def loss_terms(plan: Plan, forecast: torch.Tensor, action: torch.Tensor, observed: torch.Tensor,
               reference: torch.Tensor, reached: torch.Tensor, live: torch.Tensor,
               first_size: int) -> dict[str, torch.Tensor]:
    """Compute self-supervision after the batch. Actions [B,4,10] exist only for live prefixes.

    The first and replanned sample sets each receive equal weight when both
    have observations. Mask before arithmetic, including unseen frame pairs.
    """
    batch = len(plan.start)
    if (observed.shape != plan.path.shape or forecast.shape != observed.shape
            or observed.shape[1] != 5 or action.shape != (batch, 4, 10) or reference.shape != action.shape
            or reached.shape != (batch, 5) or live.shape != (batch, 4)
            or reached.dtype != torch.bool or live.dtype != torch.bool or not 0 < first_size <= batch):
        raise ValueError("Invalid measurement or actor dimensions")

    def average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = torch.where(mask, values, 0.)
        counts = torch.stack((mask[:first_size].sum(), mask[first_size:].sum()))
        total = torch.stack((masked[:first_size].sum(), masked[first_size:].sum()))
        return (total / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)

    clean = torch.where(reached[:, :, None], observed, 0.)
    pred = torch.where(reached[:, :, None], forecast, 0.)
    visual = (pred-clean).square().mean(dim=2)
    live = live & reached[:, :4]
    motor = torch.where(live[:, :, None], action-reference, 0.).square().mean(dim=2)
    gt = torch.cat((plan.start[:, None], clean), dim=1)
    logits = -(pred[:, :, None]-gt[:, None]).square().mean(dim=3)/.04
    allowed = torch.cat((torch.ones_like(reached[:, :1]), reached), dim=1)
    logits = logits.masked_fill(~allowed[:, None], -torch.inf)
    target = logits[:, :, 1:].diagonal(dim1=1, dim2=2)
    temporal = logits.logsumexp(dim=2) - torch.where(reached, target, 0.)
    delta, actual = (v[:, 1:4]-v[:, :3] for v in (pred, clean))
    motion = 1.-F.cosine_similarity(delta, actual, dim=2, eps=1.e-7)
    reliable = live[:, 1:] & live[:, :-1] & (actual.norm(dim=2) > 1.e-7)
    return dict(visual=average(visual, reached)/.04, action=average(motor, live)/.02,
                temporal=average(temporal, reached), motion=average(motion, reliable))


def objective(method: str, terms: dict[str, torch.Tensor]) -> torch.Tensor:
    """Use one preregistered training objective per architecture."""
    if method not in TRAINED or set(terms) != {"visual", "action", "temporal", "motion"}:
        raise ValueError("Invalid self-supervised objective")
    if method in ACTION_HEADS:
        return terms["action"]
    if method == "visual":
        return terms["visual"]
    return sum(terms.values())

"""Map a calibrated forward JEPA error to a causal goal-conditioned action correction.

All readouts are estimated from completed batches. The current command is
a proposal produced by the inverse head. It is never the label of that row.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from . import compact_recording as compact
from .recording_memory import Prefix, _finite

MODES = ("ring", "none", "sum", "ema", "fifo", "no_error", "no_jepa", "plane", "flat")
INTERVENTIONS = ("swap", "reset", "fixed")
SPLIT = ("predictor_only", "commands_only")
DIRECTIONS = (*MODES, *INTERVENTIONS, "uncalibrated", *SPLIT)
MAX_SCALE = .5


def block_descent(gradient: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Steepest descent in the five-block subspace, with bounded two-axis step norms."""
    if (gradient.ndim != 3 or gradient.shape[1:] != (25, 2) or not len(gradient)
            or radius.ndim or radius <= 0 or gradient.device != radius.device):
        raise ValueError("Expected [B,25,2] gradients and a positive scalar radius")
    _finite(gradient, radius)
    block = gradient.reshape(-1, 5, 5, 2).mean(2)
    scale = block.norm(dim=2).amax(1).clamp_min(1.e-12)
    return (-block * (radius/scale)[:, None, None]).repeat_interleave(5, dim=1)


class Trust:
    """One nonnegative gain per direction, with a one-window ridge and a one-batch delay."""

    def __init__(self, radius: torch.Tensor) -> None:
        _finite(radius)
        if radius.ndim or radius <= 0:
            raise ValueError("Positive scalar command scale required")
        self.radius = radius.detach().clone()
        self.mass = (25*self.radius.square()).expand(len(DIRECTIONS)).clone()
        self.alignment = torch.zeros_like(self.mass)
        self.round = 0
        self.pending = None

    @torch.no_grad()
    def issue(self, step: int, proposal: torch.Tensor, directions: dict) -> tuple[dict, torch.Tensor]:
        if step != self.round or self.pending is not None:
            raise RuntimeError("Pending or stale proposal")
        if (proposal.ndim != 3 or proposal.shape[1:] != (25, 2) or not 0 < len(proposal) <= compact.MAX_PENDING
                or set(directions) != set(DIRECTIONS) or any(
                    v.shape != proposal.shape or v.dtype != proposal.dtype or v.device != proposal.device
                    for v in directions.values())):
            raise ValueError("Inconsistent goal suggestions")
        d = torch.stack([directions[k] for k in DIRECTIONS])
        _finite(proposal, d)
        if d.norm(dim=-1).amax() > self.radius * (1.+1.e-10):
            raise ValueError("Unbounded command update")
        a = (self.alignment/self.mass).clamp(0., MAX_SCALE)
        results = {"base": proposal.clone()}
        for i, key in enumerate(DIRECTIONS):
            results[key] = proposal + a[i]*d[i]
            results["same_"+key] = proposal + a[0]*d[i]
            results["quarter_"+key] = proposal + .25*d[i]
        results["reversed"] = proposal-a[0]*d[0]
        self.pending = (proposal.clone(), d)
        return results, a.clone()

    @torch.no_grad()
    def reveal(self, step: int, commands: torch.Tensor) -> None:
        if self.pending is None or self.round != step:
            raise RuntimeError("Action feedback without a matched decision")
        proposal, d = self.pending
        if commands.shape != proposal.shape or commands.device != d.device or commands.dtype != d.dtype:
            raise ValueError("Wrong action feedback")
        _finite(commands)
        self.alignment += (d * (commands-proposal)).sum((1, 2, 3))
        self.mass += d.square().sum((1, 2, 3))
        self.round += 1
        self.pending = None


@dataclass(frozen=True)
class Readout:
    """A support-defined map with a bounded online ridge readout and its initial coefficients."""

    chart: compact.Chart
    basis: compact.Dictionary
    learner: compact.BoundedRidge
    frozen: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, prefix: Prefix, terms: tuple, target: torch.Tensor, mode: str, anchors: torch.Tensor) -> Readout:
        chart = compact.Chart.fit(prefix, terms, mode)
        support = chart.inputs(prefix, terms)
        basis = compact.Dictionary.fit(support, anchors)
        stream = compact.BoundedRidge(basis.features(support), target)
        return cls(chart, basis, stream, stream.coefficients())

    def features(self, prefix: Prefix, terms: tuple, intervention: str = "none") -> torch.Tensor:
        return self.basis.features(self.chart.inputs(prefix, terms, intervention))

    def forecast(self, prefix: Prefix, u: torch.Tensor, nominal: torch.Tensor,
                 intervention: str = "none") -> torch.Tensor:
        features = self.features(prefix, prefix.prediction(u, nominal),
                                 "none" if intervention == "fixed" else intervention)
        coef = self.frozen if intervention == "fixed" else self.learner.coefficients()
        return prefix.frames[:, 5]+(self.learner.center+features@coef)

    @property
    def nbytes(self) -> int:
        """Resident tensors excluding separate frozen-control coefficients and pending batches."""
        return self.chart.nbytes+self.basis.nbytes+self.learner.nbytes


def rollout(model: nn.Module, prefix: Prefix, u: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    """Differentiate the original three-frame predictor for candidate physical commands [B,25,2]."""
    if (stats.shape != (2, 2) or (stats[1] <= 0).any() or u.shape != prefix.past.shape
            or model.training or any(p.requires_grad for p in model.parameters())):
        raise ValueError("Expected a frozen model, valid action units and paired proposals")
    _finite(stats, u)
    z = prefix.frames[:, -3:].float()
    actions = ((torch.cat((prefix.past[:, -10:], u), 1)-stats[0])/stats[1]).float().reshape(len(u), 7, 10)
    past = torch.cat((actions[:, :2], torch.zeros_like(actions[:, :1])), dim=1)
    for block in actions[:, 2:].unbind(1):
        z, past = model.rollout_one_step(z, block, past, 3)
    return z[:, -1].to(u.dtype)


def gradients(model: nn.Module, prefix: Prefix, goal: torch.Tensor, proposal: torch.Tensor,
              stats: torch.Tensor, heads: dict) -> tuple[dict, dict]:
    """Compute all interventions on the same base plan. The goal is used only in the final loss."""
    if set(heads) != set(MODES) or goal.shape != prefix.frames[:, -1].shape:
        raise ValueError("Missing calibrated readout or target")
    _finite(goal)
    with torch.enable_grad():
        u = proposal.detach().clone().requires_grad_(True)
        world = rollout(model, prefix, u, stats)
        # Separate leaves keep the command and model derivatives identifiable.
        proxy = world.detach().requires_grad_(True)
        directions, terminal = {}, {}
        for name in (*MODES, *INTERVENTIONS, "uncalibrated"):
            if name == "uncalibrated":
                result = proxy
            elif name in INTERVENTIONS:
                result = heads["ring"].forecast(prefix, u, proxy, name)
            else:
                result = heads[name].forecast(prefix, u, proxy)
            terminal[name] = result.detach()
            loss = .5*(result-goal).square().sum()
            direct, sensitivity = torch.autograd.grad(loss, (u, proxy), allow_unused=True)
            direct = torch.zeros_like(u) if direct is None else direct
            if (sensitivity is None) != (name == "no_jepa"):
                raise RuntimeError("Unexpected route from the world model")
            response = (torch.zeros_like(u) if sensitivity is None else
                        torch.autograd.grad(world, u, grad_outputs=sensitivity, retain_graph=True)[0])
            directions[name] = direct + response
            if name == "ring":
                directions["predictor_only"] = response
                directions["commands_only"] = direct
    return directions, terminal


class Inverse:
    """One isolated camera and weight. No current observed continuation reaches issue()."""

    def __init__(self, model: nn.Module, scale: torch.Tensor, anchors: torch.Tensor, prefix: Prefix,
                 goals: torch.Tensor, commands: torch.Tensor, forecasts: torch.Tensor, labels: torch.Tensor):
        if goals.shape != forecasts.shape or commands.shape != prefix.past.shape or labels.shape != (len(goals), 50):
            raise ValueError("Misaligned support")
        self.model = model
        self.stats = scale.detach().clone()
        self.proposal = Readout.fit(prefix, prefix.policy(goals), labels, "none", anchors)
        self.heads = {k: Readout.fit(prefix, prefix.prediction(commands, forecasts), goals-prefix.frames[:, 5],
                                     k, anchors) for k in MODES}
        self.trust = Trust(commands.norm(dim=2).quantile(.5))
        self.pending = None

    def issue(self, step: int, prefix: Prefix, goal: torch.Tensor) -> tuple:
        if self.pending is not None or self.trust.round != step:
            raise RuntimeError("A whole previous batch must be closed before predicting again")
        old = self.proposal
        phi = old.features(prefix, prefix.policy(goal))
        proposed = old.learner.submit(step, phi)["online"].reshape(-1, 25, 2)
        derivatives, terminal = gradients(self.model, prefix, goal, proposed, self.stats, self.heads)
        directions = {k: block_descent(g, self.trust.radius) for k, g in derivatives.items()}
        issued, scales = self.trust.issue(step, proposed, directions)
        self.pending = (Prefix(*(x.detach().clone() for x in (prefix.frames, prefix.past, prefix.forecasts))),
                        goal.detach().clone())
        return issued, scales, derivatives, terminal

    @torch.no_grad()
    def learn(self, step: int, commands: torch.Tensor, context: torch.Tensor, labels: torch.Tensor) -> dict:
        """Accept historical trajectories only after all inverse outputs have been delivered."""
        if self.pending is None or step != self.trust.round:
            raise RuntimeError("Missing decision")
        prefix, goal = self.pending
        parts = prefix.prediction(commands, context)
        truth = goal-prefix.frames[:, 5]
        if labels.shape != (len(truth), 50):
            raise ValueError("Invalid clipped label")
        _finite(labels)
        forecast = {}
        for k, h in self.heads.items():
            v = h.learner.submit(step, h.features(prefix, parts))
            forecast[k] = v["online"]+prefix.frames[:, 5]
        self.proposal.learner.reveal(step, labels)
        self.trust.reveal(step, labels.reshape_as(commands))
        for h in self.heads.values():
            h.learner.reveal(step, truth)
        self.pending = None
        return forecast

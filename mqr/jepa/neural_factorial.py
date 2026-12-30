"""Controlled interventions on the source-trained P0 neural action head."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .neural_push import NeuralPush, Output, limit, mirror, motor

DEPLOY = ("both", "current", "history", "masked")


@dataclass(frozen=True)
class Treatment:
    """Separate the dynamics objective, gradient path, and body reconstruction."""
    predictive: bool
    detach: bool
    content: bool
    inputs: str = "both"

    def __post_init__(self) -> None:
        if self.inputs not in (*DEPLOY, "difference"):
            raise ValueError("Unsupported training input")
        if self.inputs == "masked" and self.detach:
            raise ValueError("No feedback gradient exists on a state-only control")
        if self.inputs in ("difference", "current", "history") and not (self.predictive and self.detach):
            raise ValueError("Keep the auxiliary objective and stop gradient in one-input controls")

    @property
    def deployments(self) -> tuple[str, ...]:
        return DEPLOY if self.inputs == "both" else (self.inputs,)

    @property
    def key(self) -> str:
        if self.inputs == "masked":
            return f"state_p{int(self.predictive)}_c{int(self.content)}"
        if self.inputs != "both":
            return f"{self.inputs}_c{int(self.content)}"
        return f"p{int(self.predictive)}_d{int(self.detach)}_c{int(self.content)}"


TREATMENTS = (tuple(Treatment(*x) for x in product((True, False), repeat=3))
              + tuple(Treatment(p, False, c, "masked") for p, c in product((True, False), repeat=2))
              + tuple(Treatment(True, True, c, mode)
                      for mode in ("current", "history", "difference") for c in (True, False)))


class ControlledPush(NeuralPush):
    """Match NeuralPush weights. Suppress one input without changing the other."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor, cell: Treatment):
        super().__init__(mean, scale)
        self.cell = cell

    def control(self, z: torch.Tensor, previous: torch.Tensor | None, mode: str) -> Output:
        """Ablate prediction features for [B,32] states, preserving the executed-action forecast."""
        if mode not in self.cell.deployments:
            raise ValueError("Invalid deployment arm")
        a = limit(self.propose(z))
        zero = torch.zeros_like(z)
        d = self.increment(z, a) if self.cell.inputs in ("both", "current") else zero
        e = zero if previous is None else z - previous
        if self.cell.detach:
            d, e = d.detach(), e.detach()
        if mode in ("masked", "history"):
            d = zero
        if mode in ("masked", "current"):
            e = zero
        correction = self.correct(torch.cat([z, d, e], 1))
        u = limit(a + correction)
        if self.cell.inputs == "difference":
            forecast = z
        elif self.cell.inputs in ("masked", "current"):
            forecast = zero
        else:
            forecast = z + self.increment(z, u)
        return Output(u, a, forecast, e)

    def step(self, body: torch.Tensor, side: torch.Tensor, previous: torch.Tensor | None,
             mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.all((side == 1.) | (side == -1.)):
            raise ValueError("Choose an option first")
        z = self.encode(mirror(body, side))
        out = self.control(z, previous, mode)
        return motor(out.action, side), out.forecast


def objective(net: ControlledPush, data: dict, ids: torch.Tensor) -> torch.Tensor:
    """Teacher forcing with the same rectangular [B] row indices for all arms."""
    cell = net.cell
    obs, act = data["current"][ids], data["actions"][ids]
    z = net.encode(obs)
    if cell.inputs in ("masked", "current"):
        out = net.control(z, None, cell.inputs)
    else:
        prev = (ids-1).clamp_min(0)
        last = net.encode(data["current"][prev])
        forecast = last if cell.inputs == "difference" else last + net.increment(last, data["actions"][prev])
        history = torch.where(data["history"][ids, None], forecast, z)
        out = net.control(z, history, cell.inputs)
    # Keep the original autograd construction order. The sum of gradients
    # at the shared encoder is sensitive to floating-point addition order.
    loss = F.mse_loss(out.action, act) + .5*F.mse_loss(out.proposal, act)
    if cell.predictive:
        nxt = net.encode(data["future"][ids]).detach()
        prediction = F.mse_loss(z+net.increment(z, act), nxt)
    if cell.content:
        loss = loss + .1*F.mse_loss(net.recover(z), ((obs-net.mean)/net.scale).clamp(-6., 6.))
    if cell.predictive:
        loss = loss + .25*prediction
    return loss


def fit(data: dict, seed: int, cell: Treatment, *, device: str, steps: int = 600) -> tuple[ControlledPush, dict]:
    """Use the same initialization, index stream and AdamW recipe as the published local probe."""
    if steps < 1:
        raise ValueError("Missing optimization steps")
    train = {k: v.to(device) for k, v in data.items()}
    x = train["current"]
    torch.manual_seed(seed)
    net = ControlledPush(x.mean(0), x.std(0, unbiased=False).clamp_min(.05), cell).to(device)
    rng = torch.Generator(device=device).manual_seed(seed+631)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    initial = net.fingerprint()
    schedule = []
    for _ in range(steps):
        ids = torch.randint(len(x), (128,), device=device, generator=rng)
        schedule.append(ids)
        loss = objective(net, train, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
    info = dict(steps=steps, initial=initial, trained=net.fingerprint(), transitions=len(x),
                parameters=sum(p.numel() for p in net.parameters()),
                receives_gradient=sum(p.numel() for p in net.parameters() if p.grad is not None),
                schedule=sha256(torch.stack(schedule).cpu().numpy().tobytes()).hexdigest())
    net.requires_grad_(False).eval()
    return net.cpu(), info

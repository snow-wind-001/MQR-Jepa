"""Calibrate visual forecasts in the metric of a frozen differentiable actor.

No change is made to the actor, predictor or encoder. The actor Jacobian is
only required after a measurement arrives, when fitting the small readout.
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from .arrival_memory import OnlineFit, aligned


@torch.enable_grad()
def sensitivity(actor: Callable[[torch.Tensor], torch.Tensor],
                imagined: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a(p) [B,A] and J [B,A,D] for a pointwise policy with fixed goals and histories."""
    if imagined.ndim != 2:
        raise ValueError("Expected [batch, embedding] forecasts")
    aligned(imagined)
    z = imagined.detach().requires_grad_(True)
    action = actor(z)
    if action.ndim != 2 or len(action) != len(z) or not action.shape[1]:
        raise ValueError("Expected [batch, action] actor result")
    rows = [torch.autograd.grad(action[:, i].sum(), z, retain_graph=i+1 < action.shape[1])[0]
            for i in range(action.shape[1])]
    jac = torch.stack(rows, dim=1).detach()
    aligned(z, action, jac)
    return action.detach(), jac


class ActorMetric:
    """One streaming normal equation per objective for a fixed method and horizon.

    The mixed readout uses the relative reduction of each residual's squared
    error, so that changing units in one output space does not change the fit.
    """

    def __init__(self, ridge: float = .05):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Require a finite positive ridge coefficient")
        self.visual, self.motor = OnlineFit(ridge), OnlineFit(ridge)
        self.visual_energy: torch.Tensor | None = None
        self.motor_energy: torch.Tensor | None = None

    @torch.no_grad()
    def observe(self, x: torch.Tensor, residual: torch.Tensor, live: torch.Tensor,
                jacobian: torch.Tensor | None = None, action_error: torch.Tensor | None = None) -> None:
        """Update on reached rows [B,P,D], with actor supervision only for live [L,A] rows."""
        if (x.ndim != 3 or x.shape[1] < 1 or residual.shape != x[:, 0].shape or
                live.dtype != torch.bool or live.shape != (len(x),) or live.device != x.device):
            raise ValueError("Expected aligned reached rows and an eligibility mask")
        aligned(x, residual)
        n = int(live.sum())
        if n:
            if (action_error is None or jacobian is None or action_error.ndim != 2 or
                    len(action_error) != n or jacobian.shape != (*action_error.shape, x.shape[2])):
                raise ValueError("Missing action evidence or incompatible Jacobian")
            aligned(x, jacobian, action_error)
            projected = torch.bmm(x[live].double(), jacobian.transpose(1, 2).double())
        elif jacobian is not None or action_error is not None:
            raise ValueError("Terminal observations cannot supply an actuator target")
        self.visual.observe(x, residual)
        energy = residual.double().square().sum()
        self.visual_energy = energy if self.visual_energy is None else self.visual_energy+energy
        if n:
            self.motor.observe(projected, action_error.double())
            energy = action_error.double().square().sum()
            self.motor_energy = energy if self.motor_energy is None else self.motor_energy+energy

    def coefficients(self, metric: str = "joint") -> torch.Tensor | None:
        """Solve the diagonally regularized system. None denotes the frozen forecast."""
        if metric not in ("joint", "visual", "motor"):
            raise ValueError("Unknown actor metric")
        combined = OnlineFit(self.visual.ridge)
        for name, obj, energy in (("visual", self.visual, self.visual_energy),
                                  ("motor", self.motor, self.motor_energy)):
            if metric not in ("joint", name) or not obj.count or energy is None or not energy.item():
                continue
            g, v = obj.gram/energy, obj.rhs/energy
            combined.gram = g if combined.gram is None else combined.gram+g
            combined.rhs = v if combined.rhs is None else combined.rhs+v
        return None if combined.gram is None else combined.coefficients()

    @property
    def nbytes(self) -> int:
        return self.visual.nbytes+self.motor.nbytes+8*sum(
            x is not None for x in (self.visual_energy, self.motor_energy))

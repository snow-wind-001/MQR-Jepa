"""Separate contact-path corrections from terminal actuator calibration in visual PushT."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch

from . import contact_path as cp

MODES = {**{name: (name, "keep") for name in cp.od.MODES},
         **{"ring_"+mode: ("ring", mode) for mode in cp.od.METHODS[1:]}}


@dataclass(frozen=True)
class Plan:
    """Only observable inputs and the nominal Direct rollout, for one live invocation."""

    image: torch.Tensor       # [N, 2, 9] camera moments
    goal: torch.Tensor        # [N, 2, 9] goal camera moments
    previous: torch.Tensor    # [N, 5, 2] executed commands in physical units
    nominal: torch.Tensor     # [N, 25, 2] physical-unit proposal
    initial: torch.Tensor     # [N, 192] current projected latent
    path: torch.Tensor        # [N, 5, 192] causal proposal forecasts
    limit: float

    def __post_init__(self) -> None:
        n = len(self.nominal)
        fields = (self.image, self.goal, self.previous, self.nominal, self.initial, self.path)
        shapes = ((n, 2, 9), (n, 2, 9), (n, 5, 2), (n, 25, 2), (n, 192), (n, 5, 192))
        if (n == 0 or not math.isfinite(self.limit) or self.limit <= 0.
                or any(t.shape != s or t.device != self.nominal.device or not t.is_floating_point()
                       or not torch.isfinite(t).all() for t, s in zip(fields, shapes))
                or any(t.dtype != torch.float32 for t in fields[2:])):
            raise ValueError("Invalid camera, history, proposal or JEPA path")

    def actuator(self, motion: cp.od.Motion) -> torch.Tensor:
        """Compute A from a single observed and target pusher, irrespective of object occlusion."""
        x, y = self.image[:, 0], self.goal[:, 0]
        visible = (x[:, 7] > 0) & (y[:, 7] > 0)
        displacement = (y[:, :2]-x[:, :2]).double()
        result, _, _ = motion.revise(self.previous[:, -1].double(), self.nominal.double(), displacement,
                                     visible, self.limit)
        return result.float()


def estimator(choice: str) -> str | None:
    if choice in ("direct", "actuator"):
        return None
    if choice in ("opposite", "reverse"):
        return "ring"
    if choice not in MODES:
        raise ValueError("Unknown contact estimator")
    return choice


@torch.inference_mode()
def decide(ob: Plan, motion: cp.od.Motion, models: Mapping[str, cp.od.ObjectDynamics],
           choices: tuple[str, ...]) -> tuple[dict, dict]:
    """Return independent [N,25,2] plans. A and B are never summed within a single stage.

    B reserves the previously specified A budget even though A is not issued
    in that stage. No target image, model or physical outcome from a different
    branch is used. Sharing is restricted to the same incoming observation.
    """
    if not choices or len(set(choices)) != len(choices):
        raise ValueError("Missing or repeated plan")
    u = ob.nominal
    a = ob.actuator(motion)
    plans, log = {}, dict(nominal=u, adjusted=a)
    for choice in choices:
        key = estimator(choice)
        if key is None:
            plans[choice] = a if choice == "actuator" else u
        else:
            if key+"_command" not in log:
                name, intervention = MODES[key]
                linear = cp.linearize(models[name], ob.image, ob.goal, ob.previous[:, -1], u, ob.initial,
                                      cp.od.increments(ob.initial, ob.path), motion, ob.limit, intervention)
                update = cp.adjust(linear, u, a, ob.limit)
                log.update({key+"_"+k: v for record in (linear, update) for k, v in record._asdict().items()})
            direction = choice if choice in ("opposite", "reverse") else "keep"
            plans[choice] = cp.combine(u, log[key+"_command"], direction)
        log["plan_"+choice] = plans[choice]
    return plans, log

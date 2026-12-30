"""Causal planar actuator coordinates for a frozen visual predictor or an inverse head.

If s' = A s + b u and estimated displacement is u G + vec(s'-s) C,
v = u + vec(s'-s) C G^{-1} has the same steady-state units as u.
A request is a row vector of two coordinates. The state is [B,K,2].
This model represents a command channel, never a physical safety controller.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .motor_memory import FLOAT, givens

BASES = {"static": 0, "recent1": 1, "recent3": 3, "ring1": 1, "ring3": 3, "ema": 3}
HEADS = {"direct": "multi_static", "ring": "multi_ring3_anchor",
         "recent1": "multi_recent1", "recent3": "multi_recent3", "ring1": "multi_ring1_anchor",
         "ema": "multi_ema", "joint": "multi_ring3", "one": "one_ring3_anchor",
         "motor_fixed": "multi_ring3_anchor"}
HISTORY = ("reset", "swap")
FORECAST = ("world_only", "commands_only", "no_predictor")
POLICY = ("history_only", "target_only")
COMMON = (*HEADS, "visual_fixed", *HISTORY)


def _unit(x: torch.Tensor, dim: int, device: torch.device) -> None:
    if (x.dtype != FLOAT or x.device != device or x.ndim != 3 or x.shape[1:] != (dim, 2)
            or not len(x) or not torch.isfinite(x).all()):
        raise ValueError("Expected finite FP64 planar coordinates on one device")


def _step(kind: str, h: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    if kind.startswith("ring"):
        return givens(h, command)[0]
    if kind.startswith("recent"):
        return torch.cat((command[:, None], h[:, :-1]), 1)
    if kind == "ema":
        alpha = h.new_tensor([.25, .5, .875])[:, None]
        return alpha*h + (1.-alpha.square()).sqrt()*command[:, None]
    if kind == "static":
        return h
    raise ValueError("Unknown command history")


@dataclass(frozen=True)
class ExecutionMap:
    """A fixed command-response model, fitted only on previous batches."""
    kind: str
    correction: torch.Tensor
    inverse_direct: torch.Tensor
    condition: float

    @classmethod
    def from_head(cls, kind: str, weight: torch.Tensor) -> ExecutionMap:
        """Normalize the first two rows of a [2+2K,2] multi-horizon displacement head."""
        if (kind not in BASES or weight.shape != (2+2*BASES[kind], 2)
                or weight.dtype != FLOAT or not torch.isfinite(weight).all()):
            raise ValueError("Invalid command-response coefficients")
        w = weight.detach().clone()
        if torch.linalg.cond(w[:2]) > 1.e6 or not torch.isfinite(torch.linalg.cond(w[:2])):
            raise ValueError("Unidentifiable steady gain")
        g = torch.linalg.solve(w[:2].T, w[2:].T).T.contiguous()
        eye = torch.eye(2, dtype=FLOAT, device=w.device)
        b = _step(kind, w.new_zeros((2, BASES[kind], 2)), eye)
        direct = eye + b.flatten(1) @ g
        condition = float(torch.linalg.cond(direct))
        if not (1. <= condition <= 1.e6) or torch.linalg.svdvals(direct).min() < 1.e-6:
            raise ValueError("No well-conditioned instantaneous inverse")
        return cls(kind, g, torch.linalg.inv(direct), condition)

    def initial(self, batch: int) -> torch.Tensor:
        if batch < 1:
            raise ValueError("An observation batch is required")
        return self.correction.new_zeros(batch, BASES[self.kind], 2)

    def transform(self, x: torch.Tensor, state: torch.Tensor, *, inverse: bool = False
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert [B,T,2] requests to v or invert v in chronological order, T > 0."""
        if x.ndim != 3 or x.size(1) < 1 or x.size(0) != state.size(0):
            raise ValueError("One starting history per nonempty command sequence")
        _unit(x, x.size(1), self.correction.device)
        _unit(state, BASES[self.kind], x.device)
        if self.kind == "static":
            return x.clone(), state.clone()
        result = []
        for value in x.unbind(1):
            if inverse:
                natural = _step(self.kind, state, torch.zeros_like(value))
                offset = (natural-state).flatten(1) @ self.correction
                request = (value-offset) @ self.inverse_direct
                new = _step(self.kind, state, request)
                result.append(request)
            else:
                new = _step(self.kind, state, value)
                result.append(value + (new-state).flatten(1) @ self.correction)
            state = new
        y = torch.stack(result, 1)
        _unit(y, x.size(1), x.device)
        _unit(state, BASES[self.kind], x.device)
        return y, state

    def prepare(self, past: torch.Tensor, intervention: str = "keep") -> tuple[torch.Tensor, torch.Tensor]:
        """Keep the exposed past unchanged under interventions on the boundary state."""
        _unit(past, 25, self.correction.device)
        zero = self.initial(len(past))
        exposed, boundary = self.transform(past, zero)
        if intervention == "reset":
            boundary = zero
        elif intervention == "swap":
            altered = torch.cat((past[:, :-2], past[:, -2:].flip(1)), 1)
            _, boundary = self.transform(altered, zero)
        elif intervention != "keep":
            raise ValueError("Unknown initial-state intervention")
        return exposed, boundary

    @property
    def history_bytes(self) -> int:
        return 2 * BASES[self.kind] * self.correction.element_size()


def imagine(model, current: torch.Tensor, past: torch.Tensor, given: torch.Tensor,
            stats: torch.Tensor) -> torch.Tensor:
    """Return all five predictions from the three actually observed states and effective commands."""
    if (model.training or any(p.requires_grad for p in model.parameters())
            or current.shape != (len(given), 3, 192) or current.dtype != FLOAT
            or stats.shape != (2, 2) or stats.dtype != FLOAT or stats.device != current.device
            or not torch.isfinite(current).all() or not torch.isfinite(stats).all() or (stats[1] <= 0).any()
            or len(past) != len(given)):
        raise ValueError("Only frozen JEPA, three observed frames and valid command scales are allowed")
    _unit(past, 25, current.device)
    _unit(given, 25, current.device)
    movements = torch.cat((past[:, -10:], given), 1)
    actions = ((movements-stats[0])/stats[1]).float().reshape(len(past), 7, 10)
    z = current.float()
    history = torch.cat((actions[:, :2], torch.zeros_like(actions[:, :1])), 1)
    for command in actions[:, 2:].unbind(1):
        z, history = model.rollout_one_step(z, command, history, 3)
    if (not torch.equal(history[:, :7], actions) or z.shape != (len(past), 8, 192)
            or not torch.isfinite(z).all()):
        raise ValueError("Shifted or invalid JEPA imagination")
    return z[:, 3:].to(FLOAT)

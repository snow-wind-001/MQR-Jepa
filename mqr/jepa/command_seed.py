"""Prime an INTACT residual predictor with the five already available 2-D requests."""
from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from .predictive_memory import MotionMemory
from .predictor_fusion import State
from .zero_fusion import apply_cyclic_givens

METHODS = ("empty", "last", "recent", "flat", "sum", "gru", "ring")
ORDERS = {"ring": (0, 1, 2, 3, 4), "early": (0, 2, 1, 3, 4), "late": (0, 1, 2, 4, 3),
          "last": (4,), "recent": (3, 4)}


def prior_state(memory: MotionMemory, previous: torch.Tensor, mode: str) -> State:
    """Write [B,10] normalized commands, keeping the planning step counter at zero.

    The same input matrix is trained for both history and rollout. Atomic writes
    use no time labels. In particular, changing the order in memory never modifies
    the actor's original input. All history operations use the model precision.
    """
    cell = memory.recurrent
    if (mode not in (*METHODS, "early", "late") or cell is None or memory.action_dim != 10
            or previous.ndim != 2 or previous.shape[-1] != 10 or not len(previous)
            or previous.device != cell.initial.device or previous.dtype != cell.initial.dtype
            or not torch.isfinite(previous).all() or memory.kind != ("gru" if mode == "gru" else "ring")):
        raise ValueError("Expected aligned action history and a compatible recurrent memory")
    h = cell.initial.expand(len(previous), -1)
    if mode == "empty":
        return State(h)
    with torch.autocast(previous.device.type, enabled=False):
        if mode == "flat":
            tokens = previous[:, None]
        else:
            order = ORDERS.get(mode, ORDERS["ring"])
            atoms = previous.reshape(-1, 5, 2)[:, order, :]
            tokens = atoms.repeat(1, 1, 5)
        # The action part of the very same input layer, without image or affine offset.
        q = torch.tanh(F.linear(4.*tokens, cell.input.weight[:, -10:]))
        if mode == "sum":
            q = q.sum(dim=1, keepdim=True)
        for atom in q.unbind(1):
            if mode == "gru":
                h = cell.cell(atom, h)
            else:
                even, odd = (.5*atom).chunk(2, dim=-1)
                h = apply_cyclic_givens(h, even, odd)
    return State(h)


class CommandMemory(MotionMemory):
    """A stateless fitted module with an explicit, call-local view of the past.

    Use for_history() once per plan or batch. Views share fitted parameters and
    never store recurrent states on the source model or in its checkpoint.
    """

    def __init__(self, mode: str):
        if mode not in METHODS:
            raise ValueError("Unregistered command memory")
        super().__init__("gru" if mode == "gru" else "ring")
        self.mode = mode
        self._prior = None

    def for_history(self, previous: torch.Tensor, mode: str | None = None) -> CommandMemory:
        """Bind [B,10] for one solve. Alternative writes are limited to the primary model."""
        if self._prior is not None or (mode is not None and self.mode != "ring"):
            raise ValueError("Use a fresh source model and the registered interventions")
        if mode not in (None, "ring", "empty", "early", "late", "recent"):
            raise ValueError("Unknown history intervention")
        state = prior_state(self, previous, mode or self.mode)
        view = copy.copy(self)
        view._prior = state
        return view

    def initial_state(self, batch: int) -> State:
        if self._prior is None or batch != len(self._prior.h):
            raise ValueError("A fresh matched history is required")
        return self._prior

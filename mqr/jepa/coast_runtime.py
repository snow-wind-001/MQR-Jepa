"""Live residual impulse compensation after a frozen two-link Direct replan."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from . import coast_observer as model
from .marker_runtime import MarkerRuntime, _check, _goal_signature
from .orthogonal_innovation import Path


class Prefix(NamedTuple):
    """Only the start, four forecasts and the nominal first command blocks."""
    start: torch.Tensor
    prediction: torch.Tensor
    command: torch.Tensor


class Correction(NamedTuple):
    """Physical requests [B,25,2] and observer diagnostics for surviving rows."""
    command: torch.Tensor
    bend: torch.Tensor
    valid: torch.Tensor
    knots: torch.Tensor
    full: torch.Tensor
    recent: torch.Tensor
    energy: torch.Tensor


class CoastRuntime(MarkerRuntime):
    """Use the same guarded two-FIFO interface as the visible-marker adapter.

    Keep the fixed Reacher calibration and residual law outside the solver.
    Caller supplies only the current planner path, images and delivered history.
    No earlier batch, later observation or simulator state is consulted.
    """

    def __init__(self, scale: np.ndarray, count: int, mode: str = "ring") -> None:
        super().__init__(scale, count, mode)
        _check(self.width == 2 and mode == "ring", "Expected the registered two-motor residual observer")

    @torch.no_grad()
    def plan(self, slots: list[int], path: Path, history: np.ndarray,
             pixels: np.ndarray, goal: np.ndarray) -> Correction | None:
        """Submit one nominal path at each solve, at primitive steps 0 and 25."""
        ix = self._slots(slots)
        n = len(ix)
        _check(self.time in (0, 25) and self.time == self._planned_at + 25
               and (self.time == 25 or n == self.count), "Unscheduled solve")
        _check(pixels.shape == goal.shape == (n, 224, 224, 3)
               and pixels.dtype == goal.dtype == np.uint8
               and history.shape == (n, 5, 2) and history.dtype == np.float32
               and np.isfinite(history).all(), "Mismatched camera or commands")
        _check(path.start.shape == (n, 192) and path.command.shape == (n, 5, 10)
               and path.command.dtype == torch.float32
               and all(t.isfinite().all() for t in (path.start, path.prediction, path.command)),
               "Unexpected Direct path")
        nominal = path.command.detach().cpu().numpy().reshape(n, 25, 2).copy()
        # Match both in-place StandardScaler roundings.
        nominal *= self.scale[1]
        nominal += self.scale[0]
        _check(np.isfinite(nominal).all(), "Invalid physical plan")
        signature = _goal_signature(goal)
        bend, valid = model.extent(pixels)
        device = path.start.device
        if self.time == 0:
            self._first = Prefix(*(x.detach().clone(memory_format=torch.contiguous_format) for x in
                                   (path.start, path.prediction[:, :4], path.command)))
            self._previous = history.copy()
            self._tracks = np.stack((bend, valid), 1)
            self._goals = signature
            decision = None
        else:
            _check(np.array_equal(signature, self._goals[ix])
                   and np.array_equal(history, self._nominal[ix, 20:])
                   and device == self._first.start.device, "Changed goal, history or device")
            angles = torch.as_tensor(np.stack((self._tracks[ix, 0], bend), 1), device=device)
            valid &= self._tracks[ix, 1].astype(bool)
            pred = torch.cat((self._first.prediction[slots], path.start[:, None]), 1)
            seen = Path(self._first.start[slots], pred, self._first.command[slots])
            knots = model.smooth(seen, path.start, angles, "ring")
            momentum = model.propagate(knots, torch.as_tensor(self._previous[ix], device=device),
                                       torch.as_tensor(self._nominal[ix], device=device), "ring")
            command = model.revise(nominal, momentum, valid, "residual")
            _check(np.isfinite(command).all() and np.array_equal(command[:, 5:], nominal[:, 5:])
                   and np.array_equal(command[~valid], nominal[~valid])
                   and momentum.energy_error.max() < 1.e-12, "Invalid residual correction")
            self._replacement = command.copy()
            decision = Correction(torch.from_numpy(command), angles, torch.from_numpy(valid), knots,
                                  momentum.full, momentum.recent, momentum.energy_error)
            self._first = self._previous = self._tracks = self._goals = None
        self._nominal = nominal
        self._slot_row.fill(-1)
        self._slot_row[ix] = np.arange(n)
        self._planned_at = self.time
        return decision

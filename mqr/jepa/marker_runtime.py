"""A single registered E1 marker policy on the two actual 25-step command queues.

The released solver keeps its nominal plan. This adapter runs downstream of
the physical scaler, before the returned request enters the action history.
"""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch

from . import marker_response as marker
from .orthogonal_innovation import Path


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _goal_signature(pixels: np.ndarray) -> np.ndarray:
    return np.stack([np.frombuffer(sha256(np.ascontiguousarray(x)).digest(), np.uint8)
                     for x in pixels])


class MarkerRuntime:
    """State for a single synchronous E1 batch with wait-mode first-hit stopping.

    `plan` takes the original RGB images, physical history, actual JEPA path
    and the sorted surviving slot IDs. `send` must then see the actual FIFO
    output once per environment step, including slots that have since stopped.
    No simulator state, future frames, episode labels or branch scores enter.
    """

    def __init__(self, scale: np.ndarray, count: int, mode: str = "ring") -> None:
        _check(isinstance(scale, np.ndarray) and scale.ndim == 2 and scale.shape[0] == 2
               and scale.shape[1] in (2, 5) and np.isfinite(scale).all() and (scale[1] > 0).all()
               and np.issubdtype(scale.dtype, np.floating), "Invalid primitive scaler")
        _check(type(count) is int and count > 0 and mode in marker.MODES, "Invalid marker batch")
        self.scale = scale.copy()
        self.cap = float(np.sqrt(np.mean(scale[1, :2] ** 2)))
        self.width, self.mode, self.count = scale.shape[1], mode, count
        self.time = 0
        self.live = np.ones(count, dtype=bool)
        self._slot_row = np.full(count, -1, dtype=np.int64)
        self._planned_at = -25
        self._nominal = self._replacement = None
        self._first = self._previous = self._goals = self._tracks = None

    def _slots(self, slots: list[int], allow_empty: bool = False) -> np.ndarray:
        _check(isinstance(slots, list) and (allow_empty or len(slots) > 0)
               and all(type(i) is int and 0 <= i < self.count for i in slots)
               and slots == sorted(set(slots)), "Invalid slot list")
        ix = np.asarray(slots, dtype=np.int64)
        _check(self.live[ix].all(), "Stopped slot returned")
        return ix

    def storage(self) -> dict[str, int]:
        """Bytes in persistent numeric buffers, including the copy for FIFO checks."""
        sizes = dict(scale=self.scale.nbytes, slots=self.live.nbytes+self._slot_row.nbytes)
        for name in ("nominal", "replacement", "previous", "goals", "tracks"):
            data = getattr(self, "_"+name)
            sizes[name] = 0 if data is None else data.nbytes
        sizes["first_path"] = 0 if self._first is None else sum(
            t.element_size()*t.numel() for t in
            (self._first.start, self._first.prediction, self._first.command))
        return sizes

    @torch.no_grad()
    def plan(self, slots: list[int], path: Path, history: np.ndarray,
             pixels: np.ndarray, goal: np.ndarray) -> marker.Adjustment | None:
        """Read one nominal path without modifying upstream tensors or raw images."""
        ix = self._slots(slots)
        n, d = len(ix), self.width
        _check(self.time in (0, 25) and self.time == self._planned_at+25
               and (self.time == 25 or n == self.count), "Unscheduled solver call")
        _check(history.shape == (n, 5, d) and history.dtype == np.float32
               and np.isfinite(history).all() and pixels.dtype == goal.dtype == np.uint8
               and pixels.shape == goal.shape == (n, 224, 224, 3), "Misaligned physical observations")
        _check(path.command.shape == (n, 5, 5*d) and path.start.shape == (n, 192)
               and path.command.dtype == torch.float32
               and all(torch.isfinite(x).all() for x in (path.start, path.prediction, path.command)),
               "Nonfinite or mismatched Direct path")
        nominal = path.command.detach().cpu().numpy().reshape(n, 25, d).copy()
        # StandardScaler has two separate in-place float32 roundings.
        nominal *= self.scale[1]
        nominal += self.scale[0]
        _check(np.isfinite(nominal).all(), "Invalid physical requests")
        signature = _goal_signature(goal)
        if self.time == 0:
            tracks = marker.detect(np.stack((pixels, goal), axis=1))
            # Keep the original five increments together, never the raw camera buffer.
            self._first = Path(*(x.detach().clone() for x in
                                 (path.start, path.prediction, path.command)))
            self._tracks, self._goals = tracks, signature
            self._previous = history[:, -1].copy()
            decision = None
        else:
            _check(np.array_equal(signature, self._goals[ix])
                   and np.array_equal(self._nominal[ix, -5:], history),
                   "Changed goal or unissued action history")
            device = path.start.device
            _check(device == self._first.start.device, "Solver device changed")
            first = Path(*(x[slots] for x in
                           (self._first.start, self._first.prediction, self._first.command)))
            tracks = np.concatenate((self._tracks[ix], marker.detect(pixels)[:, None]), 1)
            tensors = [torch.as_tensor(t, device=device) for t in
                       (tracks, self._previous[ix], self._nominal[ix], nominal)]
            decision = marker.adjust(first, path, *tensors, self.cap, self.mode)
            self._replacement = decision.command.detach().cpu().numpy().copy()
            _check(np.isfinite(self._replacement).all(), "Invalid issued command")
            self._first = self._previous = self._goals = self._tracks = None
        self._nominal = nominal
        self._slot_row.fill(-1)
        self._slot_row[ix] = np.arange(n)
        self._planned_at = self.time
        return decision

    def send(self, physical: np.ndarray, slots: list[int]) -> np.ndarray:
        """Check the nominal primitive, then replace only live rows of the second FIFO."""
        ix = self._slots(slots, allow_empty=True)
        _check(self.time < 50 and physical.shape == (self.count, self.width)
               and physical.dtype == np.float32, "Wrong command shape or budget")
        j = self.time-self._planned_at
        output = physical
        if j == 0:
            _check(len(ix) == len(self._nominal), "Changed live slots within solve")
        if len(ix):
            rows = self._slot_row[ix]
            _check(0 <= j < 25 and (rows >= 0).all()
                   and np.array_equal(physical[ix], self._nominal[rows, j]), "Wrong FIFO slot or step")
            if self._replacement is not None:
                output = physical.copy()
                output[ix] = self._replacement[rows, j]
        self.live.fill(False)
        self.live[ix] = True
        self.time += 1
        return output

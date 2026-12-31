"""A one-episode JEPA controller with an ordered memory and one measured innovation.

The neural solver remains nominal. Call plan before the first and, for
survivors only, the 26th primitive. Pass the original physical requests to
send. Append the *returned* actions to the environment's command history.
"""
from __future__ import annotations

from hashlib import sha256
from typing import NamedTuple

import numpy as np
import torch

from . import content_update as update
from .frame_controller import DirectPlan, alternatives
from .visual_content import image_code


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _identity(goals: np.ndarray) -> np.ndarray:
    return np.stack([np.frombuffer(sha256(np.ascontiguousarray(v)).digest(), np.uint8) for v in goals])


class _Saved(NamedTuple):
    start: np.ndarray
    goal: np.ndarray
    path: np.ndarray
    blocks: np.ndarray
    contents: np.ndarray
    goal_id: np.ndarray


class ContentRuntime:
    """Batched RGB control with first-hit retirement and at most 50 primitive requests.

    A separate instance is needed per batch. All episodes use the same
    pretrained model and command scale. No measured reward is needed.
    """

    def __init__(self, scale: np.ndarray, count: int, *, mode: str = "ring",
                 device: str | torch.device = "cuda:0") -> None:
        scale = np.asarray(scale, dtype=np.float64)
        _check(scale.shape in ((2, 2), (2, 5)) and np.isfinite(scale).all() and (scale[1] > 0).all()
               and type(count) is int and count > 0 and mode in update.METHODS, "Bad controller settings")
        self._scale = scale.copy()
        self._device = torch.device(device)
        self._mode = mode
        self._active = np.ones(count, dtype=bool)
        self._row = np.full(count, -1, dtype=np.int64)
        self._first: _Saved | None = None
        self._nominal: np.ndarray | None = None
        self._selected: np.ndarray | None = None
        self._at = -25
        self.time = 0

    @property
    def storage(self) -> dict[str, int]:
        """Numeric buffer bytes, excluding framework overhead and caller-owned values."""
        return dict(scale=self._scale.nbytes, slots=self._row.nbytes+self._active.nbytes,
                    memory=sum(v.nbytes for v in self._first or ()),
                    nominal=0 if self._nominal is None else self._nominal.nbytes,
                    selected=0 if self._selected is None else self._selected.nbytes)

    def _check_slots(self, slots: np.ndarray) -> None:
        _check(isinstance(slots, np.ndarray) and slots.ndim == 1 and slots.dtype == np.int64
               and np.all((slots >= 0) & (slots < len(self._active))) and np.all(np.diff(slots) > 0)
               and self._active[slots].all(), "Duplicate, reordered or retired slots")

    def _commands(self, blocks: np.ndarray) -> np.ndarray:
        u = blocks.reshape(len(blocks), 25, self._scale.shape[1]).copy()
        u *= self._scale[1]
        u += self._scale[0]
        _check(np.isfinite(u).all(), "Nonfinite physical requests")
        return u

    @torch.no_grad()
    def _update(self, prior: _Saved, slots: np.ndarray, plan: DirectPlan,
                pixels: np.ndarray) -> tuple[update.Review, np.ndarray]:
        """Fit using the completed first segment only. No branch input or outcome table."""
        codes = np.concatenate((prior.contents[slots], image_code(pixels)[:, None]), axis=1)
        requests = alternatives(plan.blocks)
        def pair(a, b):
            x = np.stack((a[slots], b), axis=1)
            return torch.as_tensor(x, device=self._device)
        inputs = (pair(prior.start, plan.start), pair(prior.path, plan.path), pair(prior.blocks, plan.blocks))
        a, b = [update.Path(*(v[:, i] for v in inputs)) for i in range(2)]
        result = update.evaluate(a, b, pair(prior.goal, plan.goal), torch.as_tensor(codes, device=self._device),
                                 torch.as_tensor(requests, device=self._device), self._mode)
        selected = requests[np.arange(len(slots)), result.choice.cpu().numpy()]
        return result, self._commands(selected)

    def plan(self, slots: np.ndarray, nominal: DirectPlan,
             pixels: np.ndarray, goal: np.ndarray) -> update.Review | None:
        """Receive unmodified Direct latents and the two corresponding RGB batches [N,224,224,3]."""
        self._check_slots(slots)
        n = len(slots)
        _check(n > 0 and self.time in (0, 25) and self.time == self._at+25
               and (self.time == 25 or n == len(self._active)), "Missing or duplicate nominal solve")
        nominal.validate(n, self._scale.shape[1])
        for view in (pixels, goal):
            _check(isinstance(view, np.ndarray) and view.shape == (n, 224, 224, 3)
                   and view.dtype == np.uint8, "Expected one raw RGB view per live slot")
        planned = self._commands(nominal.blocks)
        signature = _identity(goal)
        if self.time == 0:
            content = image_code(np.stack((pixels, goal), 1))
            self._first = _Saved(nominal.start.copy(), nominal.goal.copy(), nominal.path.copy(),
                                 nominal.blocks.copy(), content, signature)
            output, selected = None, None
        else:
            _check(self._first is not None and np.array_equal(self._first.goal_id[slots], signature)
                   and np.array_equal(nominal.history, self._nominal[slots, -5:]), "Goal or history changed")
            output, selected = self._update(self._first, slots, nominal, pixels)
            self._first = None
        self._active.fill(False)
        self._active[slots] = True
        self._row.fill(-1)
        self._row[slots] = np.arange(n)
        self._nominal, self._selected, self._at = planned, selected, self.time
        return output

    def send(self, physical: np.ndarray, slots: np.ndarray) -> np.ndarray:
        """Check the nominal FIFO on every live slot and substitute only its actual next request.

        The dense array preserves unassigned positions. Dispatch only rows
        indexed by slots. A row leaving the batch is permanently retired.
        Discard the batch on completion or supply empty slot arrays.
        """
        self._check_slots(slots)
        _check(isinstance(physical, np.ndarray) and physical.dtype == np.float32
               and physical.shape == (len(self._active), self._scale.shape[1]) and self.time < 50,
               "Invalid physical request batch")
        j = self.time - self._at
        _check(self._nominal is not None and (j or len(slots) == len(self._nominal)),
               "Missing solve or first request")
        output = physical.copy()
        if len(slots):
            idx = self._row[slots]
            _check(0 <= j < 25 and (idx >= 0).all() and np.array_equal(physical[slots], self._nominal[idx, j]),
                   "Different Direct queue or missing replan")
            if self._selected is not None:
                output[slots] = self._selected[idx, j]
        else:
            self._first = self._selected = None
        self._active.fill(False)
        self._active[slots] = True
        self.time += 1
        if self.time == 50:
            self._selected = self._nominal = None
        return output

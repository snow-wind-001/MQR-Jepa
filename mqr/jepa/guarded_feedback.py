"""One real feedback update for a frozen JEPA's second Guarded A proposal.

All arrays are local to one live environment. The reference search scores
the unmodified predictions. Only proposals for the next round use the fit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .intact_proposal import BLOCK, SAMPLES, Moments, Proposal, encode, rms_rows

FEEDBACK = ("feedback_ring", "feedback_swap", "feedback_sum", "feedback_endpoint",
            "wrong_feedback", "constant_feedback", "key_swap", "reference_feedback")
MODES = ("plain", "endpoint", *FEEDBACK, "ring", "swap", "sum", "duplicate", "mismatch")


def feature(paths: np.ndarray, width: float, mode: str) -> np.ndarray:
    """Read [N,D] from [N,6,D] paths, matching the norm of each endpoint displacement."""
    if (paths.ndim != 3 or paths.shape[1] != BLOCK+1 or not len(paths) or not paths.shape[-1]
            or not np.isfinite(paths).all() or mode not in ("ring", "swap", "sum", "endpoint")
            or not math.isfinite(width) or width < 0.):
        raise ValueError("Expected five finite predicted steps and a shared scale")
    x = paths.astype(np.float64, copy=False)
    delta = x[:, 1:]-x[:, :1]
    if mode == "endpoint":
        return delta[:, -1].copy()
    if width < 1.e-8:
        return np.zeros_like(delta[:, -1])
    state = encode(delta, width, mode)
    norm = np.linalg.norm(state, axis=1, keepdims=True)
    ratio = np.divide(np.linalg.norm(delta[:, -1], axis=1, keepdims=True), norm,
                      out=np.zeros_like(norm), where=norm > 1.e-12)
    return state*ratio


@dataclass(frozen=True)
class PathFeedback:
    """Persistent across one action horizon. No future observation or outcome is stored."""

    mode: str
    key: np.ndarray
    prediction: np.ndarray
    width: float

    @classmethod
    def write(cls, path: np.ndarray, mode: str) -> PathFeedback:
        """Compress one [6,D] winning JEPA path before any second-plan images arrive."""
        if mode not in FEEDBACK or path.ndim != 2 or path.shape[0] != BLOCK+1:
            raise ValueError("Invalid first path or feedback method")
        width = rms_rows(np.diff(path.astype(float), axis=0))
        rule = mode.removeprefix("feedback_") if mode.startswith("feedback_") else "ring"
        if mode == "key_swap":
            rule = "swap"
        key = feature(path[None], width, rule)[0].copy()
        prediction = path[-1].astype(float, copy=True)
        key.flags.writeable = prediction.flags.writeable = False
        return cls(mode, key, prediction, width)

    @property
    def nbytes(self) -> int:
        return self.key.nbytes+self.prediction.nbytes+8

    def correct(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return [N,6,D] proposal paths and bounded [N] coefficients, never overwriting scores."""
        if (candidates.ndim != 3 or candidates.shape[1:] != (BLOCK+1, len(self.key))
                or not len(candidates) or not np.isfinite(candidates).all()
                or not np.all(candidates[:, 0] == candidates[0, 0])):
            raise ValueError("One measured observation per proposal set is required")
        paths = candidates.astype(float, copy=True)
        residual = paths[0, 0]-self.prediction
        if self.mode == "wrong_feedback":
            residual = np.roll(residual, len(residual)//2)
        if self.mode == "constant_feedback":
            beta = np.full(len(paths), .5)
        else:
            rule = self.mode.removeprefix("feedback_") if self.mode.startswith("feedback_") else "ring"
            query = feature(paths, self.width, rule)
            denom = self.key @ self.key + np.square(query).sum(1)
            beta = np.divide((query*self.key).sum(1), denom, out=np.zeros_like(denom), where=denom > 1.e-24)
            if self.mode == "reference_feedback":
                beta.fill(beta[0])
        if not np.isfinite(beta).all() or np.max(np.abs(beta)) > .5+1.e-12:
            raise FloatingPointError("Invalid single-sample ridge coefficient")
        paths[:, -1] += beta[:, None]*residual
        return paths, beta


class FeedbackProposal(Proposal):
    """Use the measured error only for future proposals. The optimizer retains its original loss."""

    def __init__(self, mode: str, memory: PathFeedback | None = None):
        if (mode not in MODES or (mode in FEEDBACK) != (memory is not None)
                or (memory is not None and memory.mode != mode)):
            raise ValueError("Method and saved information do not match")
        inner = {"plain": "neutral", "duplicate": "ring", "mismatch": "ring"}.get(mode, mode)
        super().__init__("endpoint" if memory is not None else inner)
        self.method = mode
        self.memory = memory
        self._beta: np.ndarray | None = None

    def update(self, actions: np.ndarray, paths: np.ndarray, goal: np.ndarray) -> None:
        """Fit only after receiving one scored round of 128 candidates."""
        if self.memory is not None:
            paths, self._beta = self.memory.correct(paths)
        if self.method not in ("duplicate", "mismatch"):
            super().update(actions, paths, goal)
            return
        self._auxiliary(actions, paths, goal)

    def _auxiliary(self, actions: np.ndarray, paths: np.ndarray, goal: np.ndarray) -> None:
        """Controls keep the full output width. Only the auxiliary response changes."""
        if (self.count >= 2 or actions.ndim != 3 or actions.shape[:2] != (SAMPLES, BLOCK)
                or not actions.shape[-1] or actions.shape[-1] % BLOCK
                or paths.shape != (SAMPLES, BLOCK+1, len(goal)) or goal.ndim != 1
                or not all(np.isfinite(v).all() for v in (actions, paths, goal))
                or not np.all(paths[:, 0] == paths[0, 0])):
            raise ValueError("Invalid matched-width proposal")
        if not self.count:
            self._ref, self._path, self._goal = actions[0].copy(), paths[0].copy(), goal.copy()
        if not all(np.array_equal(x, y) for x, y in
                   ((self._ref, actions[0]), (self._path, paths[0]), (self._goal, goal))):
            raise ValueError("Reference changed between rounds")
        self.count += 1
        x = (actions.astype(float)-self._ref).reshape(SAMPLES, BLOCK, BLOCK, -1).mean(2).reshape(SAMPLES, -1)
        dp = paths[:, 1:].astype(float)-self._path[None, 1:]
        target = self._goal.astype(float)-self._path[-1]
        if self.count == 1:
            self.scale = rms_rows(np.diff(dp, axis=1, prepend=np.zeros_like(dp[:, :1])))
        y = dp[:, -1]
        if min(self.scale, np.linalg.norm(target), rms_rows(x), rms_rows(y)) < 1.e-8:
            self.offset = None
            return
        if self.method == "duplicate":
            self.ratio = 1.
            response, desired = y, target
        else:
            ramp = (np.arange(1, BLOCK+1)/BLOCK)[:, None]*target
            h = encode(np.concatenate((dp, ramp[None])), self.scale, "ring")
            if self.count == 1:
                self.ratio = rms_rows(y)/max(rms_rows(h[:-1]), 1.e-8)
            response, desired = self.ratio*h[:-1], self.ratio*h[-1]
            # All 63 revised candidates now take a retained sample's
            # auxiliary response. The designated reference stays at zero.
            response[1:] = np.roll(response[1:], 63, axis=0)
        batch = Moments.from_batch(x, np.concatenate((y, response), axis=1))
        if self.stats is None:
            self.stats = batch
        else:
            self.stats.add(batch)
        command = self.stats.command(np.r_[target, desired])
        self.offset = command.reshape(BLOCK, 1, -1) if np.any(command) else None

    def receipt(self) -> dict:
        """Return sufficient-statistic and cross-plan bytes, excluding diagnostic logs."""
        return dict(super().receipt(), method=self.method, memory_bytes=self.memory.nbytes if self.memory else 0,
                    coefficients=None if self._beta is None else self._beta.tolist())

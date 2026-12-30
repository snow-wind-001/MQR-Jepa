"""Online centered ridge for visual forecasts at several causal horizons."""
from __future__ import annotations

import numpy as np


def design(current: np.ndarray, commands: np.ndarray, prediction: np.ndarray | None) -> np.ndarray:
    """Form [B,3,F] from the current image, optional predicted change, and cumulative commands.

    commands are the next 25 recorded 2D controls. The three feature rows
    only use the first 5, 15 and 25 controls respectively. Predictions must
    obey the same convention and use the same coordinates as current.
    """
    if (current.ndim != 2 or not len(current) or commands.shape != (len(current), 25, 2)
            or not np.isfinite(current).all() or not np.isfinite(commands).all()):
        raise ValueError("Expected current image vectors and 25 two-axis commands")
    position = np.broadcast_to(current.astype(np.float64)[:, None], (len(current), 3, current.shape[1]))
    sums = np.stack([commands[:, :t].sum(1, dtype=np.float64) for t in (5, 15, 25)], 1)
    if prediction is None:
        return np.concatenate((position, sums), axis=2)
    if prediction.shape != position.shape or not np.isfinite(prediction).all():
        raise ValueError("Mismatched conditional predictions")
    return np.concatenate((position, prediction-position, sums), axis=2)


class SequentialRidge:
    """A different affine predictor for each horizon, updated after each complete group.

    Maintains centered cross-products rather than subtracting uncentered
    matrices. A pending batch is retained only until its own outcome arrives.
    No online examples are kept between groups. The frozen form only needs
    the coefficients, feature centers and target means for prediction.
    """

    def __init__(self, penalty: float = .05) -> None:
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("Ridge penalty must be positive")
        self.penalty = penalty
        self.count = self.batches = 0
        self.pending = None
        self.frozen = False
        self.center = self.mean = self.gram = self.cross = self.weight = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate [B,H,F] features at the last completed update."""
        if (not self.count or x.ndim != 3 or x.shape[1:] != self.center.shape
                or not np.isfinite(x).all()):
            raise ValueError("Missing model or changed feature layout")
        return self.mean + ((x-self.center).transpose(1, 0, 2) @ self.weight).transpose(1, 0, 2)

    def submit(self, batch: int, x: np.ndarray, current: np.ndarray) -> np.ndarray:
        """Commit to forecasts before consuming any labels in this group. Hold at cold start."""
        if (self.frozen or batch != self.batches or self.pending is not None or x.ndim != 3
                or current.ndim != 2 or not len(current) or x.shape[0] != len(current)
                or x.shape[1] < 1 or x.shape[2] < 1 or current.shape[1] < 1
                or not np.isfinite(x).all() or not np.isfinite(current).all()
                or (self.count and current.shape[-1] != self.mean.shape[-1])):
            raise ValueError("Incomplete previous batch, frozen fit or invalid features")
        xp = np.array(x, dtype=np.float64, copy=True)
        shape = (len(x), x.shape[1], current.shape[1])
        response = self.predict(xp) if self.count else np.broadcast_to(current[:, None], shape).copy()
        self.pending = xp, shape
        return response

    def learn(self, batch: int, target: np.ndarray) -> None:
        """Merge a matched [B,H,D] target into each horizon's centered statistics."""
        if (self.frozen or self.pending is None or batch != self.batches
                or target.shape != self.pending[1] or not np.isfinite(target).all()):
            raise ValueError("Invalid or repeated post-decision update")
        x = self.pending[0]
        y = target.astype(np.float64)
        cx, cy = x.mean(0), y.mean(0)
        dx = (x-cx).transpose(1, 0, 2)
        dy = (y-cy).transpose(1, 0, 2)
        g = dx.swapaxes(1, 2) @ dx
        b = dx.swapaxes(1, 2) @ dy
        if self.count:
            alpha = len(x)/(self.count+len(x))
            vx = cx-self.center
            vy = cy-self.mean
            g += self.gram + self.count*alpha*vx[:, :, None]*vx[:, None, :]
            b += self.cross + self.count*alpha*vx[:, :, None]*vy[:, None, :]
            cx = self.center + alpha*vx
            cy = self.mean + alpha*vy
        reg = g.copy()
        d = np.arange(g.shape[-1])
        reg[:, d, d] += self.penalty*np.maximum(1.e-16, g[:, d, d])
        w = np.linalg.solve(reg, b)
        if not np.isfinite(w).all():
            raise FloatingPointError("Nonfinite readout")
        self.center, self.mean, self.gram, self.cross, self.weight = cx, cy, g, b, w
        self.count += len(x)
        self.batches += 1
        self.pending = None

    def freeze(self) -> None:
        """Discard fitting-only statistics. Reject any further support updates."""
        if not self.count or self.pending is not None or self.frozen:
            raise ValueError("Incomplete fitting sequence")
        self.frozen = True
        self.gram = self.cross = None
        for a in (self.center, self.mean, self.weight):
            a.setflags(write=False)

    def nbytes(self) -> int:
        """Persistent numeric bytes, excluding pending input and solver workspaces."""
        return sum(a.nbytes for a in (self.center, self.mean, self.gram, self.cross, self.weight) if a is not None)

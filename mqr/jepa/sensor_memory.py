"""Single-episode spatial photometric calibration for the 224-pixel JEPA interface."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID = np.arange(7, 224, 14)
FIT = np.indices((16, 16)).sum(axis=0) % 2 == 0
MODES = ("dct", "flat", "negative")


def _validate(rgb: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3) or not len(rgb):
        raise ValueError("Expected nonempty uint8 [N,224,224,3]")


def basis(width: int) -> np.ndarray:
    """Mode k has phase pi*k*x/224. The columns at the 16 grid coordinates are orthonormal."""
    if width not in (1, 4):
        raise ValueError("Use the DC component or four low spatial frequencies")
    phi = np.cos(np.pi*np.outer(np.arange(224)/224., np.arange(width)))/np.sqrt(8.)
    phi[:, 0] = .25
    return phi


@dataclass(frozen=True)
class SensorMemory:
    """Per-slot 16x16 RGB reference, held only from initial encoding to the replan."""

    samples: np.ndarray

    @classmethod
    def store(cls, x: np.ndarray) -> SensorMemory:
        _validate(x)
        samples = x[:, GRID[:, None], GRID].copy()
        samples.setflags(write=False)
        return cls(samples)

    def select(self, indices: list[int]) -> SensorMemory:
        if not indices or sorted(set(indices)) != indices or indices[0] < 0 or indices[-1] >= len(self.samples):
            raise ValueError("Expected distinct ordered live slots")
        return SensorMemory(self.samples[indices])

    def correct(self, current: np.ndarray, mode: str) -> tuple[np.ndarray, dict]:
        """Return a bounded field applied to current RGB, without other slots or the goal."""
        _validate(current)
        if (self.samples.dtype != np.uint8 or self.samples.shape != (len(current), 16, 16, 3)
                or mode not in MODES):
            raise ValueError("A camera record is required for each live slot")
        x = current[:, GRID[:, None], GRID]
        delta = self.samples.astype(np.int16)-x
        gap = np.abs(delta).max(axis=3)
        q1, q3 = np.quantile(gap[:, FIT], [.25, .75], axis=1)
        cap = np.minimum(32., 4*q3-3*q1)
        quiet = gap <= cap[:, None, None]
        fit, test = quiet & FIT, quiet & ~FIT
        nfit, ntest = (a.sum(axis=(1, 2)) for a in (fit, test))
        axis = basis(1 if mode == "flat" else 4)
        grid = axis[GRID]
        # Twice the even-square quadrature. Missing writes contribute zero.
        support = (2.*delta*fit[:, :, :, None]).transpose(0, 3, 1, 2)
        coef = grid.T@support@grid
        pred = (grid@coef@grid.T).transpose(0, 2, 3, 1)
        limit = cap[:, None, None, None]
        pred = np.clip(pred, -limit, limit)
        baseline = ((delta.astype(float)**2)*test[:, :, :, None]).sum((1, 2, 3))
        updated = (np.square(delta-pred)*test[:, :, :, None]).sum((1, 2, 3))
        on = (nfit >= 96) & (ntest >= 96) & (2*updated < baseline)
        out = current.copy()
        eligible_count = np.zeros(len(current), dtype=int)
        held_eligible = np.zeros(len(current), dtype=int)
        selected = np.flatnonzero(on)
        for i in selected:
            # No spatial replacement or extra render. Move each eligible
            # observed color by a small signed amount, retaining local edges.
            colors = x[i, fit[i]]
            eligible = ((current[i] >= colors.min(0)) & (current[i] <= colors.max(0))).all(2)
            eligible_count[i] = int(eligible.sum())
            held_eligible[i] = int((eligible[GRID[:, None], GRID] & test[i]).sum())
            field = (axis@coef[i]@axis.T).transpose(1, 2, 0)
            change = np.clip(field, -cap[i], cap[i])
            if mode == "negative":
                change = -change
            corrected = np.rint(current[i]+change).clip(0, 255).astype(np.uint8)
            out[i, eligible] = corrected[eligible]
        applied = self.samples.astype(float)-out[:, GRID[:, None], GRID]
        actual = (np.square(applied)*test[:, :, :, None]).sum((1, 2, 3))
        log = dict(fit=nfit.tolist(), test=ntest.tolist(), cap=cap.tolist(), coefficients=coef.tolist(),
                   applied=actual.tolist(), eligible=eligible_count.tolist(), held_eligible=held_eligible.tolist(),
                   raw=baseline.tolist(), calibrated=updated.tolist(), on=on.tolist(),
                   changed=(out != current).any(3).sum((1, 2)).tolist(),
                   max_change=np.abs(out.astype(np.int16)-current).max((1, 2, 3)).tolist())
        return out, log

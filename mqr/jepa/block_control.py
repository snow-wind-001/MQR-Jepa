"""Apply a single post-plan amplitude update in the physical command basis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .intact_blocks import revise

MODES = ("block_ring", "block_identity", "block_swap", "block_sum", "block_equal", "block_median")
MEDIAN = (-.13322980435470255, -.33477506391178374, -.3808160942652708,
          -.35183827675122575, -.2817050066637194)


@dataclass(frozen=True)
class CommandUpdate:
    """Full standardized plans and physical [B,5,5,2] commands before early termination."""
    plan: np.ndarray
    nominal: np.ndarray
    revised: np.ndarray
    alpha: np.ndarray
    angle: np.ndarray
    delta_energy: np.ndarray
    peak_rounding: float


def equal_energy(commands: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Project a [B,5] correction onto one scalar with equal physical perturbation energy."""
    if (commands.ndim != 4 or commands.shape[1:] != (5, 5, 2) or alpha.shape != commands.shape[:2]
            or not np.isfinite(commands).all() or not np.isfinite(alpha).all()):
        raise ValueError("Invalid energy inputs")
    mass = np.square(commands.astype(np.float64)).sum((2, 3))
    total = mass.sum(1)
    positive = (mass * alpha).sum(1) >= 0
    energy = (mass * alpha**2).sum(1)
    value = np.sqrt(np.divide(energy, total, where=total > 0, out=np.zeros_like(total)))
    return np.repeat(np.where(positive, value, -value)[:, None], 5, axis=1)


def adjust(mode: str, first: torch.Tensor | None, current: torch.Tensor | None,
           plan: np.ndarray, scaler) -> CommandUpdate:
    """Use the actual upstream scaler for both conversions, with one [5,10] plan per slot."""
    n = len(plan)
    if (mode not in MODES or not n or plan.shape != (n, 5, 10) or plan.dtype != np.float32
            or not np.isfinite(plan).all()):
        raise ValueError("Invalid mode or standardized plan")
    nominal = scaler.inverse_transform(plan.copy().reshape(-1, 2)).reshape(n, 5, 5, 2)
    if mode == "block_median":
        if first is not None or current is not None:
            raise ValueError("Fixed baseline does not accept predictions")
        angle = np.zeros(n)
        alpha = np.tile(MEDIAN, (n, 1))
    else:
        if current is None or (first is None) != (mode == "block_identity"):
            raise ValueError("Inconsistent history for this control")
        name = "ring" if mode == "block_equal" else mode.removeprefix("block_")
        # The identity control has only the nominal second plan's trajectory.
        result = revise(current if first is None else first, current, torch.from_numpy(nominal), name)
        angle = result.angle.numpy()
        alpha = result.corrections.numpy()
        if mode == "block_equal":
            alpha = equal_energy(nominal, alpha)
    physical = (nominal*(1.+alpha[:, :, None, None])).astype(np.float32)
    enc = scaler.transform(physical.copy().reshape(-1, 2)).reshape(n, 5, 10)
    enc[alpha == 0.] = plan[alpha == 0.]
    restored = scaler.inverse_transform(enc.copy().reshape(-1, 2)).reshape(physical.shape)
    if not np.isfinite(restored).all() or np.max(abs(alpha)) > .5+1.e-12:
        raise FloatingPointError("Invalid command revision")
    energy = np.square(restored.astype(float)-nominal).sum((1, 2, 3))
    return CommandUpdate(enc, nominal, restored, alpha, angle, energy, float(abs(restored-physical).max()))

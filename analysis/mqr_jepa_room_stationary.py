"""Independent projection with the exact fixed point for an already feasible axis.

The original bisection returns -2**-62 for zero requests, equal weights and
a zero target. Use the unique zero-cost solution instead. No changes to
the producer, tolerances, policy receipt, or submitted float32 requests.
"""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_room_response as audit

exp, check_calibration = audit.exp, audit.check_calibration
bisect = audit.project


def project(u: np.ndarray, target: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(u.astype(float), -1., 1.)
    stationary = z.sum(1) == np.clip(target, -25., 25.)
    out = bisect(u, target, w)
    return np.where(stationary[:, None], z.astype(u.dtype), out)


def validate(x: dict, scale: np.ndarray, fixed: float, saved: dict) -> dict:
    with patch.object(audit, "project", project):
        entry = audit.validate(x, scale, fixed, saved)
    return dict(**entry, reviewer=exp.sha(Path(__file__)))


if __name__ == "__main__":
    args = exp.options(True)
    exp.check(args.phase == "audit", "Only the proposal audit uses numerical projection")
    exp.run(args, sys.modules[__name__])

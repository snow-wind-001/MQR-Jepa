"""Diagnose command-quantization remnants in the measured-history control only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import check
from mqr.jepa import real_plan


# Each block contains two mean command coordinates followed by progress and speed.
# Commands 16 and 17 duplicate the FIFO in different units, before float32 rounding.
DUPLICATES = (16, 17)
KEEP = tuple(i for i in range(20) if i not in DUPLICATES)


def without_duplicates(features: np.ndarray) -> np.ndarray:
    """Remove the last two measured command means, retaining their visual measurements."""
    check(features.ndim == 2 and features.shape[1] == 20, "Expected five measured blocks")
    return features[:, KEEP].copy()


def matched_means(past: np.ndarray, independent: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Match the summation order of two duplicate means, checking the original means first."""
    final = torch.as_tensor(past, dtype=torch.float64, device=device)[:, -1]
    avg = final.reshape(len(past), 5, 2).mean(1).cpu().numpy()
    check(np.allclose(avg, independent[:, DUPLICATES], rtol=1.e-14, atol=1.e-14),
          "Unmatched command scaling")
    out = independent.copy()
    out[:, DUPLICATES] = avg
    return out


@dataclass(frozen=True)
class Projection:
    """A boundary immediately before the independent augmented least squares solve."""
    remove: np.ndarray
    weighted: np.ndarray
    ratios: list[float]
    gap: float


@torch.no_grad()
def measured_projection(u: np.ndarray, i: np.ndarray, extra: dict[str, np.ndarray],
                        independent: np.ndarray, weighted: np.ndarray,
                        device: str = "cuda:0") -> Projection:
    """Replay only the rounding-sensitive projection, checking it against the CPU design.

    Everything after this boundary, including the regression and the evaluation,
    stays independent of the submitting readout. No held commands are used here.
    """
    def value(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    labels = value(u)
    idx = torch.as_tensor(i, dtype=torch.int64, device=device)
    y, past = labels[idx], labels[idx-1, -5:]
    weights, _ = real_plan.influence(torch.cat((past, y), 1))
    root = weights.sqrt()[:, None]
    x = real_plan.design(y.mean(1), past)
    cols = [value(a) for a in extra.values()]
    slots = [a.shape[1] for a in cols]
    # Full width prevents a different reduction order in a two-column GEMM.
    z = torch.cat(cols, 1)
    a = torch.linalg.pinv(root*x, rtol=1.e-12)@(root*z)
    r = root*(z-x@a)
    name = list(extra).index("measured")
    remove = a.split(slots, 1)[name].cpu().numpy()
    residual = r.split(slots, 1)[name].cpu().numpy()
    raw = (root*cols[name]).cpu().numpy()
    ratios = np.linalg.norm(residual[:, DUPLICATES], axis=0)/np.linalg.norm(raw[:, DUPLICATES], axis=0)
    gap = max(float(np.max(np.abs(remove-independent))),
              float(np.max(np.abs(residual-weighted))))
    check(np.max(ratios) < 1.e-6 and gap < 1.e-9, "Unexpected measured projection or scale")
    return Projection(remove, residual, ratios.tolist(), gap)

"""Use real motion to update the slope of a frozen LeWM forecast in one episode.

The learning targets are visual changes from the completed first plan. Every
candidate of the next solve receives a private copy of the last memory; no
candidate changes either the memory or the fitted coefficient for another.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .erasure_memory import turn


METHODS = ("unchanged", "scalar", "current", "sum", "parallel", "ring", "swap", "removed")
MODES = ("scalar", "current", "sum", "parallel", "ring", "swap")


class Calibration(NamedTuple):
    state: torch.Tensor   # [N,10] final history before the second solve
    weights: torch.Tensor  # [N,21]
    held_gain: torch.Tensor  # [N] fifth-block gain predicted from blocks one through four
    errors: torch.Tensor  # [N,2] uncorrected, corrected squared error on the fifth block

    def subset(self, index) -> "Calibration":
        return Calibration(*(x[index] for x in self))


def origin(actions: torch.Tensor) -> torch.Tensor:
    h = torch.zeros_like(actions[:, 0])
    h[:, 0::2] = math.sqrt(2.)
    return h


def transition(state: torch.Tensor, angles: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in ("scalar", "current"):
        return state
    if mode == "sum":
        return state + angles
    inner = turn(state, angles[:, ::2])
    return turn(inner, angles[:, 1::2], shifted=mode != "parallel")


def features(actions: torch.Tensor, mode: str, start: torch.Tensor | None = None) -> tuple:
    """Causal features [N,5,21] from five normalized command blocks [N,5,10]."""
    if mode not in MODES or actions.ndim != 3 or actions.shape[1:] != (5, 10):
        raise ValueError("Expected a registered response and five planar command blocks")
    base = origin(actions)
    h = base if start is None else start
    if h.shape != base.shape:
        raise ValueError("One memory per candidate is required")
    x = actions.tanh()
    angles = .5 * x
    states = []
    for j in range(5):
        if j == 2 and mode == "swap":
            h = transition(transition(states[0], angles[:, 2], mode), angles[:, 1], mode)
        else:
            h = transition(h, angles[:, j], mode)
        states.append(h)
    memory = torch.stack(states, 1) - base[:, None]
    direct = torch.zeros_like(x) if mode == "scalar" else x
    inputs = torch.cat((torch.ones_like(x[:, :, :1]), direct / math.sqrt(10.),
                        memory / math.sqrt(10.)), -1)
    return inputs, h


def fit(x: torch.Tensor, expected: torch.Tensor, measured: torch.Tensor) -> torch.Tensor:
    """Fit one regularized scalar response to all visual coordinates per block."""
    if (expected.shape != measured.shape or expected.ndim != 3 or expected.size(-1) != 192
            or x.shape != (*expected.shape[:2], 21) or not x.size(1)):
        raise ValueError("Aligned nonempty features and visual increments are required")
    f, d, b = x.double(), expected.double(), measured.double()
    energy = d.square().sum(-1, keepdim=True)
    inner = (d * (b - d)).sum(-1, keepdim=True)
    ridge = energy.mean(1, keepdim=True).clamp_min(1.e-8)
    gram = f.transpose(1, 2) @ (energy * f)
    system = gram + ridge * torch.eye(f.size(-1), device=f.device, dtype=f.dtype)
    return torch.linalg.solve(system, f.transpose(1, 2) @ inner).squeeze(2).to(x.dtype)


def adjustment(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w[:, None]).sum(-1).clamp(-.5, .5)


def calibrate(actions: torch.Tensor, path: torch.Tensor, actual: torch.Tensor, mode: str) -> Calibration:
    """Input elite path [B,6,192] and the five actual camera responses [B,5,192]."""
    if (mode not in METHODS or path.shape != (len(actions), 6, 192)
            or actual.shape != (len(actions), 5, 192)):
        raise ValueError("One closed first segment per origin required")
    arm = "ring" if mode in ("unchanged", "removed") else mode
    x, h = features(actions, arm)
    expected = path.diff(dim=1)
    measured = torch.cat((path[:, :1], actual), 1).diff(dim=1)
    # Estimate the last block before opening its outcome.
    prior = fit(x[:, :4], expected[:, :4], measured[:, :4])
    query = x[:, 4:].clone()
    if mode == "removed":
        query[:, :, 11:] = 0.
    alpha = adjustment(query, prior)
    if mode == "unchanged":
        alpha.zero_()
    error = measured[:, 4] - expected[:, 4]
    values = torch.stack((error, error - alpha * expected[:, 4]), 1).square().mean(-1)
    weights = fit(x, expected, measured)
    return Calibration(h, weights, alpha[:, 0] + 1., values)


def endpoint(history: Calibration, actions: torch.Tensor, prediction: torch.Tensor,
             mode: str) -> torch.Tensor:
    """Correct only the endpoint, never the LeWM context or a real observed frame."""
    n = len(actions)
    if (mode not in METHODS or prediction.shape != (n, 6, 192) or actions.shape != (n, 5, 10)
            or history.state.shape != (1, 10) or history.weights.shape != (1, 21)):
        raise ValueError("One observed history and a batch of independent candidates required")
    if mode == "unchanged":
        return prediction[:, -1]
    arm = "ring" if mode == "removed" else mode
    x, _ = features(actions, arm, history.state.expand(n, -1))
    if mode == "removed":
        x = torch.cat((x[:, :, :11], torch.zeros_like(x[:, :, 11:])), -1)
    delta = adjustment(x, history.weights.expand(n, -1))
    return prediction[:, -1] + (delta.unsqueeze(-1) * prediction.diff(dim=1)).sum(1)

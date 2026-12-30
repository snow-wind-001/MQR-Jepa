"""Centered kernel readers for offline measurements in a fixed visual coordinate system."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .arrival_memory import aligned

KERNELS = ("linear", "quadratic", "rbf")
MODES = ("frame", "difference", "history")


def design(sequence: torch.Tensor, mode: str, previous: str = "own") -> torch.Tensor:
    """Read time 1..T of [N,T+1,D]. No command, state or future observation."""
    if (sequence.ndim != 3 or sequence.shape[1] < 2 or not sequence.is_floating_point()
            or mode not in MODES or previous not in ("own", "same", "wrong")
            or (previous == "wrong" and len(sequence) < 2) or (mode == "frame" and previous != "own")):
        raise ValueError("Invalid diagnostic prefix")
    current = sequence[:, 1:]
    if mode == "frame":
        return current
    past = sequence[:, :-1]
    if previous == "wrong":
        past = past.roll(1, 0)
    elif previous == "same":
        past = current
    delta = current-past
    return delta if mode == "difference" else torch.cat((current, delta), -1)


def gram(x: torch.Tensor, y: torch.Tensor, method: str) -> torch.Tensor:
    """Polynomial or radial kernel of standardized rows [N,D] and [M,D]."""
    if method not in KERNELS or x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not x.shape[1]:
        raise ValueError("Incompatible kernel or features")
    k = x@y.T/x.shape[1]
    if method == "linear":
        return k
    if method == "quadratic":
        return k+k.square()
    r = x.square().mean(1)[:, None]
    c = y.square().mean(1)[None, :]
    return (k-.5*(r+c)).clamp_max_(0.).exp_()


@dataclass(frozen=True)
class Probe:
    """Fit using only probe episodes. The test batch never defines centering statistics."""
    kernel: str
    mean: torch.Tensor
    std: torch.Tensor
    features: torch.Tensor
    location: torch.Tensor
    target_std: torch.Tensor
    kernel_offset: torch.Tensor
    coefficients: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: torch.Tensor, labels: torch.Tensor, method: str) -> Probe:
        """Labels [episodes,times,8]. Fit factual and episode-shifted controls together."""
        if (x.ndim != 3 or len(x) < 2 or x.dtype != torch.float64
                or labels.shape != (*x.shape[:2], 8) or not x.shape[1]):
            raise ValueError("A complete time series of aligned double precision targets is required")
        aligned(x, labels)
        inputs = x.flatten(0, 1)
        n, d = inputs.shape
        mean = inputs.mean(0)
        std = inputs.std(0, unbiased=False).clamp_min(1.e-10)
        u = (inputs-mean)/std
        k = gram(u, u, method)
        col = k.mean(0)
        offset = col-col.mean()
        k -= k.mean(1, keepdim=True)
        k -= offset[None, :]
        k.diagonal().add_(.01*n/d)
        location = labels.mean((0, 1))
        spread = labels.std((0, 1), unbiased=False).clamp_min(1.e-10)
        truth = (labels-location)/spread
        y = torch.cat((truth, truth.roll(1, 0)), 2).flatten(0, 1)
        coef = torch.cholesky_solve(y, torch.linalg.cholesky(k))
        if not coef.isfinite().all():
            raise ValueError("Invalid content readout")
        return cls(method, mean, std, u, location, spread, offset, coef)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, chunk: int = 384) -> torch.Tensor:
        """Return factual and wrong-label readouts [N,T,2,8] in original physical units."""
        if (x.ndim != 3 or x.shape[-1] != self.features.shape[1] or not x.numel()
                or x.dtype != self.features.dtype or x.device != self.features.device or chunk < 1):
            raise ValueError("Invalid measurement rows")
        result = []
        for rows in x.flatten(0, 1).split(chunk):
            k = gram((rows-self.mean)/self.std, self.features, self.kernel)
            k -= k.mean(1, keepdim=True)
            k -= self.kernel_offset[None, :]
            result.append(k@self.coefficients)
        output = torch.cat(result, 0).reshape(*x.shape[:2], 2, 8)
        return self.location+self.target_std*output

"""Robust source reference for online drift in filtered JEPA innovations.

The encoder and the dynamics predictor are fixed. Only a small auxiliary
regression is fit, using source predictions as targets. Query confirmation is
a separate intervention on the address router.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import torch

from .innovation_memory import AddressMemory, Decision, _rows


@dataclass(frozen=True)
class ResidualReference:
    """Map Z [T,D] to source-typical innovations U [T,K]."""

    z_mean: np.ndarray
    u_mean: np.ndarray
    linear: np.ndarray
    robust: np.ndarray

    @classmethod
    def fit(cls, z: np.ndarray, u: np.ndarray, *, device: str) -> "ResidualReference":
        """Use source rows after the initial frame, no episode metadata or labels."""
        z, u = _rows(z), _rows(u)
        if len(z) != len(u) or len(z) <= z.shape[1]:
            raise ValueError("Missing paired source observations")
        x = torch.as_tensor(z, device=device, dtype=torch.float64)
        y = torch.as_tensor(u, device=device, dtype=torch.float64)
        a, b = x.mean(0), y.mean(0)
        x, y = x - a, y - b
        w = torch.ones((len(z), 1), dtype=x.dtype, device=x.device)
        ridge = .05 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        for i in range(7):
            h = (w * x).T
            matrix = torch.linalg.solve(h @ x + ridge, h @ y)
            if i == 0:
                linear = matrix
            w = 1. / (1. + (x @ matrix - y).square().sum(dim=1, keepdim=True) / .05)
        return cls(*(v.cpu().numpy() for v in (a, b, linear, matrix)))

    def apply(self, z: np.ndarray, u: np.ndarray | None, method: str) -> np.ndarray:
        """Correct one episode. The output at t depends only on inputs up to t."""
        z = _rows(z, len(self.z_mean))
        if len(z) < 1:
            raise ValueError("Empty stream")
        if method in ("ols", "distilled"):
            w = self.linear if method == "ols" else self.robust
            out = (z - self.z_mean) @ w + self.u_mean
            out[0] = 0.
            return out
        if u is None or len(z) != len(u):
            raise ValueError("Need aligned live innovation stream")
        u = _rows(u, len(self.u_mean))
        if method == "raw":
            return u.copy()
        if method == "highpass":
            result = u.copy()
            bias = np.zeros_like(self.u_mean)
            for t in range(1, len(u)):
                result[t] = u[t] - bias
                bias += .25 * result[t]
            return result
        prior = self.apply(z, None, "distilled")
        deviation = u - prior
        if method == "instant":
            return u - .75 * deviation
        if method == "switch":
            return np.where(np.linalg.norm(deviation, axis=1, keepdims=True) > .25, prior, u)
        if method == "clip":
            return prior + deviation / np.maximum(1., np.linalg.norm(deviation, axis=1, keepdims=True) / .15)
        if method != "tracking":
            raise ValueError("Unrecognized correction")
        bias = np.zeros_like(self.u_mean)
        result = u.copy()
        for t in range(1, len(u)):
            bias += .75 * (deviation[t] - bias)
            result[t] = u[t] - bias
        return result

    def payload(self, method: str) -> int:
        """Persistent parameters plus the one live bias if present."""
        if method == "raw":
            return 0
        if method == "highpass":
            return self.u_mean.nbytes
        return (self.z_mean.nbytes + self.u_mean.nbytes + self.robust.nbytes
                + int(method == "tracking") * self.u_mean.nbytes)


class ConfirmedMemory(AddressMemory):
    """Require three matching novel addresses in the last 32 feedback events."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending: list[tuple[int, tuple[float, float]]] = []

    def fingerprint(self) -> str:
        return sha256((super().fingerprint() + repr(self.pending)).encode()).hexdigest()

    @property
    def payload(self) -> int:
        return super().payload + 24 * len(self.pending)

    def observe(self, decision: Decision, *, success: bool, delivered: bool) -> None:
        """A first novel query never changes the active set, even on success."""
        if decision.step != self.step:
            raise ValueError("Stale decision")
        self.pending = [p for p in self.pending if self.step - p[0] < 32]
        if decision.uid < 0 and np.linalg.norm(decision.address) > .99:
            q = np.asarray(decision.address)
            self.pending.append((self.step, decision.address))
            matches = [v for _, v in self.pending if q @ v >= self.match_cos]
            if len(matches) < 3:
                self.step += 1
                return
            self.pending = [p for p in self.pending if q @ p[1] < self.match_cos]
            center = np.sum(matches, axis=0)
            center /= np.linalg.norm(center)
            decision = replace(decision, address=tuple(map(float, center)))
        super().observe(decision, success=success, delivered=delivered)

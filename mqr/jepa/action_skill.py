"""Small action residuals for deployment on a frozen P1 neural MPC.

A route uses ten *observed* prediction errors. Support and test share no
feedback. Each residual modulates the state-dependent neural command and
learns velocity feedback. The phase head adds one SO(2) oscillator per skill.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

import numpy as np


def signature(errors: np.ndarray, mode: str = "ring") -> np.ndarray:
    """Map [batch,10,latent] innovations to a fixed-size routing key."""
    x = np.asarray(errors, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 10 or not np.isfinite(x).all():
        raise ValueError("Expected ten finite probe innovations")
    if mode == "mean":
        return x.mean(axis=1)
    if mode == "last":
        return x[:, -1].copy()
    if mode != "ring":
        raise ValueError("Unknown temporal key")
    # Two harmonic planes per latent coordinate. Equivalent to two Fourier bins.
    angle = 2 * np.pi * np.arange(1, 3)[None, :, None] / 10
    c, s = np.cos(angle), np.sin(angle)
    u = v = np.zeros((len(x), 2, x.shape[2]))
    for frame in x.transpose(1, 0, 2):
        u, v = c*u - s*v + frame[:, None], s*u + c*v
    return np.concatenate((u, v), axis=1).reshape(len(x), -1) / math.sqrt(10)


@dataclass(frozen=True)
class Head:
    """One immutable correction, with 4 constant or 8 time-varying coefficients."""
    mode: str
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        width = {"base": 0, "static": 4, "phase": 8, "decay": 8}.get(self.mode)
        if (not isinstance(self.weights, tuple) or len(self.weights) != width
                or not np.isfinite(self.weights).all()):
            raise ValueError("Invalid action readout")


BASE = Head("base", ())


@dataclass(frozen=True)
class Library:
    """One key per accepted response and an unchanged source fallback."""
    keys: tuple[tuple[float, ...], ...]
    heads: tuple[Head, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.keys, tuple) or not isinstance(self.heads, tuple)
                or any(not isinstance(k, tuple) for k in self.keys)
                or any(not isinstance(h, Head) for h in self.heads)):
            raise ValueError("Library requires immutable tuples of keys and heads")
        x = np.asarray(self.keys)
        if (not self.heads or self.heads[0] != BASE or len(self.keys) != len(self.heads)
                or x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()):
            raise ValueError("Expected aligned finite keys and a frozen source head")

    def extend(self, key: np.ndarray, head: Head) -> Library:
        return Library((*self.keys, tuple(map(float, key))), (*self.heads, head))

    def route(self, queries: np.ndarray) -> np.ndarray:
        """Closest previously observed response. No environment identity or scores."""
        q = np.asarray(queries)
        if q.ndim != 2 or q.shape[1] != len(self.keys[0]) or not np.isfinite(q).all():
            raise ValueError("Incompatible queries")
        return np.linalg.norm(q[:, None] - np.asarray(self.keys), axis=-1).argmin(1)

    def pack(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":"), allow_nan=False).encode()

    @classmethod
    def unpack(cls, data: bytes) -> Library:
        obj = json.loads(data)
        return cls(tuple(tuple(k) for k in obj["keys"]),
                   tuple(Head(h["mode"], tuple(h["weights"])) for h in obj["heads"]))


class ActionBatch:
    """Fresh temporal state per episode. A masked head is exactly the MPC."""
    def __init__(self, heads: list[Head]):
        self.weights = np.zeros((len(heads), 8))
        self.weights[:, 1] = 1.
        for i, head in enumerate(heads):
            self.weights[i, :len(head.weights)] = head.weights
        self.phase = np.array([h.mode == "phase" for h in heads])
        self.decay = np.array([h.mode == "decay" for h in heads])
        self.u = (self.phase | self.decay).astype(float)
        self.v = self.decay.astype(float)

    def step(self, mpc: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Modulate commands [B,2] using public scaled pusher velocities [B,2]."""
        if mpc.shape != (len(self.weights), 2) or obs.shape != (len(mpc), 16):
            raise ValueError("Expected P1 partial-state observations and batched commands")
        if not np.isfinite(mpc).all() or not np.isfinite(obs).all():
            raise ValueError("Non-finite control input")
        w = self.weights
        horizontal = np.exp(np.clip(w[:, 0] + w[:, 4]*self.u + w[:, 5]*self.v, -4., 1.5))
        lateral = w[:, 1] + w[:, 6]*self.u + w[:, 7]*self.v
        action = mpc * np.stack((horizontal, lateral), axis=1) - w[:, 2:4]*obs[:, 2:4]
        c, s = math.cos(math.pi/14), math.sin(math.pi/14)
        u, v = self.u, self.v
        self.u = np.where(self.phase, c*u - s*v, .95*u)
        self.v = np.where(self.phase, s*u + c*v, .70*v)
        return np.clip(action, -1., 1.).astype(np.float32)


class Search:
    """Cross-entropy updates from one executed episode per sampled policy."""
    def __init__(self, mode: str, seed: int):
        if mode not in ("static", "decay", "phase"):
            raise ValueError("Unsupported proposal family")
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.mean = np.array([0., 1., 0., 0., 0., 0., 0., 0.])
        self.spread = np.array([1.35, 1.3, .9, .7, .55, .55, .4, .4])
        self.pending: np.ndarray | None = None

    def _head(self, row: np.ndarray) -> Head:
        return Head(self.mode, tuple(map(float, row[:4 if self.mode == "static" else 8])))

    def propose(self, count: int) -> list[Head]:
        """Lock proposals before observing the next outcomes."""
        if self.pending is not None or count < 4 or count % 2:
            raise ValueError("Need a settled learner and an even batch of at least four")
        noise = self.rng.normal(size=(count // 2, 8))
        self.pending = self.mean + np.vstack((noise, -noise)) * self.spread
        return [self._head(row) for row in self.pending]

    def update(self, utility: np.ndarray) -> Head:
        """Fit only to completed trials. Equal returns provide no selection signal."""
        if self.pending is None or utility.shape != (len(self.pending),) or not np.isfinite(utility).all():
            raise ValueError("Missing or invalid episode feedback")
        cut = np.sort(utility)[-max(2, len(utility)//4)]
        elite = self.pending[utility >= cut]
        if len(elite) < len(utility):
            self.mean = .2*self.mean + .8*elite.mean(axis=0)
            self.spread = .35*self.spread + .65*elite.std(axis=0)
        self.pending = None
        return self._head(self.mean)

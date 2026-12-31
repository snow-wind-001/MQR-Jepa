"""Online search priors from completed PushT requests, with no future actions.

The unforced part of the streaming transform is orthogonal. Inputs add
energy. Its final projection is exactly DCT-II, so this is also realizable
by buffering the commands and taking their transform after termination.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .command_spectrum import LENGTH

ADAPTIVE = ("online", "unfiltered", "reordered")
STATIC = ("original", "spectrum", "smooth")
ARMS = STATIC + ADAPTIVE
PSEUDOCOUNT = 25


def smooth_power() -> np.ndarray:
    """Diagonal DCT variances for a fixed, stationary AR(1) with correlation .85."""
    t = np.arange(LENGTH)
    matrix = np.cos(np.pi / LENGTH * t[:, None] * (t[None, :] + .5)) * np.sqrt(2. / LENGTH)
    matrix[0] /= np.sqrt(2.)
    covariance = .85 ** np.abs(t[:, None] - t[None, :])
    return ((matrix @ covariance) * matrix).sum(1)


class Resonators:
    """Twenty-five real rotation planes per motor. Each insert takes [N,2]."""

    def __init__(self, count: int) -> None:
        if count < 1:
            raise ValueError("An empty batch has no commands")
        self.state = np.zeros((count, 2, LENGTH, 2))
        self.frequency = np.arange(LENGTH) * (np.pi / LENGTH)
        self.cos, self.sin = np.cos(self.frequency), np.sin(self.frequency)
        self.step = 0

    def insert(self, command: np.ndarray) -> None:
        """Add a signed command to the real component then advance all phases."""
        if (self.step >= LENGTH or command.shape != self.state.shape[:2]
                or not np.isfinite(command).all()):
            raise ValueError("Expected one finite observation for each motor")
        a = self.state[..., 0] + command[..., None]
        b = self.state[..., 1]
        self.state[..., 0] = self.cos * a - self.sin * b
        self.state[..., 1] = self.sin * a + self.cos * b
        self.step += 1

    def project(self) -> np.ndarray:
        """Return orthonormal coefficients [N,2,25] after exactly 25 updates."""
        if self.step != LENGTH:
            raise ValueError("Complete the interval, including zero writes after stopping")
        phase = (LENGTH + .5) * self.frequency
        result = self.state[..., 0] * np.cos(phase) + self.state[..., 1] * np.sin(phase)
        result *= np.sqrt(2. / LENGTH)
        result[..., 0] /= np.sqrt(2.)
        return result


def requests(sent: np.ndarray, alive: np.ndarray, hit: np.ndarray,
             scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take only [T<=25,N,2] actual requests and first-stage success flags."""
    if (sent.ndim != 3 or sent.shape[-1] != 2 or not 0 < len(sent) <= LENGTH
            or sent.shape[:2] != alive.shape or hit.shape != alive.shape
            or alive.dtype != bool or hit.dtype != bool or not alive[0].all()
            or (hit & ~alive).any() or not np.array_equal(alive[1:], alive[:-1] & ~hit[:-1])
            or (len(sent) < LENGTH and not hit.any(0).all())
            or scales.shape != (2, 2) or not np.isfinite(scales).all()
            or (scales[1] <= 0).any() or not np.isfinite(sent[alive]).all()):
        raise ValueError("Unsynchronized live actions or incomplete first-stage feedback")
    u = np.zeros((LENGTH, sent.shape[1], 2))
    allowed = u[:len(sent)]
    allowed[alive] = (sent[alive].astype(float) - scales[0]) / scales[1]
    return u.transpose(1, 0, 2), hit.any(0)


def shuffled(u: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Preserve endpoints, internal multiset and padding, permute the live interior."""
    if (u.shape != (len(lengths), LENGTH, 2) or lengths.dtype.kind not in "iu"
            or (lengths < 1).any() or (lengths > LENGTH).any()):
        raise ValueError("Invalid prefix lengths")
    out = u.copy()
    for j, n in enumerate(lengths):
        if n > 3:
            interior = np.arange(1, n-1)
            order = np.r_[interior[interior%2 == 0], interior[interior%2 == 1]]
            out[j, 1:n-1] = u[j, order]
    return out


@dataclass(frozen=True)
class Memory:
    """Persist just a vector of 25 summed powers and an integer sample mass."""
    total: np.ndarray
    count: int

    def __post_init__(self) -> None:
        if (self.total.shape != (LENGTH,) or self.count < PSEUDOCOUNT
                or not np.isfinite(self.total).all() or (self.total < 0).any()
                or not np.isclose(self.total.sum(), self.count * LENGTH, rtol=1.e-12)):
            raise ValueError("Invalid search memory")
        self.total.setflags(write=False)

    @classmethod
    def initial(cls) -> Memory:
        return cls(smooth_power() * PSEUDOCOUNT, PSEUDOCOUNT)

    @property
    def power(self) -> np.ndarray:
        return self.total / self.count

    def learn(self, name: str, sent: np.ndarray, alive: np.ndarray, hit: np.ndarray,
              scales: np.ndarray) -> Memory:
        """Read one completed first-stage batch. No plans, goals or late outcomes."""
        if name not in ADAPTIVE:
            raise ValueError("Only the registered adaptive methods can update")
        u, early = requests(sent, alive, hit, scales)
        if name == "reordered":
            u = shuffled(u, alive.sum(0))
        h = Resonators(len(u))
        for x in u.transpose(1, 0, 2):
            h.insert(x)
        energy = (h.project()**2).sum(1)
        total = energy.sum(1)
        keep = (total > 0.) & (early | (name == "unfiltered"))
        updates = LENGTH * energy[keep] / total[keep, None]
        return Memory(self.total + updates.sum(0), self.count + int(keep.sum()))

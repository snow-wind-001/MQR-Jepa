"""Bound the region in which a new action correction can override prior skills."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import numpy as np

from mqr.jepa.action_skill import BASE, Head, Library


def _region(samples: np.ndarray) -> tuple[tuple[float, ...], float]:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected non-empty finite support [N, D]")
    mean = x.mean(0)
    return tuple(mean.tolist()), float(np.linalg.norm(x - mean, axis=1).max())


@dataclass(frozen=True)
class LocalLibrary:
    """Immutable nearest-centre policy with per-skill support radii.

    The source always competes. Extending the bank cannot affect the routing
    of a query outside the new ball. Overlaps still need empirical validation.
    """
    keys: tuple[tuple[float, ...], ...]
    heads: tuple[Head, ...]
    radii: tuple[float, ...]

    def __post_init__(self) -> None:
        Library(self.keys, self.heads)
        if (not isinstance(self.radii, tuple) or len(self.radii) != len(self.keys)
                or any(not isinstance(r, (int, float)) or not np.isfinite(r) or r < 0
                       for r in self.radii) or self.radii[0] != 0):
            raise ValueError("Expected one finite radius per key and a zero source sentinel")

    @classmethod
    def from_reference(cls, x: np.ndarray) -> LocalLibrary:
        key, _ = _region(x)
        return cls((key,), (BASE,), (0.,))

    def extend(self, x: np.ndarray, head: Head) -> LocalLibrary:
        """Fit a new region from support probes only, without moving older keys."""
        key, radius = _region(x)
        return LocalLibrary((*self.keys, key), (*self.heads, head), (*self.radii, radius))

    def route(self, queries: np.ndarray) -> np.ndarray:
        """Return one index per query [B,D], with stable earliest-key ties."""
        q = np.asarray(queries, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != len(self.keys[0]) or not np.isfinite(q).all():
            raise ValueError("Incompatible queries")
        d = np.linalg.norm(q[:, None] - np.asarray(self.keys), axis=-1)
        d[:, 1:] = np.where(d[:, 1:] <= self.radii[1:], d[:, 1:], np.inf)
        return d.argmin(1)

    def pack(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":"), allow_nan=False).encode()

    @classmethod
    def unpack(cls, data: bytes) -> LocalLibrary:
        core = Library.unpack(data)
        return cls(core.keys, core.heads, tuple(json.loads(data)["radii"]))

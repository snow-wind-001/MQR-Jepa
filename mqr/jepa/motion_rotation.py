"""Fit a common JEPA motion readout about the actual start of each plan.

All visual vectors are rows. Statistics live in float64 and are updated only
from the observed prefix, never a padded row or a future evaluation batch.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


NAMES = ("frozen", "adaptive", "full", "strong_prior", "one", "four", "inverse",
         "anchored", "adjacent", "reverse", "scalar", "ridge")
ROTATIONS = NAMES[:-2]


def _square(x: torch.Tensor) -> None:
    if (x.ndim != 2 or x.shape[0] != x.shape[1] or not len(x)
            or not x.is_floating_point() or not torch.isfinite(x).all()):
        raise ValueError("Expected a finite real square matrix")


@dataclass(frozen=True)
class Planes:
    """Orthonormal [D,K] column pairs and K nonnegative skew frequencies."""
    a: torch.Tensor
    b: torch.Tensor
    frequency: torch.Tensor

    @classmethod
    def from_cross(cls, cross: torch.Tensor) -> Planes:
        """Extract the positive half of the Hermitian spectrum of i(C-C^T)/2."""
        _square(cross)
        x = cross.double()
        values, vectors = torch.linalg.eigh(.5j*(x-x.T))
        cutoff = 128*len(x)*torch.finfo(x.dtype).eps*x.norm()
        mask = values > cutoff
        modes = vectors[:, mask].flip(1)*math.sqrt(2.)
        return cls(modes.real, modes.imag, values[mask].flip(0))

    def required(self, fraction: float = .95) -> int:
        """Keep ties at the selected frequency, including in a degenerate subspace."""
        if not 0. < fraction <= 1.:
            raise ValueError("Expected a retained fraction in (0,1]")
        if not len(self.frequency):
            return 0
        power = self.frequency.square().cumsum(0)
        i = int((power < power[-1]*fraction).sum())
        return int((self.frequency >= self.frequency[i]*(1.-1.e-10)).sum())

    def matrix(self, cross: torch.Tensor, limit: int | None = None) -> torch.Tensor:
        """SO(D) matrix for the selected orthogonal planes, evaluated on the right."""
        _square(cross)
        if cross.device != self.a.device or len(cross) != len(self.a):
            raise ValueError("Basis must match the matrix device and size")
        if limit is not None and (not isinstance(limit, int) or limit < 0):
            raise ValueError("Expected a nonnegative plane count")
        k = self.required() if limit is None else limit
        u, v = self.a[:, :k], self.b[:, :k]
        x = cross.double()
        cu, cv = x@u, x@v
        angle = torch.atan2((v*cu-u*cv).sum(0), (u*cu+v*cv).sum(0))
        c, s = angle.cos()-1., angle.sin()
        return (torch.eye(len(x), device=x.device, dtype=x.dtype)
                + (u*c+v*s)@u.T + (v*c-u*s)@v.T)


def procrustes(cross: torch.Tensor) -> torch.Tensor:
    """Maximize the Frobenius product with C over SO(D), excluding reflections."""
    _square(cross)
    u, _, vt = torch.linalg.svd(cross.double(), full_matrices=False)
    sign = torch.linalg.slogdet(u@vt).sign
    return u[:, :-1]@vt[:-1] + sign*u[:, -1:]@vt[-1:]


class MotionReadout:
    """Accumulate displacement and step-pair statistics with a shared query budget."""

    def __init__(self, width: int, device: torch.device | str) -> None:
        if not isinstance(width, int) or width < 1:
            raise ValueError("Expected a positive visual width")
        self.eye = torch.eye(width, dtype=torch.float64, device=device)
        # Two geometries, each with Gram, aligned cross and within-prefix reversed cross.
        self.stats = self.eye.new_zeros(2, 3, width, width)
        self.count = 0

    @torch.no_grad()
    def observe(self, start: torch.Tensor, path: torch.Tensor, observed: torch.Tensor,
                valid: torch.Tensor) -> None:
        """Commit a completed batch [N,T,D] using only its [N,T] true prefixes."""
        if (path.ndim != 3 or path.shape[-1] != len(self.eye) or not path.shape[1]
                or observed.shape != path.shape or start.shape != path[:, 0].shape
                or valid.shape != path.shape[:2] or valid.dtype != torch.bool
                or any(v.device != self.eye.device for v in (start, path, observed, valid))
                or any(not v.is_floating_point() for v in (start, path, observed))
                or (valid[:, 1:] & ~valid[:, :-1]).any()):
            raise ValueError("Expected time-ordered matching prefix arrays")
        i, t = valid.nonzero(as_tuple=True)
        if not len(i):
            return
        z = start[i].double()
        x, y = path[i, t].double()-z, observed[i, t].double()-z
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Non-finite observed displacement")
        # Each prefix includes its own first step. Invalid positions never enter a difference.
        x0 = torch.where((t > 0)[:, None], x.roll(1, 0), 0.)
        y0 = torch.where((t > 0)[:, None], y.roll(1, 0), 0.)
        xx, yy = torch.stack((x, x-x0)), torch.stack((y, y-y0))
        reverse = torch.arange(len(i), device=i.device)+valid.sum(1)[i]-1-2*t
        left = xx.transpose(1, 2)
        stats = torch.stack((left@xx, left@yy, left@yy[:, reverse]), dim=1)
        if not torch.isfinite(stats).all():
            raise ValueError("Non-finite support statistic")
        self.stats.add_(stats)
        self.count += len(i)

    @torch.no_grad()
    def matrices(self) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        """Read without changing support state. Return all controls and plane counts."""
        eye = self.eye
        mass = self.stats[:, 0].diagonal(dim1=1, dim2=2).sum(1)
        unit = self.stats/torch.where(mass > 0., mass, 1.)[:, None, None, None]
        g, c, r = unit.mean(0)
        prior = eye/len(eye)
        if not self.count or not (mass > 0.).any():
            return ({m: eye.clone() for m in NAMES}, {m: 0 for m in ("adaptive", "anchored", "adjacent", "reverse")})
        basis = Planes.from_cross(c)
        rotate = basis.matrix(c+prior)
        maps = dict(frozen=eye.clone(), adaptive=rotate, full=procrustes(c+prior),
                    strong_prior=basis.matrix(c+10.*prior), one=basis.matrix(c+prior, 1),
                    four=basis.matrix(c+prior, 4), inverse=rotate.T)
        counts = {"adaptive": basis.required()}
        for mode, cross in (("anchored", unit[0, 1]), ("adjacent", unit[1, 1]), ("reverse", r)):
            alt = Planes.from_cross(cross)
            maps[mode] = alt.matrix(cross+prior)
            counts[mode] = alt.required()
        maps["scalar"] = eye*((c+prior).trace()/(g+prior).trace())
        maps["ridge"] = torch.linalg.solve(g+prior, c+prior)
        return maps, counts


def transform(start: torch.Tensor, path: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a shared right action to [N,T,D] positions about their [N,D] starts."""
    if (path.ndim != 3 or not path.shape[1] or start.shape != path[:, 0].shape
            or matrix.shape != (path.shape[2], path.shape[2])
            or start.dtype != path.dtype or not path.is_floating_point()
            or not matrix.is_floating_point() or path.device != matrix.device
            or start.device != path.device):
        raise ValueError("Expected an aligned real trajectory and square map")
    z = start[:, None].double()
    return (z + (path.double()-z)@matrix.double()).to(path)

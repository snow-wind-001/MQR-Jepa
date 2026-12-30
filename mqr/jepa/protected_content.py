"""Distance- and spectrum-controlled JEPA image projection, relative to a supplied feature map."""
from __future__ import annotations

from math import asin

import numpy as np
import torch
from torch import nn

from .zero_fusion import apply_cyclic_givens


class ProtectedContent(nn.Module):
    """Map [...,D] to [...,D]. A bounded residual preserves at least 1-rho of each distance.

    The guarantee is for two inputs processed by the same parameters. It does not
    recover distinctions missing upstream. The free-gain control is uncertified.
    """

    def __init__(self, width: int = 192, *, rho: float = .25, bounded: bool = True):
        super().__init__()
        if not isinstance(width,int) or width<2 or width%2 or not 0. <= rho < 1.:
            raise ValueError("Expected a positive even width and 0 <= rho < 1")
        self.width,self.rho,self.bounded = width,float(rho),bounded
        self.angle = nn.Parameter(torch.zeros(2,width))
        self.gain = nn.Parameter(torch.zeros(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def slopes(self) -> torch.Tensor:
        """Diagonal of the nonexpanding middle layer in bounded mode."""
        return self.gain.tanh() if self.bounded else self.gain

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        if (x.ndim<1 or x.size(-1)!=self.width or x.device!=self.gain.device
                or x.dtype!=self.gain.dtype or x.dtype not in (torch.float32,torch.float64)):
            raise ValueError("Use the projector's floating dtype, device and last dimension")
        # Fixed permutations are structural, never read from mutable checkpoints.
        y = x.reshape(-1,2,self.width//2).transpose(1,2).reshape(-1,self.width)
        a,b = self.angle.unbind(0)
        u = apply_cyclic_givens(y,*a.chunk(2))
        v = self.slopes()*((u+self.bias).tanh()-self.bias.tanh())
        w = apply_cyclic_givens(v,*b.chunk(2))
        return self.rho*w.reshape(-1,self.width//2,2).transpose(1,2).reshape_as(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x+self.residual(x)

    def inverse(self, z: torch.Tensor, iterations: int = 20) -> torch.Tensor:
        """Contraction iteration. Starting at z gives error <= rho**iterations times initial error."""
        if not self.bounded or not isinstance(iterations,int) or iterations<0:
            raise ValueError("Inversion requires a bounded projector and nonnegative iteration count")
        x = z
        for _ in range(iterations):
            x = z-self.residual(x)
        return x


def spectrum(x: np.ndarray) -> np.ndarray:
    """Normalized squared singular values after the caller's chosen centering or differencing."""
    x = np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError("Require a finite nonempty feature matrix")
    maximum = np.max(np.abs(x))
    if maximum==0.:
        raise ValueError("No input variation to protect")
    y = x/maximum
    covariance = y.T@y if y.shape[0]>=y.shape[1] else y@y.T
    energy = np.linalg.eigvalsh(covariance)[::-1].clip(0.)
    return energy/energy.sum()


def entropy_rank(values: np.ndarray) -> float:
    """Effective rank of a normalized covariance spectrum, with zero masses omitted."""
    v = np.asarray(values,dtype=np.float64)
    if (v.ndim!=1 or not np.isfinite(v).all() or np.any(v<0.)
            or abs(v.sum()-1.)>1.e-10):
        raise ValueError("Expected a probability vector")
    nonzero = v[v>0.]
    return float(np.exp(-(nonzero*np.log(nonzero)).sum()))


def envelope(values: np.ndarray, rho: float) -> tuple[np.ndarray,float]:
    """Upper bounds on all spectral cumulative fractions and a lower bound on entropy rank.

    The output matrix may move by at most rho times the input Frobenius norm.
    This includes a shared projection of centered points or a stack of pair
    differences, with no additional centering of the differences.
    """
    v = np.asarray(values,dtype=np.float64)
    entropy_rank(v)
    if not 0.<=rho<1. or np.any(np.diff(v)>1.e-12):
        raise ValueError("Expected decreasing spectrum and a relative error below one")
    cumulative = np.cumsum(v).clip(0.,1.)
    angle = np.maximum(0.,np.arccos(np.sqrt(cumulative))-asin(rho))
    upper = np.maximum.accumulate(np.cos(angle)**2).clip(0.,1.)
    upper[-1] = 1.
    majorant = np.sort(np.diff(np.r_[0.,upper]))[::-1]
    return upper,entropy_rank(majorant)

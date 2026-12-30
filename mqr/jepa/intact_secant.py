"""A single transition defines one bounded response direction per E1 slot."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .intact_frame import FrameConfig, advance


SECANTS = ("ring", "swap", "sum", "endpoint", "opposite")


@dataclass(frozen=True)
class BoundedSecant:
    """Represent Q = I + residual key^T on [B,D] displacements, not positions."""

    residual: torch.Tensor
    key: torch.Tensor

    @classmethod
    def fit(cls, displacement: torch.Tensor, error: torch.Tensor, frame: torch.Tensor | None = None,
            gain: float = .5, limit: float = .35) -> BoundedSecant:
        """Fit a rank-one update from one [B,D] displacement and endpoint error.

        Optional [B,D,A] visible frame U changes the response away from the
        observed direction. M = I + U U^T / ||U||_F^2 is positive definite.
        k = M d / (d^T M d) has k^T d = 1 for a nonzero displacement. Bound
        the update's operator norm by reducing its gain independently per slot.
        """
        d = displacement
        if (d.ndim != 2 or error.shape != d.shape or not d.is_floating_point() or error.device != d.device
                or error.dtype != d.dtype or not -1. <= gain <= 1. or not 0. < limit < 1.
                or not torch.isfinite(d).all() or not torch.isfinite(error).all()):
            raise ValueError("Require finite, matched displacements and a subunit bound")
        weighted = d
        if frame is not None:
            if (frame.ndim != 3 or frame.shape[:2] != d.shape or frame.device != d.device
                    or frame.dtype != d.dtype or not torch.isfinite(frame).all()):
                raise ValueError("Mismatched visible basis")
            energy = frame.square().sum((1,2))[:,None]
            coordinates = (frame*d[:,:,None]).sum(1)
            weighted = d+(frame*coordinates[:,None]).sum(2)/energy.clamp_min(1e-10)
        den = (d*weighted).sum(1,keepdim=True)
        key = torch.where(d.norm(dim=1,keepdim=True)>1e-5, weighted/den.clamp_min(1e-10), 0.)
        update = gain*error
        magnitude = key.norm(dim=1,keepdim=True)*update.norm(dim=1,keepdim=True)
        return cls(update*(limit/magnitude.clamp_min(limit)), key)

    def magnitude(self) -> torch.Tensor:
        return self.residual.norm(dim=-1)*self.key.norm(dim=-1)

    def apply(self, x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Apply Q or its Sherman–Morrison inverse without forming a dense matrix."""
        if x.shape != self.key.shape:
            raise ValueError("Unexpected response direction")
        scale = (self.key*x).sum(-1,keepdim=True)
        if inverse:
            scale = -scale/(1.+(self.key*self.residual).sum(-1,keepdim=True))
        return x + scale*self.residual


@torch.no_grad()
def two_view_update(start: torch.Tensor, imagined: torch.Tensor, commands: torch.Tensor,
                    actual: torch.Tensor, mode: str) -> BoundedSecant:
    """Use [B,5,D] predictions, [B,5,A] block means and two [B,D] observations."""
    if (mode not in SECANTS or start.ndim != 2 or actual.shape != start.shape
            or imagined.shape != (len(start),5,start.size(-1))
            or commands.ndim != 3 or commands.shape[:2] != imagined.shape[:2]
            or commands.shape[-1] not in (2,3)
            or any(v.device != start.device or v.dtype != start.dtype or not torch.isfinite(v).all()
                   for v in (start, imagined, commands, actual))):
        raise ValueError("Incorrect two-view sample")
    displacement = imagined[:, -1]-start
    error = actual-imagined[:, -1]
    if mode == "endpoint":
        return BoundedSecant.fit(displacement, error)
    width = commands.size(-1)
    frame = start.new_zeros(len(start), start.size(1)+width, width)
    frame[:, -width:] = torch.eye(width,device=start.device,dtype=start.dtype)
    steps = torch.cat([start[:,None],imagined],1).diff(dim=1)
    cfg = FrameConfig("frame_sum" if mode == "sum" else "frame_ring")
    for i in ([0,2,1,3,4] if mode == "swap" else range(5)):
        frame = advance(frame, steps[:,i], commands[:,i], cfg)
    return BoundedSecant.fit(displacement, error, frame[:,:-width], -.5 if mode == "opposite" else .5)

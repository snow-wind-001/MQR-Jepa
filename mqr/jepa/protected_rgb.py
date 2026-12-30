"""Use a bounded, trainable map of observed low-frequency pixels in an INTACT world model."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .protected_content import ProtectedContent
from .spatial_training import Projection


@dataclass(frozen=True)
class Recipe:
    image: str
    memory: str


RECIPES = {
    "fixed": Recipe("fixed","frozen"),
    "fixed_ring": Recipe("fixed","ring"),
    "bounded": Recipe("bounded","frozen"),
    "bounded_gru": Recipe("bounded","gru"),
    "bounded_instant": Recipe("bounded","instant"),
    "diagonal_ring": Recipe("diagonal","ring"),
    "free_ring": Recipe("free","ring"),
    "bounded_ring": Recipe("bounded","ring"),
}
PRIMARY = "bounded_ring"
RHO = .25


class CosineEncoder(nn.Module):
    """Fixed 3 x 8 x 8 image code from normalized [B,3,224,224] byte-origin inputs.

    This is an explicit low-pass front end. The learned projection that follows
    it cannot reverse subsampling. The integer block sums match unprocessed RGB.
    """

    def __init__(self, center: np.ndarray, denominator: np.ndarray, mean: tuple, std: tuple):
        super().__init__()
        if (np.shape(center)!=(192,) or np.shape(denominator)!=(192,)
                or np.shape(mean)!=(3,) or np.shape(std)!=(3,)
                or any(not np.isfinite(x).all() for x in (center,denominator,mean,std))
                or not (np.asarray(denominator)>0.).all() or not (np.asarray(std)>0.).all()):
            raise ValueError("Invalid low-frequency coordinates or RGB normalization")
        self.register_buffer("center",torch.tensor(center,dtype=torch.float64))
        self.register_buffer("denominator",torch.tensor(denominator,dtype=torch.float64))
        self.register_buffer("mean",torch.tensor(mean,dtype=torch.float32)[None,:,None,None])
        self.register_buffer("std",torch.tensor(std,dtype=torch.float32)[None,:,None,None])
        q = np.cos((np.arange(16)[:,None]+.5)*np.pi*np.arange(8)/16.)/np.sqrt(8.)
        q[:,0] /= np.sqrt(2.)
        self.register_buffer("basis",torch.from_numpy(q))

    def forward(self, pixels: torch.Tensor, **kwargs) -> SimpleNamespace:
        if (pixels.ndim!=4 or pixels.shape[1:]!=(3,224,224) or not len(pixels)
                or pixels.dtype!=torch.float32 or pixels.device!=self.mean.device
                or self.basis.dtype!=torch.float64):
            raise ValueError("Expected normalized FP32 images at the training resolution")
        with torch.autocast(pixels.device.type,enabled=False):
            source = (pixels*self.std+self.mean)*255.
            byte = source.round()
            if not torch.all((source-byte).abs()<=1.e-4) or byte.min()<0 or byte.max()>255:
                raise ValueError("Require exact normalized uint8 pixels")
            blocks = byte.reshape(len(byte),3,16,14,16,14).sum((3,5),dtype=torch.int32)
            code = self.basis.T@(blocks.double()/(14*14*255.))@self.basis
            h = ((code.flatten(1)-self.center)/self.denominator).float()
        return SimpleNamespace(last_hidden_state=h[:,None])


def configure(model: nn.Module, recipe: Recipe, encoder: CosineEncoder) -> None:
    """Replace only image encoding and the two projections. Keep JEPA predictor and actor."""
    if recipe not in RECIPES.values() or model.predict_residual or not isinstance(encoder,CosineEncoder):
        raise ValueError("Expected an untouched INTACT model and a registered recipe")
    device = next(model.parameters()).device
    model.encoder = encoder.to(device)
    if recipe.image=="fixed":
        model.projector = nn.Identity()
    else:
        head = ProtectedContent(192,rho=RHO,bounded=recipe.image!="free").to(device)
        head.angle.requires_grad_(recipe.image!="diagonal")
        model.projector = head
    model.pred_proj = Projection(model.pred_proj,False)
    model.predict_residual = True


@torch.no_grad()
def bound_at_snapshot(projector: nn.Module) -> dict:
    """A free slope can still give a conditional contraction guarantee at a frozen snapshot."""
    if isinstance(projector,nn.Identity):
        return dict(slope=0.,radius=0.,theoretical=0.)
    if not isinstance(projector,ProtectedContent):
        raise TypeError("Unknown protected image projection")
    slopes = torch.tanh(projector.gain.double()) if projector.bounded else projector.gain.double()
    maximum = float(slopes.abs().max())
    return dict(slope=maximum,radius=projector.rho*maximum,
                theoretical=projector.rho if projector.bounded else None)

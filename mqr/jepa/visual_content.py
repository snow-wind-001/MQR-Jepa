"""Fixed low-frequency image targets and memory corrections for trainable JEPA encoders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .predictive_memory import MotionMemory


def image_code(rgb: np.ndarray) -> np.ndarray:
    """Map [...,224,224,3] uint8 RGB to [...,192] orthonormal low-frequency coefficients."""
    if rgb.ndim<4 or rgb.shape[-3:]!=(224,224,3) or rgb.dtype!=np.uint8:
        raise ValueError("Expected batches of 224-pixel RGB images")
    grid = rgb.reshape(-1,16,14,16,14,3).mean((2,4)).transpose(0,3,1,2)/255.
    basis = np.cos((np.arange(16)[:,None]+.5)*np.pi*np.arange(8)/16.)/np.sqrt(8.)
    basis[:,0] /= np.sqrt(2.)
    return (basis.T@grid@basis).reshape(*rgb.shape[:-3],192)


@dataclass(frozen=True)
class ImageScale:
    """Center and scale are fitted on training images only. No learned representation enters."""
    center: np.ndarray
    denominator: np.ndarray

    @classmethod
    def fit(cls, code: np.ndarray) -> ImageScale:
        if code.ndim<2 or not code.size or code.shape[-1]!=192 or not np.isfinite(code).all():
            raise ValueError("Expected finite image coefficients")
        x = code.astype(float).reshape(-1,192)
        var = x.var(0)
        if var.mean()<1.e-16:
            raise ValueError("No measurable training-image variation")
        weight = np.sqrt(var+.01*var.mean())
        rms = np.sqrt((var/weight**2).mean())
        return cls(x.mean(0),weight*rms)

    def transform(self, code: np.ndarray) -> np.ndarray:
        if code.shape[-1]!=192 or not np.isfinite(code).all():
            raise ValueError("Mismatched RGB coordinates")
        return ((code-self.center)/self.denominator).astype(np.float32)


def image_losses(h: torch.Tensor, z: torch.Tensor, p: torch.Tensor,
                 target: torch.Tensor) -> dict[str,torch.Tensor]:
    """Read [B,T,D] real-image targets for losses only. The target never follows a student."""
    if h.ndim!=3 or z.shape!=h.shape or z.size(1)<2 or p.shape!=z[:,1:].shape or target.shape!=z.shape:
        raise ValueError("Missing adjacent transition or visual target")
    h,z,p = (x.float() for x in (h,z,p))
    anchor = target.detach().float()
    return dict(encoder=(h-anchor).square().mean(),projector=(z-anchor).square().mean(),
                motion=(p-z[:,:-1]-anchor.diff(dim=1)).square().mean())


def adjacent(net: MotionMemory, z: torch.Tensor, u: torch.Tensor, predicted: torch.Tensor,
             method: str="keep") -> torch.Tensor:
    """Teacher-forced *starts*, never teacher-forced endpoints. Correct the seven nominal outputs."""
    if z.ndim!=3 or z.shape[:2]!=u.shape[:2] or z.size(1)<2 or predicted.shape!=z[:,1:].shape:
        raise ValueError("Need one nominal prediction for each transition")
    if net.kind=="frozen" or method=="off":
        return predicted
    with torch.autocast(device_type=z.device.type,enabled=False):
        state = net.initial_state(len(z))
        rows = []
        for t in range(z.size(1)-1):
            y,state = net.correct(z[:,t].float(),u[:,t].float(),predicted[:,t].float(),state,method)
            rows.append(y)
        return torch.stack(rows,1)


def encoder_guard(encoder: nn.Module) -> None:
    """Only stateless, sample-separable ViTs can be replayed with these image slices."""
    if (not encoder.training or any(isinstance(m,nn.modules.batchnorm._BatchNorm)
                                    or (isinstance(m,nn.Dropout) and m.p!=0.) for m in encoder.modules())):
        raise ValueError("Cached gradients require an encoder without batch statistics or dropout")


def extract(encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """ViT CLS for a single [N,3,224,224] chunk."""
    return encoder(x,interpolate_pos_encoding=True).last_hidden_state[:,0].contiguous()


def encode_detached(encoder: nn.Module, pixels: torch.Tensor, micro: int) -> torch.Tensor:
    """Images [B,T,C,H,W] -> detached CLS leaf [B,T,D]. Keep heads at full batch size."""
    if pixels.ndim!=5 or micro<=0 or not pixels.is_floating_point() or min(pixels.shape)<1:
        raise ValueError("Expected nonempty [B,T,C,H,W] images and positive chunk size")
    encoder_guard(encoder)
    with torch.no_grad():
        hidden = torch.cat([extract(encoder,x) for x in pixels.flatten(0,1).split(micro)])
        cls = hidden.reshape(*pixels.shape[:2],-1)
    return cls.requires_grad_(True)


def replay_encoder(encoder: nn.Module, pixels: torch.Tensor, cls: torch.Tensor, micro: int) -> None:
    """Accumulate each sample's actual full-batch loss gradient through the recomputed ViT."""
    encoder_guard(encoder)
    if (not cls.is_leaf or cls.grad is None or cls.ndim!=3 or pixels.shape[:2]!=cls.shape[:2]
            or micro<=0 or not torch.isfinite(cls.grad).all()):
        raise ValueError("Expected computed full-batch gradient on the matching feature leaf")
    for x,h,grad in zip(pixels.flatten(0,1).split(micro),cls.detach().flatten(0,1).split(micro),
                        cls.grad.flatten(0,1).split(micro),strict=True):
        again = extract(encoder,x)
        if not torch.equal(h,again):
            raise ValueError("The visual backbone changed during gradient replay")
        again.backward(grad)

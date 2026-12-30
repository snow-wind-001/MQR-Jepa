"""Read spatial features already computed by the frozen PushT ViT.

The readout sees patch tensors and no simulator coordinates. The segmentation
target is supplied by an external teacher only during fitting and diagnosis.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn

PATCH = 14
SIDE = 16
PIXELS = PATCH*SIDE
WIDTH = 192
STAGES = ("early", "late", "random")
LAYOUTS = ("own", "reverse", "average")


def patchify(images: torch.Tensor) -> torch.Tensor:
    """Split [N,C,224,224] into [N,256,C*196], preserving channel-major order."""
    if images.ndim != 4 or tuple(images.shape[-2:]) != (PIXELS, PIXELS) or not images.size(1):
        raise ValueError("Expected [N,C,224,224]")
    n, c = images.shape[:2]
    return images.reshape(n,c,SIDE,PATCH,SIDE,PATCH).permute(0,2,4,1,3,5).reshape(n,SIDE**2,c*PATCH**2)


def fold(values: torch.Tensor) -> torch.Tensor:
    """Undo patchify for raw images, pseudo-masks or mask logits only."""
    if values.ndim != 3 or values.size(1) != SIDE**2 or values.size(2) % PATCH**2:
        raise ValueError("Expected [N,256,C*196]")
    n, c = values.size(0), values.size(2)//(PATCH*PATCH)
    return values.reshape(n,SIDE,SIDE,c,PATCH,PATCH).permute(0,3,1,4,2,5).reshape(n,c,PIXELS,PIXELS)


def projection(seed: int, device: torch.device | str) -> torch.Tensor:
    """A fixed patchwise Gaussian control, with no learned JEPA weights."""
    rng = torch.Generator(device="cpu").manual_seed(32221+seed)
    d = 3*PATCH**2
    return (torch.randn(d, WIDTH, generator=rng, device="cpu", dtype=torch.float32)/(d**.5)).to(device)


@contextmanager
def capture(encoder: nn.Module) -> Iterator[dict]:
    """Collect encoder outputs without replacing forward calls or retaining graphs."""
    if encoder.training:
        raise ValueError("Capture is only valid on a frozen evaluation path")
    result = dict(early=[], late=[])

    def patch(_, args, out):
        result["early"].append(out.detach().clone())

    def final(_, args, out):
        result["late"].append(out.last_hidden_state.detach().clone())

    hook = encoder.embeddings.patch_embeddings.register_forward_hook(patch)
    last = encoder.register_forward_hook(final)
    try:
        yield result
    finally:
        last.remove()
        hook.remove()


def strip(record: dict, index: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [N,256,192] before positions, after the encoder, and a separate [N,192] CLS."""
    if len(record["early"]) != len(record["late"]) or not 0 <= index < len(record["early"]):
        raise ValueError("Missing or unpaired encoder activation")
    early, output = record["early"][index], record["late"][index]
    if early.shape != (n,SIDE**2,WIDTH) or output.shape != (n,1+SIDE**2,WIDTH):
        raise ValueError("Unexpected patch grid or extra special tokens")
    return early, output[:, 1:], output[:, 0]


def layout(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode not in LAYOUTS or x.ndim != 3 or tuple(x.shape[1:]) != (SIDE**2,WIDTH):
        raise ValueError("Invalid visual layout")
    if mode == "reverse":
        return x.flip(1)
    if mode == "average":
        return x.mean(1, keepdim=True).expand_as(x)
    return x


def sample(positive: torch.Tensor, seed: int, count: int) -> torch.Tensor:
    """Generate one fixed matched stream of [512] patch indices per update."""
    if (positive.ndim != 2 or positive.size(1) != 2 or positive.dtype != torch.bool
            or count < 1 or not bool(positive.any(0).all())):
        raise ValueError("Need both foregrounds and a positive sample count")
    rows = positive.cpu()
    rng = torch.Generator(device="cpu").manual_seed(83167+seed)
    subsets = []
    for ids in rows.T:
        idx = ids.nonzero().flatten()
        subsets.append(idx[torch.randint(len(idx), (count,128), generator=rng)])
    uniform = torch.randint(len(rows), (count,256), generator=rng)
    return torch.cat([*subsets, uniform], dim=1)


class RegionDecoder(nn.Module):
    """Predict two binary masks per local patch from the same 192-dimensional inputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(()))
        self.first = nn.Linear(WIDTH, 128)
        self.last = nn.Linear(128, 2*PATCH**2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.size(-1) != WIDTH:
            raise ValueError("Incorrect feature width")
        x = (tokens-self.center)/self.scale
        return self.last(torch.nn.functional.gelu(self.first(x)))

    def masks(self, tokens: torch.Tensor, mode: str = "own") -> torch.Tensor:
        """Use precisely the half-precision storage rounding at inference."""
        x = layout(tokens.half().float(), mode)
        return fold(self.forward(x)) > 0

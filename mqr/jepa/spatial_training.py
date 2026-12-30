"""Spatial summaries and displacement training for the INTACT image and prediction heads."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from .predictive_memory import MotionMemory


@dataclass(frozen=True)
class Recipe:
    spatial: bool = True
    anchor: bool = True
    memory: str = "frozen"


RECIPES = {
    "cls": Recipe(spatial=False),
    "cls_ring": Recipe(spatial=False, memory="ring"),
    "spatial_free": Recipe(anchor=False),
    "spatial_free_ring": Recipe(anchor=False, memory="ring"),
    "spatial": Recipe(),
    "spatial_gru": Recipe(memory="gru"),
    "spatial_instant": Recipe(memory="instant"),
    "spatial_ring": Recipe(memory="ring"),
}
PRIMARY = "spatial_ring"


def cosine_rows() -> torch.Tensor:
    """First eight orthonormal DCT-II rows over the 16 patch indices."""
    i = torch.arange(16, dtype=torch.float64)
    table = torch.cos(torch.pi / 16 * i[:8, None] * (i[None, :] + .5)) / 8.**.5
    table[0] = .25
    return table.float()


class Pool(nn.Module):
    """Reduce [B,257,192] final ViT tokens to [B,192] with no image-level bypass."""

    def __init__(self, spatial: bool):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.register_buffer("cosines", cosine_rows())
            self.register_buffer("signs", torch.tensor([.125, -.125] * 32, dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if (tokens.ndim != 3 or tokens.shape[1:] != (257, 192)
                or not len(tokens) or not tokens.is_floating_point()):
            raise ValueError("Expected one CLS plus 16x16 final patch vectors, each with 192 coordinates")
        with torch.autocast(tokens.device.type, enabled=False):
            if self.spatial:
                maps = tokens.float().reshape(len(tokens), 257, 3, 64) @ self.signs
                patches = maps[:, 1:].transpose(1, 2).reshape(-1, 3, 16, 16)
                grid = self.cosines @ patches @ self.cosines.T
                y = torch.cat((maps[:, 0, :, None], grid.flatten(2)[:, :, 1:]), -1).flatten(1)
            else:
                y = tokens[:, 0].float()
            return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1.e-4)


class Encoder(nn.Module):
    """Expose the pooled feature in the single token slot consumed by JEPA.encode."""

    def __init__(self, vit: nn.Module, spatial: bool) -> None:
        super().__init__()
        self.vit, self.pool = vit, Pool(spatial)

    def forward(self, pixels: torch.Tensor, **kwargs) -> SimpleNamespace:
        tokens = self.vit(pixels, **kwargs).last_hidden_state
        return SimpleNamespace(last_hidden_state=self.pool(tokens)[:, None])


class Projection(nn.Module):
    """Use the original MLP widths and train an initially neutral fixed-scale residual."""

    def __init__(self, network: nn.Module, skip: bool):
        super().__init__()
        layers = network.net
        if (len(layers) != 4 or type(layers[1]) is not nn.BatchNorm1d or layers[1].num_features != 2048
                or layers[0].in_features != 192 or layers[3].out_features != 192):
            raise ValueError("Expected the original INTACT MLP")
        self.skip = skip
        self.net = nn.Sequential(layers[0], nn.LayerNorm(2048).to(layers[0].weight), layers[2], layers[3])
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = .25 * self.net(x).float()
        return x.float() + y if self.skip else y


def configure(model: nn.Module, recipe: Recipe) -> None:
    """Apply once, before fitting. The upstream JEPA adds the prediction skip itself."""
    if model.predict_residual or isinstance(model.encoder, Encoder):
        raise ValueError("Residual predictor already configured")
    model.encoder = Encoder(model.encoder, recipe.spatial).to(next(model.parameters()).device)
    model.projector = Projection(model.projector, True)
    model.pred_proj = Projection(model.pred_proj, False)
    model.predict_residual = True


def rollout(model: nn.Module, net: MotionMemory, start: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
    """Five differentiable transitions. The release API aligns the outgoing command histories."""
    if (start.ndim != 2 or start.shape[1] != net.width or start.dtype != torch.float32
            or commands.shape != (len(start), 5, net.action_dim) or commands.dtype != start.dtype):
        raise ValueError("Expected FP32 [B,D] and exactly five [B,A] commands")
    z = start[:, None]
    actions = torch.zeros_like(commands[:, :1])
    state = net.initial_state(len(z))
    for u in commands.unbind(1):
        prediction, actions = model.rollout_one_step(z, u, actions, 3)
        with torch.autocast(z.device.type, enabled=False):
            nxt, state = net.correct(z[:, -1], u, prediction[:, -1].float(), state)
            z = torch.cat((z, nxt[:, None]), 1)
    return z[:, 1:]


def displacement(z: torch.Tensor, adjacent: torch.Tensor, imagined: torch.Tensor) -> tuple:
    """The shared starting coordinate has zero direct gradient in each residual."""
    if (z.ndim != 3 or z.shape[1] != 8 or adjacent.shape != z[:, 1:].shape
            or imagined.shape != z[:, 1:6].shape):
        raise ValueError("Expected eight images, seven observed starts and five imagined successors")
    y, p, q = z.float(), adjacent.float(), imagined.float()
    single = (p - y[:, :-1]) - (y[:, 1:] - y[:, :-1]).detach()
    repeated = (q - y[:, :1]) - (y[:, 1:6] - y[:, :1]).detach()
    return single.square().mean(), repeated.square().mean()

"""MQR-JEPA action ranking for a visually guided wrist turn.

Training uses actual camera detections after release, without simulator pose
labels. Inference compares a fixed grid of relative rotations in latent space.
The gripper and the rest of the motion path are controlled independently.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel

FITS = ("ring", "no_ring", "cache")
GRID_SIZE = 545


class TurnModel(nn.Module):
    """[B, 3, 10] calibrated observations, [B, 1] relative turn in radians."""

    def __init__(self, kind: str):
        super().__init__()
        if kind not in FITS:
            raise ValueError(kind)
        self.kind = kind
        cfg = MQRJEPAGrowConfig(obs_dim=10, action_dim=1, enc_dim=20, latent_dim=8,
                                hidden_dim=48, projector_norm="none", mem_dim=12,
                                ring_dim=12, ring_hidden_dim=16, gate_init_bias=-.5,
                                gate_deadzone=.04, use_ring=kind == "ring",
                                use_surprise_ring=False, use_sadl=False)
        self.world = MQRJEPAGrowWorldModel(cfg)
        self.reconstruct = nn.Linear(cfg.latent_dim, cfg.obs_dim)
        self.cache = nn.Linear(2 * cfg.latent_dim, cfg.mem_dim) if kind == "cache" else None
        # This experiment learns the action-conditioned predictor, not the
        # separate INTACT direct actor, online OGD or a surprise residual.
        self.world.requires_grad_(False)
        for mod in [self.world.encoder, self.world.projector, self.world.predictor]:
            mod.requires_grad_(True)
        if kind == "ring":
            self.world.rings.requires_grad_(True)
            self.world.ring_projections.requires_grad_(True)

    def history(self, x: torch.Tensor, clear: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance head -> wrist -> carry. The carry token contains no angle."""
        b = len(x)
        if self.kind == "ring":
            state = self.world.reset_episode_memory(b)
            for t in range(2 if clear else 0, 3):
                _, z, state, _ = self.world.step_online_rings(x[:, t], x.new_zeros((b, 1)), state)
            return z, state.m_t
        _, z = self.world.encode(x)
        m = self.cache(z[:, :2].flatten(1)) if self.cache is not None else x.new_zeros((b, 12))
        return z[:, 2], m

    def loss(self, x: torch.Tensor, a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z, m = self.history(x)
        pred = self.world.predict_next(z, m, a)
        seen = torch.cat((x, y.unsqueeze(1)), dim=1)
        _, encoded = self.world.encode(seen)
        # Auxiliary visual reconstruction anchors orientation and glyph. All
        # targets, including the yaw coordinate, come from image measurements.
        aux = F.mse_loss(self.reconstruct(encoded), seen)
        orient = F.mse_loss(encoded[..., 0], seen[..., 0])
        jepa = F.smooth_l1_loss(pred, encoded[:, -1].detach(), beta=.025)
        return jepa + .35 * aux + .8 * orient

    @torch.no_grad()
    def plan(self, x: torch.Tensor, clear: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected turn and [B, 545] scores. The grid never sees the pose."""
        z, m = self.history(x, clear=clear)
        goal = x[:, 2].clone()
        goal[:, 1] = goal[:, 5] = 1.
        goal[:, 4] = 0.
        _, target = self.world.encode(goal)
        angles = torch.linspace(-1.36, 1.36, GRID_SIZE, dtype=z.dtype, device=z.device)
        expand = lambda t: t.unsqueeze(1).expand(-1, GRID_SIZE, -1)
        pred = self.world.predict_next(expand(z), expand(m), angles[None, :, None].expand(len(z), -1, -1))
        cost = (pred - target[:, None]).square().mean(-1)
        return angles[cost.argmin(-1)], cost


def read_weights(path: Path, kind: str) -> TurnModel:
    model = TurnModel(kind)
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({name: torch.as_tensor(data[name]) for name in data.files})
    return model.eval()


def load_planner(folder: Path, mode: str):
    """Load on the CPU for deterministic single-example MuJoCo inference."""
    kind = "ring" if mode == "clear" else mode
    torch.set_num_threads(1)
    model = read_weights(folder / f"turn_{kind}.npz", kind)

    def turn(history: np.ndarray) -> float:
        command, _ = model.plan(torch.as_tensor(history)[None], clear=mode == "clear")
        return float(command[0])

    return turn

"""Direct Embodied Visual MQR-JEPA-Zero World Model (64x64x3 RGB + Proprioception).

Implements Phase 3 (Route 1) end-to-end visual control directly from real MuJoCo ``64x64x3``
RGB camera frames plus robot-internal low-dimensional proprioception ``(qpos, qvel, ee)``
with ZERO privileged object/goal/barrier state:

1. **Strict-Parity Visual Backbones (``build_visual_encoder_projector``)**:
   - ``backbone="cnn"``: Compact CoordConv + GroupNorm residual ConvNet with Spatial Softmax
     + Global Average Pooling + proprioception fusion (total model ``~190k–210k`` params,
     sub-ms ``> 1 kHz`` GPU inference).
   - ``backbone="vit"``: Tiny-ViT (``patch=8``, ``64`` visual tokens + learnable 2D positional
     embedding + CLS token + proprioception token + 2 pre-LN Transformer blocks; total model
     ``~250k–280k`` params).
   Both share exact ``VisualSharedConfig`` and deterministic seeding before module init with
   all 7 strict-parity visual SOTA baselines in ``mqr/jepa/visual_baselines.py``.

2. **Explicit Pixel-Space SADL (``H`` vs ``Z`` Collapse Prevention)**:
   - Exposes ``cfg.use_sadl`` (``True`` vs ``False``) directly so pixel-space representation
     collapse (low ``eff_rank_h`` / ``eff_rank_z`` / ``transmission``) is directly auditable
     against SADL rank & spectral transmission preservation (with shuffled-null control).

3. **Live Event-Clocked Non-Abelian ``SO(d)`` Orthogonal Belief & Surprise Rings**:
   - ``EventClockedOrthogonalRing`` (exact ``SO(mem_dim)`` cyclic Givens, fp64 error ``< 1e-12``,
     SwiGLU Hard-Zero deadzone) + ``DynamicsSurpriseRing`` (exact ``SO(dyn_dim)``) run live on
     every closed-loop visual control step for zero-shot occlusion extrapolation (``L=16 -> 48``)
     and online visual dynamics surprise detection.
   - INTACT search-free direct action operator ``f_psi(z_t, h_mem, h_dyn, z_goal - z_t, a_{t-1})``
     delivers ``< 1 ms`` GPU control latency (``> 1 kHz``), with optional predictor-guarded and
     MPPI planning modes and full compatibility with ``contact_lora.py`` / ``zero_adapt_v3.py``.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sadl import SupplyAndDemandLoss, demand_regularizer, shuffled_transmission_null
from .zero_fusion import (
    DynamicsSurpriseRing,
    EventClockedOrthogonalRing,
    OnlineZeroState,
    _call_adapter_control_action,
    _call_adapter_forward_gauge,
    _ep_field,
)


# ---------------------------------------------------------------------------
# Strict-Parity Visual Configuration & Shared Visual Encoder/Projector Factory
# ---------------------------------------------------------------------------


@dataclass
class VisualSharedConfig:
    """Single source of truth for visual encoder, projector, and training recipe parity."""

    backbone: str = "cnn"              # "cnn" (Compact CoordConv+SpatialSoftmax) or "vit" (Tiny-ViT patch=8)
    img_size: int = 64
    in_channels: int = 3
    proprio_dim: int = 17
    action_dim: int = 4
    enc_dim: int = 64                  # H dimension (encoder representation)
    latent_dim: int = 32               # Z dimension (JEPA predictor & INTACT latent)
    hidden_dim: int = 128              # Predictor / projector / action head width
    mem_dim: int = 24                  # Belief orthogonal ring state dim (even)
    dyn_dim: int = 12                  # Dynamics-surprise orthogonal ring state dim (even)
    ring_hidden_dim: int = 32
    projector_norm: str = "batch"      # "batch" (prevents static-bg mean starvation in pixel SADL), "layer", or "none"
    # Visual backbone sizing knobs
    cnn_channels: Tuple[int, int, int, int] = (24, 40, 56, 56)
    vit_patch_size: int = 8
    vit_dim: int = 80
    vit_heads: int = 4
    vit_layers: int = 2
    vit_mlp_dim: int = 192
    # Event-clocked ring & PO occlusion extrapolation knobs
    param_mode: str = "cyclic_givens"
    write_leak: float = 1.0
    gate_init_bias: float = -1.4
    gate_deadzone: float = 0.15
    dyn_retention: float = 1.0
    dyn_surp_thresh: float = 0.05
    mem_col_init_scale: float = 1.0
    # Strict recipe parity loss weights (shared across VisualMQRJEPAZero & all 7 visual baselines)
    prev_action_dropout: float = 0.25
    w_pred: float = 1.0
    w_goal_act: float = 1.5
    w_local_act: float = 0.5
    w_erasure: float = 0.15
    erasure_prob: float = 0.12
    w_gate_reg: float = 0.022
    w_gate_reg_markov: float = 0.010
    w_po_idemp: float = 0.25           # Post-prefix causal distractor idempotence on PO visual occlusion
    po_topk_exempt: int = 4
    # Explicit Pixel-Space SADL toggle (for direct No-SADL vs SADL collapse ablation)
    use_sadl: bool = True
    use_demand_reg: bool = False
    lambda_d: float = 0.50
    lambda_s: float = 0.50
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    # Optimization & VRAM safety knobs
    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.5
    aug_pad: int = 0                   # Optional deterministic DrQ-style random shift pad (0 = off for pure parity)
    max_enc_chunk: int = 512           # Bit-exact GPU chunking cleanly under 450 MB/worker VRAM
    # ConvNet PO occlusion recipe knobs (ViT retains its proven baseline Transformer schedule!)
    cnn_po_ring_lr_mult: float = 3.0
    cnn_po_w_goal_act: float = 2.0
    cnn_po_w_gate_reg: float = 0.55
    cnn_po_w_gate_open: float = 0.35
    cnn_po_u_open_target: float = 0.55
    cnn_po_w_po_idemp: float = 2.5
    cnn_po_idemp_steps: int = 12
    cnn_po_dz_target: float = 0.125
    cnn_po_erasure_prob: float = 0.25
    cnn_po_w_det_pre: float = 0.25
    cnn_po_lambda_d: float = 0.30
    cnn_po_lambda_s: float = 0.38
    cnn_po_grad_clip: float = 1.3
    # Planning defaults (for guarded / mppi modes)
    guarded_candidates: int = 24
    guarded_horizon: int = 2
    guarded_margin: float = 0.20
    mppi_samples: int = 64
    mppi_horizon: int = 4
    mppi_temp: float = 0.25
    mppi_noise_std: float = 0.35


def normalize_rgb_tensor(
    rgb: torch.Tensor | np.ndarray,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert ``rgb`` (HWC or CHW; uint8 ``[0,255]`` or float ``[0,1]``) into CHW float in ``[-1, 1]``.

    Supports shapes ``[H, W, C]``, ``[C, H, W]``, ``[B, H, W, C]``, ``[B, C, H, W]``,
    ``[B, T, H, W, C]``, and ``[B, T, C, H, W]``.
    """
    if isinstance(rgb, np.ndarray):
        x = torch.from_numpy(rgb)
    else:
        x = rgb
    if device is not None and x.device != device:
        x = x.to(device=device, non_blocking=True)

    was_uint8 = x.dtype == torch.uint8
    if x.ndim == 3:
        # [H, W, C] vs [C, H, W]
        if x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
            x = x.permute(2, 0, 1).contiguous()
        x = x.unsqueeze(0)
    elif x.ndim == 4:
        if x.shape[-1] in (1, 3, 4) and x.shape[1] not in (1, 3, 4):
            x = x.permute(0, 3, 1, 2).contiguous()
    elif x.ndim == 5:
        if x.shape[-1] in (1, 3, 4) and x.shape[2] not in (1, 3, 4):
            x = x.permute(0, 1, 4, 2, 3).contiguous()
    else:
        raise ValueError(f"Expected 3D/4D/5D RGB tensor, got shape {tuple(x.shape)}")

    x_f = x.to(dtype=dtype)
    if was_uint8:
        x_f = x_f * (2.0 / 255.0) - 1.0
    else:
        # Handle float tensors either in [0, 255], [0, 1], or already centered [-1, 1]
        if x_f.numel() > 0:
            x_max = float(x_f.detach().max().item())
            x_min = float(x_f.detach().min().item())
            if x_max > 1.5:
                x_f = x_f * (2.0 / 255.0) - 1.0
            elif x_min >= 0.0 and x_max <= 1.0 + 1e-4:
                x_f = x_f * 2.0 - 1.0
    return x_f


def random_shift_aug(
    rgb_chw: torch.Tensor,
    pad: int,
    *,
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Deterministic DrQ-style spatial random shift on ``[N, C, H, W]`` (supports ``[B, T, C, H, W]``)."""
    if pad <= 0:
        return rgb_chw
    orig_ndim = rgb_chw.ndim
    if orig_ndim == 5:
        bsz, t_len, ch, h_img, w_img = rgb_chw.shape
        x = rgb_chw.reshape(bsz * t_len, ch, h_img, w_img)
        # Apply consistent shift per episode across time for temporal coherence!
        padded = F.pad(x, (pad, pad, pad, pad), mode="replicate").view(bsz, t_len, ch, h_img + 2 * pad, w_img + 2 * pad)
        dy = torch.randint(0, 2 * pad + 1, (bsz,), generator=rng, device=rgb_chw.device)
        dx = torch.randint(0, 2 * pad + 1, (bsz,), generator=rng, device=rgb_chw.device)
        out = torch.empty_like(rgb_chw)
        for i in range(bsz):
            yi, xi = int(dy[i].item()), int(dx[i].item())
            out[i] = padded[i, :, :, yi : yi + h_img, xi : xi + w_img]
        return out

    n_img, ch, h_img, w_img = rgb_chw.shape
    padded = F.pad(rgb_chw, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (n_img,), generator=rng, device=rgb_chw.device)
    dx = torch.randint(0, 2 * pad + 1, (n_img,), generator=rng, device=rgb_chw.device)
    out = torch.empty_like(rgb_chw)
    for i in range(n_img):
        yi, xi = int(dy[i].item()), int(dx[i].item())
        out[i] = padded[i, :, yi : yi + h_img, xi : xi + w_img]
    return out


class _SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax extracting expected ``(x, y)`` keypoints per channel."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, int(height), dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, int(width), dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pos_x", grid_x.reshape(1, 1, -1))
        self.register_buffer("pos_y", grid_y.reshape(1, 1, -1))
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [N, C, H, W] -> [N, 2*C]
        n, c, h, w = feat.shape
        temp = F.softplus(self.log_temp) + 0.25
        flat = feat.reshape(n, c, h * w) / temp
        attn = torch.softmax(flat, dim=-1)
        if self.pos_x.shape[-1] != h * w:
            ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            px = gx.reshape(1, 1, -1)
            py = gy.reshape(1, 1, -1)
        else:
            px = self.pos_x.to(dtype=feat.dtype)
            py = self.pos_y.to(dtype=feat.dtype)
        exp_x = (attn * px).sum(dim=-1)
        exp_y = (attn * py).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class VisualConvEncoder(nn.Module):
    """Compact CoordConv + GroupNorm Residual CNN with Spatial Softmax + Proprioception Fusion.

    Maps ``(rgb [N, 3, 64, 64], proprio [N, Dp]) -> H [N, enc_dim]`` with crisp 2D object/goal
    localization and ``< 0.5 ms`` GPU inference latency.
    """

    def __init__(
        self,
        *,
        img_size: int = 64,
        in_channels: int = 3,
        proprio_dim: int = 17,
        enc_dim: int = 64,
        hidden_dim: int = 128,
        channels: Tuple[int, int, int, int] = (24, 40, 56, 56),
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.proprio_dim = int(proprio_dim)
        self.enc_dim = int(enc_dim)
        c1, c2, c3, c4 = (int(c) for c in channels)

        # Static 2D normalized coordinate grid for CoordConv (preserves exact spatial geometry!)
        ys = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))  # [1, 2, H, W]

        def _gn(ch: int) -> nn.GroupNorm:
            for g in (8, 4, 2, 1):
                if ch % g == 0:
                    return nn.GroupNorm(g, ch)
            return nn.GroupNorm(1, ch)

        # 64 -> 32 -> 16 -> 8 + residual 8x8 refinement
        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channels + 2, c1, kernel_size=4, stride=2, padding=1),
            _gn(c1),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            _gn(c2),
            nn.GELU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            _gn(c3),
            nn.GELU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1),
            _gn(c4),
            nn.GELU(),
        )
        self.skip34 = nn.Identity() if c3 == c4 else nn.Conv2d(c3, c4, kernel_size=1)
        feat_hw = max(1, self.img_size // 8)
        self.spatial_softmax = _SpatialSoftmax(feat_hw, feat_hw)

        prop_feat_dim = 32 if self.proprio_dim > 0 else 0
        self.proprio_net: Optional[nn.Module] = (
            nn.Sequential(
                nn.Linear(self.proprio_dim, 32),
                nn.GELU(),
            )
            if self.proprio_dim > 0
            else None
        )

        # Spatial Softmax (2*c4) + Compact 2x8 Spatial Max-Pyramid (16*12, resolves multi-zone cues!) + Proprio (32)
        self.pyr_channels = 12
        self.pyr_proj = nn.Conv2d(c4, self.pyr_channels, kernel_size=1)
        vis_dim = 2 * c4 + 16 * self.pyr_channels
        self.fusion = nn.Sequential(
            nn.Linear(vis_dim + prop_feat_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.enc_dim),
        )

    def forward(self, rgb_chw: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        n, _, h, w = rgb_chw.shape
        if self.coord_grid.shape[2] == h and self.coord_grid.shape[3] == w:
            coords = self.coord_grid.to(dtype=rgb_chw.dtype).expand(n, -1, -1, -1)
        else:
            ys = torch.linspace(-1.0, 1.0, h, device=rgb_chw.device, dtype=rgb_chw.dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=rgb_chw.device, dtype=rgb_chw.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(n, -1, -1, -1)

        x = torch.cat([rgb_chw, coords], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x3) + self.skip34(x3)

        sp = self.spatial_softmax(x4)          # [N, 2*c4]
        qp_in = F.gelu(self.pyr_proj(x4))      # [N, 12, H', W']
        if qp_in.shape[-2] >= 2 and qp_in.shape[-2] % 2 == 0 and qp_in.shape[-1] == 8:
            qp = qp_in.view(n, self.pyr_channels, 2, qp_in.shape[-2] // 2, 8).amax(dim=3).flatten(1)
        else:
            qp = F.adaptive_max_pool2d(qp_in, (2, 8)).flatten(1)
        feats = [sp, qp]
        if self.proprio_net is not None:
            if proprio is None:
                p_in = rgb_chw.new_zeros(n, self.proprio_dim)
            else:
                p_in = proprio.to(device=rgb_chw.device, dtype=rgb_chw.dtype)
            feats.append(self.proprio_net(p_in))
        return self.fusion(torch.cat(feats, dim=-1))


class VisualTinyViTEncoder(nn.Module):
    """Tiny-ViT Visual Encoder (``patch=8``, 64 visual tokens, 2 pre-LN Transformer blocks).

    Fuses robot-internal proprioception as an explicit learnable query token alongside CLS and
    64 patch tokens so self-attention attends directly from joint state to visual objects.
    """

    def __init__(
        self,
        *,
        img_size: int = 64,
        in_channels: int = 3,
        proprio_dim: int = 17,
        enc_dim: int = 64,
        hidden_dim: int = 128,
        patch_size: int = 8,
        d_model: int = 80,
        n_heads: int = 4,
        n_layers: int = 2,
        mlp_dim: int = 192,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.proprio_dim = int(proprio_dim)
        self.enc_dim = int(enc_dim)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.num_patches = (self.img_size // self.patch_size) ** 2

        self.patch_embed = nn.Conv2d(
            self.in_channels,
            self.d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.num_patches, self.d_model) * 0.02)

        self.proprio_tok: Optional[nn.Module] = (
            nn.Sequential(
                nn.Linear(self.proprio_dim, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            if self.proprio_dim > 0
            else None
        )
        self.prop_pos = nn.Parameter(torch.zeros(1, 1, self.d_model)) if self.proprio_dim > 0 else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(mlp_dim),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(self.d_model)

        readout_dim = 3 * self.d_model if self.proprio_dim > 0 else 2 * self.d_model
        self.head = nn.Sequential(
            nn.Linear(readout_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.enc_dim),
        )

    def forward(self, rgb_chw: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        n = rgb_chw.shape[0]
        patches = self.patch_embed(rgb_chw).flatten(2).transpose(1, 2)  # [N, 64, d_model]
        cls = self.cls_token.expand(n, 1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embed[:, : 1 + patches.shape[1], :]
        if self.proprio_tok is not None and self.prop_pos is not None:
            p_in = (
                rgb_chw.new_zeros(n, self.proprio_dim)
                if proprio is None
                else proprio.to(device=rgb_chw.device, dtype=rgb_chw.dtype)
            )
            p_tok = self.proprio_tok(p_in).unsqueeze(1) + self.prop_pos
            tokens = torch.cat([tokens, p_tok], dim=1)

        out = self.norm(self.blocks(tokens))
        cls_out = out[:, 0]
        if self.proprio_tok is not None:
            patch_mean = out[:, 1:-1].mean(dim=1)
            prop_out = out[:, -1]
            pooled = torch.cat([cls_out, patch_mean, prop_out], dim=-1)
        else:
            patch_mean = out[:, 1:].mean(dim=1)
            pooled = torch.cat([cls_out, patch_mean], dim=-1)
        return self.head(pooled)


def build_visual_projector(
    enc_dim: int,
    hidden_dim: int,
    latent_dim: int,
    norm: str = "layer",
) -> nn.Sequential:
    """Canonical 2-layer visual JEPA projector ``H [N, enc_dim] -> Z [N, latent_dim]``."""
    layers: List[nn.Module] = [
        nn.Linear(int(enc_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(latent_dim)),
    ]
    if norm == "layer":
        layers.append(nn.LayerNorm(int(latent_dim)))
    elif norm == "batch":
        layers.append(nn.BatchNorm1d(int(latent_dim)))
    elif norm != "none":
        raise ValueError(f"Unknown projector norm: {norm}")
    return nn.Sequential(*layers)


def build_visual_encoder_projector(
    cfg: VisualSharedConfig,
    *,
    seed: Optional[int] = None,
) -> Tuple[nn.Module, nn.Sequential]:
    """Deterministically instantiate exact matched visual ``(encoder, projector)`` pair.

    Seeds PyTorch & NumPy BEFORE module construction when ``seed`` is provided (Lesson #68).
    """
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    if cfg.backbone == "cnn":
        encoder: nn.Module = VisualConvEncoder(
            img_size=cfg.img_size,
            in_channels=cfg.in_channels,
            proprio_dim=cfg.proprio_dim,
            enc_dim=cfg.enc_dim,
            hidden_dim=cfg.hidden_dim,
            channels=cfg.cnn_channels,
        )
    elif cfg.backbone == "vit":
        encoder = VisualTinyViTEncoder(
            img_size=cfg.img_size,
            in_channels=cfg.in_channels,
            proprio_dim=cfg.proprio_dim,
            enc_dim=cfg.enc_dim,
            hidden_dim=cfg.hidden_dim,
            patch_size=cfg.vit_patch_size,
            d_model=cfg.vit_dim,
            n_heads=cfg.vit_heads,
            n_layers=cfg.vit_layers,
            mlp_dim=cfg.vit_mlp_dim,
        )
    else:
        raise ValueError(f"Unknown visual backbone '{cfg.backbone}'; expected 'cnn' or 'vit'")

    projector = build_visual_projector(
        enc_dim=cfg.enc_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        norm=cfg.projector_norm,
    )
    return encoder, projector


# ---------------------------------------------------------------------------
# Visual MQR-JEPA-Zero World Model
# ---------------------------------------------------------------------------


class VisualMQRJEPAZeroWorldModel(nn.Module):
    """Direct Embodied Visual MQR-JEPA-Zero World Model with Pixel-Space SADL & Dual SO(d) Rings."""

    def __init__(
        self,
        cfg: Optional[VisualSharedConfig] = None,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or VisualSharedConfig()
        c = self.cfg

        if encoder is None or projector is None:
            enc_built, proj_built = build_visual_encoder_projector(c)
            self.encoder = encoder if encoder is not None else enc_built
            self.projector = projector if projector is not None else proj_built
        else:
            self.encoder = encoder
            self.projector = projector

        # 1) Live Event-Clocked Non-Abelian SO(mem_dim) Belief Ring
        self.belief_ring = EventClockedOrthogonalRing(
            latent_dim=c.latent_dim,
            state_dim=c.mem_dim,
            hidden_dim=c.ring_hidden_dim,
            action_dim=c.action_dim,
            param_mode=c.param_mode,
            write_leak=c.write_leak,
            gate_init_bias=c.gate_init_bias,
            deadzone=c.gate_deadzone,
        )

        # 2) Live Dynamics-Surprise SO(dyn_dim) Orthogonal Ring
        self.surprise_ring = DynamicsSurpriseRing(
            latent_dim=c.latent_dim,
            action_dim=c.action_dim,
            dyn_dim=c.dyn_dim,
            hidden_dim=max(24, c.ring_hidden_dim),
            retention=c.dyn_retention,
            surp_thresh_init=c.dyn_surp_thresh,
        )

        # 3) JEPA Action-Conditioned Forward Predictor P_phi(z_t, h_mem, a_t) -> z_t + delta_z
        pred_in = c.latent_dim + c.mem_dim + c.action_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.latent_dim),
        )

        # 4) Online Dynamics-Residual Predictor Head dP(h_dyn, a_t) (zero-init)
        self.dyn_pred_residual = nn.Sequential(
            nn.Linear(c.dyn_dim + c.action_dim, max(32, c.hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(32, c.hidden_dim // 2), c.latent_dim),
        )
        nn.init.zeros_(self.dyn_pred_residual[-1].weight)
        nn.init.zeros_(self.dyn_pred_residual[-1].bias)

        # 5) INTACT Direct Intent-to-Action Operator f_psi(z_t, h_mem, h_dyn, m_t, a_{t-1}) -> a_t
        act_in = c.latent_dim + c.mem_dim + c.dyn_dim + c.latent_dim + c.action_dim
        self.action_operator = nn.Sequential(
            nn.Linear(act_in, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.action_dim),
        )
        # Keep nominal Markov motor control clean at init while preserving live PO gradient flow
        with torch.no_grad():
            mem_start = c.latent_dim
            mem_end = mem_start + c.mem_dim
            dyn_end = mem_end + c.dyn_dim
            self.action_operator[0].weight[:, mem_start:mem_end].mul_(float(c.mem_col_init_scale))
            self.action_operator[0].weight[:, mem_end:dyn_end].zero_()

        self.sadl = SupplyAndDemandLoss(
            gamma=c.sadl_gamma,
            rho=c.sadl_rho,
            lambda_d=c.lambda_d,
            lambda_s=c.lambda_s,
        )

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        return int(sum(p.numel() for p in self.parameters()))

    @torch.no_grad()
    def orthogonality_error(self) -> Dict[str, float]:
        from .memory import cayley_orthogonal
        from .zero_fusion import cyclic_givens_matrix

        br = self.belief_ring
        dev = br.h0.device
        gen = torch.Generator(device="cpu").manual_seed(0)
        z = torch.randn(4, br.latent_dim, generator=gen).to(device=dev, dtype=br.h0.dtype)
        dj = torch.randn(4, br.latent_dim, generator=gen).to(device=dev, dtype=br.h0.dtype)
        pa = torch.randn(4, br.action_dim, generator=gen).clamp(-1.0, 1.0).to(device=dev, dtype=br.h0.dtype)
        feat = br._encode_content(z, dj, pa)
        rot_raw = (br.base_rot.unsqueeze(0) + math.pi * torch.tanh(br.rot_head(feat))).double()
        eye_m = torch.eye(br.state_dim, dtype=torch.float64, device=dev)
        if br.param_mode == "cyclic_givens":
            half = br.state_dim // 2
            q_mat = cyclic_givens_matrix(rot_raw[:, :half], rot_raw[:, half:])
        else:
            q_mat = cayley_orthogonal(rot_raw, br.state_dim)
        mem_err = float((q_mat.transpose(-1, -2) @ q_mat - eye_m).abs().max().item())

        sr = self.surprise_ring
        q_dyn = cyclic_givens_matrix(
            sr.theta_even.double().unsqueeze(0),
            sr.theta_odd.double().unsqueeze(0),
        )[0]
        eye_d = torch.eye(sr.dyn_dim, dtype=torch.float64, device=sr.theta_even.device)
        dyn_err = float((q_dyn.T @ q_dyn - eye_d).abs().max().item())
        return {
            "mem_ortho_err": mem_err,
            "dyn_ortho_err": dyn_err,
            "max_ortho_err": max(mem_err, dyn_err),
        }

    def encode(
        self,
        rgb: torch.Tensor | np.ndarray,
        proprio: Optional[torch.Tensor | np.ndarray] = None,
        *,
        update_bn: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode RGB frames + proprioception -> ``(H [..., enc_dim], Z [..., latent_dim])``.

        Accepts ``[B, H, W, 3]``, ``[B, 3, H, W]``, ``[B, T, H, W, 3]``, or ``[B, T, 3, H, W]``.
        Set ``update_bn=False`` when encoding low-variance/constant neutral ``goal_rgb`` batches
        during training so ``BatchNorm1d`` running stats are never corrupted by zero-variance goals.
        """
        dev = self.belief_ring.h0.device
        dt = self.belief_ring.h0.dtype
        rgb_chw = normalize_rgb_tensor(rgb, device=dev, dtype=dt)

        if rgb_chw.ndim == 5:
            bsz, t_len, ch, h_img, w_img = rgb_chw.shape
            lead_shape: Tuple[int, ...] = (bsz, t_len)
            flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_img, w_img)
            if proprio is not None:
                p_t = torch.as_tensor(proprio, device=dev, dtype=dt).reshape(bsz * t_len, -1)
            else:
                p_t = None
        else:
            bsz, ch, h_img, w_img = rgb_chw.shape
            lead_shape = (bsz,)
            flat_rgb = rgb_chw
            if proprio is not None:
                p_t = torch.as_tensor(proprio, device=dev, dtype=dt)
                if p_t.ndim == 1:
                    p_t = p_t.unsqueeze(0).expand(bsz, -1)
                else:
                    p_t = p_t.reshape(bsz, -1)
            else:
                p_t = None

        n_total = flat_rgb.shape[0]
        chunk = max(1, int(self.cfg.max_enc_chunk))
        if n_total <= chunk:
            h_flat = self.encoder(flat_rgb, p_t)
        else:
            h_parts = []
            for start in range(0, n_total, chunk):
                end = min(n_total, start + chunk)
                p_slice = p_t[start:end] if p_t is not None else None
                h_parts.append(self.encoder(flat_rgb[start:end], p_slice))
            h_flat = torch.cat(h_parts, dim=0)

        if self.cfg.projector_norm == "batch" and self.training and (h_flat.shape[0] <= 1 or not update_bn):
            was_tr = self.projector.training
            self.projector.eval()
            z_flat = self.projector(h_flat)
            self.projector.train(was_tr)
        else:
            z_flat = self.projector(h_flat)

        return h_flat.view(*lead_shape, self.cfg.enc_dim), z_flat.view(*lead_shape, self.cfg.latent_dim)

    def predict_next(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        action: torch.Tensor,
        *,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_m_ro = self.belief_ring.readout(h_mem)
        delta_z = self.predictor(torch.cat([z_t, h_m_ro, action], dim=-1))
        if h_dyn is not None:
            h_d_ro = self.surprise_ring.readout(h_dyn)
            delta_z = delta_z + self.dyn_pred_residual(torch.cat([h_d_ro, action], dim=-1))
        return z_t + delta_z

    def _apply_action_head(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        h_m_ro = self.belief_ring.readout(h_mem)
        h_d_ro = self.surprise_ring.readout(h_dyn)
        inp = torch.cat([z_t, h_m_ro, h_d_ro, intent, prev_action], dim=-1)
        return torch.tanh(self.action_operator(inp))

    def act_direct(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        return self._apply_action_head(z_t, h_mem, h_dyn, z_goal.detach() - z_t, prev_action)

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        a_dir = self.act_direct(z_t, h_mem, h_dyn, z_goal, prev_action)
        a_dir = _call_adapter_control_action(adapter, a_dir, z_t=z_t, h_dyn=h_dyn)

        k = max(2, int(self.cfg.guarded_candidates))
        noise = torch.randn(bsz, k - 1, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.30
        cands = torch.cat([a_dir.unsqueeze(1), (a_dir.unsqueeze(1) + noise).clamp(-1.0, 1.0)], dim=1)

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        hm_rep = h_mem.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)

        a_step = cands.reshape(bsz * k, -1)
        for step_h in range(max(1, int(self.cfg.guarded_horizon))):
            a_fwd = _call_adapter_forward_gauge(adapter, a_step, z_t=z_cur)
            z_cur = self.predict_next(z_cur, hm_rep, a_fwd, h_dyn=hd_rep)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            if step_h + 1 < int(self.cfg.guarded_horizon):
                a_next = self.act_direct(z_cur, hm_rep, hd_rep, zg_rep, a_fwd)
                a_next = _call_adapter_control_action(adapter, a_next, z_t=z_cur, h_dyn=hd_rep)
                a_step = a_next

        cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, k)
        dir_cost = cost[:, 0]
        best_cost, best_idx = cost.min(dim=1)
        use_best = best_cost < (1.0 - float(self.cfg.guarded_margin)) * dir_cost
        chosen_idx = torch.where(use_best, best_idx, torch.zeros_like(best_idx))
        return cands[torch.arange(bsz, device=dev), chosen_idx]

    @torch.no_grad()
    def act_mppi(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        n_samp = max(8, int(self.cfg.mppi_samples))
        horizon = max(1, int(self.cfg.mppi_horizon))

        mean_actions = []
        z_w = z_t
        pa_w = prev_action
        for _ in range(horizon):
            a_w = self.act_direct(z_w, h_mem, h_dyn, z_goal, pa_w)
            a_w = _call_adapter_control_action(adapter, a_w, z_t=z_w, h_dyn=h_dyn)
            mean_actions.append(a_w)
            a_fwd = _call_adapter_forward_gauge(adapter, a_w, z_t=z_w)
            z_w = self.predict_next(z_w, h_mem, a_fwd, h_dyn=h_dyn)
            pa_w = a_fwd
        mean_seq = torch.stack(mean_actions, dim=1)

        noise = torch.randn(
            bsz, n_samp, horizon, self.cfg.action_dim, generator=gen, device=dev, dtype=dt
        ) * float(self.cfg.mppi_noise_std)
        cands = (mean_seq.unsqueeze(1) + noise).clamp(-1.0, 1.0)
        cands[:, 0] = mean_seq

        z_cur = z_t.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        hm_rep = h_mem.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)

        total_cost = torch.zeros(bsz * n_samp, device=dev, dtype=dt)
        for h_i in range(horizon):
            a_h = cands[:, :, h_i, :].reshape(bsz * n_samp, -1)
            a_fwd = _call_adapter_forward_gauge(adapter, a_h, z_t=z_cur)
            z_cur = self.predict_next(z_cur, hm_rep, a_fwd, h_dyn=hd_rep)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            w_h = 2.0 if h_i == horizon - 1 else 0.5
            total_cost = total_cost + w_h * ((z_cur - zg_rep) ** 2).sum(dim=-1)

        cost_2d = total_cost.view(bsz, n_samp)
        cost_shifted = cost_2d - cost_2d.min(dim=1, keepdim=True).values
        weights = torch.softmax(-cost_shifted / max(float(self.cfg.mppi_temp), 1e-4), dim=1)
        return torch.einsum("bn,bna->ba", weights, cands[:, :, 0, :]).clamp(-1.0, 1.0)

    # ------------------------------------------------------------------
    # Live Closed-Loop Visual Control API
    # ------------------------------------------------------------------

    def reset_episode_memory(
        self,
        batch_size: int = 1,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> OnlineZeroState:
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else next(self.parameters()).dtype
        return OnlineZeroState(
            h_mem=self.belief_ring.init_state(batch_size, device=dev, dtype=dt),
            h_dyn=self.surprise_ring.init_state(batch_size, device=dev, dtype=dt),
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.cfg.action_dim, device=dev, dtype=dt),
            step=0,
        )

    reset_online_state = reset_episode_memory

    def step_online_rings(
        self,
        rgb_t: torch.Tensor | np.ndarray,
        proprio_t: Optional[torch.Tensor | np.ndarray],
        prev_action: torch.Tensor,
        state: OnlineZeroState,
    ) -> Tuple[torch.Tensor, torch.Tensor, OnlineZeroState, Dict[str, torch.Tensor]]:
        h_enc, z_t = self.encode(rgb_t, proprio_t)
        if state.prev_z is None:
            delta_jepa = torch.zeros_like(z_t)
            h_dyn_next = state.h_dyn
            g_dyn = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
        else:
            z_hat = self.predict_next(state.prev_z, state.h_mem, prev_action, h_dyn=None)
            delta_jepa = z_t - z_hat.detach()
            h_dyn_next, g_dyn = self.surprise_ring.step(state.h_dyn, delta_jepa, prev_action)

        h_mem_next, mem_diag = self.belief_ring.step(state.h_mem, z_t, delta_jepa, prev_action=prev_action)
        next_state = OnlineZeroState(
            h_mem=h_mem_next,
            h_dyn=h_dyn_next,
            prev_z=z_t,
            prev_a=prev_action,
            step=state.step + 1,
        )
        return h_enc, z_t, next_state, {
            "h_enc": h_enc,
            "z_t": z_t,
            "delta_jepa": delta_jepa,
            "jepa_surprise_sq": delta_jepa.pow(2).sum(dim=-1),
            "g_rot": mem_diag["g_rot"],
            "g_write": mem_diag["g_write"],
            "g_dyn": g_dyn,
        }

    @torch.inference_mode()
    def step_control(
        self,
        rgb_t: torch.Tensor | np.ndarray,
        proprio_t: Optional[torch.Tensor | np.ndarray],
        goal_rgb: Optional[torch.Tensor | np.ndarray],
        prev_action: torch.Tensor | np.ndarray,
        state: Optional[OnlineZeroState] = None,
        *,
        z_goal_cached: Optional[torch.Tensor] = None,
        goal_proprio: Optional[torch.Tensor | np.ndarray] = None,
        mode: str = "direct",
        adapter: Optional[Any] = None,
        seed: int = 0,
        _dev: Optional[torch.device] = None,
        _dt: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if self.training:
            self.eval()
        dev = _dev if _dev is not None else self.belief_ring.h0.device
        dt = _dt if _dt is not None else self.belief_ring.h0.dtype

        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt)
        if pa_t.ndim == 1:
            pa_t = pa_t.unsqueeze(0)
        bsz = pa_t.shape[0]

        cur_state = state if state is not None else self.reset_episode_memory(bsz, device=dev, dtype=dt)
        pa_ring = _call_adapter_forward_gauge(adapter, pa_t, z_t=cur_state.prev_z)
        _, z_t, next_state, diag = self.step_online_rings(rgb_t, proprio_t, pa_ring, cur_state)

        if z_goal_cached is not None:
            z_goal = z_goal_cached
        elif goal_rgb is not None:
            _, z_goal = self.encode(goal_rgb, goal_proprio)
            if z_goal.shape[0] == 1 and bsz > 1:
                z_goal = z_goal.expand(bsz, -1)
        else:
            raise ValueError("Either goal_rgb or z_goal_cached must be provided")

        pa_ctrl = _call_adapter_forward_gauge(adapter, pa_t, z_t=z_t)
        h_mem_eff = next_state.h_mem
        if adapter is not None and hasattr(adapter, "transform_belief"):
            h_mem_eff = adapter.transform_belief(h_mem_eff)

        if mode == "direct":
            act = self.act_direct(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl)
            act = _call_adapter_control_action(adapter, act, z_t=z_t, h_dyn=next_state.h_dyn)
        elif mode == "guarded":
            act = self.act_guarded(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl, adapter=adapter, seed=seed + next_state.step)
        elif mode == "mppi":
            act = self.act_mppi(z_t, h_mem_eff, next_state.h_dyn, z_goal, pa_ctrl, adapter=adapter, seed=seed + next_state.step)
        else:
            raise ValueError(f"Unknown control mode: {mode}")

        return act, {
            "state": next_state,
            "h_mem": next_state.h_mem,
            "h_dyn": next_state.h_dyn,
            "z_t": z_t,
            "delta_jepa": diag["delta_jepa"],
            "jepa_surprise_sq": diag["jepa_surprise_sq"],
            "g_rot": diag["g_rot"],
            "g_write": diag["g_write"],
            "g_dyn": diag["g_dyn"],
        }

    def _build_direct_cuda_graph_runner(
        self,
        dev: torch.device,
        dt: torch.dtype,
    ) -> Optional[Dict[str, Any]]:
        """Capture a reusable CUDA Graph for ``< 0.5 ms`` (``> 2 kHz``) bit-exact direct visual control."""
        if dev.type != "cuda" or dt != torch.float32:
            return None
        try:
            c = self.cfg
            self.eval()
            with torch.cuda.device(dev), torch.inference_mode():
                rgb_u8_dev = torch.empty(c.img_size, c.img_size, c.in_channels, device=dev, dtype=torch.uint8)
                prop_buf = torch.zeros(1, max(1, c.proprio_dim), device=dev, dtype=dt)
                pa_buf = torch.zeros(1, c.action_dim, device=dev, dtype=dt)
                hm_buf = self.belief_ring.init_state(1, device=dev, dtype=dt)
                hd_buf = self.surprise_ring.init_state(1, device=dev, dtype=dt)
                pz_buf = torch.zeros(1, c.latent_dim, device=dev, dtype=dt)
                has_pz_buf = torch.zeros(1, 1, device=dev, dtype=dt)
                zg_buf = torch.zeros(1, c.latent_dim, device=dev, dtype=dt)

                def _step_ops() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    rgb_f = rgb_u8_dev.permute(2, 0, 1).unsqueeze(0).to(dtype=dt).mul_(2.0 / 255.0).sub_(1.0)
                    p_in = prop_buf if c.proprio_dim > 0 else None
                    h_e = self.encoder(rgb_f, p_in)
                    z_t = self.projector(h_e)
                    z_hat = self.predict_next(pz_buf, hm_buf, pa_buf, h_dyn=None)
                    dj = has_pz_buf * (z_t - z_hat)
                    hd_cand, _ = self.surprise_ring.step(hd_buf, dj, pa_buf)
                    hd_new = torch.where(has_pz_buf > 0.5, hd_cand, hd_buf)
                    hm_new, _ = self.belief_ring.step(hm_buf, z_t, dj, prev_action=pa_buf)
                    act_out = self.act_direct(z_t, hm_new, hd_new, zg_buf, pa_buf)
                    return act_out, hm_new, hd_new, z_t

                # Warmup on side stream before CUDA Graph capture (device-scoped for non-cuda:0 safety!)
                rgb_u8_dev.zero_()
                stream = torch.cuda.Stream(device=dev)
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = _step_ops()
                torch.cuda.current_stream(dev).wait_stream(stream)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    act_out, hm_out, hd_out, z_out = _step_ops()

            return {
                "graph": graph,
                "rgb_u8_dev": rgb_u8_dev,
                "prop_buf": prop_buf,
                "pa_buf": pa_buf,
                "hm_buf": hm_buf,
                "hd_buf": hd_buf,
                "pz_buf": pz_buf,
                "has_pz_buf": has_pz_buf,
                "zg_buf": zg_buf,
                "act_out": act_out,
                "hm_out": hm_out,
                "hd_out": hd_out,
                "z_out": z_out,
            }
        except Exception:
            return None

    def make_live_visual_policy(
        self,
        goal_rgb: np.ndarray | torch.Tensor,
        *,
        goal_proprio: Optional[np.ndarray | torch.Tensor] = None,
        mode: str = "direct",
        adapter: Optional[Any] = None,
        seed: int = 0,
        pre_rgb_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_proprio_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        record_trace: bool = False,
        cuda_graph_runner: Optional[Dict[str, Any]] = None,
    ) -> Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray]:
        """Return stateful live visual policy ``(rgb_u8, proprio_f32, step_idx, prev_a) -> act``."""
        dev = self.belief_ring.h0.device
        dt = self.belief_ring.h0.dtype
        self.eval()
        with torch.inference_mode():
            _, z_goal_cached = self.encode(goal_rgb, goal_proprio)

        holder: Dict[str, Any] = {
            "state": self.reset_episode_memory(1, device=dev, dtype=dt),
            "trace": [],
        }

        # Causal warmup on prefix occlusion frames BEFORE first live control step
        if pre_rgb_seq is not None and len(pre_rgb_seq) > 1:
            n_pre = len(pre_rgb_seq) - 1
            zeros_a = torch.zeros(1, self.cfg.action_dim, device=dev, dtype=dt)
            pre_a = (
                torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                if pre_act_seq is not None and len(pre_act_seq) > 0
                else None
            )
            with torch.inference_mode():
                for t_p in range(n_pre):
                    if pre_a is None or t_p == 0:
                        pa_step = zeros_a
                    elif pre_a.shape[0] == n_pre:
                        pa_step = pre_a[t_p - 1 : t_p]
                    else:
                        idx_a = min(t_p, pre_a.shape[0] - 1)
                        pa_step = pre_a[idx_a : idx_a + 1]
                    prop_p = pre_proprio_seq[t_p] if pre_proprio_seq is not None else None
                    _, _, holder["state"], _ = self.step_online_rings(
                        pre_rgb_seq[t_p], prop_p, pa_step, holder["state"]
                    )

        use_cg = (
            cuda_graph_runner is not None
            and dev.type == "cuda"
            and mode == "direct"
            and adapter is None
            and not record_trace
        )
        if use_cg and cuda_graph_runner is not None:
            cg = cuda_graph_runner
            st0 = holder["state"]
            with torch.cuda.device(dev), torch.inference_mode():
                cg["zg_buf"].copy_(z_goal_cached)
                cg["hm_buf"].copy_(st0.h_mem)
                cg["hd_buf"].copy_(st0.h_dyn)
                if st0.prev_z is not None:
                    cg["pz_buf"].copy_(st0.prev_z)
                    cg["has_pz_buf"].fill_(1.0)
                else:
                    cg["pz_buf"].zero_()
                    cg["has_pz_buf"].zero_()

            c_img = self.cfg.img_size
            c_prop = self.cfg.proprio_dim

            @torch.inference_mode()
            def _cg_policy(
                rgb_u8: np.ndarray,
                proprio_f32: np.ndarray,
                step_idx: int,
                prev_a_f32: np.ndarray,
            ) -> np.ndarray:
                if rgb_u8.dtype == np.uint8 and rgb_u8.shape == (c_img, c_img, 3):
                    with torch.cuda.device(dev):
                        cg["rgb_u8_dev"].copy_(torch.from_numpy(rgb_u8), non_blocking=True)
                        if c_prop > 0 and proprio_f32 is not None:
                            cg["prop_buf"][0].copy_(torch.from_numpy(np.asarray(proprio_f32, dtype=np.float32)), non_blocking=True)
                        cg["pa_buf"][0].copy_(torch.from_numpy(np.asarray(prev_a_f32, dtype=np.float32)), non_blocking=True)
                        cg["graph"].replay()
                        cg["hm_buf"].copy_(cg["hm_out"])
                        cg["hd_buf"].copy_(cg["hd_out"])
                        cg["pz_buf"].copy_(cg["z_out"])
                        cg["has_pz_buf"].fill_(1.0)
                        return cg["act_out"][0].cpu().numpy().astype(np.float32)
                # Fallback if unusual input shape/dtype
                act, info = self.step_control(
                    rgb_u8, proprio_f32, goal_rgb=None, prev_action=prev_a_f32,
                    state=holder["state"], z_goal_cached=z_goal_cached, mode=mode,
                    adapter=adapter, seed=seed, _dev=dev, _dt=dt,
                )
                holder["state"] = info["state"]
                return act[0].cpu().numpy().astype(np.float32)

            _cg_policy.holder = holder  # type: ignore[attr-defined]
            return _cg_policy

        @torch.inference_mode()
        def _policy(
            rgb_u8: np.ndarray,
            proprio_f32: np.ndarray,
            step_idx: int,
            prev_a_f32: np.ndarray,
        ) -> np.ndarray:
            act, info = self.step_control(
                rgb_u8,
                proprio_f32,
                goal_rgb=None,
                prev_action=prev_a_f32,
                state=holder["state"],
                z_goal_cached=z_goal_cached,
                mode=mode,
                adapter=adapter,
                seed=seed,
                _dev=dev,
                _dt=dt,
            )
            holder["state"] = info["state"]
            if record_trace:
                holder["trace"].append(
                    {
                        "step": int(step_idx),
                        "surprise_sq": float(info["jepa_surprise_sq"][0].item()),
                        "g_rot": float(info["g_rot"][0, 0].item()),
                        "g_write": float(info["g_write"][0, 0].item()),
                    }
                )
            return act[0].cpu().numpy().astype(np.float32)

        _policy.holder = holder  # type: ignore[attr-defined]
        return _policy

    # ------------------------------------------------------------------
    # Sequence Rollout & Training Objectives (PO Visual Occlusion & Markov)
    # ------------------------------------------------------------------

    def forward_sequence(
        self,
        rgb_seq: torch.Tensor,
        proprio_seq: Optional[torch.Tensor],
        act_seq: torch.Tensor,
        *,
        prev_act_init: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
        pre_encoded: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Roll dual orthogonal rings causally across visual sequences ``[B, T, C, H, W]``."""
        dev = self.belief_ring.h0.device
        dt = self.belief_ring.h0.dtype
        if pre_encoded is not None:
            h_enc_all, z_all = pre_encoded
        else:
            h_enc_all, z_all = self.encode(rgb_seq, proprio_seq)

        bsz, steps, _ = z_all.shape
        h_mem = self.belief_ring.init_state(bsz, device=dev, dtype=dt)
        h_dyn = self.surprise_ring.init_state(bsz, device=dev, dtype=dt)
        pa0 = prev_act_init if prev_act_init is not None else torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)

        h_mems, h_dyns, z_hats, dj_list, g_rots, g_writes, g_means, u_means = [], [], [], [], [], [], [], []
        prev_z: Optional[torch.Tensor] = None
        for t in range(steps):
            z_t = z_all[:, t]
            if erasure_mask is not None:
                m_er = erasure_mask[:, t].unsqueeze(-1)
                z_ring_in = torch.where(m_er, torch.zeros_like(z_t), z_t)
            else:
                z_ring_in = z_t

            pa_t = pa0 if t == 0 else act_seq[:, t - 1]
            if prev_z is None:
                delta_jepa = torch.zeros_like(z_t)
            else:
                z_hat_t = self.predict_next(prev_z, h_mem, pa_t, h_dyn=None)
                z_hats.append(z_hat_t)
                delta_jepa = z_t - z_hat_t.detach()
                h_dyn, _ = self.surprise_ring.step(h_dyn, delta_jepa, pa_t)

            h_mem, diag = self.belief_ring.step(h_mem, z_ring_in, delta_jepa, prev_action=pa_t)
            h_mems.append(h_mem)
            h_dyns.append(h_dyn)
            dj_list.append(delta_jepa)
            g_rots.append(diag["g_rot"])
            g_writes.append(diag["g_write"])
            g_means.append(diag["g_mean"])
            u_means.append(diag["u_mean"])
            prev_z = z_t

        return {
            "h_enc": h_enc_all,
            "z_seq": z_all,
            "h_mem_seq": torch.stack(h_mems, dim=1),
            "h_dyn_seq": torch.stack(h_dyns, dim=1),
            "z_pred_seq": torch.stack(z_hats, dim=1) if z_hats else z_all[:, :0],
            "delta_jepa_seq": torch.stack(dj_list, dim=1),
            "g_rot_seq": torch.stack(g_rots, dim=1),
            "g_write_seq": torch.stack(g_writes, dim=1),
            "g_mean_seq": torch.stack(g_means, dim=1),
            "u_mean_seq": torch.stack(u_means, dim=1),
        }

    def compute_reg_loss(self, h_pool: torch.Tensor, z_pool: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute explicit Pixel-Space SADL (or No-SADL = 0.0) regularizer + diagnostics.

        Offloads tiny ``64x64`` float64 ``cholesky``/``slogdet`` SADL math to CPU with exact
        differentiable autograd back to GPU (~39x faster on consumer GPUs with 1:64 FP64 ratio!).
        """
        c = self.cfg
        dev = h_pool.device
        if not c.use_sadl and not c.use_demand_reg:
            with torch.no_grad():
                _, sadl_info = self.sadl(h_pool.detach().cpu(), z_pool.detach().cpu())
            return h_pool.new_zeros(()), sadl_info
        if dev.type == "cuda":
            sadl_loss_cpu, sadl_info = self.sadl(h_pool.cpu(), z_pool.cpu())
            if c.use_sadl:
                return sadl_loss_cpu.to(dev), sadl_info
            return (c.lambda_d * demand_regularizer(z_pool.cpu().double()).to(h_pool.dtype)).to(dev), sadl_info
        sadl_loss, sadl_info = self.sadl(h_pool, z_pool)
        if c.use_sadl:
            return sadl_loss, sadl_info
        return c.lambda_d * demand_regularizer(z_pool.double()).to(h_pool.dtype), sadl_info

    def training_loss_on_trajectories(
        self,
        rgb_seq: torch.Tensor,
        proprio_seq: Optional[torch.Tensor],
        act_seq: torch.Tensor,
        goal_rgb: torch.Tensor,
        *,
        goal_proprio: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        control_mask: Optional[torch.Tensor] = None,
        ctrl_starts: Optional[torch.Tensor] = None,
        gate_reg_scale: float = 1.0,
        act_scale: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """End-to-end visual trajectory loss for PO visual occlusion & continuous control."""
        c = self.cfg
        dev = self.belief_ring.h0.device
        dt = self.belief_ring.h0.dtype

        rgb_norm = normalize_rgb_tensor(rgb_seq, device=dev, dtype=dt)
        goal_norm = normalize_rgb_tensor(goal_rgb, device=dev, dtype=dt)
        if self.training and c.aug_pad > 0:
            rgb_norm = random_shift_aug(rgb_norm, c.aug_pad, rng=rng)
            goal_norm = random_shift_aug(goal_norm, c.aug_pad, rng=rng)

        bsz, t_plus1 = rgb_norm.shape[0], rgb_norm.shape[1]
        t_steps = t_plus1 - 1
        act_seq = act_seq.to(device=dev, dtype=dt)
        act_pad = torch.cat([act_seq, torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt)], dim=1)

        roll = self.forward_sequence(rgb_norm, proprio_seq, act_pad)
        z_seq = roll["z_seq"]
        h_mem_seq = roll["h_mem_seq"]
        h_dyn_seq = roll["h_dyn_seq"]
        z_pred_seq = roll["z_pred_seq"]
        h_goal, z_goal = self.encode(goal_norm, goal_proprio, update_bn=False)

        vmask = valid_mask.to(device=dev, dtype=dt) if valid_mask is not None else torch.ones(bsz, t_steps, device=dev, dtype=dt)
        cmask = control_mask.to(device=dev, dtype=dt) if control_mask is not None else vmask
        v_denom = vmask.sum().clamp_min(1.0)
        c_denom = cmask.sum().clamp_min(1.0)
        if ctrl_starts is not None:
            cs = ctrl_starts.to(device=dev, dtype=torch.long).clamp(0, max(0, t_steps - 1))
        else:
            cs = (cmask > 0.5).float().argmax(dim=1).long().clamp(0, max(0, t_steps - 1))
        has_hist = bool((cs > 0).any().item())

        # ConvNet PO occlusion branch uses pure control-phase prediction + self-supervised 8x8 pixel
        # k-NN novelty + cue-safe curtain erasure + 12-step detached curtain idempotence; ViT retains
        # its proven baseline Transformer PO training branch untouched for exact 0.0000 drift!
        use_cnn_po = has_hist and str(c.backbone).lower() == "cnn"
        if use_cnn_po:
            act_w = act_scale.to(device=dev, dtype=dt) if act_scale is not None else None

            def _act_sq(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                sq = (pred - target).pow(2)
                return (sq * act_w).mean(dim=-1) if act_w is not None else sq.mean(dim=-1)

            pre_mask = (vmask - cmask).clamp_min(0.0)
            pred_sq = (z_pred_seq - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
            loss_pred = (pred_sq * cmask).sum() / c_denom
            z_pred_pre_det = self.predict_next(
                z_seq[:, :-1].detach().reshape(-1, c.latent_dim),
                h_mem_seq[:, :-1].detach().reshape(-1, c.mem_dim),
                act_seq.reshape(-1, c.action_dim),
                h_dyn=None,
            ).view(bsz, t_steps, c.latent_dim)
            loss_pred_pre_det = (
                ((z_pred_pre_det - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * pre_mask).sum()
                / pre_mask.sum().clamp_min(1.0)
            )
            z_pred_dyn = self.predict_next(
                z_seq[:, :-1].detach().reshape(-1, c.latent_dim),
                h_mem_seq[:, :-1].detach().reshape(-1, c.mem_dim),
                act_seq.reshape(-1, c.action_dim),
                h_dyn=h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim),
            ).view(bsz, t_steps, c.latent_dim)
            loss_pred = (
                0.5 * (loss_pred + ((z_pred_dyn - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * cmask).sum() / c_denom)
                + float(c.cnn_po_w_det_pre) * loss_pred_pre_det
            )

            u_seq = roll["u_mean_seq"].squeeze(-1)
            g_seq = roll["g_mean_seq"].squeeze(-1)
            t_all = torch.arange(t_plus1, device=dev).unsqueeze(0)
            pref_m = (t_all < cs.unsqueeze(1)).to(dt)
            pref_len = min(int(cs.max().item()) + 1, t_plus1)
            k_ex = min(int(c.po_topk_exempt), max(1, int(cs.min().item())))
            pm_sub = pref_m[:, :pref_len]

            pix_p = F.adaptive_avg_pool2d(
                rgb_norm[:, :pref_len].reshape(bsz * pref_len, c.in_channels, rgb_norm.shape[-2], rgb_norm.shape[-1]),
                (8, 8),
            ).reshape(bsz, pref_len, -1)
            p_dist = torch.cdist(pix_p, pix_p, p=2).masked_fill(pm_sub.unsqueeze(1) < 0.5, 1e6)
            if pref_len >= 2:
                pix_nov = p_dist.topk(k=min(5, max(2, pref_len - 1)), dim=-1, largest=False).values[:, :, -1]
                nov_z = (pix_nov - pix_nov.mean(dim=1, keepdim=True)) / pix_nov.std(dim=1, keepdim=True).clamp_min(1e-4)
            else:
                nov_z = torch.zeros(bsz, pref_len, device=dev, dtype=dt)
            # Pure self-supervised 8x8 pixel novelty: top-4 exempt window + top-2 peak novelty frames
            nov_masked = nov_z.masked_fill(pm_sub < 0.5, -1e9)
            topk_idx = nov_masked.topk(k=k_ex, dim=1).indices
            topk2_idx = nov_masked.topk(k=min(2, k_ex), dim=1).indices
            ex_mask = torch.zeros_like(pref_m)
            ex_mask[:, :pref_len] = torch.zeros_like(pm_sub).scatter_(1, topk_idx, 1.0)
            peak2_mask = torch.zeros_like(pref_m)
            peak2_mask[:, :pref_len] = torch.zeros_like(pm_sub).scatter_(1, topk2_idx, 1.0)
            non_top_pref = (pref_m * (1.0 - ex_mask)).clamp_min(0.0)
            ntp_sub = non_top_pref[:, :pref_len]

            b_idx = torch.arange(bsz, device=dev)
            n_ntp_min = int(ntp_sub.sum(dim=1).min().item())
            shift = int(torch.randint(1, max(2, bsz), (1,), generator=rng, device=dev).item()) if bsz > 1 else 0
            other_b = (b_idx + shift) % bsz
            ntp_idx_pool = ntp_sub.topk(k=max(1, n_ntp_min), dim=1, largest=True).indices

            prev_a_seq = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt), act_seq[:, :-1]], dim=1)
            if self.training and c.prev_action_dropout > 0.0:
                drop = (torch.rand(bsz, t_steps, 1, generator=rng, device=dev) < c.prev_action_dropout).to(dt)
                prev_a_in = prev_a_seq * (1.0 - drop)
            else:
                prev_a_in = prev_a_seq

            z_in = z_seq[:, :-1].reshape(-1, c.latent_dim)
            hm_in = h_mem_seq[:, :-1].reshape(-1, c.mem_dim)
            hd_in = h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim)
            zg_rep = z_goal.unsqueeze(1).expand(bsz, t_steps, c.latent_dim).reshape(-1, c.latent_dim)
            pa_flat = prev_a_in.reshape(-1, c.action_dim)

            a_goal_pred = self.act_direct(z_in, hm_in, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
            act_sq = _act_sq(a_goal_pred, act_seq)
            lag_seq = (act_sq * cmask).sum() / c_denom
            t_grid = torch.arange(t_steps, device=dev).unsqueeze(0)
            first_mask = (t_grid == cs.unsqueeze(1)).to(dt) * cmask
            loss_first_act = (act_sq * first_mask).sum() / first_mask.sum().clamp_min(1.0)
            hm_dec = h_mem_seq[b_idx, cs]
            hm_dec_rep = hm_dec.unsqueeze(1).expand(bsz, t_steps, c.mem_dim).reshape(-1, c.mem_dim)
            a_goal_dec = self.act_direct(z_in, hm_dec_rep, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
            dec_sq = _act_sq(a_goal_dec, act_seq)

            # Anti-shortcut h_mem-only bottleneck at decision step t=cs (zeroes z_dec/h_dyn/z_goal/prev_a
            # so action_operator cannot bypass belief_ring by memorizing training-episode z_dec poses!)
            z_dec_t = z_seq[b_idx, cs]
            z_nxt_dec = z_seq[b_idx, (cs + 1).clamp(max=t_steps)].detach()
            a_dec_t = act_seq[b_idx, cs]
            a_mem_only = self.act_direct(
                torch.zeros_like(z_dec_t),
                hm_dec,
                torch.zeros_like(h_dyn_seq[b_idx, cs]),
                torch.zeros_like(z_goal),
                torch.zeros_like(prev_a_seq[b_idx, cs]),
            )
            loss_mem_bot = _act_sq(a_mem_only, a_dec_t).mean()
            loss_act_goal = (
                0.50 * lag_seq
                + 0.50 * ((dec_sq * cmask).sum() / c_denom)
                + 0.50 * loss_first_act
                + 0.75 * loss_mem_bot
            )

            # Cue-safe curtain erasure: only masks non-top-k prefix frames (never erases rare cue frames!)
            if c.w_erasure > 0.0 and t_steps >= 4:
                er_mask = (ntp_sub > 0.5) & (
                    torch.rand(bsz, pref_len, generator=rng, device=dev) < float(c.cnn_po_erasure_prob)
                )
                er_mask[:, 0] = False
                er_mask[b_idx, cs.clamp(max=pref_len - 1)] = False
                roll_er = self.forward_sequence(
                    rgb_norm[:, :pref_len],
                    None,
                    act_pad[:, :pref_len],
                    erasure_mask=er_mask,
                    pre_encoded=(roll["h_enc"][:, :pref_len], z_seq[:, :pref_len]),
                )
                hm_er_dec = roll_er["h_mem_seq"][b_idx, cs.clamp(max=pref_len - 1)]
                a_er_pred = self.act_direct(z_dec_t, hm_er_dec, h_dyn_seq[b_idx, cs], z_goal, prev_a_seq[b_idx, cs])
                a_er_mem = self.act_direct(
                    torch.zeros_like(z_dec_t),
                    hm_er_dec,
                    torch.zeros_like(h_dyn_seq[b_idx, cs]),
                    torch.zeros_like(z_goal),
                    torch.zeros_like(prev_a_seq[b_idx, cs]),
                )
                loss_erasure = (
                    F.mse_loss(self.predict_next(z_dec_t, hm_er_dec, a_dec_t), z_nxt_dec)
                    + 0.5 * _act_sq(a_er_pred, a_dec_t).mean()
                    + 0.5 * _act_sq(a_er_mem, a_dec_t).mean()
                    + 0.25 * F.mse_loss(hm_er_dec, hm_dec.detach())
                )
            else:
                loss_erasure = z_seq.new_zeros(())

            m_local = (z_seq[:, 1:] - z_seq[:, :-1]).reshape(-1, c.latent_dim)
            a_local_pred = self._apply_action_head(z_in, hm_in, hd_in, m_local, pa_flat).view(bsz, t_steps, c.action_dim)
            loss_act_local = (_act_sq(a_local_pred, act_seq) * cmask).sum() / c_denom

            valid_flat = vmask.reshape(-1) > 0.5
            h_v = roll["h_enc"][:, :-1].reshape(-1, c.enc_dim)[valid_flat]
            z_v = z_seq[:, :-1].reshape(-1, c.latent_dim)[valid_flat]
            if h_v.shape[0] > 384:
                s_idx = torch.randint(0, h_v.shape[0], (384,), generator=rng, device=dev)
                h_v, z_v = h_v[s_idx], z_v[s_idx]
            loss_reg, sadl_info = self.compute_reg_loss(torch.cat([h_v, h_goal], dim=0), torch.cat([z_v, z_goal], dim=0))

            # Sharp Self-Supervised Contrastive Event-Clock Gate: open top-2 rarest frames, hard-zero routine curtain
            dz_target = max(0.0, float(c.cnn_po_dz_target))
            u_open_t = float(c.cnn_po_u_open_target)
            if gate_reg_scale > 0.0:
                l_close = (
                    ((F.relu(u_seq - dz_target) + 3.0 * g_seq) * non_top_pref).sum()
                    / non_top_pref.sum().clamp_min(1.0)
                )
                l_open = (F.relu(u_open_t - u_seq) * peak2_mask).sum() / peak2_mask.sum().clamp_min(1.0)
                loss_gate_w = float(gate_reg_scale) * (
                    float(c.cnn_po_w_gate_reg) * l_close + float(c.cnn_po_w_gate_open) * l_open
                )
            else:
                loss_gate_w = z_seq.new_zeros(())
            loss_idemp = z_seq.new_zeros(())
            if float(c.cnn_po_w_po_idemp) > 0.0 and gate_reg_scale > 0.0 and n_ntp_min >= 2:
                h_cur = hm_dec.detach()
                h_target = h_cur
                z_d_all = z_seq.detach()
                dj_d_all = roll["delta_jepa_seq"].detach()
                for r_i in range(max(1, int(c.cnn_po_idemp_steps))):
                    rs = torch.randint(0, n_ntp_min, (bsz,), generator=rng, device=dev)
                    src_b = b_idx if (r_i % 2 == 0) else other_b
                    ti = ntp_idx_pool[src_b, rs]
                    h_cur, _ = self.belief_ring.step(h_cur, z_d_all[src_b, ti], dj_d_all[src_b, ti])
                loss_idemp = float(c.cnn_po_w_po_idemp) * float(gate_reg_scale) * F.mse_loss(h_cur, h_target)

            total = (
                c.w_pred * loss_pred
                + float(c.cnn_po_w_goal_act) * loss_act_goal
                + c.w_local_act * loss_act_local
                + c.w_erasure * loss_erasure
                + loss_reg
                + loss_gate_w
                + loss_idemp
            )
            return total, {
                "loss_total": float(total.detach()),
                "loss_pred": float(loss_pred.detach()),
                "loss_act_goal": float(loss_act_goal.detach()),
                "loss_act_local": float(loss_act_local.detach()),
                "loss_erasure": float(loss_erasure.detach()),
                "loss_reg": float(loss_reg.detach()),
                "loss_gate": float(loss_gate_w.detach()),
                "loss_idemp": float(loss_idemp.detach()),
                **sadl_info,
            }

        # 1) JEPA Forward Prediction Loss (exact baseline path for ViT PO & Markov!)
        pred_sq = (z_pred_seq - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
        if has_hist:
            pre_mask = (vmask - cmask).clamp_min(0.0)
            loss_pred = (
                0.25 * ((pred_sq * pre_mask).sum() / pre_mask.sum().clamp_min(1.0))
                + 0.75 * ((pred_sq * cmask).sum() / c_denom)
            )
        else:
            loss_pred = (pred_sq * vmask).sum() / v_denom

        z_pred_dyn = self.predict_next(
            z_seq[:, :-1].reshape(-1, c.latent_dim),
            h_mem_seq[:, :-1].reshape(-1, c.mem_dim),
            act_seq.reshape(-1, c.action_dim),
            h_dyn=h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim),
        ).view(bsz, t_steps, c.latent_dim)
        loss_pred_dyn = ((z_pred_dyn - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * vmask).sum() / v_denom
        loss_pred = 0.5 * (loss_pred + loss_pred_dyn)

        # 2) INTACT Goal-Intent & Local-Intent Action Losses
        prev_a_seq = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt), act_seq[:, :-1]], dim=1)
        if self.training and c.prev_action_dropout > 0.0:
            drop = (torch.rand(bsz, t_steps, 1, generator=rng, device=dev) < c.prev_action_dropout).to(dt)
            prev_a_in = prev_a_seq * (1.0 - drop)
        else:
            prev_a_in = prev_a_seq

        z_in = z_seq[:, :-1].reshape(-1, c.latent_dim)
        hm_in = h_mem_seq[:, :-1].reshape(-1, c.mem_dim)
        hd_in = h_dyn_seq[:, :-1].reshape(-1, c.dyn_dim)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, t_steps, c.latent_dim).reshape(-1, c.latent_dim)
        pa_flat = prev_a_in.reshape(-1, c.action_dim)

        a_goal_pred = self.act_direct(z_in, hm_in, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
        act_sq = (a_goal_pred - act_seq).pow(2).mean(dim=-1)
        loss_act_goal = (act_sq * cmask).sum() / c_denom

        if has_hist:
            t_grid = torch.arange(t_steps, device=dev).unsqueeze(0)
            first_mask = (t_grid == cs.unsqueeze(1)).to(dt) * cmask
            loss_first_act = (act_sq * first_mask).sum() / first_mask.sum().clamp_min(1.0)
            b_idx = torch.arange(bsz, device=dev)
            hm_dec = h_mem_seq[b_idx, cs]
            hm_dec_rep = hm_dec.unsqueeze(1).expand(bsz, t_steps, c.mem_dim).reshape(-1, c.mem_dim)
            a_goal_dec = self.act_direct(z_in, hm_dec_rep, hd_in, zg_rep, pa_flat).view(bsz, t_steps, c.action_dim)
            dec_sq = (a_goal_dec - act_seq).pow(2).mean(dim=-1)
            loss_act_goal = 0.5 * loss_act_goal + 0.5 * ((dec_sq * cmask).sum() / c_denom) + 0.75 * loss_first_act

        m_local = (z_seq[:, 1:] - z_seq[:, :-1]).reshape(-1, c.latent_dim)
        a_local_pred = self._apply_action_head(z_in, hm_in, hd_in, m_local, pa_flat).view(bsz, t_steps, c.action_dim)
        loss_act_local = ((a_local_pred - act_seq).pow(2).mean(dim=-1) * cmask).sum() / c_denom

        # 3) Causal MemJEPA Latent Erasure (reuses pre-encoded z_seq — zero extra CNN/ViT pass!)
        if c.w_erasure > 0.0 and t_steps >= 4:
            if has_hist:
                max_cs = int(cs.max().item())
                pref_len = min(max_cs + 1, t_plus1)
                er_mask = torch.rand(bsz, pref_len, generator=rng, device=dev) < c.erasure_prob
                er_mask[:, 0] = False
                b_idx = torch.arange(bsz, device=dev)
                er_mask[b_idx, cs.clamp(max=pref_len - 1)] = False
                roll_er = self.forward_sequence(
                    rgb_norm[:, :pref_len],
                    None,
                    act_pad[:, :pref_len],
                    erasure_mask=er_mask,
                    pre_encoded=(roll["h_enc"][:, :pref_len], z_seq[:, :pref_len]),
                )
                hm_er_dec = roll_er["h_mem_seq"][b_idx, cs.clamp(max=pref_len - 1)]
                z_dec_t = z_seq[b_idx, cs]
                z_nxt_dec = z_seq[b_idx, (cs + 1).clamp(max=t_steps)].detach()
                a_dec_t = act_seq[b_idx, cs]
                pa_dec_t = prev_a_seq[b_idx, cs]
                hd_dec_t = h_dyn_seq[b_idx, cs]
                loss_erasure = F.mse_loss(
                    self.predict_next(z_dec_t, hm_er_dec, a_dec_t), z_nxt_dec
                ) + F.mse_loss(
                    self.act_direct(z_dec_t, hm_er_dec, hd_dec_t, z_goal, pa_dec_t), a_dec_t
                )
            else:
                er_mask = torch.rand(bsz, t_plus1, generator=rng, device=dev) < c.erasure_prob
                er_mask[:, 0] = False
                roll_er = self.forward_sequence(
                    rgb_norm,
                    None,
                    act_pad,
                    erasure_mask=er_mask,
                    pre_encoded=(roll["h_enc"], z_seq),
                )
                er_pred_sq = (roll_er["z_pred_seq"] - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
                loss_erasure = (er_pred_sq * vmask).sum() / v_denom
        else:
            loss_erasure = z_seq.new_zeros(())

        # 4) Explicit Pixel-Space SADL (H vs Z) over well-populated valid frames (prevents null saturation!)
        valid_flat = vmask.reshape(-1) > 0.5
        h_v = roll["h_enc"][:, :-1].reshape(-1, c.enc_dim)[valid_flat]
        z_v = z_seq[:, :-1].reshape(-1, c.latent_dim)[valid_flat]
        if h_v.shape[0] > 384:
            s_idx = torch.randint(0, h_v.shape[0], (384,), generator=rng, device=dev)
            h_v, z_v = h_v[s_idx], z_v[s_idx]
        h_pool = torch.cat([h_v, h_goal], dim=0)
        z_pool = torch.cat([z_v, z_goal], dim=0)
        loss_reg, sadl_info = self.compute_reg_loss(h_pool, z_pool)

        # 5) Self-Supervised PO Top-k-Exempt Gate Deadzone + Post-Prefix Distractor Idempotence (L=16->48!)
        loss_idemp = z_seq.new_zeros(())
        if has_hist:
            vm_p1 = torch.cat([torch.ones(bsz, 1, device=dev, dtype=dt), vmask], dim=1).unsqueeze(-1)
            v_p1_den = vm_p1.sum().clamp_min(1.0)
            u_seq = roll["u_mean_seq"].squeeze(-1)  # [B, T+1]
            g_seq = roll["g_mean_seq"].squeeze(-1)  # [B, T+1]

            # Exempt top-k highest-gate prefix steps per episode (purely self-supervised, ZERO cue labels!)
            t_all = torch.arange(t_plus1, device=dev).unsqueeze(0)
            pref_m = (t_all < cs.unsqueeze(1)).to(dt)
            k_ex = min(int(c.po_topk_exempt), max(1, int(cs.min().item())))
            scores = u_seq.detach().masked_fill(pref_m < 0.5, -1e9)
            topk_idx = scores.topk(k=k_ex, dim=1).indices
            ex_mask = torch.zeros_like(pref_m)
            ex_mask.scatter_(1, topk_idx, 1.0)
            non_top_pref = (pref_m * (1.0 - ex_mask)).clamp_min(0.0)
            nt_den = non_top_pref.sum().clamp_min(1.0)

            w_g_eff = float(c.w_gate_reg) * float(gate_reg_scale)
            if w_g_eff > 0.0:
                g_m = (g_seq * vm_p1.squeeze(-1)).sum() / v_p1_den
                u_nt = (u_seq * non_top_pref).sum() / nt_den
                loss_gate = 0.50 * g_m + 0.50 * u_nt
            else:
                loss_gate = z_seq.new_zeros(())

            # Distractor idempotence: replaying 4 low-gate non-top-k prefix frames on h_dec leaves h_dec invariant!
            if c.w_po_idemp > 0.0 and gate_reg_scale > 0.0 and float(non_top_pref.sum().item()) >= float(bsz):
                b_idx = torch.arange(bsz, device=dev)
                h_cur = h_mem_seq[b_idx, cs].detach()
                h_target = h_cur
                # Pick 4 lowest-gate distractor steps from prefix per episode
                dist_scores = u_seq.detach().masked_fill(non_top_pref < 0.5, 1e9)
                n_rep = min(4, max(1, int(cs.min().item()) - k_ex))
                dist_idx = dist_scores.topk(k=n_rep, dim=1, largest=False).indices
                z_d_all = z_seq.detach()
                dj_d_all = roll["delta_jepa_seq"].detach()
                for r_i in range(n_rep):
                    ti = dist_idx[:, r_i]
                    h_cur, _ = self.belief_ring.step(h_cur, z_d_all[b_idx, ti], dj_d_all[b_idx, ti])
                loss_idemp = float(c.w_po_idemp) * float(gate_reg_scale) * F.mse_loss(h_cur, h_target)
        else:
            w_g_eff = float(c.w_gate_reg_markov)
            loss_gate = (
                0.5 * (roll["g_rot_seq"].mean() + roll["g_write_seq"].mean())
                if w_g_eff > 0.0
                else z_seq.new_zeros(())
            )

        total = (
            c.w_pred * loss_pred
            + c.w_goal_act * loss_act_goal
            + c.w_local_act * loss_act_local
            + c.w_erasure * loss_erasure
            + loss_reg
            + w_g_eff * loss_gate
            + loss_idemp
        )
        return total, {
            "loss_total": float(total.detach()),
            "loss_pred": float(loss_pred.detach()),
            "loss_act_goal": float(loss_act_goal.detach()),
            "loss_act_local": float(loss_act_local.detach()),
            "loss_erasure": float(loss_erasure.detach()),
            "loss_reg": float(loss_reg.detach()),
            "loss_idemp": float(loss_idemp.detach()),
            "exc_h": sadl_info["exc_h"],
            "tr": sadl_info["tr"],
            "eff_rank_h": sadl_info["eff_rank_h"],
            "eff_rank_z": sadl_info["eff_rank_z"],
        }


# ---------------------------------------------------------------------------
# Visual Episode Collation & Representation Health Audit (SADL + Shuffled Null)
# ---------------------------------------------------------------------------


def collate_visual_trajectories(
    episodes: Sequence[Any],
    *,
    action_dim: int,
    proprio_dim: int,
) -> Dict[str, Any]:
    """Collate variable-length visual episodes into CPU uint8 RGB + float32 proprio/action tensors.

    Keeps full dataset ``uint8`` on CPU RAM and streams only minibatches to GPU so VRAM stays low.
    Duck-types ``VisualEpisode`` (``rgb_seq``, ``proprio_seq``, ``nav_rgb``, ``nav_proprio``,
    ``nav_actions``, ``hist_actions``, ``goal_rgb``, optional ``goal_proprio``).
    """
    rgb_seqs: List[np.ndarray] = []
    prop_seqs: List[np.ndarray] = []
    act_seqs: List[np.ndarray] = []
    goal_rgbs: List[np.ndarray] = []
    goal_props: List[np.ndarray] = []
    ctrl_starts: List[int] = []

    for ep in episodes:
        full_rgb = _ep_field(ep, "full_rgb", "traj_rgb")
        full_prop = _ep_field(ep, "full_proprio", "traj_proprio")
        full_a = _ep_field(ep, "full_actions", "traj_actions")
        if full_rgb is not None and full_a is not None:
            r_arr = np.asarray(full_rgb)
            a_arr = np.asarray(full_a, dtype=np.float32)
            p_arr = (
                np.asarray(full_prop, dtype=np.float32)
                if full_prop is not None
                else np.zeros((r_arr.shape[0], proprio_dim), dtype=np.float32)
            )
            c_start = int(_ep_field(ep, "control_start_step", "decision_step", default=0))
        else:
            pre_r = _ep_field(ep, "rgb_seq")
            pre_p = _ep_field(ep, "proprio_seq")
            nav_r = _ep_field(ep, "nav_rgb")
            nav_p = _ep_field(ep, "nav_proprio")
            nav_a = _ep_field(ep, "nav_actions", "actions")

            if nav_r is not None and nav_a is not None and len(nav_a) > 0:
                nav_r_arr = np.asarray(nav_r)
                nav_a_arr = np.asarray(nav_a, dtype=np.float32)
                nav_p_arr = (
                    np.asarray(nav_p, dtype=np.float32)
                    if nav_p is not None
                    else np.zeros((nav_r_arr.shape[0], proprio_dim), dtype=np.float32)
                )
                if pre_r is not None and len(pre_r) > 1:
                    pre_r_arr = np.asarray(pre_r)
                    n_pre = pre_r_arr.shape[0] - 1
                    pre_p_arr = (
                        np.asarray(pre_p, dtype=np.float32)
                        if pre_p is not None and len(pre_p) == pre_r_arr.shape[0]
                        else np.zeros((pre_r_arr.shape[0], proprio_dim), dtype=np.float32)
                    )
                    hist_a = _ep_field(ep, "hist_actions")
                    if hist_a is not None and len(hist_a) == n_pre:
                        pre_a_arr = np.asarray(hist_a, dtype=np.float32)
                    else:
                        pre_a_arr = np.zeros((n_pre, action_dim), dtype=np.float32)
                    r_arr = np.concatenate([pre_r_arr[:-1], nav_r_arr], axis=0)
                    p_arr = np.concatenate([pre_p_arr[:-1], nav_p_arr], axis=0)
                    a_arr = np.concatenate([pre_a_arr, nav_a_arr], axis=0)
                    c_start = n_pre
                else:
                    r_arr = nav_r_arr
                    p_arr = nav_p_arr
                    a_arr = nav_a_arr
                    c_start = 0
            else:
                raise ValueError("VisualEpisode must supply nav_rgb+nav_actions or full_rgb+full_actions")

        g_rgb = _ep_field(ep, "goal_rgb")
        g_rgb_arr = np.asarray(g_rgb if g_rgb is not None else r_arr[-1])
        g_prop = _ep_field(ep, "goal_proprio")
        g_prop_arr = (
            np.asarray(g_prop, dtype=np.float32)
            if g_prop is not None
            else np.zeros((proprio_dim,), dtype=np.float32)
        )

        # Ensure exact T+1 frames for T actions
        t_a = a_arr.shape[0]
        if r_arr.shape[0] < t_a + 1:
            pad_n = t_a + 1 - r_arr.shape[0]
            r_arr = np.concatenate([r_arr, np.repeat(r_arr[-1:], pad_n, axis=0)], axis=0)
            p_arr = np.concatenate([p_arr, np.repeat(p_arr[-1:], pad_n, axis=0)], axis=0)
        elif r_arr.shape[0] > t_a + 1:
            r_arr = r_arr[: t_a + 1]
            p_arr = p_arr[: t_a + 1]

        rgb_seqs.append(r_arr)
        prop_seqs.append(p_arr)
        act_seqs.append(a_arr)
        goal_rgbs.append(g_rgb_arr)
        goal_props.append(g_prop_arr)
        ctrl_starts.append(c_start)

    bsz = len(rgb_seqs)
    max_t = max(a.shape[0] for a in act_seqs)
    img_shape = rgb_seqs[0].shape[1:]
    rgb_dtype = rgb_seqs[0].dtype

    rgb_pad = np.zeros((bsz, max_t + 1, *img_shape), dtype=rgb_dtype)
    prop_pad = np.zeros((bsz, max_t + 1, proprio_dim), dtype=np.float32)
    act_pad = np.zeros((bsz, max_t, action_dim), dtype=np.float32)
    valid_mask = np.zeros((bsz, max_t), dtype=np.float32)
    control_mask = np.zeros((bsz, max_t), dtype=np.float32)

    for i, (r_arr, p_arr, a_arr, c_s) in enumerate(zip(rgb_seqs, prop_seqs, act_seqs, ctrl_starts)):
        t_i = a_arr.shape[0]
        rgb_pad[i, : t_i + 1] = r_arr
        prop_pad[i, : t_i + 1] = p_arr
        if t_i < max_t:
            rgb_pad[i, t_i + 1 :] = r_arr[-1]
            prop_pad[i, t_i + 1 :] = p_arr[-1]
        act_pad[i, :t_i] = a_arr
        valid_mask[i, :t_i] = 1.0
        control_mask[i, min(c_s, t_i) : t_i] = 1.0

    return {
        "rgb_seq": torch.from_numpy(rgb_pad),
        "proprio_seq": torch.from_numpy(prop_pad),
        "act_seq": torch.from_numpy(act_pad),
        "goal_rgb": torch.from_numpy(np.stack(goal_rgbs, axis=0)),
        "goal_proprio": torch.from_numpy(np.stack(goal_props, axis=0)),
        "valid_mask": torch.from_numpy(valid_mask),
        "control_mask": torch.from_numpy(control_mask),
        "ctrl_starts": torch.tensor(ctrl_starts, dtype=torch.long),
    }


@torch.no_grad()
def measure_visual_representation_health(
    model: nn.Module,
    episodes: Sequence[Any],
    *,
    max_frames: int = 512,
    n_shuffles: int = 64,
    seed: int = 0,
    gamma: float = 9.0,
    rho: float = 1e-3,
    batch_size: int = 128,
) -> Dict[str, float]:
    """Compute exact Pixel-Space SADL health (``eff_rank_h``, ``eff_rank_z``, ``transmission``, shuffled null)."""
    model.eval()
    rgb_list: List[np.ndarray] = []
    prop_list: List[np.ndarray] = []
    prop_dim = int(getattr(getattr(model, "cfg", None), "proprio_dim", 0))

    for ep in episodes:
        pre_r = _ep_field(ep, "rgb_seq")
        pre_p = _ep_field(ep, "proprio_seq")
        if pre_r is not None and len(pre_r) > 1:
            r_pre = np.asarray(pre_r)
            p_pre = (
                np.asarray(pre_p, dtype=np.float32)
                if pre_p is not None and len(pre_p) == len(r_pre)
                else np.zeros((len(r_pre), prop_dim), dtype=np.float32)
            )
            for k in range(len(r_pre) - 1):
                rgb_list.append(r_pre[k])
                prop_list.append(p_pre[k])

        nav_r = _ep_field(ep, "nav_rgb", "full_rgb", "rgb_seq")
        nav_p = _ep_field(ep, "nav_proprio", "full_proprio", "proprio_seq")
        if nav_r is None:
            continue
        r_arr = np.asarray(nav_r)
        p_arr = (
            np.asarray(nav_p, dtype=np.float32)
            if nav_p is not None and len(nav_p) == len(r_arr)
            else np.zeros((len(r_arr), prop_dim), dtype=np.float32)
        )
        for k in range(len(r_arr)):
            rgb_list.append(r_arr[k])
            prop_list.append(p_arr[k])
        g_r = _ep_field(ep, "goal_rgb")
        if g_r is not None:
            g_p = _ep_field(ep, "goal_proprio")
            rgb_list.append(np.asarray(g_r))
            prop_list.append(
                np.asarray(g_p, dtype=np.float32) if g_p is not None else np.zeros((prop_dim,), dtype=np.float32)
            )

    if len(rgb_list) < 4:
        return {
            "eff_rank_h": 0.0,
            "eff_rank_z": 0.0,
            "exc_h": 0.0,
            "exc_z": 0.0,
            "transmission": 0.0,
            "shuffled_null_mean": 0.0,
            "shuffled_null_gap": 0.0,
            "p_value": 1.0,
            "saturated_null": True,
            "n_frames": float(len(rgb_list)),
        }

    # Deterministically subsample up to max_frames evenly across all collected frames
    if len(rgb_list) > max_frames:
        idxs = np.linspace(0, len(rgb_list) - 1, num=max_frames, dtype=np.int64)
        rgb_arr = np.stack([rgb_list[i] for i in idxs], axis=0)
        prop_arr = np.stack([prop_list[i] for i in idxs], axis=0)
    else:
        rgb_arr = np.stack(rgb_list, axis=0)
        prop_arr = np.stack(prop_list, axis=0)

    hs, zs = [], []
    n_fr = rgb_arr.shape[0]
    for start in range(0, n_fr, batch_size):
        end = min(n_fr, start + batch_size)
        p_in = prop_arr[start:end] if prop_dim > 0 else None
        h_b, z_b = model.encode(rgb_arr[start:end], p_in)  # type: ignore[operator]
        hs.append(h_b.detach().cpu())
        zs.append(z_b.detach().cpu())
    h_all = torch.cat(hs, dim=0)
    z_all = torch.cat(zs, dim=0)

    diag = shuffled_transmission_null(
        h_all,
        z_all,
        n_shuffles=int(n_shuffles),
        seed=int(seed),
        gamma=float(gamma),
        rho=float(rho),
    )
    return {
        "eff_rank_h": float(diag["eff_rank_h"]),
        "eff_rank_z": float(diag["eff_rank_z"]),
        "exc_h": float(diag["exc_h"]),
        "exc_z": float(diag["exc_z"]),
        "transmission": float(diag["tr"]),
        "shuffled_null_mean": float(diag["shuffled_mean"]),
        "shuffled_null_gap": float(diag["tr_excess"]),
        "p_value": float(diag["p_value"]),
        "saturated_null": bool(diag["saturated_null"]),
        "n_frames": float(n_fr),
    }


# ---------------------------------------------------------------------------
# Visual MQR-JEPA-Zero Unified Trainer & Closed-Loop Evaluator
# ---------------------------------------------------------------------------


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def train_visual_zero_model(
    train_episodes: Sequence[Any],
    cfg: VisualSharedConfig,
    *,
    seed: int = 0,
    steps: int = 260,
    batch_size: int = 16,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    device: torch.device | str = "cuda:0",
    encoder: Optional[nn.Module] = None,
    projector: Optional[nn.Module] = None,
) -> VisualMQRJEPAZeroWorldModel:
    """Train ``VisualMQRJEPAZeroWorldModel`` deterministically on GPU (``< 2.5 GB`` VRAM) or CPU.

    - Markov visual tasks use hybrid dense-transition batching (``mb_trans=160``) + live-ring
      chunks so visual encoder gradients are low-variance, fast, and smooth.
    - Partially observable visual occlusion tasks run full causal visual sequence rollouts
      with self-supervised top-``k``-exempt Hard-Zero deadzone + distractor idempotence.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = _resolve_device(device)

    model = VisualMQRJEPAZeroWorldModel(cfg, encoder=encoder, projector=projector).to(dev)
    lr_val = float(cfg.lr if lr is None else lr)
    wd_val = float(cfg.weight_decay if weight_decay is None else weight_decay)

    data = collate_visual_trajectories(
        train_episodes,
        action_dim=cfg.action_dim,
        proprio_dim=cfg.proprio_dim,
    )
    rgb_all = data["rgb_seq"]         # CPU uint8 [N, T+1, H, W, 3]
    prop_all = data["proprio_seq"]    # CPU float32 [N, T+1, Dp]
    act_all = data["act_seq"]         # CPU float32 [N, T, Da]
    goal_rgb_all = data["goal_rgb"]
    goal_prop_all = data["goal_proprio"]
    vm_all = data["valid_mask"]
    cm_all = data["control_mask"]
    cs_all = data["ctrl_starts"]

    n_eps = int(rgb_all.shape[0])
    has_hist = bool((cs_all > 0).any().item())
    n_steps = max(1, int(steps))
    use_cnn_po = has_hist and str(cfg.backbone).lower() == "cnn"

    if use_cnn_po:
        # ConvNet PO SADL balance & dual-group AdamW (ViT retains exact baseline schedule!)
        model.sadl.lambda_d = float(cfg.cnn_po_lambda_d)
        model.sadl.lambda_s = float(cfg.cnn_po_lambda_s)
        ring_ids = {id(p) for p in model.belief_ring.parameters()} | {id(p) for p in model.surprise_ring.parameters()}
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in model.parameters() if id(p) not in ring_ids], "lr": lr_val},
                {"params": [p for p in model.parameters() if id(p) in ring_ids], "lr": lr_val * float(cfg.cnn_po_ring_lr_mult)},
            ],
            weight_decay=wd_val,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=wd_val)

    lr_warmup = min(20, max(1, n_steps // 12))

    def _lr_lambda(step_i: int) -> float:
        if step_i < lr_warmup:
            return 0.1 + 0.9 * float(step_i + 1) / float(lr_warmup)
        prog = float(step_i - lr_warmup) / float(max(1, n_steps - lr_warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 137)
    dev_rng = torch.Generator(device=dev).manual_seed(int(seed) + 277)

    model.train()
    if has_hist:
        mb = min(max(4, int(batch_size)), n_eps)
        warmup_end = int((0.03 if use_cnn_po else 0.42) * n_steps)
        ramp_len = max(1, int((0.18 if use_cnn_po else 0.38) * n_steps))
        g_clip = float(cfg.cnn_po_grad_clip) if use_cnn_po else float(cfg.grad_clip)

        act_scale: Optional[torch.Tensor] = None
        if use_cnn_po and int((cm_all > 0.5).sum().item()) > 1:
            a_var = act_all[cm_all > 0.5].var(dim=0, unbiased=False)
            dim_bal = (0.35 * a_var.max() / a_var.clamp_min(0.05)).clamp(1.0, 3.5)
            eff_var = (a_var * dim_bal).mean()
            task_gain = (0.10 / eff_var.clamp_min(0.02)).clamp(1.0, 2.5)
            act_scale = (dim_bal * task_gain).clamp(1.0, 4.5).to(dev).detach()

        perm_pool = torch.empty(0, dtype=torch.long)
        for step_i in range(n_steps):
            opt.zero_grad(set_to_none=True)
            if use_cnn_po and mb < n_eps:
                if perm_pool.numel() < mb:
                    perm_pool = torch.cat([perm_pool, torch.randperm(n_eps, generator=cpu_rng)], dim=0)
                idx = perm_pool[:mb]
                perm_pool = perm_pool[mb:]
            else:
                idx = torch.randint(0, n_eps, (mb,), generator=cpu_rng) if mb < n_eps else torch.arange(n_eps)
            gate_ramp = min(1.0, max(0.0, float(step_i - warmup_end) / float(ramp_len)))
            loss, _ = model.training_loss_on_trajectories(
                rgb_all[idx],
                prop_all[idx] if cfg.proprio_dim > 0 else None,
                act_all[idx],
                goal_rgb_all[idx],
                goal_proprio=goal_prop_all[idx] if cfg.proprio_dim > 0 else None,
                valid_mask=vm_all[idx],
                control_mask=cm_all[idx],
                ctrl_starts=cs_all[idx],
                gate_reg_scale=gate_ramp,
                act_scale=act_scale,
                rng=dev_rng,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), g_clip)
            opt.step()
            sched.step()
    else:
        # Markov Visual Path: hybrid uniform dense transitions (low-variance CNN/ViT + SADL!) +
        # compact live-ring trajectory chunks (trains dual rings + dyn_pred_residual cleanly!)
        ep_ids, t_ids = torch.nonzero(vm_all > 0.5, as_tuple=True)
        n_trans = int(ep_ids.shape[0])
        pa_all = torch.cat([torch.zeros(n_eps, 1, cfg.action_dim), act_all[:, :-1]], dim=1)
        mb_trans = min(max(96, int(batch_size) * 10), n_trans)
        mb_ep = min(max(4, int(batch_size) // 2), n_eps)
        max_chunk = 20

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            # 1) Dense uniform visual transition minibatch
            t_pick = torch.randint(0, n_trans, (mb_trans,), generator=cpu_rng)
            pe, pt = ep_ids[t_pick], t_ids[t_pick]

            rgb_o = normalize_rgb_tensor(rgb_all[pe, pt], device=dev)
            rgb_n = normalize_rgb_tensor(rgb_all[pe, pt + 1], device=dev)
            rgb_g = normalize_rgb_tensor(goal_rgb_all[pe], device=dev)
            if cfg.aug_pad > 0:
                rgb_o = random_shift_aug(rgb_o, cfg.aug_pad, rng=dev_rng)
                rgb_n = random_shift_aug(rgb_n, cfg.aug_pad, rng=dev_rng)
                rgb_g = random_shift_aug(rgb_g, cfg.aug_pad, rng=dev_rng)

            prop_o = prop_all[pe, pt].to(dev) if cfg.proprio_dim > 0 else None
            prop_n = prop_all[pe, pt + 1].to(dev) if cfg.proprio_dim > 0 else None
            prop_g = goal_prop_all[pe].to(dev) if cfg.proprio_dim > 0 else None
            a_sub = act_all[pe, pt].to(dev)
            pa_sub = pa_all[pe, pt].to(dev)

            h_o, z_o = model.encode(rgb_o, prop_o)
            h_n, z_n = model.encode(rgb_n, prop_n)
            h_g, z_g = model.encode(rgb_g, prop_g, update_bn=False)

            hm0 = model.belief_ring.init_state(a_sub.shape[0], device=dev)
            hd0 = model.surprise_ring.init_state(a_sub.shape[0], device=dev)

            loss_pred_d = F.mse_loss(model.predict_next(z_o, hm0, a_sub), z_n.detach())
            keep = (torch.rand(a_sub.shape[0], 1, generator=dev_rng, device=dev) >= cfg.prev_action_dropout).float()
            loss_ag_d = F.mse_loss(model.act_direct(z_o, hm0, hd0, z_g, keep * pa_sub), a_sub)
            loss_al_d = F.mse_loss(model._apply_action_head(z_o, hm0, hd0, z_n - z_o, keep * pa_sub), a_sub)

            # 2) Compact live-ring visual trajectory chunks (keeps live h_mem & h_dyn calibrated!)
            e_idx = torch.randint(0, n_eps, (mb_ep,), generator=cpu_rng) if mb_ep < n_eps else torch.arange(n_eps)
            t_max_b = int(vm_all[e_idx].sum(dim=1).max().item())
            chunk_t = min(max_chunk, max(2, t_max_b))
            max_start = max(0, t_max_b - chunk_t)
            s0 = int(torch.randint(0, max_start + 1, (1,), generator=cpu_rng).item()) if max_start > 0 else 0
            r_ch = rgb_all[e_idx, s0 : s0 + chunk_t + 1]
            p_ch = prop_all[e_idx, s0 : s0 + chunk_t + 1] if cfg.proprio_dim > 0 else None
            a_ch = act_all[e_idx, s0 : s0 + chunk_t].to(dev)
            vm_ch = vm_all[e_idx, s0 : s0 + chunk_t].to(dev)
            g_ch_r = goal_rgb_all[e_idx]
            g_ch_p = goal_prop_all[e_idx] if cfg.proprio_dim > 0 else None

            ap_ch = torch.cat([a_ch, torch.zeros(a_ch.shape[0], 1, cfg.action_dim, device=dev)], dim=1)
            roll = model.forward_sequence(r_ch, p_ch, ap_ch)
            zs_c, hm_c, hd_c, zp_c = roll["z_seq"], roll["h_mem_seq"], roll["h_dyn_seq"], roll["z_pred_seq"]
            vd = vm_ch.sum().clamp_min(1.0)
            lp_c = ((zp_c - zs_c[:, 1:].detach()).pow(2).mean(-1) * vm_ch).sum() / vd
            zpd_c = model.predict_next(
                zs_c[:, :-1].reshape(-1, cfg.latent_dim),
                hm_c[:, :-1].reshape(-1, cfg.mem_dim),
                a_ch.reshape(-1, cfg.action_dim),
                h_dyn=hd_c[:, :-1].reshape(-1, cfg.dyn_dim),
            ).view(a_ch.shape[0], chunk_t, cfg.latent_dim)
            lp_cd = ((zpd_c - zs_c[:, 1:].detach()).pow(2).mean(-1) * vm_ch).sum() / vd

            _, zg_c = model.encode(g_ch_r, g_ch_p, update_bn=False)
            zg_rep = zg_c.unsqueeze(1).expand(-1, chunk_t, -1).reshape(-1, cfg.latent_dim)
            pa_ch = torch.cat([torch.zeros(a_ch.shape[0], 1, cfg.action_dim, device=dev), a_ch[:, :-1]], dim=1)
            keep_c = (torch.rand(a_ch.shape[0], chunk_t, 1, generator=dev_rng, device=dev) >= cfg.prev_action_dropout).float()
            ag_c = model.act_direct(
                zs_c[:, :-1].reshape(-1, cfg.latent_dim),
                hm_c[:, :-1].reshape(-1, cfg.mem_dim),
                hd_c[:, :-1].reshape(-1, cfg.dyn_dim),
                zg_rep,
                (keep_c * pa_ch).reshape(-1, cfg.action_dim),
            ).view(a_ch.shape[0], chunk_t, cfg.action_dim)
            loss_ag_c = ((ag_c - a_ch).pow(2).mean(-1) * vm_ch).sum() / vd

            # 3) Explicit Pixel-Space SADL on pooled (H, Z)
            h_pool = torch.cat([h_o, h_n, h_g], dim=0)
            z_pool = torch.cat([z_o, z_n, z_g], dim=0)
            loss_reg, _ = model.compute_reg_loss(h_pool, z_pool)

            loss_pred = 0.5 * loss_pred_d + 0.25 * lp_c + 0.25 * lp_cd
            loss_ag = 0.65 * loss_ag_d + 0.35 * loss_ag_c
            loss_gate = float(cfg.w_gate_reg_markov) * 0.5 * (roll["g_rot_seq"].mean() + roll["g_write_seq"].mean())

            total = cfg.w_pred * loss_pred + cfg.w_goal_act * loss_ag + cfg.w_local_act * loss_al_d + loss_reg + loss_gate
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            opt.step()
            sched.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_visual_zero_model(
    model: VisualMQRJEPAZeroWorldModel,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: str = "direct",
    adapter: Optional[Any] = None,
    device: torch.device | str = "cuda:0",
    seed: int = 0,
    n_shuffles: int = 64,
) -> Dict[str, float]:
    """Evaluate ``VisualMQRJEPAZeroWorldModel`` via live closed-loop visual rollouts & SADL audit."""
    dev = _resolve_device(device)
    model_eval = copy.deepcopy(model).to(dev).eval()
    use_cuda = dev.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    health = measure_visual_representation_health(
        model_eval,
        eval_episodes,
        max_frames=512,
        n_shuffles=n_shuffles,
        seed=seed,
        gamma=model_eval.cfg.sadl_gamma,
        rho=model_eval.cfg.sadl_rho,
    )

    successes, raw_reached, collisions, hit_barriers, lifted_l, grasped_l = [], [], [], [], [], []
    final_dists, first_accs, step_lat_ms = [], [], []

    cg_runner = (
        model_eval._build_direct_cuda_graph_runner(dev, next(model_eval.parameters()).dtype)
        if (use_cuda and mode == "direct" and adapter is None)
        else None
    )

    for i, ep in enumerate(eval_episodes):
        rgb_seq = _ep_field(ep, "rgb_seq")
        prop_seq = _ep_field(ep, "proprio_seq")
        hist_act = _ep_field(ep, "hist_actions")
        goal_rgb = _ep_field(ep, "goal_rgb")
        if goal_rgb is None:
            nav_r = _ep_field(ep, "nav_rgb", "full_rgb")
            goal_rgb = nav_r[-1] if nav_r is not None else rgb_seq[-1]
        goal_prop = _ep_field(ep, "goal_proprio")

        pre_rgb = rgb_seq if (rgb_seq is not None and len(rgb_seq) > 1) else None
        pre_prop = prop_seq if (pre_rgb is not None and prop_seq is not None and len(prop_seq) == len(pre_rgb)) else None
        pre_act = hist_act if (pre_rgb is not None and hist_act is not None and len(hist_act) > 0) else None

        pol = model_eval.make_live_visual_policy(
            goal_rgb,
            goal_proprio=goal_prop,
            mode=mode,
            adapter=adapter,
            seed=seed + i * 97,
            pre_rgb_seq=pre_rgb,
            pre_proprio_seq=pre_prop,
            pre_act_seq=pre_act,
            cuda_graph_runner=cg_runner,
        )

        def _timed_pol(rgb_u8: np.ndarray, prop_f32: np.ndarray, step_idx: int, prev_a_f32: np.ndarray, _p=pol) -> np.ndarray:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            act = _p(rgb_u8, prop_f32, step_idx, prev_a_f32)
            if use_cuda:
                torch.cuda.synchronize(dev)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        if hasattr(env, "rollout_visual_policy"):
            res = env.rollout_visual_policy(ep, _timed_pol)
        else:
            from .visual_benchmark_v3 import rollout_visual_episode

            res = rollout_visual_episode(env, ep, _timed_pol)

        coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False)))))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res.get("reached", ok))))
        collisions.append(float(coll))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        lifted_l.append(float(res.get("lifted", False)))
        grasped_l.append(float(res.get("grasped", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))
        first_accs.append(float(res.get("first_action_correct", ok)))

    # Exclude 1st JIT/cuDNN warmup step if many steps ran, for stable steady-state inference Hz
    lat_samples = step_lat_ms[1:] if len(step_lat_ms) > 5 else step_lat_ms
    mean_lat = float(np.mean(lat_samples)) if lat_samples else 0.0
    ortho = model_eval.orthogonality_error()
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if use_cuda else 0.0

    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "hit_barrier_rate": float(np.mean(hit_barriers)) if hit_barriers else 0.0,
        "lifted_rate": float(np.mean(lifted_l)) if lifted_l else 0.0,
        "grasped_rate": float(np.mean(grasped_l)) if grasped_l else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "first_action_acc": float(np.mean(first_accs)) if first_accs else 0.0,
        "eff_rank_h": float(health["eff_rank_h"]),
        "eff_rank_z": float(health["eff_rank_z"]),
        "exc_h": float(health["exc_h"]),
        "exc_z": float(health["exc_z"]),
        "transmission": float(health["transmission"]),
        "shuffled_null_mean": float(health["shuffled_null_mean"]),
        "shuffled_null_gap": float(health["shuffled_null_gap"]),
        "saturated_null": float(health["saturated_null"]),
        "latency_ms": mean_lat,
        "control_hz": float(1000.0 / max(mean_lat, 1e-6)),
        "param_count": float(model_eval.parameter_count()),
        "mem_ortho_err": float(ortho["mem_ortho_err"]),
        "dyn_ortho_err": float(ortho["dyn_ortho_err"]),
        "peak_vram_mb": peak_vram_mb,
    }


__all__ = [
    "VisualConvEncoder",
    "VisualMQRJEPAZeroWorldModel",
    "VisualSharedConfig",
    "VisualTinyViTEncoder",
    "build_visual_encoder_projector",
    "build_visual_projector",
    "collate_visual_trajectories",
    "evaluate_visual_zero_model",
    "measure_visual_representation_health",
    "normalize_rgb_tensor",
    "random_shift_aug",
    "train_visual_zero_model",
]

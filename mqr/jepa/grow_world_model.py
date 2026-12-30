"""MQR-JEPA-Grow World Model (Phase 4): Fixed-Width Multi-Ring Growth, Official SADL, & Zero-Disruption Interfaces.

Core architectural innovations of ``MQRJEPAGrowWorldModel``:

1. **Fixed-Width Shared Memory Interface Allowing Dynamic Ring Growth**:
   Every ring ``i in {0, ..., N-1}`` maintains its own live causal orthogonal state ``h_{i,t} in R^{d_i}``
   with distinct incommensurate frequencies (eliminating multi-ring spectral collisions) and projects into a
   **fixed-width** shared memory vector ``m_t in R^{d_m}`` via a dedicated linear map ``B_i`` and causal
   routing weight ``alpha_{i,t} in [0, 1]`` (ZERO task IDs):

       ``m_t = m_t^(0) + sum_{i=1}^{N-1} alpha_{i,t} * B_i * readout_i(h_{i,t})``

   Because ``m_t`` always has fixed width ``d_m``, the JEPA forward predictor ``P_phi(z_t, m_t, a_t)`` and
   the INTACT action operator ``f_psi(z_t, m_t, h_dyn, intent, z_t * intent, a_{t-1})`` NEVER change input
   dimension as rings are added!

2. **Exact Zero-Disruption Structural Growth (``max_diff == 0.0``)**:
   - ``grow_ring()`` appends a new ``GrowableOrthogonalRing`` with incommensurate frequency offset
     ``pi / (8 + 3*(i-1))`` and initializes ``B_{N+1} = 0`` identically -> bit-exact ``0.0`` disruption
     to ``m_t``, ``P_phi``, and ``f_psi`` at growth time.
   - ``add_readout()`` appends a zero-initialized residual readout slot bound to existing rings
     -> bit-exact ``0.0`` disruption at creation, and slot ``0`` always executes standalone base control.
   - ``add_dynamics_slot()`` appends a zero-initialized structured action/prediction gauge slot
     -> bit-exact ``0.0`` disruption at creation, and slot ``0`` is the immutable nominal identity.

3. **Official-Aligned SADL & INTACT Grammar (``Usedcode/JEPA/{SADL,INTACT-JEPA}/``)**:
   - ``OfficialSADLLoss`` detaches ``Z`` in ``transmission(H, sg(Z))`` (supply gradients hit ONLY encoder
     ``H``), uses ``D(0)``-calibrated demand ``q = sqrt(clamp(1 - D(Z)/D(0), 0, 1) * F_exc(sg(Z)))`` with
     Epps-Pulley ``SIGReg`` (or VICReg), and ``eps = 1e-6``.
   - Supports BOTH State MLP (``obs_mode="state"``) and Visual RGB CNN/Tiny-ViT (``obs_mode="visual"``)
     plus external ``(encoder, projector)`` injection for 100% controlled ablations.

4. **Online Protection & Representation Health Hooks**:
   - Exposes per-module ``named_*_parameters()`` getters compatible with ``mqr.online.OrthogonalGradientMemory``
     fixed-layout invariants, atomic ``snapshot_state()`` / ``restore_state()``, and
     ``measure_full_representation_health()`` (``eff_rank(H, Z, h_ring_i, m_t)``, transmission, cross-ring
     orthogonality, gate retention stats, and cross-validated linear history decodability).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import cayley_orthogonal
from .sadl import SupplyAndDemandLoss, demand_regularizer, effective_rank, shuffled_transmission_null
from .visual_zero import (
    VisualSharedConfig,
    build_visual_encoder_projector,
    collate_visual_trajectories,
    normalize_rgb_tensor,
)
from .zero_fusion import (
    DynamicsSurpriseRing,
    _call_adapter_control_action,
    _call_adapter_forward_gauge,
    apply_cyclic_givens,
    build_shared_encoder,
    build_shared_projector,
    collate_full_trajectories,
    cyclic_givens_matrix,
)


# ---------------------------------------------------------------------------
# Official-Aligned SIGReg & SADL (Usedcode/JEPA/SADL/ & le-wm/)
# ---------------------------------------------------------------------------


def sigreg_epps_pulley(
    z: torch.Tensor,
    *,
    num_proj: int = 256,
    knots: int = 17,
    t_max: float = 3.0,
    seed: int = 0,
    deterministic: bool = True,
) -> torch.Tensor:
    """Epps-Pulley isotropic Gaussian characteristic-function test ``SIGReg(Z)``.

    Matches ``Usedcode/JEPA/le-wm/module.py`` & ``Usedcode/JEPA/SADL/``: integrates
    ``(E[cos(t u)] - exp(-t^2/2))^2 + E[sin(t u)]^2`` against ``exp(-t^2/2)`` over ``knots``
    trapezoidal grid points in ``[0, t_max]`` along ``num_proj`` random unit directions.

    Accepts ``[N, D]`` or ``[T, B, D]`` tensors and runs in ``float64`` when input is float64.
    """
    if z.ndim == 2:
        z_3d = z.unsqueeze(0)  # [1, N, D]
    elif z.ndim == 3:
        z_3d = z
    else:
        raise ValueError(f"Expected 2D [N, D] or 3D [T, B, D] tensor, got shape {tuple(z.shape)}")
    _, n_b, d = z_3d.shape
    if n_b < 2 or d < 1:
        return z.new_zeros(())

    dev, dt = z_3d.device, z_3d.dtype
    if deterministic:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + d * 31 + num_proj)
        proj = torch.randn(d, int(num_proj), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
    else:
        proj = torch.randn(d, int(num_proj), device=dev, dtype=dt)
    proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-12)

    t_grid = torch.linspace(0.0, float(t_max), int(knots), device=dev, dtype=dt)
    dt_step = float(t_max) / float(max(int(knots) - 1, 1))
    phi = torch.exp(-0.5 * t_grid * t_grid)
    weights = torch.full_like(t_grid, 2.0 * dt_step)
    weights[0] = dt_step
    weights[-1] = dt_step
    w_phi = weights * phi  # [K]

    u = torch.matmul(z_3d, proj)  # [T, B, M]
    x_t = u.unsqueeze(-1) * t_grid.view(1, 1, 1, -1)  # [T, B, M, K]
    cos_m = torch.cos(x_t).mean(dim=1)  # [T, M, K]
    sin_m = torch.sin(x_t).mean(dim=1)  # [T, M, K]
    err = (cos_m - phi.view(1, 1, -1)).pow(2) + sin_m.pow(2)
    stat = torch.matmul(err, w_phi) * float(n_b)
    return stat.mean()


def official_excitation(u: torch.Tensor, *, gamma: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """Official SADL normalized excitation ``F_exc(U) in [0, 1]`` with full ``d_U`` denominator."""
    if u.ndim != 2:
        raise ValueError(f"Expected 2D [N, d] tensor, got {tuple(u.shape)}")
    n, d = int(u.shape[0]), int(u.shape[1])
    uc = u - u.mean(dim=0, keepdim=True)
    cov = (uc.T @ uc) / float(max(n, 1))
    energy = (u * u).mean().clamp_min(eps)
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    mat = 0.5 * (cov + cov.T) * (float(gamma) / energy) + eye
    _, logdet = torch.linalg.slogdet(mat)
    denom = float(d) * math.log(1.0 + float(gamma))
    return (logdet / denom).clamp(min=0.0, max=1.0)


def official_transmission(
    h: torch.Tensor,
    z_detached: torch.Tensor,
    *,
    gamma: float = 9.0,
    rho: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Official SADL whitened transmission ``F_tr(H, sg(Z)) in [0, 1]`` (supply grads hit ONLY ``H``!)."""
    if h.ndim != 2 or z_detached.ndim != 2:
        raise ValueError("h and z_detached must be 2D [N, d] tensors")
    n_h, d_h = int(h.shape[0]), int(h.shape[1])
    n_z, d_z = int(z_detached.shape[0]), int(z_detached.shape[1])
    if n_h != n_z:
        raise ValueError(f"Batch size mismatch: {n_h} vs {n_z}")

    zd = z_detached.detach()
    hc = h - h.mean(dim=0, keepdim=True)
    zc = zd - zd.mean(dim=0, keepdim=True)
    sig_h = (hc.T @ hc) / float(max(n_h, 1))
    sig_z = (zc.T @ zc) / float(max(n_z, 1))
    sig_hz = (hc.T @ zc) / float(max(n_h, 1))

    # Keep tau_H attached to autograd to prevent false radial H-norm inflation (official SADL!)
    tau_h = (torch.diagonal(sig_h).sum() / float(d_h)).clamp_min(eps)
    tau_z = (torch.diagonal(sig_z).sum() / float(d_z)).clamp_min(eps)
    eye_h = torch.eye(d_h, device=h.device, dtype=h.dtype)
    eye_z = torch.eye(d_z, device=h.device, dtype=h.dtype)
    a_h = 0.5 * (sig_h + sig_h.T) + (float(rho) * tau_h) * eye_h
    a_z = 0.5 * (sig_z + sig_z.T) + (float(rho) * tau_z) * eye_z

    if d_h <= d_z:
        chol_z = torch.linalg.cholesky(a_z)
        inv_az_szh = torch.cholesky_solve(sig_hz.T, chol_z)
        coupled = 0.5 * ((a_h + float(gamma) * (sig_hz @ inv_az_szh)) + (a_h + float(gamma) * (sig_hz @ inv_az_szh)).T)
        _, ld_c = torch.linalg.slogdet(coupled)
        _, ld_b = torch.linalg.slogdet(a_h)
    else:
        chol_h = torch.linalg.cholesky(a_h)
        inv_ah_shz = torch.cholesky_solve(sig_hz, chol_h)
        coupled = 0.5 * ((a_z + float(gamma) * (sig_hz.T @ inv_ah_shz)) + (a_z + float(gamma) * (sig_hz.T @ inv_ah_shz)).T)
        _, ld_c = torch.linalg.slogdet(coupled)
        _, ld_b = torch.linalg.slogdet(a_z)

    r = min(d_h, d_z)
    denom = float(r) * math.log(1.0 + float(gamma))
    return ((ld_c - ld_b) / denom).clamp(min=0.0, max=1.0)


class OfficialSADLLoss(nn.Module):
    """Official-aligned SADL (`Usedcode/JEPA/SADL/`): detached-Z transmission + D(0)-calibrated demand.

    Computes:
        ``L_reg = lambda_d * D(Z) + lambda_s * relu(log(q + eps) - log(k + eps))^2``
    where:
        - ``k = min(F_exc(H), F_tr(H, sg(Z)))`` (supply gradients hit encoder ``H`` ONLY!)
        - ``q_reg = clamp(1 - sg(D(Z)) / D(0), 0, 1)``, ``q_exc = F_exc(sg(Z))``
        - ``q = (q_reg ** (1 - demand_alpha)) * (q_exc ** demand_alpha)`` (default ``sqrt(q_reg * q_exc)``)
    """

    def __init__(
        self,
        *,
        gamma: float = 9.0,
        rho: float = 1e-3,
        lambda_d: float = 0.015,
        lambda_s: float = 0.01,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
        demand_type: str = "sigreg",  # "sigreg" (official Epps-Pulley) or "vicreg"
        sigreg_num_proj: int = 256,
        sigreg_knots: int = 17,
    ) -> None:
        super().__init__()
        if demand_type not in ("sigreg", "vicreg"):
            raise ValueError('demand_type must be "sigreg" or "vicreg"')
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.lambda_d = float(lambda_d)
        self.lambda_s = float(lambda_s)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self.demand_type = str(demand_type)
        self.sigreg_num_proj = int(sigreg_num_proj)
        self.sigreg_knots = int(sigreg_knots)
        self._d0_cache: Dict[Tuple[int, ...], float] = {}
        self._sigreg_cache: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _demand_fn(self, z_in: torch.Tensor) -> torch.Tensor:
        if self.demand_type == "sigreg":
            z_3d = z_in.unsqueeze(0) if z_in.ndim == 2 else z_in
            _, n_b, d = z_3d.shape
            if n_b < 2 or d < 1:
                return z_in.new_zeros(())
            key = (int(d), str(z_3d.device), z_3d.dtype)
            cached = self._sigreg_cache.get(key)
            if cached is None:
                dev, dt = z_3d.device, z_3d.dtype
                gen = torch.Generator(device="cpu").manual_seed(d * 31 + self.sigreg_num_proj)
                proj = torch.randn(d, self.sigreg_num_proj, generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
                proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-12)
                t_grid = torch.linspace(0.0, 3.0, self.sigreg_knots, device=dev, dtype=dt)
                dt_step = 3.0 / float(max(self.sigreg_knots - 1, 1))
                phi = torch.exp(-0.5 * t_grid * t_grid)
                weights = torch.full_like(t_grid, 2.0 * dt_step)
                weights[0] = dt_step
                weights[-1] = dt_step
                w_phi = weights * phi
                cached = (proj, t_grid, phi, w_phi)
                self._sigreg_cache[key] = cached
            proj, t_grid, phi, w_phi = cached
            u = torch.matmul(z_3d, proj)  # [T, B, M]
            # Vectorized chunk-free FP32/FP64 Epps-Pulley statistic with B scaling (official le-wm/SADL!)
            x_t = u.unsqueeze(-1) * t_grid.view(1, 1, 1, -1)
            cos_m = torch.cos(x_t).mean(dim=1)
            sin_m = torch.sin(x_t).mean(dim=1)
            err = (cos_m - phi.view(1, 1, -1)).pow(2) + sin_m.pow(2)
            return (torch.matmul(err, w_phi) * float(n_b)).mean()
        z2d = z_in.reshape(-1, z_in.shape[-1]) if z_in.ndim == 3 else z_in
        return demand_regularizer(z2d.double())

    def _get_d0(self, shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype) -> float:
        key = tuple(int(s) for s in shape)
        if key not in self._d0_cache:
            with torch.no_grad():
                zeros = torch.zeros(key, device=device, dtype=dtype)
                d0 = float(self._demand_fn(zeros).item())
            self._d0_cache[key] = max(d0, 1e-8)
        return self._d0_cache[key]

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        demand_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute official SADL loss on 2D ``[N, D]`` or 3D ``[B, T, D]`` tensors.

        When given 3D ``[B, T, D]`` (with ``B >= 2``), flattens ``(B, T)`` to ``N = B*T`` for
        excitation/transmission and evaluates Epps-Pulley ``SIGReg`` on ``z.transpose(0, 1)``
        (``[T, B, D]``), matching official ``Usedcode/JEPA/SADL/`` & ``le-wm`` scaling ``B`` (not ``B*T``!).
        """
        orig_dtype = h.dtype
        dem_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        if h.ndim == 3 and z.ndim == 3:
            bsz = int(z.shape[0])
            h64 = h.reshape(-1, h.shape[-1]).double()
            z64 = z.reshape(-1, z.shape[-1]).double()
            z_dem = z.transpose(0, 1).to(dtype=dem_dtype) if bsz >= 2 else z64.to(dtype=dem_dtype)
        else:
            h64 = h.double()
            z64 = z.double()
            z_dem = z.to(dtype=dem_dtype)

        f_exc_h = official_excitation(h64, gamma=self.gamma, eps=self.eps)
        with torch.no_grad():
            f_exc_z = official_excitation(z64.detach(), gamma=self.gamma, eps=self.eps)
        # CRITICAL official SADL contract: Z is detached so supply gradients hit encoder H ONLY!
        f_tr = official_transmission(h64, z64.detach(), gamma=self.gamma, rho=self.rho, eps=self.eps)

        d_loss = demand_override.double() if demand_override is not None else self._demand_fn(z_dem).double()
        d0 = self._get_d0(tuple(int(s) for s in z_dem.shape), z.device, dem_dtype)

        with torch.no_grad():
            q_reg = (1.0 - d_loss.detach() / d0).clamp(0.0, 1.0)
            q_demand = (q_reg.clamp_min(0.0).pow(1.0 - self.demand_alpha)) * (
                f_exc_z.clamp_min(0.0).pow(self.demand_alpha)
            )

        k_supply = torch.minimum(f_exc_h, f_tr)
        log_gap = torch.relu(torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps))
        l_supply = log_gap * log_gap
        total = (self.lambda_d * d_loss + self.lambda_s * l_supply).to(orig_dtype)

        bottleneck = "excitation" if float(f_exc_h.detach()) <= float(f_tr.detach()) else "transmission"
        info: Dict[str, Any] = {
            "exc_h": float(f_exc_h.detach()),
            "exc_z": float(f_exc_z.detach()),
            "tr": float(f_tr.detach()),
            "supply_k": float(k_supply.detach()),
            "demand_q": float(q_demand.detach()),
            "d0": float(d0),
            "loss_d": float(d_loss.detach()),
            "loss_s": float(l_supply.detach()),
            "loss_total": float(total.detach()),
            "eff_rank_h": effective_rank(h64.detach()),
            "eff_rank_z": effective_rank(z64.detach()),
            "bottleneck": bottleneck,
        }
        return total, info


def build_grow_projector(
    enc_dim: int = 32,
    hidden_dim: int = 64,
    latent_dim: int = 16,
    norm: str = "hidden_batch",
) -> nn.Sequential:
    """Build JEPA projector supporting official ``hidden_batch`` (BN on hidden, NO norm on Z) & legacy modes."""
    if norm == "hidden_batch":
        return nn.Sequential(
            nn.Linear(int(enc_dim), int(hidden_dim)),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )
    return build_shared_projector(enc_dim=enc_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, norm=norm)


class GrowVisualConvEncoder(nn.Module):
    """Vertical-preserving CoordConv + GroupNorm CNN with 4x4 Max-Pyramid + Spatial Softmax + Global Avg.

    Fixes the v3 ``2x8`` vertical collapse (``#263``): preserves 4 vertical rows so 3D barrier Z-clearance
    above the table/barrier is cleanly resolved alongside 2D keypoint localization and proprioception.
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
        from .visual_zero import _SpatialSoftmax

        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.proprio_dim = int(proprio_dim)
        self.enc_dim = int(enc_dim)
        c1, c2, c3, c4 = (int(c) for c in channels)

        ys = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))

        def _gn(ch: int) -> nn.GroupNorm:
            for g in (8, 4, 2, 1):
                if ch % g == 0:
                    return nn.GroupNorm(g, ch)
            return nn.GroupNorm(1, ch)

        self.conv1 = nn.Sequential(nn.Conv2d(self.in_channels + 2, c1, 4, 2, 1), _gn(c1), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv2d(c1, c2, 4, 2, 1), _gn(c2), nn.GELU())
        self.conv3 = nn.Sequential(nn.Conv2d(c2, c3, 4, 2, 1), _gn(c3), nn.GELU())
        self.conv4 = nn.Sequential(nn.Conv2d(c3, c4, 3, 1, 1), _gn(c4), nn.GELU())
        self.skip34 = nn.Identity() if c3 == c4 else nn.Conv2d(c3, c4, 1)
        feat_hw = max(1, self.img_size // 8)
        self.spatial_softmax = _SpatialSoftmax(feat_hw, feat_hw)

        self.pyr_channels = 12
        self.pyr_proj = nn.Conv2d(c4, self.pyr_channels, kernel_size=1)
        prop_feat_dim = 32 if self.proprio_dim > 0 else 0
        self.proprio_net: Optional[nn.Module] = (
            nn.Sequential(nn.Linear(self.proprio_dim, 32), nn.GELU()) if self.proprio_dim > 0 else None
        )
        # Spatial Softmax (2*c4) + 4x4 Vertical-Preserving Max-Pyramid (16*12) + Global Avg (c4) + Proprio (32)
        vis_dim = 2 * c4 + 16 * self.pyr_channels + c4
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

        x = self.conv3(self.conv2(self.conv1(torch.cat([rgb_chw, coords], dim=1))))
        x4 = self.conv4(x) + self.skip34(x)
        sp = self.spatial_softmax(x4)
        gap = x4.mean(dim=(-2, -1))
        qp = F.adaptive_max_pool2d(F.gelu(self.pyr_proj(x4)), (4, 4)).flatten(1)
        feats = [sp, qp, gap]
        if self.proprio_net is not None:
            p_in = rgb_chw.new_zeros(n, self.proprio_dim) if proprio is None else proprio.to(device=rgb_chw.device, dtype=rgb_chw.dtype)
            feats.append(self.proprio_net(p_in))
        return self.fusion(torch.cat(feats, dim=-1))


def build_grow_visual_encoder_projector(
    cfg: "MQRJEPAGrowConfig",
    *,
    seed: Optional[int] = None,
) -> Tuple[nn.Module, nn.Sequential]:
    """Deterministically build matched v4 visual ``(encoder, projector)`` (4x4 vertical-preserving CNN or Tiny-ViT)."""
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
    if cfg.visual_backbone == "cnn":
        encoder: nn.Module = GrowVisualConvEncoder(
            img_size=cfg.img_size,
            in_channels=cfg.in_channels,
            proprio_dim=cfg.proprio_dim,
            enc_dim=cfg.enc_dim,
            hidden_dim=cfg.hidden_dim,
        )
    else:
        vcfg = VisualSharedConfig(
            backbone=cfg.visual_backbone,
            img_size=cfg.img_size,
            in_channels=cfg.in_channels,
            proprio_dim=cfg.proprio_dim,
            action_dim=cfg.action_dim,
            enc_dim=cfg.enc_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            projector_norm="none",
        )
        encoder, _ = build_visual_encoder_projector(vcfg)
    projector = build_grow_projector(cfg.enc_dim, cfg.hidden_dim, cfg.latent_dim, norm=cfg.projector_norm)
    return encoder, projector


# ---------------------------------------------------------------------------
# Growable Multi-Ring Components (Incommensurate Frequencies + Exact Zero-Disruption)
# ---------------------------------------------------------------------------


def ring_frequency_offset(ring_idx: int) -> float:
    """Deterministic incommensurate frequency offset for ring ``ring_idx`` (0.0 for base ring 0)."""
    idx = int(ring_idx)
    if idx <= 0:
        return 0.0
    return math.pi / (8.0 + 3.0 * float(idx - 1))


def ring_impulse_response_matrix(
    ring_offsets: Sequence[float],
    n_steps: int,
    state_dim: int = 6,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Analytical stacked Fourier impulse-response matrix ``F [sum(d_i), n_steps]`` for multi-ring capacity proofs.

    At ``ring_offsets = [0.0]`` with ``state_dim = 6``, ``Q(0)^6 = -I`` causes exact rank collision
    at ``n_steps >= 7`` (``rank == 6 < 7``); appending ``ring_offset = pi/8`` lifts ``sigma_min(G) > 0``!
    """
    if state_dim < 2 or state_dim % 2 != 0:
        raise ValueError("state_dim must be a positive even integer")
    half = state_dim // 2
    base_omega = torch.arange(1, 2 * half, 2, dtype=dtype) * (math.pi / float(state_dim))
    lags = torch.arange(int(n_steps) - 1, -1, -1, dtype=dtype)  # [T]
    blocks = []
    scale = 1.0 / math.sqrt(float(half))
    for off in ring_offsets:
        omega = base_omega + float(off)  # [half]
        angles = omega.unsqueeze(1) * lags.unsqueeze(0)  # [half, T]
        block = torch.empty(state_dim, int(n_steps), dtype=dtype)
        block[0::2] = torch.cos(angles) * scale
        block[1::2] = torch.sin(angles) * scale
        blocks.append(block)
    return torch.cat(blocks, dim=0)


class GrowableOrthogonalRing(nn.Module):
    """Event-clocked gated non-abelian ``SO(d)`` ring with incommensurate frequency offset & optional non-ortho ablation.

    Exact step recurrence:
        ``h_rot = Q_t h_{t-1}``  (``Q_t in SO(d)`` when ``non_orthogonal=False``, exact ``||Q_t^T Q_t - I|| < 1e-14`` fp64)
        ``h_t = (1 - write_leak * g_wr) * h_rot + g_wr * tanh(CandHead(feat, r_t * h_rot))``
    with Hard-Zero deadzone ``u <= deadzone -> g = 0.0`` guaranteeing exact zero-drift retention!
    """

    def __init__(
        self,
        latent_dim: int,
        state_dim: int = 16,
        *,
        ring_idx: int = 0,
        hidden_dim: int = 20,
        action_dim: int = 2,
        param_mode: str = "cyclic_givens",
        write_leak: float = 1.0,
        gate_init_bias: float = -1.4,
        deadzone: float = 0.15,
        non_orthogonal: bool = False,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        if state_dim < 2 or state_dim % 2 != 0:
            raise ValueError("state_dim must be a positive even integer")
        if param_mode not in ("cyclic_givens", "cayley"):
            raise ValueError('param_mode must be "cyclic_givens" or "cayley"')
        self.ring_idx = int(ring_idx)
        self.name = str(name) if name is not None else f"ring_{self.ring_idx}"
        self.freq_offset = ring_frequency_offset(self.ring_idx)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.param_mode = str(param_mode)
        self.write_leak = float(write_leak)
        self.deadzone = float(deadzone)
        self.non_orthogonal = bool(non_orthogonal)

        # Canonical unit-norm initial state rotated distinctly per ring index
        half = state_dim // 2
        h0_init = torch.zeros(state_dim, dtype=torch.float32)
        phase_shift = float(self.ring_idx) * 0.61803398875 * math.pi
        for j in range(half):
            ang = phase_shift + float(j) * self.freq_offset
            h0_init[2 * j] = math.cos(ang) / math.sqrt(float(half))
            h0_init[2 * j + 1] = math.sin(ang) / math.sqrt(float(half))
        self.h0 = nn.Parameter(h0_init)
        self.surp_in_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        obs_in = 2 * self.latent_dim + 1
        self.in_gate = nn.Linear(obs_in, int(hidden_dim))
        self.in_val = nn.Linear(obs_in, int(hidden_dim))
        self.trunk_norm = nn.LayerNorm(int(hidden_dim))

        fh_dim = int(hidden_dim) + self.state_dim
        self.wr_gate_head = nn.Linear(fh_dim, self.state_dim)
        self.rot_gate_head = nn.Linear(fh_dim, self.state_dim if param_mode == "cyclic_givens" else 1)
        self.reset_head = nn.Linear(fh_dim, self.state_dim)
        nn.init.constant_(self.wr_gate_head.bias, float(gate_init_bias))
        nn.init.constant_(self.rot_gate_head.bias, float(gate_init_bias) - 0.1)
        nn.init.constant_(self.reset_head.bias, 0.5)

        self.cand_head = nn.Linear(fh_dim, self.state_dim)

        if self.non_orthogonal:
            # Matched-parameter unconstrained recurrent transition (for Experiment 1 G3 orthogonality ablation!)
            self.rot_head: Optional[nn.Linear] = None
            self.base_rot = nn.Parameter(torch.zeros(self.state_dim, dtype=torch.float32))
            self.free_transition = nn.Linear(self.state_dim, self.state_dim, bias=False)
            nn.init.eye_(self.free_transition.weight)
            with torch.no_grad():
                self.free_transition.weight.add_(0.05 * torch.randn_like(self.free_transition.weight))
            self.free_mod = nn.Linear(int(hidden_dim), self.state_dim)
        else:
            self.free_transition = None
            self.free_mod = None
            rot_out = 2 * half if param_mode == "cyclic_givens" else state_dim * (state_dim - 1) // 2
            self.rot_head = nn.Linear(int(hidden_dim), rot_out)
            if param_mode == "cyclic_givens":
                base_even = torch.arange(1, 2 * half, 2, dtype=torch.float32) * (math.pi / float(state_dim))
                base_even = base_even + float(self.freq_offset)
                base_odd = base_even * 0.61803398875 + 0.5 * float(self.freq_offset)
                init_base = torch.cat([base_even, base_odd], dim=0)
            else:
                init_base = torch.linspace(-0.25, 0.25, rot_out, dtype=torch.float32) + float(self.freq_offset)
            self.base_rot = nn.Parameter(init_base)

        self.readout_norm = nn.LayerNorm(self.state_dim)

    def init_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dev = device if device is not None else self.h0.device
        dt = dtype if dtype is not None else self.h0.dtype
        return self.h0.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, self.state_dim).clone()

    def _hard_zero_gate(self, logit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = torch.sigmoid(logit)
        dz = self.deadzone
        if dz > 0.0:
            g_hard = ((u - dz) / max(1.0 - 2.0 * dz, 1e-4)).clamp(0.0, 1.0)
            g = g_hard + 0.05 * (u - u.detach()) if self.training else g_hard
            return g, u
        return u, u

    def _encode_content(self, z_t: torch.Tensor, delta_jepa: torch.Tensor) -> torch.Tensor:
        s_scale = torch.tanh(self.surp_in_scale)
        dj_s = s_scale * delta_jepa
        surp_s = s_scale * torch.linalg.norm(delta_jepa, dim=-1, keepdim=True)
        x = torch.cat([z_t, dj_s, surp_s], dim=-1)
        return self.trunk_norm(F.silu(self.in_gate(x)) * self.in_val(x))

    @torch.no_grad()
    def compute_rotation_matrix(
        self,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        *,
        g_rot: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        """Materialize explicit ``[B, D, D]`` rotation matrix ``Q_t`` in ``dtype`` for theory & ortho audits."""
        if self.non_orthogonal:
            assert self.free_transition is not None
            w = self.free_transition.weight.to(device=z_t.device, dtype=dtype)
            return w.unsqueeze(0).expand(z_t.shape[0], -1, -1).clone()
        assert self.rot_head is not None
        feat = self._encode_content(z_t, delta_jepa)
        rot_raw = (self.base_rot.unsqueeze(0) + math.pi * torch.tanh(self.rot_head(feat))).to(dtype=dtype)
        if g_rot is not None:
            rot_raw = rot_raw * g_rot.to(dtype=dtype)
        if self.param_mode == "cyclic_givens":
            half = self.state_dim // 2
            return cyclic_givens_matrix(rot_raw[:, :half], rot_raw[:, half:])
        return cayley_orthogonal(rot_raw, self.state_dim)

    def step(
        self,
        h_prev: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del prev_action
        feat = self._encode_content(z_t, delta_jepa)
        fh = torch.cat([feat, h_prev], dim=-1)
        g_wr, u_wr = self._hard_zero_gate(self.wr_gate_head(fh))
        g_rot, u_rot = self._hard_zero_gate(self.rot_gate_head(fh))
        r_reset = torch.sigmoid(self.reset_head(fh))

        if self.non_orthogonal:
            assert self.free_transition is not None and self.free_mod is not None
            h_lin = self.free_transition(h_prev) * (1.0 + 0.25 * torch.tanh(self.free_mod(feat)))
            h_rot = (1.0 - g_rot) * h_prev + g_rot * h_lin
        else:
            assert self.rot_head is not None
            rot_raw = self.base_rot.unsqueeze(0) + math.pi * torch.tanh(self.rot_head(feat))
            if self.param_mode == "cyclic_givens":
                half = self.state_dim // 2
                h_rot = apply_cyclic_givens(h_prev, g_rot[:, :half] * rot_raw[:, :half], g_rot[:, half:] * rot_raw[:, half:])
            else:
                q_mat = cayley_orthogonal(g_rot * rot_raw, self.state_dim)
                h_rot = torch.einsum("bij,bj->bi", q_mat, h_prev)

        cand = torch.tanh(self.cand_head(torch.cat([feat, r_reset * h_rot], dim=-1)))
        keep = (1.0 - self.write_leak * g_wr).clamp(min=0.0, max=1.0) if self.write_leak > 0.0 else torch.ones_like(g_wr)
        write_delta = g_wr * cand
        h_next = keep * h_rot + write_delta

        g_rot_m = g_rot.mean(dim=-1, keepdim=True)
        g_wr_m = g_wr.mean(dim=-1, keepdim=True)
        u_rot_m = u_rot.mean(dim=-1, keepdim=True)
        u_wr_m = u_wr.mean(dim=-1, keepdim=True)
        return h_next, {
            "g_rot": g_rot_m,
            "g_write": g_wr_m,
            "g_mean": 0.5 * (g_rot_m + g_wr_m),
            "u_mean": 0.5 * (u_rot_m + u_wr_m),
            "g_wr_vec": g_wr,
            "g_rot_vec": g_rot,
            "keep_vec": keep,
            "cand": cand,
            "write_delta": write_delta,
            "h_rot": h_rot,
        }

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.readout_norm(h)

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        """Exact ``||Q^T Q - I||_inf`` in ``float64`` (reports actual deviation if ``non_orthogonal=True``)."""
        dev = self.h0.device
        gen = torch.Generator(device="cpu").manual_seed(self.ring_idx + 17)
        z = torch.randn(4, self.latent_dim, generator=gen).to(device=dev, dtype=self.h0.dtype)
        dj = torch.randn(4, self.latent_dim, generator=gen).to(device=dev, dtype=self.h0.dtype)
        q_mat = self.compute_rotation_matrix(z, dj, dtype=torch.float64)
        eye = torch.eye(self.state_dim, dtype=torch.float64, device=dev)
        return float((q_mat.transpose(-1, -2) @ q_mat - eye).abs().max().item())


class RingCausalGate(nn.Module):
    """Task-ID-free causal routing gate ``alpha_{i,t} in [0, 1]`` driven purely by ``(z_t, delta_jepa, h_{i,t})``."""

    def __init__(self, latent_dim: int, ring_dim: int, *, init_bias: float = 2.0) -> None:
        super().__init__()
        self.net = nn.Linear(2 * int(latent_dim) + int(ring_dim), 1)
        nn.init.zeros_(self.net.weight)
        nn.init.constant_(self.net.bias, float(init_bias))

    def forward(self, z_t: torch.Tensor, delta_jepa: torch.Tensor, h_ro: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([z_t, delta_jepa, h_ro], dim=-1)))  # [B, 1]


class GrowReadoutSlot(nn.Module):
    """Zero-initialized residual readout head bound to a fixed subset of existing rings.

    Guarantees exact ``0.0`` action disruption at creation (last linear layer weights and bias == 0)
    and supports nonlinear (e.g. XOR) decision rules over existing frozen ring states without growing rings!
    """

    def __init__(
        self,
        latent_dim: int,
        bound_ring_ids: Sequence[int],
        bound_ring_total_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 48,
        use_intact_bilinear: bool = True,
        name: str = "readout",
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.bound_ring_ids = tuple(int(i) for i in bound_ring_ids)
        self.bound_ring_total_dim = int(bound_ring_total_dim)
        self.use_intact_bilinear = bool(use_intact_bilinear)
        intent_slots = 2 * int(latent_dim) if self.use_intact_bilinear else int(latent_dim)
        in_dim = int(latent_dim) + self.bound_ring_total_dim + intent_slots + int(action_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(action_dim)),
        )
        # Exact zero-disruption initialization!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        z_t: torch.Tensor,
        ring_readouts: Sequence[torch.Tensor],
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        h_cat = torch.cat([ring_readouts[i] for i in self.bound_ring_ids], dim=-1)
        parts = [z_t, h_cat, intent]
        if self.use_intact_bilinear:
            parts.append(z_t * intent)
        parts.append(prev_action)
        return self.net(torch.cat(parts, dim=-1))


class GrowDynamicsSlot(nn.Module):
    """Zero-initialized structured dynamics calibration slot (low-DoF action gauge + optional latent residual).

    At creation: ``delta_A = 0, b_fwd = 0, delta_G = 0, c_ctrl = 0, z_bias = 0, res_mlp_out = 0``,
    guaranteeing exact bit-identical ``0.0`` disruption to both ``P_phi`` and ``f_psi``.
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        use_residual_mlp: bool = True,
        name: str = "dyn_slot",
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.use_residual_mlp = bool(use_residual_mlp)

        # Forward gauge: a_fwd = a + a @ delta_A^T + b_fwd (exact identity at 0!)
        self.delta_A = nn.Parameter(torch.zeros(self.action_dim, self.action_dim, dtype=torch.float32))
        self.b_fwd = nn.Parameter(torch.zeros(self.action_dim, dtype=torch.float32))

        # Inverse control gauge: a_ctrl = a_base + a_base @ delta_G^T + c_ctrl (exact identity at 0!)
        self.delta_G = nn.Parameter(torch.zeros(self.action_dim, self.action_dim, dtype=torch.float32))
        self.c_ctrl = nn.Parameter(torch.zeros(self.action_dim, dtype=torch.float32))

        # Latent dynamics residual bias & optional zero-init MLP
        self.z_bias = nn.Parameter(torch.zeros(self.latent_dim, dtype=torch.float32))
        self.res_mlp: Optional[nn.Sequential] = None
        if self.use_residual_mlp:
            self.res_mlp = nn.Sequential(
                nn.Linear(self.latent_dim + int(mem_dim) + self.action_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), self.latent_dim),
            )
            nn.init.zeros_(self.res_mlp[-1].weight)
            nn.init.zeros_(self.res_mlp[-1].bias)

    def forward_gauge(self, action: torch.Tensor) -> torch.Tensor:
        return action + F.linear(action, self.delta_A, self.b_fwd)

    def control_gauge(self, a_base: torch.Tensor) -> torch.Tensor:
        return (a_base + F.linear(a_base, self.delta_G, self.c_ctrl)).clamp(-1.0, 1.0)

    def latent_residual(self, z_t: torch.Tensor, m_t: torch.Tensor, a_fwd: torch.Tensor) -> torch.Tensor:
        out = self.z_bias.unsqueeze(0).expand(z_t.shape[0], -1)
        if self.res_mlp is not None:
            out = out + self.res_mlp(torch.cat([z_t, m_t, a_fwd], dim=-1))
        return out


# ---------------------------------------------------------------------------
# Configuration & Online State
# ---------------------------------------------------------------------------


@dataclass
class MQRJEPAGrowConfig:
    """Unified configuration for ``MQRJEPAGrowWorldModel`` (State MLP OR Visual RGB CNN/ViT)."""

    # Modality & backbone
    obs_mode: str = "state"            # "state" or "visual"
    obs_dim: int = 16                  # State obs dim (when obs_mode == "state")
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    hidden_dim: int = 64
    projector_norm: str = "hidden_batch"  # "hidden_batch" (official SADL/INTACT), "layer", "batch", or "none"

    # Visual backbone settings (used only when obs_mode == "visual" and encoder is not injected)
    visual_backbone: str = "cnn"       # "cnn" or "vit"
    img_size: int = 64
    in_channels: int = 3
    proprio_dim: int = 17
    max_enc_chunk: int = 512

    # Fixed-width shared memory & growable multi-ring geometry
    mem_dim: int = 16                  # Fixed width d_m of shared memory m_t!
    ring_dim: int = 16                 # Default state dim d_i of each ring (even)
    dyn_dim: int = 8                   # Live dynamics-surprise ring dim (even)
    ring_hidden_dim: int = 20
    param_mode: str = "cyclic_givens"  # "cyclic_givens" or "cayley"
    write_leak: float = 1.0
    gate_init_bias: float = -1.4
    gate_deadzone: float = 0.15
    dyn_retention: float = 1.0
    dyn_surp_thresh: float = 0.05

    # Clean structural ablation toggles (for Experiment 1 & Experiment 4!)
    use_ring: bool = True              # False -> 100% memory-free Pure JEPA / JEPA+SADL (m_t == 0, h_dyn == 0)
    use_surprise_ring: bool = True     # False -> disables surprise_ring & dyn_pred_residual cleanly (h_dyn == 0)
    non_orthogonal: bool = False       # True -> Matched non-orthogonal recurrent ablation (Exp 1 G3)
    initial_rings: int = 1             # > 1 for Fixed Final-Capacity Multi-Ring baseline (Exp 1 G4)
    init_extra_rings_nonzero: bool = False
    use_intact_bilinear: bool = True   # Official INTACT 4-slot [z_t, m_t, intent, z_t * intent, prev_a]
    use_mem_bottleneck: bool = False   # Optional visual anti-shortcut bottleneck toggle (Exp 4)
    use_action_norm: bool = True       # LayerNorm inside INTACT actor MLP (official INTACT parity)

    # Anti-collapse SADL (default: official detached-Z + D(0)-calibrated SIGReg matching official_baselines.py!)
    use_sadl: bool = True
    sadl_mode: str = "official"        # "official" or "legacy"
    sadl_demand_type: str = "sigreg"   # "sigreg" or "vicreg"
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    sadl_eps: float = 1e-6
    lambda_d: float = 0.015
    lambda_s: float = 0.01
    sigreg_num_proj: int = 256
    sigreg_knots: int = 17

    # Training weights & planning defaults
    prev_action_dropout: float = 0.0   # Official INTACT uses 0.0 (boundary-aware zero at t=0)
    w_pred: float = 1.0
    w_goal_act: float = 1.0
    w_local_act: float = 0.5
    w_mem_bot: float = 0.5             # Used when use_mem_bottleneck=True (anti-shortcut m_t-only head loss)
    w_erasure: float = 0.15
    erasure_prob: float = 0.15
    w_gate_reg: float = 0.02
    w_po_idemp: float = 0.0            # Optional post-event distractor idempotence (Exp 4 RGB memory ablation)
    guarded_candidates: int = 24
    guarded_horizon: int = 2
    guarded_margin: float = 0.20
    mppi_samples: int = 64
    mppi_horizon: int = 4
    mppi_temp: float = 0.25
    mppi_noise_std: float = 0.35
    w_feature_balance: float = 0.0
    early_control_boost: float = 0.0

    @classmethod
    def for_visual(
        cls,
        *,
        backbone: str = "cnn",
        proprio_dim: int = 17,
        action_dim: int = 4,
        **overrides: Any,
    ) -> "MQRJEPAGrowConfig":
        """Convenience constructor with clean visual RGB defaults matching ``VisualSharedConfig``."""
        defaults: Dict[str, Any] = {
            "obs_mode": "visual",
            "visual_backbone": backbone,
            "proprio_dim": int(proprio_dim),
            "action_dim": int(action_dim),
            "enc_dim": 64,
            "latent_dim": 32,
            "hidden_dim": 128,
            "mem_dim": 24,
            "ring_dim": 24,
            "dyn_dim": 12,
            "ring_hidden_dim": 32,
            "projector_norm": "hidden_batch",
        }
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class GrowOnlineState:
    """Mutable live closed-loop state carried across MuJoCo control steps for multi-ring ``MQRJEPAGrowWorldModel``."""

    h_rings: List[torch.Tensor]          # List of N tensors [B, d_i]
    h_dyn: torch.Tensor                  # [B, dyn_dim]
    m_t: torch.Tensor                    # [B, mem_dim] fixed-width shared memory
    alpha_rings: torch.Tensor            # [B, N] causal ring routing weights
    prev_z: Optional[torch.Tensor]       # [B, latent_dim]
    prev_a: torch.Tensor                 # [B, action_dim]
    step: int = 0
    active_readout_idx: int = 0          # 0 = standalone nominal base operator
    active_dynamics_slot: int = 0        # 0 = immutable nominal identity slot


# ---------------------------------------------------------------------------
# MQR-JEPA-Grow World Model
# ---------------------------------------------------------------------------


BALANCED_BASE_KWARGS = dict(w_feature_balance=0.1, early_control_boost=3.0, prev_action_dropout=0.25)


def control_feature_balance(
    h: torch.Tensor, z: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Penalize covariance concentration on real control states [B,T,D], with an RMS floor."""
    keep = mask.bool()
    if keep.sum() < 2:
        return z.new_zeros(())
    penalties = []
    for seq in (h, z):
        x = seq[keep]
        centered = x - x.mean(dim=0)
        cov = centered.T @ centered / x.shape[0]
        trace = cov.trace()
        # Inverse participation ratio. Do not reduce it by shrinking all axes to zero.
        concentration = cov.square().sum() / trace.square().clamp_min(1e-12)
        rms = (trace / x.shape[-1] + 1e-8).sqrt()
        penalties.append(concentration + torch.relu(1.0 - rms / 0.15).square())
    return torch.stack(penalties).mean()


def actor_training_inputs(
    prev_actions: torch.Tensor, mask: torch.Tensor, cfg: MQRJEPAGrowConfig, training: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop whole previous actions only for the actor. Keep executed actions for dynamics."""
    if training and cfg.prev_action_dropout:
        if not 0 <= cfg.prev_action_dropout <= 1:
            raise ValueError("prev_action_dropout must be in [0,1]")
        drop = torch.rand(mask.shape, device=mask.device) < cfg.prev_action_dropout
        prev_actions = prev_actions.masked_fill(drop.unsqueeze(-1), 0)
    if cfg.early_control_boost:
        first = mask.cumsum(dim=1) <= 3
        mask = mask * (1.0 + cfg.early_control_boost * first.to(mask.dtype))
    return prev_actions, mask


class MQRJEPAGrowWorldModel(nn.Module):
    """Growable Multi-Ring MQR-JEPA World Model with Fixed-Width Shared Memory & Zero-Disruption Growth."""

    def __init__(
        self,
        cfg: Optional[MQRJEPAGrowConfig] = None,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or MQRJEPAGrowConfig()
        c = self.cfg
        if c.obs_mode not in ("state", "visual"):
            raise ValueError('obs_mode must be "state" or "visual"')
        if c.initial_rings < 1:
            raise ValueError("initial_rings must be >= 1")

        # 1) Shared Encoder & Projector (supports external injection for 100% controlled Exp 1 ablations!)
        if c.obs_mode == "visual":
            if encoder is None or projector is None:
                enc_built, proj_built = build_grow_visual_encoder_projector(c)
                self.encoder = encoder if encoder is not None else enc_built
                self.projector = projector if projector is not None else proj_built
            else:
                self.encoder = encoder
                self.projector = projector
        else:
            self.encoder = (
                encoder
                if encoder is not None
                else build_shared_encoder(in_dim=c.obs_dim, hidden_dim=c.hidden_dim, enc_dim=c.enc_dim)
            )
            self.projector = (
                projector
                if projector is not None
                else build_grow_projector(c.enc_dim, c.hidden_dim, c.latent_dim, norm=c.projector_norm)
            )

        # 2) Dynamic Multi-Ring Bank with Fixed-Width Shared Memory Projections B_i: R^{d_i} -> R^{d_m}
        self.rings = nn.ModuleList()
        self.ring_projections = nn.ModuleList()
        self.ring_gates = nn.ModuleList()
        self._ring_active_mask: List[bool] = []
        self._ring_names: List[str] = []

        # Base Ring 0
        self._append_ring_internal(
            ring_dim=c.ring_dim,
            name="ring_0_base",
            is_base=True,
            init_b_scale=1.0,
        )
        # Optional pre-allocated extra rings (for Exp 1 G4 Fixed Final-Capacity Multi-Ring baseline)
        for r_i in range(1, int(c.initial_rings)):
            self._append_ring_internal(
                ring_dim=c.ring_dim,
                name=f"ring_{r_i}_init",
                is_base=False,
                init_b_scale=0.15 if c.init_extra_rings_nonzero else 0.0,
            )

        # 3) Live Dynamics-Surprise Orthogonal Ring
        self.surprise_ring = DynamicsSurpriseRing(
            latent_dim=c.latent_dim,
            action_dim=c.action_dim,
            dyn_dim=c.dyn_dim,
            hidden_dim=max(20, c.ring_hidden_dim),
            retention=c.dyn_retention,
            surp_thresh_init=c.dyn_surp_thresh,
        )

        # 4) Fixed-Width JEPA Forward Predictor P_phi(z_t, m_t, a_t) -> z_t + delta_z
        pred_in = c.latent_dim + c.mem_dim + c.action_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.latent_dim),
        )

        # Zero-init dynamics-surprise residual head dP(h_dyn, a_t)
        self.dyn_pred_residual = nn.Sequential(
            nn.Linear(c.dyn_dim + c.action_dim, max(24, c.hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(24, c.hidden_dim // 2), c.latent_dim),
        )
        nn.init.zeros_(self.dyn_pred_residual[-1].weight)
        nn.init.zeros_(self.dyn_pred_residual[-1].bias)

        # 5) Fixed-Width INTACT Action Operator f_psi(z_t, m_t, h_dyn, intent, [z_t*intent], a_{t-1})
        intent_dim = 2 * c.latent_dim if c.use_intact_bilinear else c.latent_dim
        act_in = c.latent_dim + c.mem_dim + c.dyn_dim + intent_dim + c.action_dim
        if c.use_action_norm:
            self.action_operator = nn.Sequential(
                nn.Linear(act_in, c.hidden_dim),
                nn.LayerNorm(c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.hidden_dim),
                nn.LayerNorm(c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.action_dim),
            )
        else:
            self.action_operator = nn.Sequential(
                nn.Linear(act_in, c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.action_dim),
            )
        with torch.no_grad():
            dyn_start = c.latent_dim + c.mem_dim
            self.action_operator[0].weight[:, dyn_start : dyn_start + c.dyn_dim].zero_()

        # 6) Dynamic Readout Slots (index 0 = standalone nominal action_operator; index >= 1 stored here)
        self.readout_slots = nn.ModuleList()
        self._readout_names: List[str] = ["readout_0_nominal"]

        # 7) Dynamic Calibration Slots (index 0 = immutable nominal identity; index >= 1 stored here)
        self.dynamics_slots = nn.ModuleList()
        self._dynamics_slot_names: List[str] = ["dyn_slot_0_nominal"]

        # 8) Official-Aligned (or Legacy) SADL Module
        if c.sadl_mode == "official":
            self.sadl: nn.Module = OfficialSADLLoss(
                gamma=c.sadl_gamma,
                rho=c.sadl_rho,
                lambda_d=c.lambda_d,
                lambda_s=c.lambda_s,
                eps=c.sadl_eps,
                demand_type=c.sadl_demand_type,
                sigreg_num_proj=c.sigreg_num_proj,
                sigreg_knots=c.sigreg_knots,
            )
        else:
            self.sadl = SupplyAndDemandLoss(
                gamma=c.sadl_gamma,
                rho=c.sadl_rho,
                lambda_d=c.lambda_d,
                lambda_s=c.lambda_s,
            )

        self._base_param_count = self.parameter_count()
        self._base_runtime_bytes = self.resident_bytes()

    # ------------------------------------------------------------------
    # Properties & Accounting
    # ------------------------------------------------------------------

    @property
    def n_rings(self) -> int:
        return len(self.rings)

    @property
    def n_active_rings(self) -> int:
        if not self.cfg.use_ring:
            return 0
        return sum(1 for a in self._ring_active_mask if a)

    @property
    def n_readout_slots(self) -> int:
        return 1 + len(self.readout_slots)

    @property
    def n_dynamics_slots(self) -> int:
        return 1 + len(self.dynamics_slots)

    @property
    def belief_ring(self) -> GrowableOrthogonalRing:
        """Backward-compatible alias for base ring 0."""
        return self.rings[0]  # type: ignore[return-value]

    def active_ring_mask(self) -> List[bool]:
        return list(self._ring_active_mask)

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        return int(sum(p.numel() for p in self.parameters()))

    def resident_bytes(self) -> int:
        p_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        b_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        return int(p_bytes + b_bytes)

    def capacity_summary(self) -> Dict[str, Any]:
        tot_p = self.parameter_count()
        tot_b = self.resident_bytes()
        return {
            "n_rings": self.n_rings,
            "n_active_rings": self.n_active_rings,
            "n_readout_slots": self.n_readout_slots,
            "n_dynamics_slots": self.n_dynamics_slots,
            "ring_names": list(self._ring_names),
            "readout_names": list(self._readout_names),
            "dynamics_slot_names": list(self._dynamics_slot_names),
            "ring_active_mask": list(self._ring_active_mask),
            "total_params": tot_p,
            "added_params": max(0, tot_p - self._base_param_count),
            "total_runtime_bytes": tot_b,
            "added_runtime_bytes": max(0, tot_b - self._base_runtime_bytes),
        }

    # ------------------------------------------------------------------
    # Dynamic Structural Growth APIs (Exact Zero-Disruption Guarantees!)
    # ------------------------------------------------------------------

    def _append_ring_internal(
        self,
        *,
        ring_dim: int,
        name: str,
        is_base: bool,
        init_b_scale: float,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> int:
        idx = len(self.rings)
        c = self.cfg
        ring = GrowableOrthogonalRing(
            latent_dim=c.latent_dim,
            state_dim=int(ring_dim),
            ring_idx=idx,
            hidden_dim=c.ring_hidden_dim,
            action_dim=c.action_dim,
            param_mode=c.param_mode,
            write_leak=c.write_leak,
            gate_init_bias=c.gate_init_bias,
            deadzone=c.gate_deadzone,
            non_orthogonal=c.non_orthogonal,
            name=name,
        )
        proj = nn.Linear(int(ring_dim), c.mem_dim, bias=False)
        with torch.no_grad():
            if is_base:
                proj.weight.zero_()
                k = min(c.mem_dim, int(ring_dim))
                proj.weight[:k, :k] = torch.eye(k)
            elif init_b_scale == 0.0:
                proj.weight.zero_()
            else:
                nn.init.orthogonal_(proj.weight)
                proj.weight.mul_(float(init_b_scale))

        gate = RingCausalGate(c.latent_dim, int(ring_dim), init_bias=2.0)

        if device is not None or dtype is not None:
            ring = ring.to(device=device, dtype=dtype)
            proj = proj.to(device=device, dtype=dtype)
            gate = gate.to(device=device, dtype=dtype)

        self.rings.append(ring)
        self.ring_projections.append(proj)
        self.ring_gates.append(gate)
        self._ring_active_mask.append(True)
        self._ring_names.append(str(name))
        return idx

    def grow_ring(
        self,
        ring_dim: Optional[int] = None,
        *,
        name: Optional[str] = None,
        init_b_scale: float = 0.0,
        seed: Optional[int] = None,
    ) -> int:
        """Dynamically append a new orthogonal ring ``R_{N+1}`` with ``B_{N+1} = 0`` (exact 0.0 disruption!).

        Returns:
            New ring index ``i = len(self.rings) - 1``.
        """
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        r_dim = int(ring_dim) if ring_dim is not None else int(self.cfg.ring_dim)
        r_name = str(name) if name is not None else f"ring_{len(self.rings)}"
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                return self._append_ring_internal(
                    ring_dim=r_dim, name=r_name, is_base=False, init_b_scale=init_b_scale, device=dev, dtype=dt
                )
        return self._append_ring_internal(
            ring_dim=r_dim, name=r_name, is_base=False, init_b_scale=init_b_scale, device=dev, dtype=dt
        )

    def set_ring_active(self, ring_idx: int, active: bool) -> None:
        idx = int(ring_idx)
        if not 0 <= idx < len(self.rings):
            raise IndexError(f"ring_idx {idx} out of range [0, {len(self.rings)})")
        self._ring_active_mask[idx] = bool(active)

    def wake_ring(self, ring_idx: int) -> None:
        self.set_ring_active(ring_idx, True)

    def sleep_ring(self, ring_idx: int) -> None:
        if int(ring_idx) == 0:
            raise ValueError("Cannot sleep base ring 0")
        self.set_ring_active(ring_idx, False)

    def add_readout(
        self,
        *,
        name: Optional[str] = None,
        hidden_dim: Optional[int] = None,
        target_ring_ids: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
    ) -> int:
        """Append a zero-initialized residual readout slot bound to existing rings (exact 0.0 disruption!).

        Returns:
            New ``readout_idx >= 1`` (slot ``0`` is always the standalone nominal ``action_operator``).
        """
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        c = self.cfg
        r_ids = tuple(range(len(self.rings))) if target_ring_ids is None else tuple(int(i) for i in target_ring_ids)
        if not r_ids or any(i < 0 or i >= len(self.rings) for i in r_ids):
            raise ValueError(f"Invalid target_ring_ids={r_ids} for n_rings={len(self.rings)}")
        total_r_dim = sum(int(self.rings[i].state_dim) for i in r_ids)  # type: ignore[attr-defined]
        h_dim = int(hidden_dim) if hidden_dim is not None else max(32, c.hidden_dim // 2)
        slot_idx = 1 + len(self.readout_slots)
        s_name = str(name) if name is not None else f"readout_{slot_idx}"

        def _build() -> GrowReadoutSlot:
            return GrowReadoutSlot(
                latent_dim=c.latent_dim,
                bound_ring_ids=r_ids,
                bound_ring_total_dim=total_r_dim,
                action_dim=c.action_dim,
                hidden_dim=h_dim,
                use_intact_bilinear=c.use_intact_bilinear,
                name=s_name,
            ).to(device=dev, dtype=dt)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                slot = _build()
        else:
            slot = _build()
        self.readout_slots.append(slot)
        self._readout_names.append(s_name)
        return slot_idx

    def add_dynamics_slot(
        self,
        *,
        name: Optional[str] = None,
        hidden_dim: Optional[int] = None,
        use_residual_mlp: bool = True,
        seed: Optional[int] = None,
    ) -> int:
        """Append a zero-initialized structured dynamics calibration slot (exact 0.0 disruption!).

        Returns:
            New ``slot_idx >= 1`` (slot ``0`` is always the immutable nominal identity).
        """
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        c = self.cfg
        h_dim = int(hidden_dim) if hidden_dim is not None else max(24, c.hidden_dim // 2)
        slot_idx = 1 + len(self.dynamics_slots)
        s_name = str(name) if name is not None else f"dyn_slot_{slot_idx}"

        def _build() -> GrowDynamicsSlot:
            return GrowDynamicsSlot(
                latent_dim=c.latent_dim,
                mem_dim=c.mem_dim,
                action_dim=c.action_dim,
                hidden_dim=h_dim,
                use_residual_mlp=use_residual_mlp,
                name=s_name,
            ).to(device=dev, dtype=dt)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                slot = _build()
        else:
            slot = _build()
        self.dynamics_slots.append(slot)
        self._dynamics_slot_names.append(s_name)
        return slot_idx

    # ------------------------------------------------------------------
    # Per-Module Parameter Groups (OrthogonalGradientMemory Safe!) & Snapshots
    # ------------------------------------------------------------------

    def named_ring_parameters(
        self,
        ring_idx: int,
        *,
        include_projection: bool = True,
        include_gate: bool = True,
    ) -> List[Tuple[str, nn.Parameter]]:
        idx = int(ring_idx)
        out: List[Tuple[str, nn.Parameter]] = [
            (f"rings.{idx}.{n}", p) for n, p in self.rings[idx].named_parameters()
        ]
        if include_projection:
            out.extend((f"ring_projections.{idx}.{n}", p) for n, p in self.ring_projections[idx].named_parameters())
        if include_gate and idx > 0:
            out.extend((f"ring_gates.{idx}.{n}", p) for n, p in self.ring_gates[idx].named_parameters())
        return out

    def named_ring_projection_parameters(self, ring_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(ring_idx)
        return [(f"ring_projections.{idx}.{n}", p) for n, p in self.ring_projections[idx].named_parameters()]

    def named_readout_parameters(self, readout_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(readout_idx)
        if idx == 0:
            return [(f"action_operator.{n}", p) for n, p in self.action_operator.named_parameters()]
        return [(f"readout_slots.{idx - 1}.{n}", p) for n, p in self.readout_slots[idx - 1].named_parameters()]

    def named_dynamics_slot_parameters(self, slot_idx: int) -> List[Tuple[str, nn.Parameter]]:
        idx = int(slot_idx)
        if idx == 0:
            return []
        return [(f"dynamics_slots.{idx - 1}.{n}", p) for n, p in self.dynamics_slots[idx - 1].named_parameters()]

    def named_predictor_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        out = [(f"predictor.{n}", p) for n, p in self.predictor.named_parameters()]
        out.extend((f"dyn_pred_residual.{n}", p) for n, p in self.dyn_pred_residual.named_parameters())
        return out

    def named_action_head_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(f"action_operator.{n}", p) for n, p in self.action_operator.named_parameters()]

    def named_backbone_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        out = [(f"encoder.{n}", p) for n, p in self.encoder.named_parameters()]
        out.extend((f"projector.{n}", p) for n, p in self.projector.named_parameters())
        return out

    def named_trainable_group(self, group: str, index: int = 0) -> List[Tuple[str, nn.Parameter]]:
        """Dispatch fixed-layout parameter group for ``OrthogonalGradientMemory`` protection."""
        if group == "ring":
            return self.named_ring_parameters(index)
        if group == "ring_proj":
            return self.named_ring_projection_parameters(index)
        if group == "readout":
            return self.named_readout_parameters(index)
        if group == "dynamics_slot":
            return self.named_dynamics_slot_parameters(index)
        if group == "predictor":
            return self.named_predictor_parameters()
        if group == "action":
            return self.named_action_head_parameters()
        if group == "backbone":
            return self.named_backbone_parameters()
        if group == "dyn_residual":
            return [(f"dyn_pred_residual.{n}", p) for n, p in self.dyn_pred_residual.named_parameters()]
        if group == "all_active":
            out = self.named_predictor_parameters() + self.named_action_head_parameters()
            for i, active in enumerate(self._ring_active_mask):
                if active:
                    out.extend(self.named_ring_parameters(i))
            return out
        raise ValueError(f"Unknown parameter group: {group!r}")

    def clone_model(self) -> "MQRJEPAGrowWorldModel":
        return copy.deepcopy(self)

    @torch.no_grad()
    def snapshot_state(self) -> Dict[str, Any]:
        """Create an exact atomic in-memory snapshot (weights + dynamic ring/readout/dynamics topology)."""
        return {
            "version": 1,
            "ring_specs": [
                (int(r.state_dim), str(self._ring_names[i]), bool(self._ring_active_mask[i]))
                for i, r in enumerate(self.rings)
            ],
            "readout_specs": [
                (
                    str(s.name),
                    tuple(s.bound_ring_ids),
                    int(s.net[0].out_features),
                )
                for s in self.readout_slots
            ],
            "dynamics_specs": [
                (
                    str(s.name),
                    int(s.res_mlp[0].out_features) if s.res_mlp is not None else 32,
                    bool(s.use_residual_mlp),
                )
                for s in self.dynamics_slots
            ],
            "state_dict": {k: v.detach().clone() for k, v in self.state_dict().items()},
        }

    @torch.no_grad()
    def restore_state(self, snapshot: Dict[str, Any]) -> None:
        """Atomically restore weights AND dynamic ring/readout/dynamics topology from ``snapshot_state()``."""
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
            raise ValueError("Invalid MQRJEPAGrowWorldModel snapshot")
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype

        # Rebuild structural ModuleLists if counts changed during candidate evaluation
        ring_specs = snapshot["ring_specs"]
        if len(ring_specs) != len(self.rings) or any(
            int(self.rings[i].state_dim) != r_dim for i, (r_dim, _, _) in enumerate(ring_specs)
        ):
            self.rings = nn.ModuleList()
            self.ring_projections = nn.ModuleList()
            self.ring_gates = nn.ModuleList()
            self._ring_active_mask = []
            self._ring_names = []
            for i, (r_dim, r_name, r_act) in enumerate(ring_specs):
                self._append_ring_internal(
                    ring_dim=r_dim, name=r_name, is_base=(i == 0), init_b_scale=0.0, device=dev, dtype=dt
                )
                self._ring_active_mask[i] = bool(r_act)
        else:
            for i, (_, r_name, r_act) in enumerate(ring_specs):
                self._ring_names[i] = str(r_name)
                self._ring_active_mask[i] = bool(r_act)

        ro_specs = snapshot["readout_specs"]
        cur_ro_specs = [
            (str(s.name), tuple(s.bound_ring_ids), int(s.net[0].out_features))
            for s in self.readout_slots
        ]
        if list(ro_specs) != cur_ro_specs:
            self.readout_slots = nn.ModuleList()
            self._readout_names = ["readout_0_nominal"]
            for s_name, r_ids, h_dim in ro_specs:
                self.add_readout(name=s_name, hidden_dim=h_dim, target_ring_ids=r_ids)

        dyn_specs = snapshot["dynamics_specs"]
        cur_dyn_specs = [
            (
                str(s.name),
                int(s.res_mlp[0].out_features) if s.res_mlp is not None else 32,
                bool(s.use_residual_mlp),
            )
            for s in self.dynamics_slots
        ]
        if list(dyn_specs) != cur_dyn_specs:
            self.dynamics_slots = nn.ModuleList()
            self._dynamics_slot_names = ["dyn_slot_0_nominal"]
            for s_name, h_dim, use_mlp in dyn_specs:
                self.add_dynamics_slot(name=s_name, hidden_dim=h_dim, use_residual_mlp=use_mlp)

        sd = {k: v.to(device=dev) for k, v in snapshot["state_dict"].items()}
        self.load_state_dict(sd, strict=True)
        # Newly reconstructed module lists start in training mode by default.
        self.train(self.training)

    # ------------------------------------------------------------------
    # Unified Encoding (State OR Visual RGB) & Fixed-Width Memory Aggregation
    # ------------------------------------------------------------------

    def _run_projector(self, h_flat: torch.Tensor, *, update_bn: bool = True) -> torch.Tensor:
        has_bn = self.cfg.projector_norm in ("batch", "hidden_batch")
        if has_bn and self.training and (h_flat.shape[0] <= 1 or not update_bn):
            was_tr = self.projector.training
            self.projector.eval()
            z_flat = self.projector(h_flat)
            self.projector.train(was_tr)
            return z_flat
        return self.projector(h_flat)

    def encode(
        self,
        obs: torch.Tensor | np.ndarray,
        proprio: Optional[torch.Tensor | np.ndarray] = None,
        *,
        update_bn: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode State ``[..., obs_dim]`` OR Visual RGB ``[..., H, W, 3]`` + ``proprio`` -> ``(H, Z)``."""
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        if self.cfg.obs_mode == "visual":
            rgb_chw = normalize_rgb_tensor(obs, device=dev, dtype=dt)
            if rgb_chw.ndim == 5:
                bsz, t_len, ch, h_img, w_img = rgb_chw.shape
                lead_shape: Tuple[int, ...] = (bsz, t_len)
                flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_img, w_img)
                p_t = torch.as_tensor(proprio, device=dev, dtype=dt).reshape(bsz * t_len, -1) if proprio is not None else None
            else:
                bsz, ch, h_img, w_img = rgb_chw.shape
                lead_shape = (bsz,)
                flat_rgb = rgb_chw
                if proprio is not None:
                    p_t = torch.as_tensor(proprio, device=dev, dtype=dt)
                    p_t = p_t.unsqueeze(0).expand(bsz, -1) if p_t.ndim == 1 else p_t.reshape(bsz, -1)
                else:
                    p_t = None
            n_total = flat_rgb.shape[0]
            chunk = max(1, int(self.cfg.max_enc_chunk))
            if n_total <= chunk:
                h_flat = self.encoder(flat_rgb, p_t)
            else:
                h_flat = torch.cat(
                    [
                        self.encoder(flat_rgb[s : min(n_total, s + chunk)], p_t[s : min(n_total, s + chunk)] if p_t is not None else None)
                        for s in range(0, n_total, chunk)
                    ],
                    dim=0,
                )
            z_flat = self._run_projector(h_flat, update_bn=update_bn)
            return h_flat.view(*lead_shape, self.cfg.enc_dim), z_flat.view(*lead_shape, self.cfg.latent_dim)

        obs_t = torch.as_tensor(obs, device=dev, dtype=dt)
        orig_shape = obs_t.shape[:-1]
        flat = obs_t.reshape(-1, obs_t.shape[-1])
        h_flat = self.encoder(flat)
        z_flat = self._run_projector(h_flat, update_bn=update_bn)
        return h_flat.view(*orig_shape, self.cfg.enc_dim), z_flat.view(*orig_shape, self.cfg.latent_dim)

    def aggregate_memory(
        self,
        h_rings: Sequence[torch.Tensor],
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        *,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Aggregate multi-ring states into fixed-width shared memory ``m_t in R^{d_m}``:

            ``m_t = m_t^(0) + sum_{i=1}^{N-1} alpha_{i,t} * B_i * readout_i(h_{i,t})``

        Returns:
            ``(m_t [B, mem_dim], alpha_rings [B, N], ring_readouts List[[B, d_i]])``.
        """
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        mask = self._ring_active_mask if active_ring_mask is None else list(active_ring_mask)
        # Readout slots consume these vectors directly, bypassing shared memory.
        # A masked ring must be absent from both paths in a paired intervention.
        ring_readouts = [
            ring.readout(h_rings[i]) if self.cfg.use_ring and i < len(mask) and mask[i]
            else h_rings[i].new_zeros(bsz, ring.state_dim)
            for i, ring in enumerate(self.rings)
        ]

        if not self.cfg.use_ring:
            m_zero = torch.zeros(bsz, self.cfg.mem_dim, device=dev, dtype=dt)
            a_zero = torch.zeros(bsz, len(self.rings), device=dev, dtype=dt)
            return m_zero, a_zero, ring_readouts

        # Base ring 0 contribution m_t^(0)
        if mask[0]:
            m_t = self.ring_projections[0](ring_readouts[0])
            alpha_list = [torch.ones(bsz, 1, device=dev, dtype=dt)]
        else:
            m_t = torch.zeros(bsz, self.cfg.mem_dim, device=dev, dtype=dt)
            alpha_list = [torch.zeros(bsz, 1, device=dev, dtype=dt)]

        # Grown rings i >= 1: B_i = 0 at growth time -> bit-exact 0.0 disruption!
        for i in range(1, len(self.rings)):
            if i < len(mask) and mask[i]:
                alpha_i = self.ring_gates[i](z_t, delta_jepa, ring_readouts[i])  # [B, 1]
                contrib_i = self.ring_projections[i](ring_readouts[i])  # [B, mem_dim]
                m_t = m_t + alpha_i * contrib_i
                alpha_list.append(alpha_i)
            else:
                alpha_list.append(torch.zeros(bsz, 1, device=dev, dtype=dt))

        return m_t, torch.cat(alpha_list, dim=-1), ring_readouts

    # ------------------------------------------------------------------
    # Forward Prediction & Action Control (Fixed-Width, Exact Nominal Equivalence!)
    # ------------------------------------------------------------------

    def _get_dynamics_slot(self, dynamics_slot: int) -> Optional[GrowDynamicsSlot]:
        idx = int(dynamics_slot)
        if idx <= 0:
            return None
        if idx > len(self.dynamics_slots):
            raise IndexError(f"dynamics_slot {idx} out of range [0, {len(self.dynamics_slots)}]")
        return self.dynamics_slots[idx - 1]  # type: ignore[return-value]

    def _surprise_active(self) -> bool:
        return bool(self.cfg.use_ring and self.cfg.use_surprise_ring)

    def predict_next(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        action: torch.Tensor,
        *,
        h_dyn: Optional[torch.Tensor] = None,
        dynamics_slot: int = 0,
    ) -> torch.Tensor:
        """JEPA action-conditioned forward predictor ``z_hat_{t+1} = z_t + P_phi(z_t, m_t, a_fwd)``."""
        slot = self._get_dynamics_slot(dynamics_slot)
        a_fwd = slot.forward_gauge(action) if slot is not None else action
        delta_z = self.predictor(torch.cat([z_t, m_t, a_fwd], dim=-1))
        if h_dyn is not None and self._surprise_active():
            h_d_ro = self.surprise_ring.readout(h_dyn)
            delta_z = delta_z + self.dyn_pred_residual(torch.cat([h_d_ro, a_fwd], dim=-1))
        if slot is not None:
            delta_z = delta_z + slot.latent_residual(z_t, m_t, a_fwd)
        return z_t + delta_z

    def _apply_action_head(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
    ) -> torch.Tensor:
        h_d_ro = self.surprise_ring.readout(h_dyn) if self._surprise_active() else torch.zeros_like(h_dyn)
        parts = [z_t, m_t, h_d_ro, intent]
        if self.cfg.use_intact_bilinear:
            parts.append(z_t * intent)
        parts.append(prev_action)
        logits = self.action_operator(torch.cat(parts, dim=-1))

        # Exact nominal equivalence: readout_idx == 0 NEVER touches extra readout slots!
        r_idx = int(readout_idx)
        if r_idx > 0:
            if r_idx > len(self.readout_slots):
                raise IndexError(f"readout_idx {r_idx} out of range [0, {len(self.readout_slots)}]")
            if ring_readouts is None:
                raise ValueError("ring_readouts must be supplied when readout_idx > 0")
            ro_slot: GrowReadoutSlot = self.readout_slots[r_idx - 1]  # type: ignore[assignment]
            logits = logits + ro_slot(z_t, ring_readouts, intent, prev_action)

        a_base = torch.tanh(logits)
        slot = self._get_dynamics_slot(dynamics_slot)
        if slot is not None:
            return slot.control_gauge(a_base)
        return a_base

    def act_direct(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
    ) -> torch.Tensor:
        """0-candidate fast INTACT Direct action using fixed-width memory ``m_t``."""
        m_goal = z_goal.detach() - z_t
        return self._apply_action_head(
            z_t,
            m_t,
            h_dyn,
            m_goal,
            prev_action,
            ring_readouts=ring_readouts,
            readout_idx=readout_idx,
            dynamics_slot=dynamics_slot,
        )

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Predictor-guarded inference around INTACT Direct proposal."""
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        a_dir = self.act_direct(
            z_t, m_t, h_dyn, z_goal, prev_action,
            ring_readouts=ring_readouts, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
        )
        a_dir = _call_adapter_control_action(adapter, a_dir, z_t=z_t, h_dyn=h_dyn)

        k = max(2, int(self.cfg.guarded_candidates))
        noise = torch.randn(bsz, k - 1, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.30
        cands = torch.cat([a_dir.unsqueeze(1), (a_dir.unsqueeze(1) + noise).clamp(-1.0, 1.0)], dim=1)

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        m_rep = m_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        ro_rep = (
            [r.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1) for r in ring_readouts]
            if ring_readouts is not None
            else None
        )

        a_step = cands.reshape(bsz * k, -1)
        for step_h in range(max(1, int(self.cfg.guarded_horizon))):
            a_fwd = _call_adapter_forward_gauge(adapter, a_step, z_t=z_cur)
            z_cur = self.predict_next(z_cur, m_rep, a_fwd, h_dyn=hd_rep, dynamics_slot=dynamics_slot)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            if step_h + 1 < int(self.cfg.guarded_horizon):
                a_next = self.act_direct(
                    z_cur, m_rep, hd_rep, zg_rep, a_fwd,
                    ring_readouts=ro_rep, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
                )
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
        m_t: torch.Tensor,
        h_dyn: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        ring_readouts: Optional[Sequence[torch.Tensor]] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Warm-started MPPI latent planning using fixed-width ``P_phi(z_t, m_t, a_t)``."""
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        n_samp = max(8, int(self.cfg.mppi_samples))
        horizon = max(1, int(self.cfg.mppi_horizon))

        mean_actions = []
        z_w = z_t
        pa_w = prev_action
        for _ in range(horizon):
            a_w = self.act_direct(
                z_w, m_t, h_dyn, z_goal, pa_w,
                ring_readouts=ring_readouts, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
            )
            a_w = _call_adapter_control_action(adapter, a_w, z_t=z_w, h_dyn=h_dyn)
            mean_actions.append(a_w)
            a_fwd = _call_adapter_forward_gauge(adapter, a_w, z_t=z_w)
            z_w = self.predict_next(z_w, m_t, a_fwd, h_dyn=h_dyn, dynamics_slot=dynamics_slot)
            pa_w = a_fwd
        mean_seq = torch.stack(mean_actions, dim=1)  # [B, H, A]

        noise = torch.randn(
            bsz, n_samp, horizon, self.cfg.action_dim, generator=gen, device=dev, dtype=dt
        ) * float(self.cfg.mppi_noise_std)
        cands = (mean_seq.unsqueeze(1) + noise).clamp(-1.0, 1.0)
        cands[:, 0] = mean_seq

        z_cur = z_t.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        m_rep = m_t.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        hd_rep = h_dyn.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)

        total_cost = torch.zeros(bsz * n_samp, device=dev, dtype=dt)
        for h_i in range(horizon):
            a_h = cands[:, :, h_i, :].reshape(bsz * n_samp, -1)
            a_fwd = _call_adapter_forward_gauge(adapter, a_h, z_t=z_cur)
            z_cur = self.predict_next(z_cur, m_rep, a_fwd, h_dyn=hd_rep, dynamics_slot=dynamics_slot)
            if adapter is not None and hasattr(adapter, "latent_bias"):
                z_cur = z_cur + adapter.latent_bias(z_cur.device, z_cur.dtype)
            w_h = 2.0 if h_i == horizon - 1 else 0.5
            total_cost = total_cost + w_h * ((z_cur - zg_rep) ** 2).sum(dim=-1)

        cost_2d = total_cost.view(bsz, n_samp)
        cost_shifted = cost_2d - cost_2d.min(dim=1, keepdim=True).values
        weights = torch.softmax(-cost_shifted / max(float(self.cfg.mppi_temp), 1e-4), dim=1)
        first_cands = cands[:, :, 0, :]
        return torch.einsum("bn,bna->ba", weights, first_cands).clamp(-1.0, 1.0)

    # ------------------------------------------------------------------
    # Live Closed-Loop Control API
    # ------------------------------------------------------------------

    def reset_episode_memory(
        self,
        batch_size: int = 1,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        active_readout_idx: int = 0,
        active_dynamics_slot: int = 0,
    ) -> GrowOnlineState:
        dev = device if device is not None else self.rings[0].h0.device
        dt = dtype if dtype is not None else self.rings[0].h0.dtype
        h_rings = [r.init_state(batch_size, device=dev, dtype=dt) for r in self.rings]
        h_dyn = self.surprise_ring.init_state(batch_size, device=dev, dtype=dt)
        z_zero = torch.zeros(batch_size, self.cfg.latent_dim, device=dev, dtype=dt)
        m_0, alpha_0, _ = self.aggregate_memory(h_rings, z_zero, z_zero)
        return GrowOnlineState(
            h_rings=h_rings,
            h_dyn=h_dyn,
            m_t=m_0,
            alpha_rings=alpha_0,
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.cfg.action_dim, device=dev, dtype=dt),
            step=0,
            active_readout_idx=int(active_readout_idx),
            active_dynamics_slot=int(active_dynamics_slot),
        )

    reset_online_state = reset_episode_memory

    def step_online_rings(
        self,
        obs_t: torch.Tensor | np.ndarray,
        prev_action: torch.Tensor,
        state: GrowOnlineState,
        *,
        proprio_t: Optional[torch.Tensor | np.ndarray] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        dynamics_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GrowOnlineState, Dict[str, Any]]:
        """Encode ``obs_t`` and causally advance ALL rings + ``surprise_ring`` + fixed-width ``m_t``."""
        d_slot = state.active_dynamics_slot if dynamics_slot is None else int(dynamics_slot)
        h_enc, z_t = self.encode(obs_t, proprio_t, update_bn=False)

        if state.prev_z is None:
            delta_jepa = torch.zeros_like(z_t)
            h_dyn_next = torch.zeros_like(state.h_dyn) if not self._surprise_active() else state.h_dyn
            g_dyn = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
        else:
            z_hat = self.predict_next(state.prev_z, state.m_t, prev_action, h_dyn=None, dynamics_slot=d_slot)
            delta_jepa = z_t - z_hat.detach()
            if self._surprise_active():
                h_dyn_next, g_dyn = self.surprise_ring.step(state.h_dyn, delta_jepa, prev_action)
            else:
                h_dyn_next = torch.zeros_like(state.h_dyn)
                g_dyn = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)

        # Handle dynamic ring growth mid-episode cleanly if len(self.rings) grew since reset!
        h_prev_list = list(state.h_rings)
        while len(h_prev_list) < len(self.rings):
            new_r = self.rings[len(h_prev_list)]
            h_prev_list.append(new_r.init_state(z_t.shape[0], device=z_t.device, dtype=z_t.dtype))

        h_next_list: List[torch.Tensor] = []
        ring_diags: List[Dict[str, torch.Tensor]] = []
        if self.cfg.use_ring:
            for i, ring in enumerate(self.rings):
                h_i_next, d_i = ring.step(h_prev_list[i], z_t, delta_jepa, prev_action=prev_action)
                h_next_list.append(h_i_next)
                ring_diags.append(d_i)
        else:
            z1 = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
            for i in range(len(self.rings)):
                h_z = torch.zeros_like(h_prev_list[i])
                h_next_list.append(h_z)
                ring_diags.append({"g_rot": z1, "g_write": z1, "g_mean": z1, "u_mean": z1})

        m_next, alpha_next, ring_readouts = self.aggregate_memory(
            h_next_list, z_t, delta_jepa, active_ring_mask=active_ring_mask
        )

        next_state = GrowOnlineState(
            h_rings=h_next_list,
            h_dyn=h_dyn_next,
            m_t=m_next,
            alpha_rings=alpha_next,
            prev_z=z_t,
            prev_a=prev_action,
            step=state.step + 1,
            active_readout_idx=state.active_readout_idx,
            active_dynamics_slot=d_slot,
        )
        diag: Dict[str, Any] = {
            "h_enc": h_enc,
            "z_t": z_t,
            "m_t": m_next,
            "alpha_rings": alpha_next,
            "ring_readouts": ring_readouts,
            "delta_jepa": delta_jepa,
            "jepa_surprise_sq": delta_jepa.pow(2).sum(dim=-1),
            "g_rot": ring_diags[0]["g_rot"],
            "g_write": ring_diags[0]["g_write"],
            "g_dyn": g_dyn,
            "ring_diags": ring_diags,
        }
        return h_enc, z_t, next_state, diag

    @torch.no_grad()
    def step_control(
        self,
        obs_t: torch.Tensor | np.ndarray,
        goal_obs: torch.Tensor | np.ndarray,
        prev_action: torch.Tensor | np.ndarray,
        state: Optional[GrowOnlineState] = None,
        *,
        proprio_t: Optional[torch.Tensor | np.ndarray] = None,
        goal_proprio: Optional[torch.Tensor | np.ndarray] = None,
        mode: str = "direct",
        readout_idx: Optional[int] = None,
        dynamics_slot: Optional[int] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        adapter: Optional[Any] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Execute ONE live closed-loop control step with exact nominal equivalence at slot 0."""
        self.eval()
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype

        if self.cfg.obs_mode == "state":
            o_in: Any = torch.as_tensor(obs_t, device=dev, dtype=dt)
            if o_in.ndim == 1:
                o_in = o_in.unsqueeze(0)
            bsz = int(o_in.shape[0])
            g_in: Any = torch.as_tensor(goal_obs, device=dev, dtype=dt)
            if g_in.ndim == 1:
                g_in = g_in.unsqueeze(0).expand(bsz, -1)
        else:
            o_in = normalize_rgb_tensor(obs_t, device=dev, dtype=dt)
            bsz = int(o_in.shape[0])
            g_in = normalize_rgb_tensor(goal_obs, device=dev, dtype=dt)
            if g_in.shape[0] == 1 and bsz > 1:
                g_in = g_in.expand(bsz, -1, -1, -1)

        pa_t = torch.as_tensor(prev_action, device=dev, dtype=dt)
        if pa_t.ndim == 1:
            pa_t = pa_t.unsqueeze(0).expand(bsz, -1)

        cur_state = state if state is not None else self.reset_episode_memory(bsz, device=dev, dtype=dt)
        ro_idx = cur_state.active_readout_idx if readout_idx is None else int(readout_idx)
        d_slot = cur_state.active_dynamics_slot if dynamics_slot is None else int(dynamics_slot)

        pa_ring = _call_adapter_forward_gauge(adapter, pa_t, z_t=cur_state.prev_z)
        _, z_t, next_state, diag = self.step_online_rings(
            o_in, pa_ring, cur_state,
            proprio_t=proprio_t, active_ring_mask=active_ring_mask, dynamics_slot=d_slot,
        )
        next_state.active_readout_idx = ro_idx
        next_state.active_dynamics_slot = d_slot
        _, z_goal = self.encode(g_in, goal_proprio, update_bn=False)
        pa_ctrl = _call_adapter_forward_gauge(adapter, pa_t, z_t=z_t)

        if mode == "direct":
            act = self.act_direct(
                z_t, next_state.m_t, next_state.h_dyn, z_goal, pa_ctrl,
                ring_readouts=diag["ring_readouts"], readout_idx=ro_idx, dynamics_slot=d_slot,
            )
            act = _call_adapter_control_action(
                adapter, act, obs=o_in if self.cfg.obs_mode == "state" else None, z_t=z_t, h_dyn=next_state.h_dyn
            )
        elif mode == "guarded":
            act = self.act_guarded(
                z_t, next_state.m_t, next_state.h_dyn, z_goal, pa_ctrl,
                ring_readouts=diag["ring_readouts"], readout_idx=ro_idx, dynamics_slot=d_slot,
                adapter=adapter, seed=seed + next_state.step,
            )
        elif mode == "mppi":
            act = self.act_mppi(
                z_t, next_state.m_t, next_state.h_dyn, z_goal, pa_ctrl,
                ring_readouts=diag["ring_readouts"], readout_idx=ro_idx, dynamics_slot=d_slot,
                adapter=adapter, seed=seed + next_state.step,
            )
        else:
            raise ValueError(f"Unknown control mode: {mode!r}")

        return act, {
            "state": next_state,
            "m_t": next_state.m_t,
            "h_rings": next_state.h_rings,
            "h_mem": next_state.h_rings[0],
            "h_dyn": next_state.h_dyn,
            "alpha_rings": next_state.alpha_rings,
            "z_t": z_t,
            "delta_jepa": diag["delta_jepa"],
            "jepa_surprise_sq": diag["jepa_surprise_sq"],
            "g_rot": diag["g_rot"],
            "g_write": diag["g_write"],
            "g_dyn": diag["g_dyn"],
        }

    def make_live_closed_loop_policy(
        self,
        goal_obs: np.ndarray | torch.Tensor,
        *,
        goal_proprio: Optional[np.ndarray | torch.Tensor] = None,
        mode: str = "direct",
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
        adapter: Optional[Any] = None,
        seed: int = 0,
        pre_obs_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_proprio_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
    ) -> Callable[..., np.ndarray]:
        """Stateful live closed-loop policy matching ``zero_fusion_v3`` and ``continual_stream_v4`` contracts."""
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        holder: Dict[str, Any] = {
            "state": self.reset_episode_memory(
                1, device=dev, dtype=dt, active_readout_idx=readout_idx, active_dynamics_slot=dynamics_slot
            ),
            "trace": [],
        }
        if pre_obs_seq is not None:
            pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt) if self.cfg.obs_mode == "state" else pre_obs_seq
            n_frames = int(pre_o.shape[0]) if hasattr(pre_o, "shape") else len(pre_o)
            if n_frames > 1:
                n_pre = n_frames - 1
                zeros_a = torch.zeros(1, self.cfg.action_dim, device=dev, dtype=dt)
                pre_a = (
                    torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                    if pre_act_seq is not None and len(pre_act_seq) > 0
                    else None
                )
                with torch.no_grad():
                    self.eval()
                    for t_p in range(n_pre):
                        if pre_a is None or t_p == 0:
                            pa_step = zeros_a
                        else:
                            idx_a = min(t_p - 1, pre_a.shape[0] - 1)
                            pa_step = pre_a[idx_a : idx_a + 1]
                        p_step = pre_proprio_seq[t_p : t_p + 1] if pre_proprio_seq is not None else None
                        o_step = pre_o[t_p : t_p + 1]
                        _, _, holder["state"], _ = self.step_online_rings(
                            o_step, pa_step, holder["state"],
                            proprio_t=p_step, active_ring_mask=active_ring_mask, dynamics_slot=dynamics_slot,
                        )

        @torch.no_grad()
        def _policy(*args: Any, **kwargs: Any) -> np.ndarray:
            """Supports both state ``(obs, step, prev_a)`` and visual ``(rgb, proprio, step, prev_a)`` calls."""
            if len(args) == 4 and isinstance(args[2], (int, np.integer)):
                # Visual benchmark convention: (rgb, proprio, step_idx, prev_a)
                obs_np, proprio_np, step_idx, prev_a_np = args[0], args[1], int(args[2]), args[3]
            elif len(args) == 4:
                # Explicit (obs, step_idx, prev_a, proprio)
                obs_np, step_idx, prev_a_np, proprio_np = args[0], int(args[1]), args[2], args[3]
            elif len(args) == 3:
                obs_np, step_idx, prev_a_np = args[0], int(args[1]), args[2]
                proprio_np = kwargs.get("proprio_np", kwargs.get("proprio", None))
            else:
                raise TypeError(f"Unexpected policy call signature with {len(args)} positional args")

            act, info = self.step_control(
                obs_np,
                goal_obs,
                prev_a_np,
                state=holder["state"],
                proprio_t=proprio_np,
                goal_proprio=goal_proprio,
                mode=mode,
                readout_idx=readout_idx,
                dynamics_slot=dynamics_slot,
                active_ring_mask=active_ring_mask,
                adapter=adapter,
                seed=seed,
            )
            holder["state"] = info["state"]
            holder["trace"].append(
                {
                    "step": int(step_idx),
                    "surprise_sq": float(info["jepa_surprise_sq"][0].item()),
                    "g_rot": float(info["g_rot"][0, 0].item()),
                    "g_write": float(info["g_write"][0, 0].item()),
                }
            )
            return act[0].detach().cpu().numpy().astype(np.float32)

        _policy.holder = holder  # type: ignore[attr-defined]
        return _policy

    # ------------------------------------------------------------------
    # Sequence Rollout & Differentiable Online/Offline Losses
    # ------------------------------------------------------------------

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
        prev_act_init: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
        reset_ring_at: Optional[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        dynamics_slot: int = 0,
        detach_encoder_to_rings: bool = False,
    ) -> Dict[str, Any]:
        """Causal vectorized rollout across all rings ``h_rings``, dynamics ring ``h_dyn``, and shared ``m_t``."""
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype
        h_enc_all, z_all = self.encode(obs_seq, proprio_seq)
        bsz, steps, _ = z_all.shape

        h_rings = [r.init_state(bsz, device=dev, dtype=dt) for r in self.rings]
        if reset_ring_at is not None:
            ring_id, resets, replacement = reset_ring_at
            if not 0 <= ring_id < len(self.rings) or resets.shape != (bsz,):
                raise ValueError("Supply one reset step per batch element for an existing ring")
            resets = resets.to(dev)
            initial = h_rings[ring_id] if replacement is None else replacement
            if initial.shape != h_rings[ring_id].shape:
                raise ValueError("Intervention state must match the selected ring [B,D]")
        h_dyn = self.surprise_ring.init_state(bsz, device=dev, dtype=dt)
        pa0 = prev_act_init if prev_act_init is not None else torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)

        h_rings_hist: List[List[torch.Tensor]] = [[] for _ in self.rings]
        ro_rings_hist: List[List[torch.Tensor]] = [[] for _ in self.rings]
        g_wr_hist: List[List[torch.Tensor]] = [[] for _ in self.rings]
        g_rot_hist: List[List[torch.Tensor]] = [[] for _ in self.rings]
        keep_hist: List[List[torch.Tensor]] = [[] for _ in self.rings]
        m_list, alpha_list, h_dyn_list, z_hat_list, g_mean_list, u_mean_list = [], [], [], [], [], []

        prev_z: Optional[torch.Tensor] = None
        prev_m: Optional[torch.Tensor] = None
        for t in range(steps):
            z_t_raw = z_all[:, t]
            z_t_in = z_t_raw.detach() if detach_encoder_to_rings else z_t_raw
            if erasure_mask is not None:
                z_t_ring = torch.where(erasure_mask[:, t].unsqueeze(-1), torch.zeros_like(z_t_in), z_t_in)
            else:
                z_t_ring = z_t_in

            pa = pa0 if t == 0 else act_seq[:, t - 1]
            if prev_z is None or prev_m is None:
                delta_jepa = torch.zeros_like(z_t_ring)
            else:
                z_hat_prev = self.predict_next(prev_z, prev_m, pa, h_dyn=None, dynamics_slot=dynamics_slot)
                z_hat_list.append(z_hat_prev)
                delta_jepa = z_t_ring - z_hat_prev.detach()
                if self._surprise_active():
                    h_dyn, _ = self.surprise_ring.step(h_dyn, delta_jepa, pa)
                else:
                    h_dyn = torch.zeros_like(h_dyn)

            next_rings = []
            mask_eff = self._ring_active_mask if active_ring_mask is None else list(active_ring_mask)
            g_step_terms: List[torch.Tensor] = []
            u_step_terms: List[torch.Tensor] = []
            if self.cfg.use_ring:
                # Audit intervention before consuming the first control observation.
                # Preserve all observations, executed actions and other recurrent states.
                if reset_ring_at is not None:
                    h_rings[ring_id] = torch.where((resets == t)[:, None], initial, h_rings[ring_id])
                for i, ring in enumerate(self.rings):
                    h_i_next, d_i = ring.step(h_rings[i], z_t_ring, delta_jepa, prev_action=pa)
                    next_rings.append(h_i_next)
                    h_rings_hist[i].append(h_i_next)
                    g_wr_hist[i].append(d_i["g_wr_vec"])
                    g_rot_hist[i].append(d_i["g_rot_vec"])
                    keep_hist[i].append(d_i["keep_vec"])
                    if i < len(mask_eff) and mask_eff[i]:
                        g_step_terms.append(d_i["g_mean"])
                        u_step_terms.append(d_i["u_mean"])
            else:
                for i in range(len(self.rings)):
                    h_z = torch.zeros_like(h_rings[i])
                    next_rings.append(h_z)
                    h_rings_hist[i].append(h_z)
                    g_wr_hist[i].append(h_z)
                    g_rot_hist[i].append(h_z)
                    keep_hist[i].append(torch.ones_like(h_z))
            if not g_step_terms:
                g_step_terms.append(torch.zeros(bsz, 1, device=dev, dtype=dt))
                u_step_terms.append(torch.zeros(bsz, 1, device=dev, dtype=dt))
            g_mean_list.append(torch.stack(g_step_terms, dim=0).mean(dim=0))
            u_mean_list.append(torch.stack(u_step_terms, dim=0).mean(dim=0))
            h_rings = next_rings

            m_t, alpha_t, ro_list = self.aggregate_memory(
                h_rings, z_t_ring, delta_jepa, active_ring_mask=active_ring_mask
            )
            for i, ro_i in enumerate(ro_list):
                ro_rings_hist[i].append(ro_i)

            m_list.append(m_t)
            alpha_list.append(alpha_t)
            h_dyn_list.append(h_dyn)
            prev_z = z_t_in
            prev_m = m_t

        return {
            "h_enc_seq": h_enc_all,                                           # [B, T, enc_dim]
            "z_seq": z_all,                                                   # [B, T, latent_dim]
            "m_seq": torch.stack(m_list, dim=1),                              # [B, T, mem_dim]
            "alpha_seq": torch.stack(alpha_list, dim=1),                      # [B, T, N]
            "h_rings_seq": [torch.stack(hs, dim=1) for hs in h_rings_hist],   # List[[B, T, d_i]]
            "ring_readouts_seq": [torch.stack(rs, dim=1) for rs in ro_rings_hist],
            "g_wr_rings_seq": [torch.stack(gs, dim=1) for gs in g_wr_hist],
            "g_rot_rings_seq": [torch.stack(gs, dim=1) for gs in g_rot_hist],
            "keep_rings_seq": [torch.stack(ks, dim=1) for ks in keep_hist],
            "h_dyn_seq": torch.stack(h_dyn_list, dim=1),                      # [B, T, dyn_dim]
            "z_hat_seq": torch.stack(z_hat_list, dim=1) if z_hat_list else z_all[:, :0],
            "g_mean_seq": torch.stack(g_mean_list, dim=1),                    # [B, T, 1]
            "u_mean_seq": torch.stack(u_mean_list, dim=1),                    # [B, T, 1]
        }

    def compute_online_window_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        goal_obs: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
        goal_proprio: Optional[torch.Tensor] = None,
        target_act_seq: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        control_mask: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
        readout_idx: int = 0,
        dynamics_slot: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
        w_pred: Optional[float] = None,
        w_sadl: float = 1.0,
        w_beh: Optional[float] = None,
        w_local_act: Optional[float] = None,
        w_gate_reg: Optional[float] = None,
        action_weights: Optional[torch.Tensor] = None,
        step_weights: Optional[torch.Tensor] = None,
        detach_encoder_to_rings: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Differentiable multi-term JEPA + SADL + behavior window loss for offline & protected OGD online updates.

        Returns ``(total_loss, scalar_metrics)``.
        """
        c = self.cfg
        bsz = int(obs_seq.shape[0])
        t_len = int(obs_seq.shape[1])
        t_act = max(0, t_len - 1)
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype

        act_pad = act_seq
        if act_pad.shape[1] == t_act:
            act_pad = torch.cat([act_pad, torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt)], dim=1)
        pa_seq = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt), act_pad[:, :-1]], dim=1)

        roll = self.forward_sequence(
            obs_seq,
            act_pad,
            proprio_seq=proprio_seq,
            erasure_mask=erasure_mask,
            active_ring_mask=active_ring_mask,
            dynamics_slot=dynamics_slot,
            detach_encoder_to_rings=detach_encoder_to_rings,
        )
        h_enc_seq = roll["h_enc_seq"]
        z_seq = roll["z_seq"]
        m_seq = roll["m_seq"]
        h_dyn_seq = roll["h_dyn_seq"]
        ro_seqs = roll["ring_readouts_seq"]

        h_goal, z_goal = self.encode(goal_obs, goal_proprio, update_bn=False)
        vm = (
            valid_mask.to(device=dev, dtype=dt)
            if valid_mask is not None
            else torch.ones(bsz, t_act, device=dev, dtype=dt)
        )
        cm = control_mask.to(device=dev, dtype=dt) * vm if control_mask is not None else vm
        balance = (control_feature_balance(h_enc_seq[:, :-1], z_seq[:, :-1], cm)
                   if c.w_feature_balance > 0 else z_seq.new_zeros(()))
        actor_prev, cm = actor_training_inputs(pa_seq[:, :-1], cm, c, self.training)

        # 1) JEPA Forward Prediction Loss L_pred (targets ALWAYS clean even when erasure_mask is set!)
        if t_act > 0 and vm.sum() > 0:
            z_pred = self.predict_next(
                z_seq[:, :-1].reshape(bsz * t_act, -1),
                m_seq[:, :-1].reshape(bsz * t_act, -1),
                act_pad[:, :-1].reshape(bsz * t_act, -1),
                h_dyn=h_dyn_seq[:, :-1].reshape(bsz * t_act, -1),
                dynamics_slot=dynamics_slot,
            ).view(bsz, t_act, -1)
            pred_err = (z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
            loss_pred = (pred_err * vm).sum() / vm.sum().clamp_min(1.0)
        else:
            loss_pred = z_seq.new_zeros(())

        # 2) SADL Anti-Collapse Regularizer on pooled (H, Z) (3D [B, T+1, D] for official SIGReg B-scaling!)
        if c.use_sadl and w_sadl > 0.0:
            if isinstance(self.sadl, OfficialSADLLoss) and bsz >= 2:
                h_3d = torch.cat([h_enc_seq, h_goal.unsqueeze(1)], dim=1)
                z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
                loss_sadl, sadl_info = self.sadl(h_3d, z_3d)
            else:
                h_pool = torch.cat([h_enc_seq.reshape(-1, c.enc_dim), h_goal.reshape(-1, c.enc_dim)], dim=0)
                z_pool = torch.cat([z_seq.reshape(-1, c.latent_dim), z_goal.reshape(-1, c.latent_dim)], dim=0)
                loss_sadl, sadl_info = self.sadl(h_pool, z_pool)
        else:
            loss_sadl = z_seq.new_zeros(())
            sadl_info = {"eff_rank_h": effective_rank(h_enc_seq.reshape(-1, c.enc_dim).detach()),
                         "eff_rank_z": effective_rank(z_seq.reshape(-1, c.latent_dim).detach())}

        # 3) Behavioral Goal & Local-Intent Action Losses (+ optional anti-shortcut m_t-only bottleneck!)
        tgt_act = target_act_seq if target_act_seq is not None else act_pad[:, :-1]
        loss_mem_bot = z_seq.new_zeros(())
        if t_act > 0 and cm.sum() > 0:
            z_cur = z_seq[:, :-1].reshape(bsz * t_act, -1)
            z_nxt = z_seq[:, 1:].reshape(bsz * t_act, -1)
            m_cur = m_seq[:, :-1].reshape(bsz * t_act, -1)
            hd_cur = h_dyn_seq[:, :-1].reshape(bsz * t_act, -1)
            pa_cur = actor_prev.reshape(bsz * t_act, -1)
            zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            ro_cur = [rs[:, :-1].reshape(bsz * t_act, -1) for rs in ro_seqs]

            a_goal = self.act_direct(
                z_cur, m_cur, hd_cur, zg_rep, pa_cur,
                ring_readouts=ro_cur, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
            ).view(bsz, t_act, -1)
            a_local = self._apply_action_head(
                z_cur, m_cur, hd_cur, z_nxt - z_cur, pa_cur,
                ring_readouts=ro_cur, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
            ).view(bsz, t_act, -1)

            aw = action_weights.to(device=dev, dtype=dt).view(1, 1, -1) if action_weights is not None else None
            cm_w = cm * step_weights.to(device=dev, dtype=dt) if step_weights is not None else cm
            denom_cm = cm_w.sum().clamp_min(1.0)
            err_g = (a_goal - tgt_act).pow(2)
            err_l = (a_local - tgt_act).pow(2)
            if aw is not None:
                err_g = err_g * aw
                err_l = err_l * aw
            loss_beh = (err_g.mean(dim=-1) * cm_w).sum() / denom_cm
            loss_loc = (err_l.mean(dim=-1) * cm_w).sum() / denom_cm

            if c.use_mem_bottleneck and c.use_ring and c.w_mem_bot > 0.0:
                zeros_z = torch.zeros_like(z_cur)
                zeros_hd = torch.zeros_like(hd_cur)
                zeros_pa = torch.zeros_like(pa_cur)
                a_bot = self.act_direct(
                    zeros_z, m_cur, zeros_hd, zeros_z, zeros_pa,
                    ring_readouts=ro_cur, readout_idx=readout_idx, dynamics_slot=dynamics_slot,
                ).view(bsz, t_act, -1)
                err_b = (a_bot - tgt_act).pow(2)
                if aw is not None:
                    err_b = err_b * aw
                loss_mem_bot = (err_b.mean(dim=-1) * cm_w).sum() / denom_cm
        else:
            loss_beh = z_seq.new_zeros(())
            loss_loc = z_seq.new_zeros(())

        # 4) Ring gate sparsity regularization (exact 0.0 when rings disabled!)
        loss_gate = roll["g_mean_seq"].mean() if c.use_ring else z_seq.new_zeros(())

        wp = float(c.w_pred if w_pred is None else w_pred)
        wb = float(c.w_goal_act if w_beh is None else w_beh)
        wl = float(c.w_local_act if w_local_act is None else w_local_act)
        wg = float(c.w_gate_reg if w_gate_reg is None else w_gate_reg)

        total = (
            wp * loss_pred
            + float(w_sadl) * loss_sadl
            + wb * loss_beh
            + wl * loss_loc
            + float(c.w_mem_bot) * loss_mem_bot
            + wg * loss_gate
            + c.w_feature_balance * balance
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_sadl": float(loss_sadl.detach().item()),
            "loss_beh": float(loss_beh.detach().item()),
            "loss_loc": float(loss_loc.detach().item()),
            "loss_mem_bot": float(loss_mem_bot.detach().item()),
            "loss_feature_balance": float(balance.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "eff_rank_h": float(sadl_info.get("eff_rank_h", 0.0)),
            "eff_rank_z": float(sadl_info.get("eff_rank_z", 0.0)),
        }
        return total, metrics

    # ------------------------------------------------------------------
    # Orthogonality & Full Representation Health Diagnostics (Exp 1 & Theory!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def orthogonality_error(self) -> Dict[str, Any]:
        """Exact ``float64`` orthogonality audit across ALL rings + ``surprise_ring``."""
        per_ring = [float(r.orthogonality_error()) for r in self.rings]  # type: ignore[attr-defined]
        dyn_err = float(self.surprise_ring.orthogonality_error())
        return {
            "per_ring_ortho_err": per_ring,
            "mem_ortho_err": max(per_ring) if per_ring else 0.0,
            "dyn_ortho_err": dyn_err,
            "max_ortho_err": max(per_ring + [dyn_err]),
        }

    @torch.no_grad()
    def measure_full_representation_health(
        self,
        obs_seq: torch.Tensor | np.ndarray,
        act_seq: torch.Tensor | np.ndarray,
        *,
        proprio_seq: Optional[torch.Tensor | np.ndarray] = None,
        history_targets: Optional[torch.Tensor | np.ndarray] = None,
        n_shuffles: int = 64,
        seed: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Dict[str, Any]:
        """Measure full encoder, projector, per-ring, shared-memory, gate-retention, & linear-probe health.

        Directly supplies every metric required by Experiment 1 (`eff_rank(H, Z)`, `eff_rank(h_ring_i)`,
        `eff_rank(m_t)`, `transmission`, cross-ring orthogonality, linear history decodability) and
        `@theory-bounds` (empirical gate retention envelopes).
        """
        was_training = self.training
        self.eval()
        dev = self.rings[0].h0.device
        dt = self.rings[0].h0.dtype

        obs_t = torch.as_tensor(obs_seq, device=dev, dtype=dt) if self.cfg.obs_mode == "state" else obs_seq
        act_t = torch.as_tensor(act_seq, device=dev, dtype=dt)
        t_obs = int(obs_t.shape[1]) if hasattr(obs_t, "shape") else len(obs_t[0])
        bsz = int(act_t.shape[0])
        if act_t.shape[1] == t_obs - 1:
            act_t = torch.cat([act_t, torch.zeros(bsz, 1, self.cfg.action_dim, device=dev, dtype=dt)], dim=1)

        roll = self.forward_sequence(obs_t, act_t, proprio_seq=proprio_seq, active_ring_mask=active_ring_mask)
        h_flat = roll["h_enc_seq"].reshape(-1, self.cfg.enc_dim).detach().cpu()
        z_flat = roll["z_seq"].reshape(-1, self.cfg.latent_dim).detach().cpu()
        m_flat = roll["m_seq"].reshape(-1, self.cfg.mem_dim).detach().cpu()
        hd_flat = roll["h_dyn_seq"].reshape(-1, self.cfg.dyn_dim).detach().cpu()

        # 1) Encoder/Projector SADL & shuffled-null transmission
        null_stats = shuffled_transmission_null(
            h_flat, z_flat, n_shuffles=int(n_shuffles), seed=int(seed),
            gamma=self.cfg.sadl_gamma, rho=self.cfg.sadl_rho,
        )

        # 2) Per-ring & shared-memory effective ranks
        eff_rank_rings: List[float] = []
        ring_flats: List[torch.Tensor] = []
        proj_flats: List[torch.Tensor] = []
        gate_stats: List[Dict[str, float]] = []
        for i, h_r_seq in enumerate(roll["h_rings_seq"]):
            hf = h_r_seq.reshape(-1, h_r_seq.shape[-1]).detach().cpu()
            ring_flats.append(hf)
            eff_rank_rings.append(float(effective_rank(hf)))

            ro_f = roll["ring_readouts_seq"][i].reshape(-1, h_r_seq.shape[-1])
            pf = self.ring_projections[i](ro_f).detach().cpu()
            proj_flats.append(pf)

            g_wr = roll["g_wr_rings_seq"][i].detach().cpu()
            g_rot = roll["g_rot_rings_seq"][i].detach().cpu()
            keep = roll["keep_rings_seq"][i].detach().cpu()
            # Retention product prod_{t=1..T-1} (1 - lam * g_t)
            ret_prod = keep[:, 1:].clamp_min(1e-12).log().sum(dim=1).exp().mean().item() if keep.shape[1] > 1 else 1.0
            gate_stats.append(
                {
                    "ring_idx": float(i),
                    "g_write_mean": float(g_wr.mean().item()),
                    "g_write_zero_frac": float((g_wr <= 1e-7).float().mean().item()),
                    "g_rot_mean": float(g_rot.mean().item()),
                    "g_rot_zero_frac": float((g_rot <= 1e-7).float().mean().item()),
                    "retention_prod_mean": float(ret_prod),
                }
            )

        rings_concat_flat = torch.cat(ring_flats, dim=-1)
        eff_rank_rings_concat = float(effective_rank(rings_concat_flat))

        # 3) Cross-ring orthogonality (pairwise principal cosine similarity of projected ring contributions)
        cross_cos_vals: List[float] = []
        if len(proj_flats) > 1:
            for i in range(len(proj_flats)):
                pi = proj_flats[i].double()
                pi = pi - pi.mean(dim=0, keepdim=True)
                ni = pi.norm()
                for j in range(i + 1, len(proj_flats)):
                    pj = proj_flats[j].double()
                    pj = pj - pj.mean(dim=0, keepdim=True)
                    nj = pj.norm()
                    if float(ni) > 1e-10 and float(nj) > 1e-10:
                        # Subspace cosine similarity via normalized Frobenius overlap
                        qi, _ = torch.linalg.qr(pi)
                        qj, _ = torch.linalg.qr(pj)
                        sv = torch.linalg.svdvals(qi.T @ qj)
                        cross_cos_vals.append(float(sv.mean().item()))
                    else:
                        cross_cos_vals.append(0.0)

        # 4) Cross-validated Ridge Linear History Decodability (optional when history_targets provided)
        probe_res: Optional[Dict[str, float]] = None
        if history_targets is not None:
            y_raw = torch.as_tensor(history_targets, dtype=torch.float64)
            # Match episode-final state [B, D] or per-step state [B*T, D]
            if y_raw.ndim == 1 and y_raw.shape[0] == bsz:
                feat_m = roll["m_seq"][:, -1].detach().cpu().double()
                feat_all = torch.cat([hs[:, -1].detach().cpu().double() for hs in roll["h_rings_seq"]], dim=-1)
                y_mat = y_raw.unsqueeze(-1)
            elif y_raw.ndim == 2 and y_raw.shape[0] == bsz:
                feat_m = roll["m_seq"][:, -1].detach().cpu().double()
                feat_all = torch.cat([hs[:, -1].detach().cpu().double() for hs in roll["h_rings_seq"]], dim=-1)
                y_mat = y_raw
            else:
                feat_m = m_flat.double()
                feat_all = rings_concat_flat.double()
                y_mat = y_raw.reshape(feat_m.shape[0], -1)
            probe_res = {
                "m_t_score": _ridge_cv_decodability(feat_m, y_mat, seed=seed),
                "rings_concat_score": _ridge_cv_decodability(feat_all, y_mat, seed=seed),
            }

        ortho = self.orthogonality_error()
        if was_training:
            self.train()

        cap = self.capacity_summary()
        return {
            "eff_rank_H": float(null_stats["eff_rank_h"]),
            "eff_rank_Z": float(null_stats["eff_rank_z"]),
            "exc_H": float(null_stats["exc_h"]),
            "exc_Z": float(null_stats["exc_z"]),
            "transmission_HZ": float(null_stats["tr"]),
            "tr_shuffled_mean": float(null_stats["shuffled_mean"]),
            "tr_excess": float(null_stats["tr_excess"]),
            "tr_p_value": float(null_stats["p_value"]),
            "saturated_null": bool(null_stats["saturated_null"]),
            "eff_rank_m": float(effective_rank(m_flat)),
            "eff_rank_h_dyn": float(effective_rank(hd_flat)),
            "eff_rank_rings": eff_rank_rings,
            "eff_rank_ring_mean": float(np.mean(eff_rank_rings)) if eff_rank_rings else 0.0,
            "eff_rank_rings_concat": eff_rank_rings_concat,
            "cross_ring_mean_cos": float(np.mean(cross_cos_vals)) if cross_cos_vals else 0.0,
            "cross_ring_max_cos": float(np.max(cross_cos_vals)) if cross_cos_vals else 0.0,
            "ring_ortho_errors": ortho["per_ring_ortho_err"],
            "dyn_ortho_err": float(ortho["dyn_ortho_err"]),
            "max_ortho_err": float(ortho["max_ortho_err"]),
            "gate_stats": gate_stats,
            "linear_history_decodability": probe_res,
            "n_active_rings": cap["n_active_rings"],
            "n_total_rings": cap["n_rings"],
            "n_readout_slots": cap["n_readout_slots"],
            "n_dynamics_slots": cap["n_dynamics_slots"],
            "total_params": cap["total_params"],
            "total_runtime_bytes": cap["total_runtime_bytes"],
        }


def _ridge_cv_decodability(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    ridge: float = 1e-3,
    seed: int = 0,
) -> float:
    """Deterministic 50/50 split closed-form ridge linear probe (accuracy for binary/discrete, R^2 for continuous)."""
    n = int(x.shape[0])
    if n < 4:
        return 0.0
    rng = np.random.default_rng(int(seed) + 41)
    perm = torch.from_numpy(rng.permutation(n))
    n_tr = max(2, n // 2)
    idx_tr, idx_ev = perm[:n_tr], perm[n_tr:]

    ones_tr = torch.ones(n_tr, 1, dtype=torch.float64)
    ones_ev = torch.ones(int(idx_ev.numel()), 1, dtype=torch.float64)
    x_tr = torch.cat([x[idx_tr], ones_tr], dim=-1)
    x_ev = torch.cat([x[idx_ev], ones_ev], dim=-1)
    y_tr = y[idx_tr]
    y_ev = y[idx_ev]

    d = x_tr.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    eye[-1, -1] = 0.0
    gram = x_tr.T @ x_tr + float(ridge) * eye
    w = torch.linalg.solve(gram, x_tr.T @ y_tr)
    pred = x_ev @ w

    # Detect binary/discrete integer classes in y_tr -> return classification accuracy; else R^2
    uniq = torch.unique(y)
    if y.shape[1] == 1 and uniq.numel() <= 8 and torch.allclose(uniq, uniq.round()):
        if uniq.numel() == 2:
            mid = 0.5 * (float(uniq[0]) + float(uniq[1]))
            acc = ((pred >= mid) == (y_ev >= mid)).double().mean().item()
            return float(acc)
        # Nearest class label
        dists = (pred - uniq.view(1, -1)).abs()
        pred_cls = uniq[dists.argmin(dim=-1, keepdim=True)]
        return float((pred_cls == y_ev).double().mean().item())

    ss_res = (y_ev - pred).pow(2).sum().item()
    ss_tot = (y_ev - y_ev.mean(dim=0, keepdim=True)).pow(2).sum().item()
    if ss_tot <= 1e-12:
        return 0.0
    return float(max(-1.0, 1.0 - ss_res / ss_tot))


# ---------------------------------------------------------------------------
# Clean Reproducible Base Trainer (State & Visual)
# ---------------------------------------------------------------------------


def train_grow_world_model(
    train_episodes: Sequence[Any],
    cfg: MQRJEPAGrowConfig,
    *,
    seed: int = 0,
    steps: int = 240,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    encoder: Optional[nn.Module] = None,
    projector: Optional[nn.Module] = None,
    allow_ring_on_markov: bool = False,
    action_weights: Optional[Sequence[float]] = None,
    gripper_transition_boost: float = 0.0,
    device: torch.device | str = "cpu",
) -> MQRJEPAGrowWorldModel:
    """Deterministically train a base ``MQRJEPAGrowWorldModel`` on state OR visual episodes (CPU/CUDA safe)."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    is_visual = cfg.obs_mode == "visual"

    model = MQRJEPAGrowWorldModel(cfg, encoder=encoder, projector=projector).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    n_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(lr) * 0.05)

    if is_visual:
        # Keep full uint8 RGB dataset on CPU RAM and stream only minibatches to dev (protects VRAM < 500 MB!)
        data = collate_visual_trajectories(
            train_episodes, action_dim=cfg.action_dim, proprio_dim=cfg.proprio_dim
        )
        obs_all = data["rgb_seq"]            # [N, T+1, H, W, C] uint8 on CPU
        prop_all: Optional[torch.Tensor] = data["proprio_seq"]
        act_all = data["act_seq"]            # [N, T, A] float32 on CPU
        goal_all = data["goal_rgb"]          # [N, H, W, C] uint8 on CPU
        goal_prop_all: Optional[torch.Tensor] = data["goal_proprio"]
        vm_all = data["valid_mask"]
        cm_all = data["control_mask"]
        cs_all = data["ctrl_starts"]
    else:
        data = collate_full_trajectories(train_episodes, action_dim=cfg.action_dim, device=dev)
        obs_all = data["obs_seq"]
        prop_all = None
        act_all = data["act_seq"]
        goal_all = data["goal_obs"]
        goal_prop_all = None
        vm_all = data["valid_mask"]
        cm_all = data["control_mask"]
        cs_all = data["ctrl_starts"]

    aw_t = torch.tensor(list(action_weights), dtype=torch.float32, device=dev) if action_weights is not None else None
    sw_all: Optional[torch.Tensor] = None
    if float(gripper_transition_boost) > 0.0 and cfg.action_dim >= 5 and act_all.shape[1] >= 2:
        # Upweight rare gripper clamp/release transitions without starving binary a_grip!
        g_col = act_all[:, :, -1]
        g_diff = torch.zeros_like(g_col)
        g_diff[:, 1:] = (g_col[:, 1:] - g_col[:, :-1]).abs()
        is_trans = (g_diff > 0.4).float()
        if is_trans.shape[1] > 1:
            is_trans[:, :-1] = torch.maximum(is_trans[:, :-1], (g_diff[:, 1:] > 0.4).float())
        sw_all = 1.0 + float(gripper_transition_boost) * is_trans

    n_eps = int(obs_all.shape[0])
    has_hist = bool((cs_all > 0).any().item())
    detach_rings = (not has_hist) and (not bool(allow_ring_on_markov))
    mb = min(max(1, int(batch_size)), n_eps)
    idx_dev = torch.device("cpu") if is_visual else dev
    rng = torch.Generator(device=idx_dev).manual_seed(int(seed) + 137)

    model.train()
    for _ in range(n_steps):
        opt.zero_grad()
        idx = (
            torch.randint(0, n_eps, (mb,), generator=rng, device=idx_dev)
            if mb < n_eps
            else torch.arange(n_eps, device=idx_dev)
        )
        if is_visual:
            nb = dev.type == "cuda"
            obs_b = obs_all[idx].to(device=dev, non_blocking=nb)
            prop_b = prop_all[idx].to(device=dev, non_blocking=nb) if prop_all is not None else None
            act_b = act_all[idx].to(device=dev, non_blocking=nb)
            goal_b = goal_all[idx].to(device=dev, non_blocking=nb)
            goal_prop_b = goal_prop_all[idx].to(device=dev, non_blocking=nb) if goal_prop_all is not None else None
            vm_b = vm_all[idx].to(device=dev, non_blocking=nb)
            cm_b = cm_all[idx].to(device=dev, non_blocking=nb)
            sw_b = sw_all[idx].to(device=dev, non_blocking=nb) if sw_all is not None else None
        else:
            obs_b = obs_all[idx]
            prop_b = None
            act_b = act_all[idx]
            goal_b = goal_all[idx]
            goal_prop_b = None
            vm_b = vm_all[idx]
            cm_b = cm_all[idx]
            sw_b = sw_all[idx] if sw_all is not None else None

        loss, _ = model.compute_online_window_loss(
            obs_b,
            act_b,
            goal_b,
            proprio_seq=prop_b,
            goal_proprio=goal_prop_b,
            valid_mask=vm_b,
            control_mask=cm_b,
            action_weights=aw_t,
            step_weights=sw_b,
            detach_encoder_to_rings=detach_rings,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_grow_world_model(
    model: MQRJEPAGrowWorldModel,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: str = "direct",
    readout_idx: int = 0,
    dynamics_slot: int = 0,
    active_ring_mask: Optional[Sequence[bool]] = None,
    adapter: Optional[Any] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate ``MQRJEPAGrowWorldModel`` via live closed-loop MuJoCo rollouts (State or Visual)."""
    import time as _time
    from .zero_fusion import _ep_field

    model_eval = model.eval()
    successes, raw_reached, collisions, lifted_l, grasped_l, final_dists, step_lat_ms = [], [], [], [], [], [], []
    is_visual = model_eval.cfg.obs_mode == "visual"

    for i, ep in enumerate(eval_episodes):
        if is_visual:
            goal_obs = _ep_field(ep, "goal_rgb", "goal_obs", default=None)
            goal_prop = _ep_field(ep, "goal_proprio", default=None)
            raw_pre = _ep_field(ep, "hist_rgb", "rgb_seq", default=None)
            pre_obs = raw_pre if (raw_pre is not None and len(raw_pre) > 1) else None
            pre_prop = _ep_field(ep, "hist_proprio", "proprio_seq", default=None) if pre_obs is not None else None
            pre_act = _ep_field(ep, "hist_actions", default=None) if pre_obs is not None else None
        else:
            goal_obs = _ep_field(ep, "goal_obs", default=None)
            goal_prop = None
            raw_pre = _ep_field(ep, "hist_obs", "obs_seq", default=None)
            pre_obs = raw_pre if (raw_pre is not None and len(raw_pre) > 1) else None
            pre_prop = None
            pre_act = _ep_field(ep, "hist_actions", default=None) if pre_obs is not None else None

        policy = model_eval.make_live_closed_loop_policy(
            goal_obs,
            goal_proprio=goal_prop,
            mode=mode,
            readout_idx=readout_idx,
            dynamics_slot=dynamics_slot,
            active_ring_mask=active_ring_mask,
            adapter=adapter,
            seed=int(seed) + i * 31,
            pre_obs_seq=pre_obs,
            pre_proprio_seq=pre_prop,
            pre_act_seq=pre_act,
        )

        # Wrap policy to measure step latency cleanly
        def _timed_policy(*args: Any, _p: Callable[..., np.ndarray] = policy) -> np.ndarray:
            t0 = _time.perf_counter()
            out = _p(*args)
            step_lat_ms.append((_time.perf_counter() - t0) * 1000.0)
            return out

        if hasattr(env, "rollout_policy"):
            roll = env.rollout_policy(ep, _timed_policy)
        elif hasattr(env, "rollout_episode"):
            roll = env.rollout_episode(ep, _timed_policy)
        elif hasattr(env, "rollout_from_episode"):
            roll = env.rollout_from_episode(ep, _timed_policy)
        else:
            from .mujoco_robotics import rollout_robotics_episode
            roll = rollout_robotics_episode(env, ep, _timed_policy)

        succ = float(bool(roll.get("success", False)))
        coll = float(bool(roll.get("collision", False)))
        successes.append(succ)
        raw_reached.append(float(bool(roll.get("raw_reached", roll.get("reached", succ > 0.5)))))
        collisions.append(coll)
        lifted_l.append(float(bool(roll.get("lifted", False))))
        grasped_l.append(float(bool(roll.get("grasped", False))))
        final_dists.append(float(roll.get("final_dist", 0.0)))

    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached_rate": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "lifted_rate": float(np.mean(lifted_l)) if lifted_l else 0.0,
        "grasped_rate": float(np.mean(grasped_l)) if grasped_l else 0.0,
        "mean_final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "step_lat_ms": float(np.mean(step_lat_ms)) if step_lat_ms else 0.0,
        "n_episodes": float(len(eval_episodes)),
    }

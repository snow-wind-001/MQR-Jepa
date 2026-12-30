"""Faithful Official-Aligned JEPA Reference Implementations & Audit Baselines (Phase 4).

Directly aligned with the official repositories and papers under ``Usedcode/JEPA/`` while
enforcing strict shared-backbone, recipe, and parameter-budget parity for Phase 4 causal
ablations (Experiments 1-4 and Official Showdown):

1. **Official Representation Regularizers & Projectors**
   - ``OfficialSIGReg`` (`Usedcode/JEPA/le-wm/module.py`, `INTACT-JEPA/module.py`)
   - ``OfficialGaussianQQRegularizer``, ``OfficialVISRegularizer`` (`Usedcode/JEPA/SADL/`)
   - ``OfficialSADL`` (`Usedcode/JEPA/SADL/src/model/collapse_study/regularizers.py`):
     detached ``Z`` in transmission, ``D(0)``-calibrated demand ``q``, ``eps=1e-6``,
     default ``SIGReg`` endpoint, ``lambda_d=0.015, lambda_s=0.01``.
   - ``build_official_projector`` with hidden-layer ``BatchNorm1d`` (NO output norm on ``Z``)
     as well as strict-parity LayerNorm/BatchNorm/None options.

2. **Official Planning Solvers**
   - ``official_guarded_cem_solve`` (`Usedcode/JEPA/INTACT-JEPA/abcd_solvers.py` Guarded A):
     forces ``cand[:, 0] = reference`` and ``cand[:, 1] = global_best`` every round +
     final-mean rescore (guaranteed ``best_cost <= ref_cost``).
   - ``official_pure_cem_solve`` (`Usedcode/JEPA/le-wm/jepa.py`, `INTACT-JEPA/cem_solvers.py`):
     zero-mean cold-start CEM with terminal-only L2 cost.
   - ``official_vjepa2_ac_cem_solve`` (`Usedcode/JEPA/vjepa2/notebooks/utils/mpc_utils.py`):
     terminal-only L1 cost, EMA ``(mean, std)`` momentum, returns elite ``mean``.

3. **Official World Models**
   - ``OfficialINTACTModel`` (`Usedcode/JEPA/INTACT-JEPA/` + `Usedcode/JEPA/SADL/`):
     4-slot actor grammar ``[z, m, z*m, A(a_{t-1})]`` + LayerNorm MLP -> diagonal Gaussian
     ``(mean, log_std in [-5, 2])`` + proper NLL (``w_local=0.10, w_goal=0.05``),
     ``prev_action_dropout=0.0``, causal AdaLN-Zero ``ARPredictor`` (``HS=3``),
     Direct / Guarded-A / Actor-CEM / Pure-CEM solvers.
   - ``OfficialLeWMModel`` (`Usedcode/JEPA/le-wm/`):
     ``MSE(pred, tgt_no_detach) + 0.09 * SIGReg`` (NO SADL, NO actor, NO aux state head),
     causal ``ARPredictor`` + terminal-only L2 Pure-CEM with matched ``frameskip`` chunks.
   - ``OfficialVJEPA2ACModel`` (`Usedcode/JEPA/vjepa2/`):
     frozen/EMA encoder + ``F.layer_norm`` + block-causal action/state-interleaved
     ``ACPredictor`` + L1 ``jloss (TF) + sloss (auto_steps=2 AR)`` + terminal-L1 CEM.
   - ``OfficialMemJEPARSSMModel`` (`Usedcode/JEPA/papers/MemJEPA.pdf`):
     latent-space PlaNet/Dreamer RSSM + DreamerV2/V3 balanced KL (``alpha=0.8``, free bits
     ``1.0 nat``) + contiguous suffix erasure (``k_vis=2, p_full=0.5``, clean targets) +
     AR(1)/donor counterfactual branch generator + prior-mean imagined CEM planner.

4. **Official Test-Time Adaptation & Dynamics Calibration**
   - ``OfficialPersistentReplayPredictorTTT`` (`JEPA-TTT.pdf` §§3.2-3.4 & `third_party/jepa-ttt-reproduction/`):
     frozen encoder/projector/actor; updates ONLY predictor modules kept strictly in ``eval()``
     mode via persistent dense sliding-window replay ``Q`` + persistent ``AdamW(lr=5e-5, wd=1e-3)``
     + teacher-forced causal MSE + Guarded/CEM planning.
   - ``JEPATTTSec14ActionCorrectionMLP`` (`JEPA-TTT.pdf` §14.1 / App. A8.1 & `experiments/v2/adapt.py`):
     ENTIRE world model frozen in ``eval()``; ONLY zero-init 2-hidden-layer 128-wide SiLU
     ``Correction`` MLP on ``[z_t, causal C-step standardized action history]`` trained through
     the frozen predictor (``a_corr -> P_phi`` during training & planning; raw ``a`` executed).
   - ``PlainOLSSystemIDBaseline``:
     closed-form ridge OLS system identification (latent-action Gauss-Newton OLS gauge +
     damped inverse control AND direct linear latent dynamics OLS ``dz = A z + B a + c``).

5. **Simple Non-Neural & Matched-Parameter Recurrent / Ring-Capacity Controls**
   - ``FirstEventLatchBaseline`` & ``PixelTop2NoveltyBaseline`` (anti-shortcut gates)
   - ``FixedCapacityEventBufferBaseline`` & ``FixedCapacityEventBufferMemory``
   - ``PlainEMABaseline`` & ``PlainEMAMemory``
   - ``MatchedGRUMemory``, ``MatchedLSTMMemory``
   - ``NonOrthogonalRecurrentMemory`` (exact structural mirror of MQR ``EventClockedOrthogonalRing``
     WITHOUT the ``SO(d)`` orthogonality constraint — directly isolating orthogonality!)
   - ``Fixed1RingMemory``, ``FixedFinalCapacityMultiRingMemory``, ``PreAllocatedRingPoolMemory``
   - ``OnlineLoRAAdapter`` (matched low-rank adapter for equal-budget multi-slot routing)

6. **Unified Strict-Parity World Model & Shared Training Loop**
   - ``SharedParityTrainConfig``, ``UnifiedParityWorldModel``, ``train_parity_world_model``,
     ``match_baseline_param_budget``, ``measure_representation_health``, ``linear_probe_accuracy``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import cayley_orthogonal
from .sadl import SupplyAndDemandLoss, effective_rank
from .sota_baselines_v2 import CausalTransformerMemory, count_parameters
from .visual_zero import (
    VisualSharedConfig,
    build_visual_encoder_projector,
    collate_visual_trajectories,
    normalize_rgb_tensor,
)
from .zero_fusion import (
    DynamicsSurpriseRing,
    EventClockedOrthogonalRing,
    _ep_field,
    apply_cyclic_givens,
    build_shared_encoder,
    build_shared_projector,
    collate_full_trajectories,
    cyclic_givens_matrix,
)


# ---------------------------------------------------------------------------
# 1. Official Representation Regularizers & Projectors (le-wm / SADL / INTACT)
# ---------------------------------------------------------------------------


class _SafeBatchNorm1d(nn.Module):
    """BatchNorm1d supporting arbitrary leading batch/time dims and ``N == 1`` safely."""

    def __init__(self, num_features: int, *, momentum: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(int(num_features), momentum=float(momentum), eps=float(eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        if flat.shape[0] <= 1 and self.bn.training:
            was_train = self.bn.training
            self.bn.eval()
            out = self.bn(flat)
            self.bn.train(was_train)
        else:
            out = self.bn(flat)
        return out.reshape(orig_shape)


def build_official_projector(
    enc_dim: int,
    hidden_dim: int,
    latent_dim: int,
    *,
    norm: str = "hidden_batch",
) -> nn.Sequential:
    """Build projector matching official INTACT/SADL/LeWM or strict-parity v2/v3 variants.

    Modes:
    - ``"hidden_batch"`` (official INTACT / SADL / LeWM):
      ``Linear(enc, hid) -> BatchNorm1d(hid) -> GELU -> Linear(hid, latent)`` (NO norm on Z!).
    - ``"hidden_layer"``:
      ``Linear(enc, hid) -> LayerNorm(hid) -> GELU -> Linear(hid, latent)``.
    - ``"layer"`` / ``"output_layer"`` (v2/v3 shared parity):
      ``Linear -> GELU -> Linear -> LayerNorm(latent)``.
    - ``"batch"`` / ``"output_batch"``:
      ``Linear -> GELU -> Linear -> SafeBatchNorm1d(latent)``.
    - ``"none"``: ``Linear -> GELU -> Linear``.
    """
    enc_d, hid_d, lat_d = int(enc_dim), int(hidden_dim), int(latent_dim)
    mode = str(norm).lower()
    if mode == "hidden_batch":
        return nn.Sequential(
            nn.Linear(enc_d, hid_d),
            _SafeBatchNorm1d(hid_d),
            nn.GELU(),
            nn.Linear(hid_d, lat_d),
        )
    if mode == "hidden_layer":
        return nn.Sequential(
            nn.Linear(enc_d, hid_d),
            nn.LayerNorm(hid_d),
            nn.GELU(),
            nn.Linear(hid_d, lat_d),
        )
    if mode in ("layer", "output_layer"):
        return nn.Sequential(
            nn.Linear(enc_d, hid_d),
            nn.GELU(),
            nn.Linear(hid_d, lat_d),
            nn.LayerNorm(lat_d),
        )
    if mode in ("batch", "output_batch"):
        return nn.Sequential(
            nn.Linear(enc_d, hid_d),
            nn.GELU(),
            nn.Linear(hid_d, lat_d),
            _SafeBatchNorm1d(lat_d),
        )
    if mode == "none":
        return nn.Sequential(
            nn.Linear(enc_d, hid_d),
            nn.GELU(),
            nn.Linear(hid_d, lat_d),
        )
    raise ValueError(f"Unknown projector norm mode: {norm!r}")


class OfficialSIGReg(nn.Module):
    """Official Sketch Isotropic Gaussian Regularizer (`le-wm/module.py` & `INTACT-JEPA/module.py`).

    Computes the Epps-Pulley characteristic-function test along ``num_proj`` random unit
    directions over uniform knots ``t in [0, 3]`` with Gaussian window ``exp(-t^2 / 2)``.
    Accepts ``[T, B, D]`` (official layout) or ``[N, D]`` (promoted to ``[1, N, D]``).
    Always computes in fp32 for numerical validity under mixed precision.
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        if knots < 2 or num_proj < 1:
            raise ValueError("knots >= 2 and num_proj >= 1 required")
        self.knots = int(knots)
        self.num_proj = int(num_proj)
        t = torch.linspace(0.0, 3.0, self.knots, dtype=torch.float32)
        dt = 3.0 / float(self.knots - 1)
        weights = torch.full((self.knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(
        self,
        proj: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        orig_dtype = proj.dtype
        if proj.ndim == 2:
            proj3 = proj.unsqueeze(0)
        elif proj.ndim == 3:
            proj3 = proj
        else:
            raise ValueError(f"OfficialSIGReg expects [T, B, D] or [N, D], got {tuple(proj.shape)}")

        proj32 = proj3.float()
        dim = proj32.size(-1)
        bsz = proj32.size(-2)
        if generator is not None:
            directions = torch.randn(dim, self.num_proj, generator=generator, device=proj.device, dtype=torch.float32)
        else:
            directions = torch.randn(dim, self.num_proj, device=proj.device, dtype=torch.float32)
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)

        x_t = (proj32 @ directions).unsqueeze(-1) * self.t  # [T, B, K, knots]
        err = (x_t.cos().mean(dim=-3) - self.phi).square() + x_t.sin().mean(dim=-3).square()
        statistic = (err @ self.weights) * float(bsz)
        return statistic.mean().to(dtype=orig_dtype)


class OfficialGaussianQQRegularizer(nn.Module):
    """Official Gaussian quantile-matching regularizer (`SADL/src/model/collapse_study/regularizers.py`)."""

    def __init__(self, num_proj: int = 1024) -> None:
        super().__init__()
        if num_proj < 1:
            raise ValueError("num_proj must be positive")
        self.num_proj = int(num_proj)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        orig_dtype = values.dtype
        vals = values.unsqueeze(0) if values.ndim == 2 else values
        if vals.ndim != 3:
            raise ValueError(f"Expected [T, B, D] or [N, D], got {tuple(values.shape)}")
        _, batch_size, dim = vals.shape
        if batch_size < 2:
            raise ValueError("OfficialGaussianQQRegularizer requires at least 2 samples")
        v32 = vals.float()
        directions = F.normalize(
            torch.randn(dim, self.num_proj, device=vals.device, dtype=torch.float32),
            dim=0,
            eps=1e-8,
        )
        ordered = (v32 @ directions).sort(dim=1).values
        probs = (torch.arange(batch_size, device=vals.device, dtype=torch.float32) + 0.5) / float(batch_size)
        gaussian = (torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)).view(1, batch_size, 1)
        return (ordered - gaussian).square().mean().to(dtype=orig_dtype)


class OfficialVISRegularizer(nn.Module):
    """Official VISReg variance/shape/center regularizer (`SADL/src/model/collapse_study/regularizers.py`)."""

    def __init__(
        self,
        num_proj: int = 1024,
        scale_weight: float = 1.0,
        shape_weight: float = 1.0,
        center_weight: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        self.scale_weight = float(scale_weight)
        self.shape_weight = float(shape_weight)
        self.center_weight = float(center_weight)
        self.eps = float(eps)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        orig_dtype = values.dtype
        vals = values.unsqueeze(0) if values.ndim == 2 else values
        if vals.ndim != 3:
            raise ValueError(f"Expected [T, B, D] or [N, D], got {tuple(values.shape)}")
        _, batch_size, dim = vals.shape
        if batch_size < 2:
            raise ValueError("OfficialVISRegularizer requires at least 2 samples")
        v32 = vals.float()
        mean = v32.mean(dim=1, keepdim=True)
        centered = v32 - mean
        std = centered.square().mean(dim=1).clamp_min(self.eps).sqrt()
        scale = (std - 1.0).square().mean()
        center = mean.square().mean()
        normalized = centered / std.detach().unsqueeze(1).clamp_min(self.eps)
        directions = F.normalize(
            torch.randn(dim, self.num_proj, device=vals.device, dtype=torch.float32),
            dim=0,
            eps=1e-8,
        )
        ordered = (normalized @ directions).sort(dim=1).values
        probs = (torch.arange(batch_size, device=vals.device, dtype=torch.float32) + 0.5) / float(batch_size)
        gaussian = (torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)).view(1, batch_size, 1)
        shape = (ordered - gaussian).square().mean()
        loss = self.scale_weight * scale + self.shape_weight * shape + self.center_weight * center
        return loss.to(dtype=orig_dtype)


def _safe_cholesky(mat: torch.Tensor, *, base_scale: torch.Tensor) -> torch.Tensor:
    """Cholesky with minimal fallback diagonal jitter only if floating-point roundoff fails."""
    sym = 0.5 * (mat + mat.T)
    try:
        return torch.linalg.cholesky(sym)
    except RuntimeError:
        eye = torch.eye(sym.size(0), device=sym.device, dtype=sym.dtype)
        for mult in (1e-5, 1e-4, 1e-3, 1e-2):
            try:
                return torch.linalg.cholesky(sym + (mult * base_scale.clamp_min(1e-6)) * eye)
            except RuntimeError:
                continue
        eigvals, eigvecs = torch.linalg.eigh(sym)
        spd = eigvecs @ torch.diag(eigvals.clamp_min(1e-6)) @ eigvecs.T
        return torch.linalg.cholesky(0.5 * (spd + spd.T))


def official_relative_excitation(
    flat: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official SADL relative excitation ``F_exc(U)`` (`regularizers.py:362-407`).

    ``A = Cov(U) / max(E[U^2], eps)``; denominator is full ``d_U * log(1 + snr)``.
    Returns ``(capacity in [0, 1], centered_energy_fraction in [0, 1])``.
    """
    if flat.ndim != 2 or flat.size(0) < 2:
        raise ValueError(f"Expected 2D [N>=2, d], got {tuple(flat.shape)}")
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(flat.size(0))
    total_energy = flat.square().mean().clamp_min(eps)
    rel_cov = cov / total_energy
    d = rel_cov.size(0)
    eye = torch.eye(d, device=flat.device, dtype=flat.dtype)
    mat = 0.5 * (rel_cov + rel_cov.T)
    _, logdet = torch.linalg.slogdet(eye + snr * mat)
    denom = float(d) * math.log1p(snr)
    cap = (logdet / denom).clamp(0.0, 1.0)
    cef = (cov.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return cap, cef


def official_canonical_transmission(
    h_flat: torch.Tensor,
    z_flat_detached: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official SADL whitened cross-covariance transmission ``F_tr(H, sg(Z))`` (`regularizers.py:183-243`).

    CRITICAL official contract:
    - Caller passes ``z_flat_detached = z.detach()`` so bridge gradients flow ONLY into encoder ``H``.
    - ``scale_h = cov_h.diagonal().mean().clamp_min(eps)`` stays ATTACHED to autograd to prevent
      false radial H-norm inflation (`regularizers.py:214-218`).
    - Denominator is ``min(d_H, d_Z) * log(1 + snr)``.
    """
    if h_flat.ndim != 2 or z_flat_detached.ndim != 2 or h_flat.size(0) != z_flat_detached.size(0):
        raise ValueError(f"Aligned [N, d_H] and [N, d_Z] required, got {tuple(h_flat.shape)} vs {tuple(z_flat_detached.shape)}")
    n = float(h_flat.size(0))
    if n < 2:
        raise ValueError("At least 2 samples required")
    hc = h_flat - h_flat.mean(dim=0, keepdim=True)
    zc = z_flat_detached - z_flat_detached.mean(dim=0, keepdim=True)
    cov_h = (hc.T @ hc) / n
    cov_z = (zc.T @ zc) / n
    cov_hz = (hc.T @ zc) / n

    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h_flat.size(1), device=h_flat.device, dtype=h_flat.dtype)
    eye_z = torch.eye(z_flat_detached.size(1), device=z_flat_detached.device, dtype=z_flat_detached.dtype)

    chol_h = _safe_cholesky(cov_h + (ridge * scale_h) * eye_h, base_scale=scale_h)
    chol_z = _safe_cholesky(cov_z + (ridge * scale_z) * eye_z, base_scale=scale_z)
    left = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
    canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T

    gram = (canonical @ canonical.T) if canonical.size(0) <= canonical.size(1) else (canonical.T @ canonical)
    gram = 0.5 * (gram + gram.T)
    rank = gram.size(0)
    eye_r = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    _, logdet = torch.linalg.slogdet(eye_r + snr * gram)
    fraction = (logdet / (float(rank) * math.log1p(snr))).clamp(0.0, 1.0)
    with torch.no_grad():
        mean_power = torch.linalg.eigvalsh(gram).clamp(0.0, 1.0).mean()
    return fraction, mean_power


class OfficialSADL(nn.Module):
    """Official Supply-And-Demand Loss (`Usedcode/JEPA/SADL/.../regularizers.py`, CanonicalCapacityMatching).

    Faithfully implements:
    - ``D(Z)`` output regularizer defaulting to ``OfficialSIGReg(knots=17, num_proj=1024)``
      (also accepts ``"visreg"``, ``"qq"``, or a custom ``nn.Module``).
    - ``F_tr(H, sg(Z))`` with EXPLICIT ``Z.detach()`` so supply gradients NEVER leak into
      projector/``Z`` (routing bridge gradients strictly into encoder ``H``).
    - ``D(0)``-calibrated demand ``q = clamp(1 - sg(D(Z)) / D(0), 0, 1)^(1-alpha) * F_exc(sg(Z))^alpha``
      (with ``alpha=0.5`` -> geometric mean, vanishing identically at output collapse).
    - Supply min-cut ``k = min(F_exc(H), F_tr(H, sg(Z)))``.
    - Asymmetric log-hinge ``L_S = relu(log(q + eps) - log(k + eps))^2`` (``eps=1e-6``).
    - Total loss ``lambda_d * D(Z) + lambda_s * L_S`` (defaults ``0.015, 0.01`` per official SADL).
    """

    def __init__(
        self,
        *,
        output_regularizer: Optional[Union[nn.Module, str]] = "sigreg",
        lambda_d: float = 0.015,
        lambda_s: float = 0.01,
        snr: float = 9.0,
        ridge: float = 1e-3,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
        mode: str = "reference_excitation_free_energy",
        sigreg_knots: int = 17,
        sigreg_num_proj: int = 1024,
        use_fp64: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(output_regularizer, nn.Module):
            self.output_regularizer: nn.Module = output_regularizer
        elif output_regularizer is None or str(output_regularizer).lower() == "sigreg":
            self.output_regularizer = OfficialSIGReg(knots=sigreg_knots, num_proj=sigreg_num_proj)
        elif str(output_regularizer).lower() == "visreg":
            self.output_regularizer = OfficialVISRegularizer(num_proj=sigreg_num_proj)
        elif str(output_regularizer).lower() == "qq":
            self.output_regularizer = OfficialGaussianQQRegularizer(num_proj=sigreg_num_proj)
        else:
            raise ValueError(f"Unknown output_regularizer: {output_regularizer!r}")
        if mode not in {
            "reference_excitation_free_energy",
            "excitation_mincut_free_energy",
            "bregman_mincut_free_energy",
        }:
            raise ValueError(f"Unknown OfficialSADL mode: {mode!r}")

        self.lambda_d = float(lambda_d)
        self.lambda_s = float(lambda_s)
        self.snr = float(snr)
        self.ridge = float(ridge)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self.mode = str(mode)
        self.use_fp64 = bool(use_fp64)
        self._d0_cache: Dict[Tuple[Tuple[int, ...], str], torch.Tensor] = {}

    def _collapse_reference(self, z_tbd: torch.Tensor) -> torch.Tensor:
        """Compute & cache ``D(0)`` for ``z_tbd`` shape without perturbing the RNG stream."""
        key = (tuple(z_tbd.shape), str(z_tbd.device))
        cached = self._d0_cache.get(key)
        if cached is not None and cached.device == z_tbd.device:
            return cached
        devices = (
            [z_tbd.device.index]
            if z_tbd.device.type == "cuda" and z_tbd.device.index is not None
            else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            zeros = torch.zeros(z_tbd.shape, device=z_tbd.device, dtype=torch.float32)
            ref = self.output_regularizer(zeros)
            if isinstance(ref, dict):
                ref = ref["loss"]
            ref_val = ref.float().reshape(()).clamp_min(self.eps).detach()
        self._d0_cache[key] = ref_val
        return ref_val

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        z_time_first: bool = False,
        output_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute ``(lambda_d * D(Z) + lambda_s * L_S, diagnostics)``.

        Args:
            h: Encoder features ``[N, d_H]`` or ``[B, T, d_H]``.
            z: Projected latents ``[N, d_Z]``, ``[B, T, d_Z]`` (when ``z_time_first=False``),
               or ``[T, B, d_Z]`` (when ``z_time_first=True``, matching official SADL).
        """
        orig_dtype = h.dtype
        work_dtype = torch.float64 if self.use_fp64 else torch.float32

        if h.ndim == 2 and z.ndim == 2:
            h_flat = h.to(dtype=work_dtype)
            z_flat = z.to(dtype=work_dtype)
            z_tbd = z.unsqueeze(0)  # [1, N, d_Z]
        elif h.ndim == 3 and z.ndim == 3:
            if z_time_first:
                z_btd = z.transpose(0, 1)
                z_tbd = z
            else:
                z_btd = z
                z_tbd = z.transpose(0, 1)
            if h.shape[:2] != z_btd.shape[:2]:
                raise ValueError(f"Aligned (B, T) required: h={tuple(h.shape)}, z_btd={tuple(z_btd.shape)}")
            h_flat = h.reshape(-1, h.size(-1)).to(dtype=work_dtype)
            z_flat = z_btd.reshape(-1, z_btd.size(-1)).to(dtype=work_dtype)
        else:
            raise ValueError(f"h and z must both be 2D or both 3D, got {tuple(h.shape)} and {tuple(z.shape)}")

        with torch.autocast(device_type=h.device.type, enabled=False):
            if output_loss is None:
                d_loss = self.output_regularizer(z_tbd.float())
                if isinstance(d_loss, dict):
                    d_loss = d_loss["loss"]
                d_loss = d_loss.to(dtype=work_dtype).reshape(())
            else:
                d_loss = output_loss.to(dtype=work_dtype).reshape(())

            # Official SADL: explicitly detach Z in transmission & Z-excitation so supply
            # gradients flow STRICTLY into encoder H (never back through projector!).
            z_det = z_flat.detach()
            k_tr, mean_power = official_canonical_transmission(
                h_flat, z_det, ridge=self.ridge, snr=self.snr, eps=self.eps
            )
            k_exc, h_cef = official_relative_excitation(h_flat, snr=self.snr, eps=self.eps)
            with torch.no_grad():
                q_exc, z_cef = official_relative_excitation(z_det, snr=self.snr, eps=self.eps)

            k_supply = torch.minimum(k_exc, k_tr)

            if self.mode == "reference_excitation_free_energy":
                d0 = self._collapse_reference(z_tbd).to(dtype=work_dtype)
                out_fe = (d_loss.detach() / d0).clamp_min(0.0)
                q_reg = (1.0 - out_fe).clamp(0.0, 1.0)
                q_demand = (
                    q_reg.pow(1.0 - self.demand_alpha) * q_exc.pow(self.demand_alpha)
                ).detach()
                gap = F.relu(torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps))
                l_supply = gap.square()
            elif self.mode == "excitation_mincut_free_energy":
                d0 = h_flat.new_tensor(float("nan"))
                q_demand = q_exc.detach()
                gap = F.relu(torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps))
                l_supply = gap.square()
            else:  # bregman_mincut_free_energy
                d0 = h_flat.new_tensor(float("nan"))
                q_demand = q_exc.detach()
                gap = F.relu(q_demand - k_supply)
                nats_scale = float(z_flat.size(-1)) * math.log1p(self.snr)
                dem = nats_scale * q_demand + self.eps
                sup = nats_scale * k_supply + self.eps
                breg = ((dem * torch.log(dem / sup) - dem + sup).clamp_min(0.0)) / nats_scale
                l_supply = torch.where(q_demand > k_supply, breg, torch.zeros_like(breg))

            total = (self.lambda_d * d_loss + self.lambda_s * l_supply).to(dtype=orig_dtype)

        bottleneck = "excitation" if float(k_exc.detach()) <= float(k_tr.detach()) else "transmission"
        info: Dict[str, float] = {
            "exc_h": float(k_exc.detach()),
            "exc_z": float(q_exc.detach()),
            "tr": float(k_tr.detach()),
            "canonical_mean_power": float(mean_power.detach()),
            "h_centered_energy_frac": float(h_cef.detach()),
            "z_centered_energy_frac": float(z_cef.detach()),
            "supply_k": float(k_supply.detach()),
            "demand_q": float(q_demand.detach()),
            "d0_ref": float(d0.detach()) if torch.isfinite(d0) else 0.0,
            "loss_d": float(d_loss.detach()),
            "loss_s": float(l_supply.detach()),
            "loss_total": float(total.detach()),
            "bridge_active": float((gap.detach() > 0).to(torch.float32)),
            "eff_rank_h": effective_rank(h_flat.detach()),
            "eff_rank_z": effective_rank(z_det),
            "bottleneck": bottleneck,  # type: ignore[dict-item]
        }
        return total, info


# ---------------------------------------------------------------------------
# 2. Official Building Blocks (Action Embedder, AdaLN ARPredictor, 4-Slot Actor)
# ---------------------------------------------------------------------------


class OfficialActionEmbedder(nn.Module):
    """Official action block embedder (`le-wm/module.py:189-214` & `INTACT-JEPA/module.py:153-174`)."""

    def __init__(
        self,
        action_dim: int,
        emb_dim: int,
        *,
        smoothed_dim: Optional[int] = None,
        mlp_scale: int = 2,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.emb_dim = int(emb_dim)
        sm = int(smoothed_dim or action_dim)
        self.patch_embed = nn.Conv1d(self.action_dim, sm, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(sm, int(mlp_scale) * self.emb_dim),
            nn.SiLU(),
            nn.Linear(int(mlp_scale) * self.emb_dim, self.emb_dim),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        """Embed ``action`` of shape ``[B, T, A]`` or ``[B, A]`` -> matching shape with ``emb_dim``."""
        squeeze = action.ndim == 2
        x = action.unsqueeze(1) if squeeze else action
        x = self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1)
        out = self.embed(x).to(dtype=action.dtype)
        return out[:, 0] if squeeze else out


class _OfficialAdaLNBlock(nn.Module):
    """Causal Transformer block with AdaLN-Zero 6-way conditioning (`le-wm` & `INTACT-JEPA`)."""

    def __init__(self, dim: int, heads: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-6)
        self.attn_norm = nn.LayerNorm(self.dim)
        self.to_qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.to_out = nn.Linear(self.dim, self.dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, int(mlp_dim)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(mlp_dim), self.dim),
            nn.Dropout(self.dropout),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, 6 * self.dim, bias=True))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def _causal_attn(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_n = self.attn_norm(x)
        q, k, v = self.to_qkv(x_n).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        return self.to_out(out)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        sa, sca, ga, sm, scm, gm = self.modulation(cond).chunk(6, dim=-1)
        x = x + ga * self._causal_attn(self.norm1(x) * (1.0 + sca) + sa)
        x = x + gm * self.mlp(self.norm2(x) * (1.0 + scm) + sm)
        return x


class OfficialAdaLNARPredictor(nn.Module):
    """Official causal AdaLN-Zero autoregressive predictor (`le-wm/module.py` & `INTACT-JEPA/module.py`)."""

    def __init__(
        self,
        latent_dim: int,
        *,
        history_size: int = 3,
        hidden_dim: int = 64,
        depth: int = 2,
        heads: int = 4,
        mlp_dim: int = 128,
        dropout: float = 0.0,
        pred_proj_norm: str = "hidden_batch",
        predict_residual: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.history_size = int(history_size)
        self.hidden_dim = int(hidden_dim)
        self.predict_residual = bool(predict_residual)

        self.pos_embedding = nn.Parameter(torch.randn(1, self.history_size, self.latent_dim) * 0.02)
        self.in_proj = nn.Linear(self.latent_dim, self.hidden_dim) if self.latent_dim != self.hidden_dim else nn.Identity()
        self.cond_proj = nn.Linear(self.latent_dim, self.hidden_dim) if self.latent_dim != self.hidden_dim else nn.Identity()
        self.layers = nn.ModuleList(
            [_OfficialAdaLNBlock(self.hidden_dim, heads=heads, mlp_dim=mlp_dim, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.latent_dim) if self.hidden_dim != self.latent_dim else nn.Identity()
        self.pred_proj = build_official_projector(
            self.latent_dim, max(self.hidden_dim, 2 * self.latent_dim), self.latent_dim, norm=pred_proj_norm
        )

    def forward(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next embeddings for ``emb [B, T, D]`` conditioned on ``act_emb [B, T, D]``."""
        t = emb.size(1)
        if t > self.history_size:
            raise ValueError(f"Sequence length {t} exceeds history_size={self.history_size}")
        x = self.in_proj(emb + self.pos_embedding[:, :t])
        c = self.cond_proj(act_emb)
        for layer in self.layers:
            x = layer(x, c)
        out = self.pred_proj(self.out_proj(self.norm(x)))
        return emb + out if self.predict_residual else out


class OfficialIntentActionActor(nn.Module):
    """Official INTACT 4-slot isomorphic intent-to-action operator (`INTACT-JEPA/module.py:199-264`).

    Exact four-slot grammar: ``[z_t, m_t, z_t * m_t, A(a_{t-1})]`` (plus optional memory slot ``r_t``).
    Outputs diagonal Gaussian ``(mean, log_std)`` with ``log_std in [min_log_std, max_log_std]``.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        action_emb_dim: int,
        action_dim: int,
        mem_dim: int = 0,
        hidden_dim: int = 64,
        depth: int = 3,
        dropout: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        tanh_mean: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_emb_dim = int(action_emb_dim)
        self.action_dim = int(action_dim)
        self.mem_dim = int(mem_dim)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.tanh_mean = bool(tanh_mean)

        in_dim = 3 * self.latent_dim + self.action_emb_dim + self.mem_dim
        layers: List[nn.Module] = [nn.Linear(in_dim, int(hidden_dim)), nn.LayerNorm(int(hidden_dim)), nn.GELU()]
        for _ in range(max(0, int(depth) - 1)):
            layers.extend(
                [
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(hidden_dim), int(hidden_dim)),
                    nn.LayerNorm(int(hidden_dim)),
                    nn.GELU(),
                ]
            )
        layers.append(nn.Linear(int(hidden_dim), 2 * self.action_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
        mem: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        parts = [z, intent, z * intent, prev_act_emb]
        if self.mem_dim > 0:
            parts.append(mem if mem is not None else z.new_zeros(*z.shape[:-1], self.mem_dim))
        params = self.net(torch.cat(parts, dim=-1))
        mean, log_std = params.chunk(2, dim=-1)
        if self.tanh_mean:
            mean = torch.tanh(mean)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)

    def action_mean(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
        mem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self(z, intent, prev_act_emb, mem=mem)[0]

    def action_nll(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
        target_action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> Dict[str, torch.Tensor]:
        mean, log_std = self(z, intent, prev_act_emb, mem=mem)
        nll = 0.5 * ((target_action - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean(dim=-1)
        loss = nll.mean() if reduction == "mean" else nll
        return {"loss": loss, "nll": nll, "mean": mean, "log_std": log_std}


class ActionStandardizer(nn.Module):
    """Official ``ddof=1`` z-score action normalizer (`INTACT-JEPA/utils.py`, `le-wm/utils.py`)."""

    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(int(action_dim), dtype=torch.float32))
        self.register_buffer("std", torch.ones(int(action_dim), dtype=torch.float32))

    @torch.no_grad()
    def fit(self, actions: torch.Tensor) -> "ActionStandardizer":
        flat = actions.reshape(-1, self.mean.numel()).float()
        if flat.size(0) >= 2:
            self.mean.copy_(flat.mean(dim=0))
            self.std.copy_(flat.std(dim=0, unbiased=True).clamp_min(1e-4))
        elif flat.size(0) == 1:
            self.mean.copy_(flat[0])
            self.std.fill_(1.0)
        return self

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions - self.mean.to(actions.device, actions.dtype)) / self.std.to(actions.device, actions.dtype)

    def denormalize(self, norm_actions: torch.Tensor) -> torch.Tensor:
        return norm_actions * self.std.to(norm_actions.device, norm_actions.dtype) + self.mean.to(
            norm_actions.device, norm_actions.dtype
        )


# ---------------------------------------------------------------------------
# 3. Official Solvers (Guarded-A, Pure-CEM, V-JEPA2-AC CEM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def official_guarded_cem_solve(
    reference_plan: torch.Tensor,
    cost_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_samples: int = 128,
    n_steps: int = 3,
    topk: int = 16,
    var_scale: float = 0.25,
    update_alpha: float = 1.0,
    std_floor: float = 1e-4,
    std_cap: float = 10.0,
    action_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Official INTACT Guarded A solver (`Usedcode/JEPA/INTACT-JEPA/abcd_solvers.py:88-226`).

    Guarantees:
    - Initializes distribution mean at ``reference_plan`` (Direct plan ``[B, H, A]``).
    - Forces ``candidates[:, 0] = reference_plan`` and ``candidates[:, 1] = global_best`` EVERY round.
    - Rescores final ``batch_mean`` once after the last round.
    - Never returns a plan worse than ``reference_plan`` under ``cost_fn``.
    """
    t0 = time.perf_counter()
    if reference_plan.ndim != 3:
        raise ValueError(f"Expected reference_plan [B, H, A], got {tuple(reference_plan.shape)}")
    bsz, horiz, a_dim = reference_plan.shape
    dev, dt = reference_plan.device, reference_plan.dtype
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    n_s = max(2, int(num_samples))
    k_elite = min(max(1, int(topk)), n_s)

    batch_mean = reference_plan.clone()
    batch_std = torch.full_like(reference_plan, float(var_scale))
    global_best = reference_plan.clone()
    global_best_cost = torch.full((bsz,), float("inf"), device=dev, dtype=torch.float32)
    ref_cost: Optional[torch.Tensor] = None
    b_idx = torch.arange(bsz, device=dev)
    cost_calls = 0

    for _ in range(max(1, int(n_steps))):
        noise = torch.randn(bsz, n_s, horiz, a_dim, generator=gen, device=dev, dtype=dt)
        cands = batch_mean.unsqueeze(1) + batch_std.unsqueeze(1) * noise
        if action_bounds is not None:
            cands = cands.clamp(float(action_bounds[0]), float(action_bounds[1]))
        cands[:, 0] = reference_plan
        cands[:, 1] = global_best

        costs = cost_fn(cands).float()
        cost_calls += 1
        if ref_cost is None:
            ref_cost = costs[:, 0].clone()

        best_c, best_i = costs.min(dim=1)
        best_cand = cands[b_idx, best_i]
        improved = best_c < global_best_cost
        global_best_cost = torch.where(improved, best_c, global_best_cost)
        global_best = torch.where(improved[:, None, None], best_cand, global_best)

        elite_i = torch.topk(costs, k=k_elite, dim=1, largest=False).indices
        elites = cands[b_idx[:, None], elite_i]
        e_mean = elites.mean(dim=1)
        e_std = elites.std(dim=1, unbiased=False)
        alpha = float(update_alpha)
        batch_mean = (1.0 - alpha) * batch_mean + alpha * e_mean
        batch_std = ((1.0 - alpha) * batch_std + alpha * e_std).clamp(min=float(std_floor), max=float(std_cap))
        if action_bounds is not None:
            batch_mean = batch_mean.clamp(float(action_bounds[0]), float(action_bounds[1]))

    # Final-mean rescore (+1 cost call per official Guarded A contract)
    final_cost = cost_fn(batch_mean.unsqueeze(1)).float()[:, 0]
    cost_calls += 1
    improved = final_cost < global_best_cost
    global_best_cost = torch.where(improved, final_cost, global_best_cost)
    global_best = torch.where(improved[:, None, None], batch_mean, global_best)

    assert ref_cost is not None
    stats = {
        "solve_time_ms": (time.perf_counter() - t0) * 1000.0,
        "get_cost_calls": float(cost_calls),
        "selected_reference_rate": float((global_best_cost >= ref_cost - 1e-12).float().mean().item()),
        "mean_ref_cost": float(ref_cost.mean().item()),
        "mean_best_cost": float(global_best_cost.mean().item()),
    }
    return global_best, global_best_cost, stats


@torch.no_grad()
def official_pure_cem_solve(
    batch_size: int,
    horizon: int,
    action_dim: int,
    cost_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_samples: int = 256,
    n_steps: int = 6,
    topk: int = 32,
    var_scale: float = 1.0,
    std_floor: float = 0.05,
    init_mean: Optional[torch.Tensor] = None,
    action_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
    return_mean: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Official LeWM / JEPA-TTT Pure-CEM solver (`le-wm/eval.py`, `jepa-ttt/src/experiment.py`)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    n_s = max(2, int(num_samples))
    k_e = min(max(1, int(topk)), n_s)

    if init_mean is not None:
        mu = init_mean.to(device=dev, dtype=dtype).clone()
    else:
        mu = torch.zeros(batch_size, horizon, action_dim, device=dev, dtype=dtype)
    std = torch.full_like(mu, float(var_scale))
    b_idx = torch.arange(batch_size, device=dev)

    best_plan = mu.clone()
    best_cost = torch.full((batch_size,), float("inf"), device=dev, dtype=torch.float32)

    for _ in range(max(1, int(n_steps))):
        noise = torch.randn(batch_size, n_s, horizon, action_dim, generator=gen, device=dev, dtype=dtype)
        cands = mu.unsqueeze(1) + std.unsqueeze(1) * noise
        if action_bounds is not None:
            cands = cands.clamp(float(action_bounds[0]), float(action_bounds[1]))
        costs = cost_fn(cands).float()
        elite_i = torch.topk(costs, k=k_e, dim=1, largest=False).indices
        elites = cands[b_idx[:, None], elite_i]
        mu = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp_min(float(std_floor))
        cur_c, cur_i = costs.min(dim=1)
        imp = cur_c < best_cost
        best_cost = torch.where(imp, cur_c, best_cost)
        best_plan = torch.where(imp[:, None, None], cands[b_idx, cur_i], best_plan)

    if action_bounds is not None:
        mu = mu.clamp(float(action_bounds[0]), float(action_bounds[1]))
    chosen = mu if return_mean else best_plan
    return chosen, best_cost, {
        "solve_time_ms": (time.perf_counter() - t0) * 1000.0,
        "mean_best_cost": float(best_cost.mean().item()),
    }


@torch.no_grad()
def official_vjepa2_ac_cem_solve(
    batch_size: int,
    horizon: int,
    action_dim: int,
    l1_cost_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_samples: int = 256,
    n_steps: int = 10,
    topk: int = 10,
    maxnorm: float = 1.0,
    momentum_mean: float = 0.15,
    momentum_std: float = 0.15,
    std_floor: float = 0.05,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Official V-JEPA 2-AC CEM (`vjepa2/notebooks/utils/mpc_utils.py`): terminal L1, EMA momentum, returns mean."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    n_s = max(2, int(num_samples))
    k_e = min(max(1, int(topk)), n_s)

    mu = torch.zeros(batch_size, horizon, action_dim, device=dev, dtype=dtype)
    std = torch.full_like(mu, float(maxnorm))
    b_idx = torch.arange(batch_size, device=dev)

    last_min_cost = 0.0
    for _ in range(max(1, int(n_steps))):
        noise = torch.randn(batch_size, n_s, horizon, action_dim, generator=gen, device=dev, dtype=dtype)
        cands = (mu.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-float(maxnorm), float(maxnorm))
        costs = l1_cost_fn(cands).float()
        last_min_cost = float(costs.min(dim=1).values.mean().item())
        elite_i = torch.topk(costs, k=k_e, dim=1, largest=False).indices
        elites = cands[b_idx[:, None], elite_i]
        e_mean = elites.mean(dim=1)
        e_std = elites.std(dim=1, unbiased=False).clamp_min(float(std_floor))
        mu = float(momentum_mean) * mu + (1.0 - float(momentum_mean)) * e_mean
        std = (float(momentum_std) * std + (1.0 - float(momentum_std)) * e_std).clamp_min(float(std_floor))

    mu = mu.clamp(-float(maxnorm), float(maxnorm))
    return mu, {"solve_time_ms": (time.perf_counter() - t0) * 1000.0, "min_l1_cost": last_min_cost}


# ---------------------------------------------------------------------------
# 4. Official World Models: INTACT (+SADL/SIGReg), LeWM, V-JEPA 2-AC, MemJEPA RSSM
# ---------------------------------------------------------------------------


@dataclass
class OfficialWorldModelConfig:
    """Configuration for official-aligned INTACT, LeWM, V-JEPA 2-AC, and MemJEPA RSSM references."""

    obs_dim: int = 16
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    hidden_dim: int = 64
    predictor_depth: int = 2
    predictor_heads: int = 4
    history_size: int = 3
    frameskip: int = 1
    projector_norm: str = "hidden_batch"
    # INTACT specifics
    intent_mode: str = "goal_displacement"  # "goal_displacement" or "waypoint"
    predict_residual: bool = False
    actor_depth: int = 3
    w_fwd: float = 1.0
    w_local: float = 0.10
    w_goal: float = 0.05
    # Regularizer: "none", "sigreg", "official_sadl"
    regularizer: str = "official_sadl"
    w_sigreg: float = 0.02                  # INTACT=0.02, LeWM=0.09
    lambda_d: float = 0.015                 # Official SADL default
    lambda_s: float = 0.01                  # Official SADL default
    sadl_snr: float = 9.0
    sadl_ridge: float = 1e-3
    sigreg_knots: int = 17
    sigreg_num_proj: int = 256              # 1024 on GPU, 256 fast-exact on CPU
    # Visual modality support
    modality: str = "state"                 # "state" or "rgb"
    visual_cfg: Optional[VisualSharedConfig] = None
    # CEM / Guarded defaults
    plan_horizon: int = 5
    guarded_samples: int = 128
    guarded_steps: int = 3
    guarded_topk: int = 16
    guarded_var_scale: float = 0.25
    cem_samples: int = 256
    cem_steps: int = 6
    cem_topk: int = 32
    cem_var_scale: float = 1.0


def _build_backbone_pair(
    cfg: OfficialWorldModelConfig,
    encoder: Optional[nn.Module] = None,
    projector: Optional[nn.Module] = None,
) -> Tuple[nn.Module, nn.Module]:
    if encoder is not None and projector is not None:
        return encoder, projector
    if cfg.modality == "rgb":
        vcfg = copy.deepcopy(cfg.visual_cfg) if cfg.visual_cfg is not None else VisualSharedConfig(
            action_dim=cfg.action_dim, enc_dim=cfg.enc_dim, latent_dim=cfg.latent_dim, hidden_dim=cfg.hidden_dim
        )
        enc_b, proj_b = build_visual_encoder_projector(vcfg)
        if cfg.projector_norm == "hidden_batch" and projector is None:
            proj_b = build_official_projector(vcfg.enc_dim, vcfg.hidden_dim, vcfg.latent_dim, norm="hidden_batch")
        return (encoder or enc_b), (projector or proj_b)
    enc_b = build_shared_encoder(cfg.obs_dim, cfg.hidden_dim, cfg.enc_dim)
    proj_b = build_official_projector(cfg.enc_dim, cfg.hidden_dim, cfg.latent_dim, norm=cfg.projector_norm)
    return (encoder or enc_b), (projector or proj_b)


class OfficialINTACTModel(nn.Module):
    """Official-aligned INTACT-JEPA (+ optional Official SADL / SIGReg) reference world model.

    Faithfully implements `Usedcode/JEPA/INTACT-JEPA/` & `Usedcode/JEPA/SADL/`:
    - Shared encoder + hidden-BN projector (NO norm on output ``Z``).
    - ``OfficialActionEmbedder`` + causal AdaLN-Zero ``OfficialAdaLNARPredictor(HS=3)``
      (direct prediction ``predict_residual=False`` by default; non-detached ``z[:, 1:]``).
    - ``OfficialIntentActionActor`` with exact 4-slot ``[z, m, z*m, A(a_{t-1})]`` + LayerNorm MLP
      outputting diagonal Gaussian ``(mean, log_std)`` trained via proper NLL
      (``w_local=0.10, w_goal=0.05``, ``prev_action_dropout=0.0``).
    - Exact ``Direct``, ``Guarded A`` (`abcd_solvers.py`), ``Actor-CEM``, and ``Pure-CEM`` solvers.
    """

    def __init__(
        self,
        cfg: OfficialWorldModelConfig,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.encoder, self.projector = _build_backbone_pair(self.cfg, encoder=encoder, projector=projector)
        block_dim = self.cfg.frameskip * self.cfg.action_dim
        self.block_dim = int(block_dim)
        self.action_std = ActionStandardizer(block_dim)
        self.action_encoder = OfficialActionEmbedder(block_dim, self.cfg.latent_dim, mlp_scale=2)
        self.predictor = OfficialAdaLNARPredictor(
            self.cfg.latent_dim,
            history_size=self.cfg.history_size,
            hidden_dim=self.cfg.hidden_dim,
            depth=self.cfg.predictor_depth,
            heads=self.cfg.predictor_heads,
            mlp_dim=2 * self.cfg.hidden_dim,
            pred_proj_norm=self.cfg.projector_norm,
            predict_residual=self.cfg.predict_residual,
        )
        self.intent_actor = OfficialIntentActionActor(
            latent_dim=self.cfg.latent_dim,
            action_emb_dim=self.cfg.latent_dim,
            action_dim=block_dim,
            hidden_dim=self.cfg.hidden_dim,
            depth=self.cfg.actor_depth,
            tanh_mean=False,
        )
        if self.cfg.regularizer == "official_sadl":
            self.regularizer: Optional[nn.Module] = OfficialSADL(
                output_regularizer="sigreg",
                lambda_d=self.cfg.lambda_d,
                lambda_s=self.cfg.lambda_s,
                snr=self.cfg.sadl_snr,
                ridge=self.cfg.sadl_ridge,
                sigreg_knots=self.cfg.sigreg_knots,
                sigreg_num_proj=self.cfg.sigreg_num_proj,
            )
        elif self.cfg.regularizer == "sigreg":
            self.regularizer = OfficialSIGReg(knots=self.cfg.sigreg_knots, num_proj=self.cfg.sigreg_num_proj)
        else:
            self.regularizer = None

    def encode(
        self,
        obs: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[B, T, ...]`` or ``[B, ...]`` observations into ``(H, Z)``."""
        if self.cfg.modality == "rgb":
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
            rgb_chw = normalize_rgb_tensor(obs, device=dev, dtype=dt)
            if rgb_chw.ndim == 5:
                bsz, t_len, ch, h_im, w_im = rgb_chw.shape
                flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_im, w_im)
                p_flat = proprio.to(dev, dt).reshape(bsz * t_len, -1) if proprio is not None else None
                h_flat = self.encoder(flat_rgb, p_flat)
                z_flat = self.projector(h_flat)
                return h_flat.view(bsz, t_len, -1), z_flat.view(bsz, t_len, -1)
            p_flat = proprio.to(dev, dt).reshape(rgb_chw.size(0), -1) if proprio is not None else None
            h_flat = self.encoder(rgb_chw, p_flat)
            z_flat = self.projector(h_flat)
            return h_flat, z_flat

        orig_shape = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        h = self.encoder(flat)
        z = self.projector(h)
        return h.view(*orig_shape, -1), z.view(*orig_shape, -1)

    def predict_sequence(self, z_seq: torch.Tensor, norm_actions: torch.Tensor) -> torch.Tensor:
        """Official sliding-window adjacent-latent prediction (`INTACT-JEPA/train.py:37-76`)."""
        hs = self.cfg.history_size
        transitions = z_seq.size(1) - 1
        act_emb = self.action_encoder(norm_actions[:, :transitions])
        pref = min(hs, transitions)
        preds = [self.predictor(z_seq[:, :pref], act_emb[:, :pref])]
        if transitions > pref:
            tails_z = [z_seq[:, i - hs + 1 : i + 1] for i in range(pref, transitions)]
            tails_a = [act_emb[:, i - hs + 1 : i + 1] for i in range(pref, transitions)]
            tail_out = self.predictor(torch.cat(tails_z, dim=0), torch.cat(tails_a, dim=0))[:, -1]
            tail_out = tail_out.view(transitions - pref, z_seq.size(0), -1).transpose(0, 1)
            preds.append(tail_out)
        return torch.cat(preds, dim=1)

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor, steps_remaining: float) -> torch.Tensor:
        disp = goal.detach() - current
        if self.cfg.intent_mode == "waypoint":
            return disp / max(float(steps_remaining), 1.0)
        return disp

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
        prev_act_seq: Optional[torch.Tensor] = None,
        goal_obs: Optional[torch.Tensor] = None,
        goal_proprio: Optional[torch.Tensor] = None,
        detach_pred_target: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Official INTACT (+ SADL/SIGReg) forward loss (`INTACT-JEPA/train.py:104-232`)."""
        h_seq, z_seq = self.encode(obs_seq, proprio_seq)
        bsz, t_len, _ = z_seq.shape
        transitions = t_len - 1
        norm_a = self.action_std.normalize(act_seq[:, :transitions])

        if prev_act_seq is None:
            zero_pad = torch.zeros(bsz, 1, self.block_dim, device=act_seq.device, dtype=act_seq.dtype)
            raw_prev = torch.cat([zero_pad, act_seq[:, : max(transitions - 1, 0)]], dim=1)
            norm_prev = self.action_std.normalize(raw_prev)
        else:
            norm_prev = self.action_std.normalize(prev_act_seq[:, :transitions])

        preds = self.predict_sequence(z_seq, norm_a)
        targets = z_seq[:, 1:].detach() if detach_pred_target else z_seq[:, 1:]
        loss_fwd = (preds - targets).square().mean()

        # Paired local + goal intent NLL (folded into shared IntentActionActor!)
        cur = z_seq[:, :-1]
        local_intent = z_seq[:, 1:] - cur  # attached!
        if goal_obs is not None:
            _, z_goal = self.encode(goal_obs, goal_proprio)
            z_g = z_goal.detach().unsqueeze(1).expand_as(cur)
        else:
            z_g = z_seq[:, -1:].detach().expand_as(cur)
        disp = z_g - cur
        if self.cfg.intent_mode == "waypoint":
            rem = torch.arange(transitions, 0, -1, device=z_seq.device, dtype=z_seq.dtype).view(1, -1, 1)
            goal_intent = disp / rem
        else:
            goal_intent = disp

        prev_emb = self.action_encoder(norm_prev)
        local_stats = self.intent_actor.action_nll(cur, local_intent, prev_emb, norm_a)
        goal_stats = self.intent_actor.action_nll(cur, goal_intent, prev_emb, norm_a)
        loss_local = local_stats["loss"]
        loss_goal = goal_stats["loss"]

        reg_info: Dict[str, float] = {}
        if isinstance(self.regularizer, OfficialSADL):
            loss_reg, reg_info = self.regularizer(h_seq, z_seq, z_time_first=False)
        elif isinstance(self.regularizer, OfficialSIGReg):
            loss_reg = float(self.cfg.w_sigreg) * self.regularizer(z_seq.transpose(0, 1))
            reg_info = {"sigreg": float(loss_reg.detach())}
        else:
            loss_reg = z_seq.new_zeros(())

        total = (
            float(self.cfg.w_fwd) * loss_fwd
            + loss_reg
            + float(self.cfg.w_local) * loss_local
            + float(self.cfg.w_goal) * loss_goal
        )
        metrics: Dict[str, float] = {
            "loss": float(total.detach()),
            "loss_fwd": float(loss_fwd.detach()),
            "loss_local_nll": float(loss_local.detach()),
            "loss_goal_nll": float(loss_goal.detach()),
            "loss_reg": float(loss_reg.detach()),
            "eff_rank_h": effective_rank(h_seq.detach().reshape(-1, h_seq.size(-1))),
            "eff_rank_z": effective_rank(z_seq.detach().reshape(-1, z_seq.size(-1))),
        }
        metrics.update({f"reg_{k}": v for k, v in reg_info.items() if isinstance(v, (int, float))})
        return total, metrics

    @torch.no_grad()
    def rollout_candidates(
        self,
        z_hist: torch.Tensor,
        past_norm_actions: torch.Tensor,
        cand_norm_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out ``cand_norm_actions [B, S, H, block_dim]`` autoregressively -> ``[B, S, H, D]``."""
        bsz, n_s, horiz, _ = cand_norm_actions.shape
        hs = self.cfg.history_size
        z_cur = z_hist.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, z_hist.size(1), -1)
        if past_norm_actions.size(1) > 0:
            a_cur = past_norm_actions.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, past_norm_actions.size(1), -1)
        else:
            a_cur = cand_norm_actions.new_empty(bsz * n_s, 0, self.block_dim)
        c_flat = cand_norm_actions.reshape(bsz * n_s, horiz, self.block_dim)
        preds = []
        for h_i in range(horiz):
            a_cat = torch.cat([a_cur, c_flat[:, h_i : h_i + 1]], dim=1)
            win = min(hs, z_cur.size(1), a_cat.size(1))
            a_win = a_cat[:, -win:]
            z_win = z_cur[:, -win:]
            z_nxt = self.predictor(z_win, self.action_encoder(a_win))[:, -1:]
            preds.append(z_nxt)
            z_cur = torch.cat([z_cur, z_nxt], dim=1)[:, -hs:]
            a_cur = a_win[:, -(hs - 1) :] if hs > 1 else a_cur[:, :0]
        return torch.cat(preds, dim=1).view(bsz, n_s, horiz, -1)

    @torch.no_grad()
    def act_direct_plan(
        self,
        z_hist: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        return_normalized: bool = False,
    ) -> torch.Tensor:
        """Official INTACT Direct autoregressive multi-step plan (0 candidates, `INTACT-JEPA/jepa.py:196-278`)."""
        horiz = int(horizon or self.cfg.plan_horizon)
        hs = self.cfg.history_size
        z_cur = z_hist.clone()  # [B, T_ctx, D]
        a_prev_norm = self.action_std.normalize(prev_action)  # [B, block_dim]
        a_last = a_prev_norm
        a_exec = z_hist.new_empty(z_hist.size(0), 0, self.block_dim)
        plan_norm = []
        for step in range(horiz):
            cur = z_cur[:, -1]
            intent = self.goal_intent(cur, z_goal, horiz - step)
            a_emb = self.action_encoder(a_last)
            a_norm = self.intent_actor.action_mean(cur, intent, a_emb)
            plan_norm.append(a_norm)
            a_cat = torch.cat([a_exec, a_norm.unsqueeze(1)], dim=1)
            win = min(hs, z_cur.size(1), a_cat.size(1))
            a_win = a_cat[:, -win:]
            z_win = z_cur[:, -win:]
            z_nxt = self.predictor(z_win, self.action_encoder(a_win))[:, -1:]
            z_cur = torch.cat([z_cur, z_nxt], dim=1)[:, -hs:]
            a_exec = a_win[:, -(hs - 1) :] if hs > 1 else a_exec[:, :0]
            a_last = a_norm
        plan_n = torch.stack(plan_norm, dim=1)
        if return_normalized:
            return plan_n
        return self.action_std.denormalize(plan_n).clamp(-1.0, 1.0)

    @torch.no_grad()
    def act_guarded_plan(
        self,
        z_hist: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        past_actions: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Official INTACT Guarded A solver around the Direct reference plan."""
        horiz = int(horizon or self.cfg.plan_horizon)
        ref_norm = self.act_direct_plan(z_hist, z_goal, prev_action, horizon=horiz, return_normalized=True)
        past_n = (
            self.action_std.normalize(past_actions)
            if past_actions is not None and past_actions.size(1) > 0
            else z_hist.new_empty(z_hist.size(0), 0, self.block_dim)
        )
        zg_det = z_goal.detach()

        def cost_fn(cands_norm: torch.Tensor) -> torch.Tensor:
            pred = self.rollout_candidates(z_hist, past_n, cands_norm)
            return ((pred[:, :, -1] - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        best_norm, _, stats = official_guarded_cem_solve(
            ref_norm,
            cost_fn,
            num_samples=self.cfg.guarded_samples,
            n_steps=self.cfg.guarded_steps,
            topk=self.cfg.guarded_topk,
            var_scale=self.cfg.guarded_var_scale,
            action_bounds=None,  # official operates in z-score normalized coordinates
            seed=seed,
        )
        return self.action_std.denormalize(best_norm).clamp(-1.0, 1.0), stats


class OfficialLeWMModel(nn.Module):
    """Official-aligned LeWorldModel (`Usedcode/JEPA/le-wm/`): SIGReg + Causal ARPredictor + Pure-CEM.

    Strictly NO SADL, NO direct actor head, NO auxiliary state/proprio decoder, NO target ``.detach()``.
    Loss: ``MSE(pred_emb, tgt_emb) + 0.09 * OfficialSIGReg(emb.transpose(0, 1))``.
    """

    def __init__(
        self,
        cfg: OfficialWorldModelConfig,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.cfg.w_sigreg = float(cfg.w_sigreg if cfg.w_sigreg > 0 else 0.09)
        self.encoder, self.projector = _build_backbone_pair(self.cfg, encoder=encoder, projector=projector)
        self.block_dim = int(self.cfg.frameskip * self.cfg.action_dim)
        self.action_std = ActionStandardizer(self.block_dim)
        self.action_encoder = OfficialActionEmbedder(self.block_dim, self.cfg.latent_dim, mlp_scale=2)
        self.predictor = OfficialAdaLNARPredictor(
            self.cfg.latent_dim,
            history_size=self.cfg.history_size,
            hidden_dim=self.cfg.hidden_dim,
            depth=self.cfg.predictor_depth,
            heads=self.cfg.predictor_heads,
            mlp_dim=2 * self.cfg.hidden_dim,
            pred_proj_norm=self.cfg.projector_norm,
            predict_residual=False,
        )
        self.sigreg = OfficialSIGReg(knots=self.cfg.sigreg_knots, num_proj=self.cfg.sigreg_num_proj)

    def encode(
        self,
        obs: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.modality == "rgb":
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
            rgb_chw = normalize_rgb_tensor(obs, device=dev, dtype=dt)
            if rgb_chw.ndim == 5:
                bsz, t_len, ch, h_im, w_im = rgb_chw.shape
                flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_im, w_im)
                p_flat = proprio.to(dev, dt).reshape(bsz * t_len, -1) if proprio is not None else None
                h = self.encoder(flat_rgb, p_flat)
                z = self.projector(h)
                return h.view(bsz, t_len, -1), z.view(bsz, t_len, -1)
            p_flat = proprio.to(dev, dt).reshape(rgb_chw.size(0), -1) if proprio is not None else None
            h = self.encoder(rgb_chw, p_flat)
            return h, self.projector(h)
        orig_shape = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        h = self.encoder(flat)
        z = self.projector(h)
        return h.view(*orig_shape, -1), z.view(*orig_shape, -1)

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Exact LeWM loss: ``MSE(pred_emb, tgt_emb) + lambd * SIGReg(emb.transpose(0, 1))``."""
        h_seq, z_seq = self.encode(obs_seq, proprio_seq)
        hs = min(self.cfg.history_size, z_seq.size(1) - 1)
        ctx_emb = z_seq[:, :hs]
        tgt_emb = z_seq[:, 1 : hs + 1]  # official LeWM: NOT detached!
        act_norm = self.action_std.normalize(act_seq[:, :hs])
        pred_emb = self.predictor(ctx_emb, self.action_encoder(act_norm))
        pred_loss = (pred_emb - tgt_emb).square().mean()
        sigreg_loss = self.sigreg(z_seq.transpose(0, 1))
        total = pred_loss + float(self.cfg.w_sigreg) * sigreg_loss
        return total, {
            "loss": float(total.detach()),
            "pred_loss": float(pred_loss.detach()),
            "sigreg_loss": float(sigreg_loss.detach()),
            "eff_rank_h": effective_rank(h_seq.detach().reshape(-1, h_seq.size(-1))),
            "eff_rank_z": effective_rank(z_seq.detach().reshape(-1, z_seq.size(-1))),
        }

    @torch.no_grad()
    def rollout_candidates(
        self,
        z_hist: torch.Tensor,
        past_norm_actions: torch.Tensor,
        cand_norm_actions: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_s, horiz, _ = cand_norm_actions.shape
        hs = self.cfg.history_size
        z_cur = z_hist.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, z_hist.size(1), -1)
        if past_norm_actions.size(1) > 0:
            a_cur = past_norm_actions.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, past_norm_actions.size(1), -1)
        else:
            a_cur = cand_norm_actions.new_empty(bsz * n_s, 0, self.block_dim)
        c_flat = cand_norm_actions.reshape(bsz * n_s, horiz, self.block_dim)
        preds = []
        for h_i in range(horiz):
            a_cat = torch.cat([a_cur, c_flat[:, h_i : h_i + 1]], dim=1)
            win = min(hs, z_cur.size(1), a_cat.size(1))
            a_win = a_cat[:, -win:]
            z_win = z_cur[:, -win:]
            z_nxt = self.predictor(z_win, self.action_encoder(a_win))[:, -1:]
            preds.append(z_nxt)
            z_cur = torch.cat([z_cur, z_nxt], dim=1)[:, -hs:]
            a_cur = a_win[:, -(hs - 1) :] if hs > 1 else a_cur[:, :0]
        return torch.cat(preds, dim=1).view(bsz, n_s, horiz, -1)

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_hist: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        past_actions: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Official LeWM terminal-only L2 Pure-CEM planning."""
        horiz = int(horizon or self.cfg.plan_horizon)
        past_n = (
            self.action_std.normalize(past_actions)
            if past_actions is not None and past_actions.size(1) > 0
            else z_hist.new_empty(z_hist.size(0), 0, self.block_dim)
        )
        zg_det = z_goal.detach()

        def cost_fn(cands_norm: torch.Tensor) -> torch.Tensor:
            pred = self.rollout_candidates(z_hist, past_n, cands_norm)
            return ((pred[:, :, -1] - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        plan_n, _, stats = official_pure_cem_solve(
            z_hist.size(0),
            horiz,
            self.block_dim,
            cost_fn,
            num_samples=self.cfg.cem_samples,
            n_steps=self.cfg.cem_steps,
            topk=self.cfg.cem_topk,
            var_scale=self.cfg.cem_var_scale,
            action_bounds=None,
            return_mean=True,
            device=z_hist.device,
            dtype=z_hist.dtype,
            seed=seed,
        )
        return self.action_std.denormalize(plan_n).clamp(-1.0, 1.0), stats


class OfficialVJEPA2ACModel(nn.Module):
    """Official-aligned V-JEPA 2-AC reference (`Usedcode/JEPA/vjepa2/app/vjepa_droid/`).

    Faithfully implements:
    - Frozen (or EMA-pretrained) encoder with ``F.layer_norm`` on latent outputs (zero reg coeff).
    - Block-causal action/state-interleaved ``ACPredictor`` (prepends ``[a_t, s_t]`` cond tokens
      to each frame token, strips cond tokens -> ``LN -> proj -> F.layer_norm``).
    - L1 ``jloss`` (teacher-forced) + ``sloss`` (``auto_steps=2`` autoregressive rollout).
    - Zero-shot goal-reaching CEM with **terminal-only L1** cost, EMA momentum, returning mean.
    """

    def __init__(
        self,
        cfg: OfficialWorldModelConfig,
        *,
        state_cond_dim: int = 4,
        auto_steps: int = 2,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.state_cond_dim = int(state_cond_dim)
        self.auto_steps = int(max(1, auto_steps))
        self.freeze_encoder = bool(freeze_encoder)
        self.encoder, self.projector = _build_backbone_pair(self.cfg, encoder=encoder, projector=projector)
        if self.freeze_encoder:
            for p in (*self.encoder.parameters(), *self.projector.parameters()):
                p.requires_grad_(False)

        d_p = int(self.cfg.hidden_dim)
        self.vis_in = nn.Linear(self.cfg.latent_dim, d_p)
        self.act_in = nn.Linear(self.cfg.action_dim, d_p)
        self.state_in = nn.Linear(max(1, self.state_cond_dim), d_p)
        self.time_pos = nn.Parameter(torch.randn(1, 32, d_p) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_p,
            nhead=max(1, self.cfg.predictor_heads),
            dim_feedforward=2 * d_p,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ac_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=max(1, self.cfg.predictor_depth), enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_p)
        self.out_proj = nn.Linear(d_p, self.cfg.latent_dim)

    def encode_frozen(self, obs: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode observations under frozen encoder + ``F.layer_norm`` (`vjepa2/app/vjepa_droid/train.py`)."""
        ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with ctx:
            if self.cfg.modality == "rgb":
                dev = next(self.parameters()).device
                dt = next(self.parameters()).dtype
                rgb_chw = normalize_rgb_tensor(obs, device=dev, dtype=dt)
                if rgb_chw.ndim == 5:
                    bsz, t_len, ch, h_im, w_im = rgb_chw.shape
                    p_f = proprio.to(dev, dt).reshape(bsz * t_len, -1) if proprio is not None else None
                    z = self.projector(self.encoder(rgb_chw.reshape(bsz * t_len, ch, h_im, w_im), p_f))
                    z = z.view(bsz, t_len, -1)
                else:
                    p_f = proprio.to(dev, dt).reshape(rgb_chw.size(0), -1) if proprio is not None else None
                    z = self.projector(self.encoder(rgb_chw, p_f))
            else:
                orig = obs.shape[:-1]
                z = self.projector(self.encoder(obs.reshape(-1, obs.shape[-1]))).view(*orig, -1)
            return F.layer_norm(z, (z.size(-1),))

    def predict_interleaved(
        self,
        z_seq: torch.Tensor,
        act_seq: torch.Tensor,
        state_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Interleave ``[a_t, s_t, z_t]`` per frame with block-causal attention -> next ``z_hat``."""
        bsz, t_len, _ = z_seq.shape
        dev, dt = z_seq.device, z_seq.dtype
        if state_seq is None:
            s_in = torch.zeros(bsz, t_len, max(1, self.state_cond_dim), device=dev, dtype=dt)
        else:
            s_in = state_seq[:, :t_len, : max(1, self.state_cond_dim)]
            if s_in.size(-1) < max(1, self.state_cond_dim):
                s_in = F.pad(s_in, (0, max(1, self.state_cond_dim) - s_in.size(-1)))
        pos = self.time_pos[:, :t_len]
        tok_a = self.act_in(act_seq[:, :t_len]) + pos
        tok_s = self.state_in(s_in) + pos
        tok_z = self.vis_in(z_seq) + pos
        # Interleave [B, T, 3, d_p] -> [B, 3*T, d_p]
        inter = torch.stack([tok_a, tok_s, tok_z], dim=2).reshape(bsz, 3 * t_len, -1)
        # Block-causal mask: frame t1 attends to all tokens in frames t2 <= t1
        f_idx = torch.arange(3 * t_len, device=dev) // 3
        mask = torch.zeros(3 * t_len, 3 * t_len, device=dev, dtype=dt)
        mask.masked_fill_(f_idx.unsqueeze(0) > f_idx.unsqueeze(1), float("-inf"))
        out = self.ac_transformer(inter, mask=mask).view(bsz, t_len, 3, -1)
        vis_out = self.out_proj(self.out_norm(out[:, :, 2, :]))
        return F.layer_norm(vis_out, (vis_out.size(-1),))

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        state_seq: Optional[torch.Tensor] = None,
        proprio_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Official V-JEPA 2-AC loss: L1 ``jloss`` (TF) + L1 ``sloss`` (``auto_steps`` AR rollout)."""
        z_all = self.encode_frozen(obs_seq, proprio_seq)
        t_trans = z_all.size(1) - 1
        # 1) Teacher-forced 1-step loss (jloss)
        pred_tf = self.predict_interleaved(z_all[:, :-1], act_seq[:, :t_trans], state_seq)
        jloss = (pred_tf - z_all[:, 1:]).abs().mean()
        # 2) Autoregressive rollout loss (sloss) over auto_steps
        ar_steps = min(self.auto_steps, t_trans)
        z_ar = z_all[:, :1]
        sloss_terms = []
        for s_i in range(ar_steps):
            s_slice = state_seq[:, : s_i + 1] if state_seq is not None else None
            z_next = self.predict_interleaved(z_ar, act_seq[:, : s_i + 1], s_slice)[:, -1:]
            sloss_terms.append((z_next[:, 0] - z_all[:, s_i + 1]).abs().mean())
            z_ar = torch.cat([z_ar, z_next], dim=1)
        sloss = torch.stack(sloss_terms).mean()
        total = jloss + sloss
        return total, {
            "loss": float(total.detach()),
            "jloss_l1": float(jloss.detach()),
            "sloss_l1": float(sloss.detach()),
            "eff_rank_z": effective_rank(z_all.detach().reshape(-1, z_all.size(-1))),
        }

    @torch.no_grad()
    def act_cem(
        self,
        z_hist: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        state_hist: Optional[torch.Tensor] = None,
        horizon: int = 2,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Official V-JEPA 2-AC terminal-only L1 CEM planning."""
        bsz = z_hist.size(0)
        zg_det = z_goal.detach()

        def l1_cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            z_cur = z_hist.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, z_hist.size(1), -1)
            s_cur = (
                state_hist.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, state_hist.size(1), -1)
                if state_hist is not None
                else None
            )
            c_flat = cands.reshape(bsz * n_s, horizon, self.cfg.action_dim)
            for h_i in range(horizon):
                t_c = z_cur.size(1)
                a_in = c_flat[:, : h_i + 1]
                if a_in.size(1) < t_c:
                    a_in = F.pad(a_in, (0, 0, t_c - a_in.size(1), 0))
                z_nxt = self.predict_interleaved(z_cur, a_in[:, -t_c:], s_cur)[:, -1:]
                z_cur = torch.cat([z_cur, z_nxt], dim=1)[:, -8:]
                if s_cur is not None:
                    s_cur = torch.cat([s_cur, s_cur[:, -1:]], dim=1)[:, -8:]
            z_fin = z_cur[:, -1].view(bsz, n_s, -1)
            return (z_fin - zg_det.unsqueeze(1)).abs().mean(dim=-1)

        return official_vjepa2_ac_cem_solve(
            bsz,
            horizon,
            self.cfg.action_dim,
            l1_cost_fn,
            num_samples=self.cfg.cem_samples,
            n_steps=self.cfg.cem_steps,
            topk=min(10, self.cfg.cem_topk),
            device=z_hist.device,
            dtype=z_hist.dtype,
            seed=seed,
        )


def apply_memjepa_suffix_erasure(
    z_seq: torch.Tensor,
    *,
    k_vis: int = 2,
    p_full: float = 0.5,
    rng: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official MemJEPA contiguous suffix erasure (`MemJEPA.pdf` App. A/B, Table 2).

    With prob ``p_full`` the clip stays fully visible; with prob ``1 - p_full`` all frames
    ``t >= k_vis`` are erased from the input (targets remain CLEAN!).
    Returns ``(z_erased [B, T, D], visible_mask [B, T])``.
    """
    bsz, t_len, _ = z_seq.shape
    mask = torch.ones(bsz, t_len, device=z_seq.device, dtype=z_seq.dtype)
    if t_len > k_vis and p_full < 1.0:
        u = torch.rand(bsz, generator=rng, device=z_seq.device)
        erase_ep = u >= float(p_full)
        mask[erase_ep, int(k_vis) :] = 0.0
    return z_seq * mask.unsqueeze(-1), mask


def generate_counterfactual_action_branches(
    actions: np.ndarray,
    *,
    rho: float = 0.9,
    sigma_scale: float = 0.1,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official MemJEPA counterfactual action branch generator (`MemJEPA.pdf` App. G).

    Given ``actions [N_ep, T, A]``, produces 2 AR(1) near-factual branches
    (``eta_t = rho * eta_{t-1} + sqrt(1-rho^2) * sigma * eps_t``) and 1 donor branch
    drawn from another episode.
    """
    rng = np.random.default_rng(int(seed))
    n_ep, t_len, a_dim = actions.shape
    a_std = np.std(actions.reshape(-1, a_dim), axis=0, keepdims=True)
    sigma = float(sigma_scale) * np.maximum(a_std, 1e-3)
    innov_scale = math.sqrt(max(1.0 - float(rho) ** 2, 1e-8))

    def _ar1_branch() -> np.ndarray:
        eta = np.zeros_like(actions, dtype=np.float32)
        for t in range(t_len):
            eps = rng.normal(0.0, 1.0, size=(n_ep, a_dim)).astype(np.float32)
            prev = eta[:, t - 1] if t > 0 else 0.0
            eta[:, t] = float(rho) * prev + innov_scale * sigma * eps
        return np.clip(actions + eta, -1.0, 1.0).astype(np.float32)

    cf1 = _ar1_branch()
    cf2 = _ar1_branch()
    perm = np.roll(np.arange(n_ep), shift=max(1, n_ep // 2)) if n_ep > 1 else np.arange(n_ep)
    donor = actions[perm].copy()
    return cf1, cf2, donor


class OfficialMemJEPARSSMModel(nn.Module):
    """Official-aligned MemJEPA Latent RSSM (`MemJEPA.pdf` §§1-2, App. B/G, Table 2).

    PlaNet/Dreamer RSSM operating in frozen (or jointly regularized) latent space:
    - ``h_t = GRU(h_{t-1}, [s_{t-1}; a_{t-1}])``
    - Prior ``p(s_t | h_t) = N(mu_p, sigma_p^2)``
    - Posterior ``q(s_t | h_t, z_tilde_t) = N(mu_q, sigma_q^2)``
    - Latent decoder ``D(h_t, s_t) -> z_hat_t`` predicting CLEAN ``sg(z_t)``
    - Balanced KL with DreamerV2 ``alpha=0.8`` and DreamerV3 free bits ``tau=1.0 nat``.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        *,
        deter_dim: int = 32,
        stoch_dim: int = 16,
        hidden_dim: int = 64,
        kl_alpha: float = 0.8,
        free_bits: float = 1.0,
        min_std: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.deter_dim = int(deter_dim)
        self.stoch_dim = int(stoch_dim)
        self.kl_alpha = float(kl_alpha)
        self.free_bits = float(free_bits)
        self.min_std = float(min_std)

        self.gru = nn.GRUCell(self.stoch_dim + self.action_dim, self.deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(self.deter_dim, int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), 2 * self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(self.deter_dim + self.latent_dim, int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), 2 * self.stoch_dim),
        )
        self.latent_decoder = nn.Sequential(
            nn.Linear(self.deter_dim + self.stoch_dim, int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), self.latent_dim),
        )

    def _dist_params(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_s = raw.chunk(2, dim=-1)
        std = F.softplus(log_s) + self.min_std
        return mu, std

    @staticmethod
    def _kl_diag_gaussian(
        mu_q: torch.Tensor, std_q: torch.Tensor, mu_p: torch.Tensor, std_p: torch.Tensor
    ) -> torch.Tensor:
        var_q = std_q.square()
        var_p = std_p.square()
        kl_elem = torch.log(std_p / std_q) + (var_q + (mu_q - mu_p).square()) / (2.0 * var_p) - 0.5
        return kl_elem.sum(dim=-1)  # nats per step [B]

    def init_belief(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.deter_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, self.stoch_dim, device=device, dtype=dtype),
        )

    def observe_step(
        self,
        h_prev: torch.Tensor,
        s_prev: torch.Tensor,
        prev_action: torch.Tensor,
        z_tilde: torch.Tensor,
        *,
        sample: bool = True,
    ) -> Dict[str, torch.Tensor]:
        h_t = self.gru(torch.cat([s_prev, prev_action], dim=-1), h_prev)
        mu_p, std_p = self._dist_params(self.prior_net(h_t))
        mu_q, std_q = self._dist_params(self.post_net(torch.cat([h_t, z_tilde], dim=-1)))
        s_t = (mu_q + std_q * torch.randn_like(std_q)) if sample else mu_q
        z_hat = self.latent_decoder(torch.cat([h_t, s_t], dim=-1))
        return {
            "h": h_t,
            "s": s_t,
            "mu_p": mu_p,
            "std_p": std_p,
            "mu_q": mu_q,
            "std_q": std_q,
            "z_hat": z_hat,
        }

    def imagine_step(self, h_prev: torch.Tensor, s_prev: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior-mean deterministic imagination step (`MemJEPA.pdf` App. G)."""
        h_t = self.gru(torch.cat([s_prev, action], dim=-1), h_prev)
        mu_p, _ = self._dist_params(self.prior_net(h_t))
        z_hat = self.latent_decoder(torch.cat([h_t, mu_p], dim=-1))
        return h_t, mu_p, z_hat

    def compute_loss(
        self,
        z_clean: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        z_erased: Optional[torch.Tensor] = None,
        k_vis: int = 2,
        p_full: float = 0.5,
        kl_weight: float = 1.0,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Exact MemJEPA RSSM loss on clean targets ``sg(z_clean)`` with DreamerV2/V3 KL balancing."""
        bsz, t_len, _ = z_clean.shape
        dev, dt = z_clean.device, z_clean.dtype
        z_in = z_erased if z_erased is not None else apply_memjepa_suffix_erasure(z_clean, k_vis=k_vis, p_full=p_full, rng=rng)[0]
        h, s = self.init_belief(bsz, dev, dt)
        pa0 = torch.zeros(bsz, self.action_dim, device=dev, dtype=dt)

        rec_losses, kl_losses = [], []
        for t in range(t_len):
            pa = pa0 if t == 0 else act_seq[:, t - 1]
            step_out = self.observe_step(h, s, pa, z_in[:, t], sample=self.training)
            h, s = step_out["h"], step_out["s"]
            rec_losses.append(F.mse_loss(step_out["z_hat"], z_clean[:, t].detach()))
            kl_prior = self._kl_diag_gaussian(
                step_out["mu_q"].detach(), step_out["std_q"].detach(), step_out["mu_p"], step_out["std_p"]
            ).clamp_min(self.free_bits).mean()
            kl_post = self._kl_diag_gaussian(
                step_out["mu_q"], step_out["std_q"], step_out["mu_p"].detach(), step_out["std_p"].detach()
            ).clamp_min(self.free_bits).mean()
            kl_losses.append(self.kl_alpha * kl_prior + (1.0 - self.kl_alpha) * kl_post)

        loss_rec = torch.stack(rec_losses).mean()
        loss_kl = torch.stack(kl_losses).mean()
        total = loss_rec + float(kl_weight) * loss_kl
        return total, {
            "loss": float(total.detach()),
            "loss_rec": float(loss_rec.detach()),
            "loss_kl": float(loss_kl.detach()),
        }

    @torch.no_grad()
    def act_cem(
        self,
        h_cur: torch.Tensor,
        s_cur: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        horizon: int = 5,
        num_samples: int = 256,
        n_steps: int = 8,
        topk: int = 30,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """PlaNet-style CEM rolling candidate copies ``(h_k, s_k)`` via prior mean."""
        bsz = h_cur.size(0)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            hk = h_cur.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            sk = s_cur.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            z_fin = zg_det.new_zeros(bsz * n_s, self.latent_dim)
            for j in range(horizon):
                aj = cands[:, :, j, :].reshape(bsz * n_s, -1)
                hk, sk, z_fin = self.imagine_step(hk, sk, aj)
            return ((z_fin.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        plan, _, stats = official_pure_cem_solve(
            bsz,
            horizon,
            self.action_dim,
            cost_fn,
            num_samples=num_samples,
            n_steps=n_steps,
            topk=topk,
            action_bounds=(-1.0, 1.0),
            return_mean=True,
            device=h_cur.device,
            dtype=h_cur.dtype,
            seed=seed,
        )
        return plan, stats


# ---------------------------------------------------------------------------
# 5. Official Test-Time Adaptation & Dynamics Calibration Baselines
#    (Persistent-Replay Predictor-TTT, JEPA-TTT §14.1 Action-Correction MLP,
#     and Plain OLS System-ID — ALL operating on ANY single frozen checkpoint!)
# ---------------------------------------------------------------------------


def _infer_model_dims(model: Any) -> Tuple[int, int, int]:
    """Infer ``(latent_dim, action_dim, mem_dim)`` across any v2/v3/v4/official world model."""
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        z_dim = int(getattr(cfg, "latent_dim", 16))
        a_dim = int(getattr(cfg, "action_dim", 2))
        m_dim = int(getattr(cfg, "mem_dim", getattr(cfg, "state_dim", 0)))
        return z_dim, a_dim, m_dim
    rec = getattr(model, "recipe", None)
    if rec is not None:
        return int(rec.latent_dim), int(rec.action_dim), int(getattr(rec, "state_dim", 0))
    return 16, 2, 0


def _encode_any_obs(model: Any, obs: torch.Tensor) -> torch.Tensor:
    """Encode state observations into latent ``z`` across all MQR / SOTA / Official models."""
    if hasattr(model, "encode_obs"):
        out = model.encode_obs(obs)
        return out[1] if isinstance(out, tuple) else out
    if hasattr(model, "encode"):
        out = model.encode(obs)
        return out[1] if isinstance(out, tuple) else out
    raise TypeError(f"Unsupported model for encoding: {type(model)}")


def _default_mem_and_dyn(
    model: Any,
    z_t: torch.Tensor,
    *,
    mem: Optional[torch.Tensor] = None,
    h_dyn: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build canonical nominal ``(mem, h_dyn)`` matching ``MQRJEPAGrowWorldModel`` & ``MQRJEPAZero*``."""
    bsz = z_t.size(0)
    dev, dt = z_t.device, z_t.dtype
    _, _, m_dim = _infer_model_dims(model)

    if mem is not None:
        m_in = mem
    elif hasattr(model, "rings") and hasattr(model, "aggregate_memory"):
        h_rings = [r.init_state(bsz, device=dev, dtype=dt) for r in model.rings]
        m_in, _, _ = model.aggregate_memory(h_rings, z_t, torch.zeros_like(z_t))
    elif hasattr(model, "belief_ring"):
        m_in = model.belief_ring.init_state(bsz, device=dev, dtype=dt)
    else:
        m_in = z_t.new_zeros(bsz, max(0, m_dim))

    hd_in = h_dyn
    if hd_in is None and hasattr(model, "surprise_ring"):
        hd_in = model.surprise_ring.init_state(bsz, device=dev, dtype=dt)
    return m_in, hd_in


def _predict_next_any_model(
    model: Any,
    z_t: torch.Tensor,
    action: torch.Tensor,
    *,
    mem: Optional[torch.Tensor] = None,
    h_dyn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Uniform 1-step forward prediction ``P_phi(z_t, [mem], action) -> z_hat_{t+1}``."""
    if isinstance(model, (OfficialINTACTModel, OfficialLeWMModel)):
        a_norm = model.action_std.normalize(action)
        return model.predictor(z_t.unsqueeze(1), model.action_encoder(a_norm.unsqueeze(1)))[:, 0]
    if hasattr(model, "predict_next"):
        m_in, _ = _default_mem_and_dyn(model, z_t, mem=mem, h_dyn=h_dyn)
        try:
            return model.predict_next(z_t, m_in, action)
        except TypeError:
            return model.predict_next(z_t, action)
    raise TypeError(f"Model {type(model)} lacks predict_next")


def _act_direct_any_model(
    model: Any,
    z_t: torch.Tensor,
    z_goal: torch.Tensor,
    prev_action: torch.Tensor,
    *,
    mem: Optional[torch.Tensor] = None,
    h_dyn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Uniform direct action query across MQR-Grow, MQR-Zero, SOTA v2, UnifiedParity & Official INTACT."""
    if isinstance(model, OfficialINTACTModel):
        return model.act_direct_plan(z_t.unsqueeze(1), z_goal, prev_action, horizon=1)[:, 0]
    if hasattr(model, "act_direct"):
        m_in, hd_in = _default_mem_and_dyn(model, z_t, mem=mem, h_dyn=h_dyn)
        if hd_in is not None:
            try:
                return model.act_direct(z_t, m_in, hd_in, z_goal, prev_action)
            except TypeError:
                pass
        try:
            return model.act_direct(z_t, m_in, z_goal, prev_action)
        except TypeError:
            return model.act_direct(z_t, z_goal, prev_action)
    return torch.zeros_like(prev_action)


def _extract_unlabeled_tensors(
    batch: Union[Dict[str, Any], Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Normalize either a dict or ``UnlabeledRolloutBatch`` into contiguous float32 tensors."""
    if isinstance(batch, dict):
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
        act = torch.as_tensor(batch["action"], dtype=torch.float32, device=device)
        nxt = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=device)
        ep_idx = torch.as_tensor(
            batch.get("ep_idx", np.zeros(obs.size(0), dtype=np.int64)), dtype=torch.long, device=device
        )
    else:
        obs = torch.as_tensor(getattr(batch, "obs"), dtype=torch.float32, device=device)
        act = torch.as_tensor(getattr(batch, "action"), dtype=torch.float32, device=device)
        nxt = torch.as_tensor(getattr(batch, "next_obs"), dtype=torch.float32, device=device)
        ep_idx = torch.as_tensor(
            getattr(batch, "ep_idx", np.zeros(obs.size(0), dtype=np.int64)), dtype=torch.long, device=device
        )
    return {"obs": obs, "action": act, "next_obs": nxt, "ep_idx": ep_idx}


def _collect_predictor_modules(model: nn.Module) -> List[nn.Module]:
    """Select strictly the official JEPA-TTT predictor modules (encoder/projector/actor frozen!)."""
    mods: List[nn.Module] = []
    for name in ("action_encoder", "predictor", "pred_proj"):
        sub = getattr(model, name, None)
        if isinstance(sub, nn.Module):
            mods.append(sub)
    if not mods:
        raise ValueError(f"Could not find predictor modules on {type(model)}")
    return mods


@dataclass
class PersistentTTTConfig:
    """Hyperparameters matching official JEPA-TTT (`JEPA-TTT.pdf` Table A1 & `src/experiment.py`)."""

    lr: float = 5e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    context_len: int = 3
    replay_batch_size: int = 64
    max_replay_windows: int = 16384
    # Exp 2 batch-calibration settings (equal budget / K_unlab)
    batch_lr: float = 2e-3
    batch_steps: int = 60
    # Planning defaults
    plan_horizon: int = 3
    guarded_samples: int = 64
    guarded_steps: int = 3
    guarded_topk: int = 12
    guarded_var_scale: float = 0.25
    cem_samples: int = 192
    cem_steps: int = 5
    cem_topk: int = 24


class OfficialPersistentReplayPredictorTTT:
    """Official-aligned Persistent-Replay Predictor-TTT + Guarded/CEM (`JEPA-TTT.pdf` §§3.2-3.4).

    Faithfully enforces every official contract:
    1. Freezes ``encoder``, ``projector``, ``action_operator``, ``memory``, and ``reward_head``.
    2. Updates ONLY ``(action_encoder, predictor, pred_proj)`` kept strictly in **``eval()`` mode**
       so BatchNorm running statistics and dropout remain frozen.
    3. Maintains persistent dense sliding-window replay buffer ``Q`` and persistent ``AdamW``
       optimizer state across episodes (1 update per ``replay_batch_size`` new dense windows).
    4. Teacher-forced causal latent MSE (NO SIGReg, NO L2 anchor).
    5. Works on ANY frozen world model checkpoint (`MQRJEPAGrowWorldModel`, `MQRJEPAZeroV3WorldModel`,
       `OfficialINTACTModel`, `OfficialLeWMModel`, `UnifiedParityWorldModel`, `SOTABaselineV2Model`).
    """

    def __init__(
        self,
        base_model: nn.Module,
        cfg: Optional[PersistentTTTConfig] = None,
        *,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = copy.deepcopy(cfg) if cfg is not None else PersistentTTTConfig()
        self.device = torch.device(device)
        self.model = copy.deepcopy(base_model).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.trainable_modules = _collect_predictor_modules(self.model)
        self.params: List[nn.Parameter] = []
        seen_ids = set()
        for mod in self.trainable_modules:
            for p in mod.parameters():
                if id(p) not in seen_ids:
                    p.requires_grad_(True)
                    self.params.append(p)
                    seen_ids.add(id(p))

        self.z_dim, self.action_dim, self.mem_dim = _infer_model_dims(self.model)
        self.optimizer = torch.optim.AdamW(
            self.params, lr=float(self.cfg.lr), weight_decay=float(self.cfg.weight_decay)
        )
        self.rng = np.random.default_rng(int(seed))
        self.replay_z: deque[torch.Tensor] = deque(maxlen=self.cfg.max_replay_windows)
        self.replay_a: deque[torch.Tensor] = deque(maxlen=self.cfg.max_replay_windows)
        self.replay_zn: deque[torch.Tensor] = deque(maxlen=self.cfg.max_replay_windows)
        self.dense_window_count: int = 0
        self.updates: int = 0
        self.losses: List[float] = []

    def _step_on_batch(
        self,
        z_b: torch.Tensor,
        a_b: torch.Tensor,
        zn_b: torch.Tensor,
        *,
        opt: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        # Official eval()-mode constraint during TTT updates!
        self.model.eval()
        use_opt = opt if opt is not None else self.optimizer
        use_opt.zero_grad(set_to_none=True)
        if z_b.ndim == 3 and isinstance(self.model, (OfficialINTACTModel, OfficialLeWMModel)):
            a_norm = self.model.action_std.normalize(a_b)
            pred = self.model.predictor(z_b, self.model.action_encoder(a_norm))
            loss = (pred.float() - zn_b.detach().float()).square().mean()
        else:
            zf = z_b.reshape(-1, z_b.size(-1))
            af = a_b.reshape(-1, a_b.size(-1))
            znf = zn_b.reshape(-1, zn_b.size(-1)).detach()
            pred = _predict_next_any_model(self.model, zf, af)
            loss = (pred.float() - znf.float()).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, float(self.cfg.grad_clip))
        use_opt.step()
        val = float(loss.detach().item())
        self.updates += 1
        self.losses.append(val)
        return val

    def observe_trajectory(
        self,
        obs_traj: Union[np.ndarray, torch.Tensor],
        act_traj: Union[np.ndarray, torch.Tensor],
        *,
        next_obs_traj: Optional[Union[np.ndarray, torch.Tensor]] = None,
        allow_cold_start_update: bool = False,
    ) -> Dict[str, float]:
        """Stream a trajectory into persistent replay ``Q`` and run scheduled official TTT step(s)."""
        obs_t = torch.as_tensor(obs_traj, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_traj, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            z_o = _encode_any_obs(self.model, obs_t)
            if next_obs_traj is not None:
                nxt_t = torch.as_tensor(next_obs_traj, dtype=torch.float32, device=self.device)
                z_n = _encode_any_obs(self.model, nxt_t)
                n_trans = min(z_o.size(0), act_t.size(0), z_n.size(0))
                z_o, act_t, z_n = z_o[:n_trans], act_t[:n_trans], z_n[:n_trans]
            else:
                n_trans = min(z_o.size(0) - 1, act_t.size(0))
                z_n = z_o[1 : n_trans + 1]
                z_o = z_o[:n_trans]
                act_t = act_t[:n_trans]

        c_len = int(self.cfg.context_len) if isinstance(self.model, (OfficialINTACTModel, OfficialLeWMModel)) else 1
        added = 0
        if c_len <= 1:
            for i in range(n_trans):
                self.replay_z.append(z_o[i].detach())
                self.replay_a.append(act_t[i].detach())
                self.replay_zn.append(z_n[i].detach())
                added += 1
        else:
            for i in range(max(0, n_trans - c_len + 1)):
                self.replay_z.append(z_o[i : i + c_len].detach())
                self.replay_a.append(act_t[i : i + c_len].detach())
                self.replay_zn.append(z_n[i : i + c_len].detach())
                added += 1
        self.dense_window_count += added

        bsz = int(self.cfg.replay_batch_size)
        ran_updates = 0
        last_loss = 0.0
        # Official rate: 1 step per replay_batch_size dense windows (or cold-start fallback)
        if len(self.replay_z) >= bsz and self.updates < self.dense_window_count // bsz:
            ix = self.rng.choice(len(self.replay_z), size=bsz, replace=False)
            zb = torch.stack([self.replay_z[int(j)] for j in ix], dim=0)
            ab = torch.stack([self.replay_a[int(j)] for j in ix], dim=0)
            znb = torch.stack([self.replay_zn[int(j)] for j in ix], dim=0)
            last_loss = self._step_on_batch(zb, ab, znb)
            ran_updates = 1
        elif allow_cold_start_update and len(self.replay_z) > 0:
            k_pick = min(bsz, len(self.replay_z))
            ix = self.rng.choice(len(self.replay_z), size=k_pick, replace=False)
            zb = torch.stack([self.replay_z[int(j)] for j in ix], dim=0)
            ab = torch.stack([self.replay_a[int(j)] for j in ix], dim=0)
            znb = torch.stack([self.replay_zn[int(j)] for j in ix], dim=0)
            last_loss = self._step_on_batch(zb, ab, znb)
            ran_updates = 1

        return {
            "added_windows": float(added),
            "replay_size": float(len(self.replay_z)),
            "ran_updates": float(ran_updates),
            "total_updates": float(self.updates),
            "last_loss": last_loss,
        }

    def fit_unlabeled_batch(
        self,
        unlabeled_batch: Union[Dict[str, Any], Any],
        *,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        max_wall_ms: Optional[float] = None,
    ) -> Dict[str, float]:
        """Single-variable batch calibration on ``K_unlab`` unlabeled rollouts (for Experiment 2)."""
        t0 = time.perf_counter()
        data = _extract_unlabeled_tensors(unlabeled_batch, self.device)
        if data["obs"].size(0) == 0:
            return {"elapsed_ms": 0.0, "steps": 0.0, "final_loss": 0.0}

        # Populate persistent replay buffer cleanly by episode
        ep_ids = data["ep_idx"].cpu().numpy()
        for eid in np.unique(ep_ids):
            mask = torch.as_tensor(ep_ids == eid, device=self.device)
            self.observe_trajectory(
                data["obs"][mask], data["action"][mask], next_obs_traj=data["next_obs"][mask]
            )

        n_steps = int(steps if steps is not None else self.cfg.batch_steps)
        use_lr = float(lr if lr is not None else self.cfg.batch_lr)
        opt = torch.optim.AdamW(self.params, lr=use_lr, weight_decay=float(self.cfg.weight_decay))

        buf_len = len(self.replay_z)
        bsz = min(int(self.cfg.replay_batch_size), buf_len)
        last_loss = 0.0
        done_steps = 0
        for _ in range(max(1, n_steps)):
            if max_wall_ms is not None and (time.perf_counter() - t0) * 1000.0 >= float(max_wall_ms):
                break
            ix = self.rng.choice(buf_len, size=bsz, replace=False) if bsz < buf_len else np.arange(buf_len)
            zb = torch.stack([self.replay_z[int(j)] for j in ix], dim=0)
            ab = torch.stack([self.replay_a[int(j)] for j in ix], dim=0)
            znb = torch.stack([self.replay_zn[int(j)] for j in ix], dim=0)
            last_loss = self._step_on_batch(zb, ab, znb, opt=opt)
            done_steps += 1

        return {
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "steps": float(done_steps),
            "replay_size": float(buf_len),
            "final_loss": last_loss,
            "trainable_params": float(sum(p.numel() for p in self.params)),
        }

    @torch.no_grad()
    def predict_next(self, z_t: torch.Tensor, action: torch.Tensor, *, mem: Optional[torch.Tensor] = None) -> torch.Tensor:
        return _predict_next_any_model(self.model, z_t, action, mem=mem)

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Guarded A planning using the TTT-adapted predictor around the frozen direct actor."""
        horiz = int(horizon or self.cfg.plan_horizon)
        bsz = z_t.size(0)
        # Build Direct reference plan rolling adapted predictor
        z_c = z_t
        pa_c = prev_action
        ref_list = []
        for _ in range(horiz):
            a_d = _act_direct_any_model(self.model, z_c, z_goal, pa_c, mem=mem).clamp(-1.0, 1.0)
            ref_list.append(a_d)
            z_c = self.predict_next(z_c, a_d, mem=mem)
            pa_c = a_d
        ref_plan = torch.stack(ref_list, dim=1)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            zc = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            mc = mem.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if mem is not None else None
            for h_i in range(horiz):
                zc = self.predict_next(zc, cands[:, :, h_i, :].reshape(bsz * n_s, -1), mem=mc)
            return ((zc.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        best_plan, _, _ = official_guarded_cem_solve(
            ref_plan,
            cost_fn,
            num_samples=self.cfg.guarded_samples,
            n_steps=self.cfg.guarded_steps,
            topk=self.cfg.guarded_topk,
            var_scale=self.cfg.guarded_var_scale,
            action_bounds=(-1.0, 1.0),
            seed=seed,
        )
        return best_plan[:, 0]

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        horiz = int(horizon or self.cfg.plan_horizon)
        bsz = z_t.size(0)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            zc = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            mc = mem.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if mem is not None else None
            for h_i in range(horiz):
                zc = self.predict_next(zc, cands[:, :, h_i, :].reshape(bsz * n_s, -1), mem=mc)
            return ((zc.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        plan, _, _ = official_pure_cem_solve(
            bsz,
            horiz,
            self.action_dim,
            cost_fn,
            num_samples=self.cfg.cem_samples,
            n_steps=self.cfg.cem_steps,
            topk=self.cfg.cem_topk,
            action_bounds=(-1.0, 1.0),
            return_mean=True,
            device=z_t.device,
            dtype=z_t.dtype,
            seed=seed,
        )
        return plan[:, 0]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "modules": [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in self.trainable_modules],
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "updates": self.updates,
            "dense_window_count": self.dense_window_count,
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        for mod, sd in zip(self.trainable_modules, snap["modules"]):
            mod.load_state_dict({k: v.to(self.device) for k, v in sd.items()})
        self.optimizer.load_state_dict(snap["optimizer"])
        self.updates = int(snap["updates"])
        self.dense_window_count = int(snap["dense_window_count"])

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.params))


class _Sec14CorrectionNet(nn.Module):
    """Exact JEPA-TTT Section 14.1 (= App. A8.1) Generic Action-Correction MLP (`experiments/v2/adapt.py:52-76`).

    ``Linear(d_z + C * block_dim, 128) -> SiLU -> Linear(128, 128) -> SiLU -> Linear(128, block_dim)``
    with **EXACT ZERO-INITIALIZED OUTPUT LAYER** so ``a_corr == a`` identically at init!
    """

    def __init__(self, latent_dim: int, block_dim: int, *, context_len: int = 3, width: int = 128) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.block_dim = int(block_dim)
        self.context_len = max(1, int(context_len))
        self.width = int(width)
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim + self.context_len * self.block_dim, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.block_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        """Causal correction on ``z [B, T, d_z]``, ``a [B, T, block_dim]`` -> ``a_corr [B, T, block_dim]``."""
        squeeze = z.ndim == 2
        if squeeze:
            z = z.unsqueeze(1)
            a = a.unsqueeze(1)
        t = a.size(1)
        m = mean.to(device=a.device, dtype=a.dtype)
        s = std.to(device=a.device, dtype=a.dtype)
        a_norm = (a - m) / s
        if self.context_len > 1:
            pad = F.pad(a_norm, (0, 0, self.context_len - 1, 0), value=0.0)
            hist = torch.cat([pad[:, i : i + t] for i in range(self.context_len)], dim=-1)
        else:
            hist = a_norm
        delta = self.net(torch.cat([z.float(), hist.float()], dim=-1)).to(dtype=a.dtype)
        a_corr = ((a_norm + delta) * s + m).clamp(-1.0, 1.0)
        return a_corr[:, 0] if squeeze else a_corr


class JEPATTTSec14ActionCorrectionMLP:
    """Official-aligned JEPA-TTT Section 14.1 Generic Action-Correction MLP baseline.

    Faithfully implements `JEPA-TTT.pdf` Appendix A8.1 (p.33) & `experiments/v2/adapt.py:52-99`:
    - **ENTIRE world model is frozen in ``eval()``** (zero weight drift verified!).
    - **ONLY** ``_Sec14CorrectionNet`` (zero-init output -> bit-exact ``0.0`` nominal identity
      at initialization) is trainable.
    - **CRITICAL official placement**: ``a_corr = Correction(z, a_hist)`` feeds into the **frozen
      predictor** during BOTH self-supervised TTT training AND Guarded/CEM planning, while the
      environment executes the raw planned action ``a``.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        context_len: int = 3,
        width: int = 128,
        lr: float = 5e-5,
        batch_lr: float = 2e-3,
        weight_decay: float = 1e-3,
        grad_clip: float = 1.0,
        replay_batch_size: int = 64,
        batch_steps: int = 60,
        plan_horizon: int = 3,
        guarded_samples: int = 64,
        guarded_steps: int = 3,
        guarded_topk: int = 12,
        guarded_var_scale: float = 0.25,
        cem_samples: int = 192,
        cem_steps: int = 5,
        cem_topk: int = 24,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = copy.deepcopy(base_model).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.z_dim, self.action_dim, self.mem_dim = _infer_model_dims(self.model)
        self.context_len = max(1, int(context_len))
        self.lr = float(lr)
        self.batch_lr = float(batch_lr)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.replay_batch_size = int(replay_batch_size)
        self.batch_steps = int(batch_steps)
        self.plan_horizon = int(plan_horizon)
        self.guarded_samples = int(guarded_samples)
        self.guarded_steps = int(guarded_steps)
        self.guarded_topk = int(guarded_topk)
        self.guarded_var_scale = float(guarded_var_scale)
        self.cem_samples = int(cem_samples)
        self.cem_steps = int(cem_steps)
        self.cem_topk = int(cem_topk)

        self.correction = _Sec14CorrectionNet(
            self.z_dim, self.action_dim, context_len=self.context_len, width=width
        ).to(self.device)
        self.act_mean = torch.zeros(self.action_dim, device=self.device, dtype=torch.float32)
        self.act_std = torch.ones(self.action_dim, device=self.device, dtype=torch.float32)
        self.optimizer = torch.optim.AdamW(
            self.correction.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.rng = np.random.default_rng(int(seed))
        self.replay_z: deque[torch.Tensor] = deque(maxlen=16384)
        self.replay_a: deque[torch.Tensor] = deque(maxlen=16384)
        self.replay_zn: deque[torch.Tensor] = deque(maxlen=16384)
        self.dense_window_count: int = 0
        self.updates: int = 0

    def forward_gauge(
        self,
        action: torch.Tensor,
        *,
        z_t: torch.Tensor,
        past_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map executed action ``[B, A]`` (or ``[B, T, A]``) to effective nominal action for ``P_phi``."""
        if action.ndim == 3:
            return self.correction(z_t, action, self.act_mean, self.act_std)
        if past_actions is not None and past_actions.size(1) > 0:
            hist = torch.cat([past_actions[:, -(self.context_len - 1) :], action.unsqueeze(1)], dim=1)
            z_seq = z_t.unsqueeze(1).expand(-1, hist.size(1), -1)
            return self.correction(z_seq, hist, self.act_mean, self.act_std)[:, -1]
        return self.correction(z_t, action, self.act_mean, self.act_std)

    def predict_next(
        self,
        z_t: torch.Tensor,
        action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        past_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_corr = self.forward_gauge(action, z_t=z_t, past_actions=past_actions)
        return _predict_next_any_model(self.model, z_t, a_corr, mem=mem)

    def _step_on_windows(
        self,
        z_w: torch.Tensor,
        a_w: torch.Tensor,
        zn_w: torch.Tensor,
        *,
        opt: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        self.model.eval()
        self.correction.train()
        use_opt = opt if opt is not None else self.optimizer
        use_opt.zero_grad(set_to_none=True)
        a_corr = self.correction(z_w, a_w, self.act_mean, self.act_std)  # [B, C, A]
        if isinstance(self.model, (OfficialINTACTModel, OfficialLeWMModel)):
            pred = self.model.predictor(z_w, self.model.action_encoder(self.model.action_std.normalize(a_corr)))
        else:
            zf = z_w.reshape(-1, z_w.size(-1))
            af = a_corr.reshape(-1, a_corr.size(-1))
            pred = _predict_next_any_model(self.model, zf, af).view_as(zn_w)
        loss = (pred.float() - zn_w.detach().float()).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.correction.parameters(), self.grad_clip)
        use_opt.step()
        self.correction.eval()
        self.updates += 1
        return float(loss.detach().item())

    def fit_unlabeled_batch(
        self,
        unlabeled_batch: Union[Dict[str, Any], Any],
        *,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        max_wall_ms: Optional[float] = None,
    ) -> Dict[str, float]:
        """Train ONLY the Section 14.1 Action-Correction MLP through the frozen predictor."""
        t0 = time.perf_counter()
        data = _extract_unlabeled_tensors(unlabeled_batch, self.device)
        if data["obs"].size(0) == 0:
            return {"elapsed_ms": 0.0, "steps": 0.0, "final_loss": 0.0}

        # Standardize action coordinates from the source/unlabeled stats if std is still default
        with torch.no_grad():
            z_all = _encode_any_obs(self.model, data["obs"])
            zn_all = _encode_any_obs(self.model, data["next_obs"])
            if data["action"].size(0) >= 2:
                self.act_mean.copy_(data["action"].mean(dim=0))
                self.act_std.copy_(data["action"].std(dim=0, unbiased=True).clamp_min(1e-3))

        ep_ids = data["ep_idx"].cpu().numpy()
        c_len = self.context_len
        for eid in np.unique(ep_ids):
            idx = np.nonzero(ep_ids == eid)[0]
            if len(idx) == 0:
                continue
            ze = z_all[idx]
            ae = data["action"][idx]
            zne = zn_all[idx]
            if len(idx) >= c_len:
                for start in range(len(idx) - c_len + 1):
                    self.replay_z.append(ze[start : start + c_len].detach())
                    self.replay_a.append(ae[start : start + c_len].detach())
                    self.replay_zn.append(zne[start : start + c_len].detach())
            else:
                pad_n = c_len - len(idx)
                self.replay_z.append(torch.cat([ze[:1].expand(pad_n, -1), ze], dim=0).detach())
                self.replay_a.append(torch.cat([torch.zeros(pad_n, self.action_dim, device=self.device), ae], dim=0).detach())
                self.replay_zn.append(torch.cat([zne[:1].expand(pad_n, -1), zne], dim=0).detach())

        n_steps = int(steps if steps is not None else self.batch_steps)
        use_lr = float(lr if lr is not None else self.batch_lr)
        opt = torch.optim.AdamW(self.correction.parameters(), lr=use_lr, weight_decay=self.weight_decay)

        buf_len = len(self.replay_z)
        bsz = min(self.replay_batch_size, buf_len)
        last_loss = 0.0
        done_steps = 0
        for _ in range(max(1, n_steps)):
            if max_wall_ms is not None and (time.perf_counter() - t0) * 1000.0 >= float(max_wall_ms):
                break
            ix = self.rng.choice(buf_len, size=bsz, replace=False) if bsz < buf_len else np.arange(buf_len)
            zw = torch.stack([self.replay_z[int(j)] for j in ix], dim=0)
            aw = torch.stack([self.replay_a[int(j)] for j in ix], dim=0)
            znw = torch.stack([self.replay_zn[int(j)] for j in ix], dim=0)
            last_loss = self._step_on_windows(zw, aw, znw, opt=opt)
            done_steps += 1

        self.correction.eval()
        return {
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "steps": float(done_steps),
            "replay_size": float(buf_len),
            "final_loss": last_loss,
            "trainable_params": float(self.param_count()),
        }

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        past_actions: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        """Guarded A planning through ``P_phi(z, Correction(z, a_hist))``; returns RAW action ``a``."""
        horiz = int(horizon or self.plan_horizon)
        bsz = z_t.size(0)
        z_c = z_t
        pa_c = prev_action
        ref_list = []
        p_hist = past_actions
        for _ in range(horiz):
            a_d = _act_direct_any_model(self.model, z_c, z_goal, pa_c, mem=mem).clamp(-1.0, 1.0)
            ref_list.append(a_d)
            z_c = self.predict_next(z_c, a_d, mem=mem, past_actions=p_hist)
            p_hist = a_d.unsqueeze(1) if p_hist is None else torch.cat([p_hist, a_d.unsqueeze(1)], dim=1)[:, -(self.context_len - 1) :]
            pa_c = a_d
        ref_plan = torch.stack(ref_list, dim=1)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            zc = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            mc = mem.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if mem is not None else None
            ph = (
                past_actions.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, past_actions.size(1), -1)
                if past_actions is not None and past_actions.size(1) > 0
                else None
            )
            for h_i in range(horiz):
                ah = cands[:, :, h_i, :].reshape(bsz * n_s, -1)
                zc = self.predict_next(zc, ah, mem=mc, past_actions=ph)
                if self.context_len > 1:
                    ph = ah.unsqueeze(1) if ph is None else torch.cat([ph, ah.unsqueeze(1)], dim=1)[:, -(self.context_len - 1) :]
            return ((zc.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        best_plan, _, _ = official_guarded_cem_solve(
            ref_plan,
            cost_fn,
            num_samples=self.guarded_samples,
            n_steps=self.guarded_steps,
            topk=self.guarded_topk,
            var_scale=self.guarded_var_scale,
            action_bounds=(-1.0, 1.0),
            seed=seed,
        )
        return best_plan[:, 0]

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        past_actions: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> torch.Tensor:
        horiz = int(horizon or self.plan_horizon)
        bsz = z_t.size(0)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            zc = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            mc = mem.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if mem is not None else None
            ph = (
                past_actions.unsqueeze(1).expand(bsz, n_s, -1, -1).reshape(bsz * n_s, past_actions.size(1), -1)
                if past_actions is not None and past_actions.size(1) > 0
                else None
            )
            for h_i in range(horiz):
                ah = cands[:, :, h_i, :].reshape(bsz * n_s, -1)
                zc = self.predict_next(zc, ah, mem=mc, past_actions=ph)
                if self.context_len > 1:
                    ph = ah.unsqueeze(1) if ph is None else torch.cat([ph, ah.unsqueeze(1)], dim=1)[:, -(self.context_len - 1) :]
            return ((zc.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        plan, _, _ = official_pure_cem_solve(
            bsz,
            horiz,
            self.action_dim,
            cost_fn,
            num_samples=self.cem_samples,
            n_steps=self.cem_steps,
            topk=self.cem_topk,
            action_bounds=(-1.0, 1.0),
            return_mean=True,
            device=z_t.device,
            dtype=z_t.dtype,
            seed=seed,
        )
        return plan[:, 0]

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.correction.parameters()))

    def snapshot(self) -> Dict[str, Any]:
        return {
            "correction": {k: v.detach().cpu().clone() for k, v in self.correction.state_dict().items()},
            "act_mean": self.act_mean.detach().cpu().clone(),
            "act_std": self.act_std.detach().cpu().clone(),
            "updates": self.updates,
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.correction.load_state_dict({k: v.to(self.device) for k, v in snap["correction"].items()})
        self.act_mean.copy_(snap["act_mean"].to(self.device))
        self.act_std.copy_(snap["act_std"].to(self.device))
        self.updates = int(snap["updates"])


class PlainOLSSystemIDBaseline:
    """Simple non-neural Ridge OLS System-ID baseline (required by Phase 4 Audit / Experiment 2).

    Operates on **ONE frozen world model + ONE NaN-scrubbed unlabeled rollout batch** with
    zero neural training and sub-millisecond closed-form ``linalg.solve``:
    - Fits linear latent dynamics ``dz = A_dyn z + B_dyn a + c_dyn`` via closed-form ridge OLS
      (for linear-model Guarded/CEM planning and surprise scoring).
    - Fits an affine action-gauge ``a_src = M_fwd @ a_tgt + d_fwd`` via Gauss-Newton linearized
      ridge OLS through the frozen predictor's action Jacobian ``J_a = d P_phi / d a``, plus its
      exact damped inverse ``W_ctrl = (M_fwd^T M_fwd + reg I)^{-1} M_fwd^T``, ``b_ctrl = -W_ctrl d_fwd``
      for sub-ms direct control ``a_tgt = clip(a_base @ W_ctrl^T + b_ctrl, -1, 1)``!
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        ridge: float = 1e-2,
        gauge_ridge: float = 5e-2,
        gn_iters: int = 4,
        inv_ridge: float = 5e-2,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = copy.deepcopy(base_model).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.z_dim, self.action_dim, self.mem_dim = _infer_model_dims(self.model)
        self.ridge = float(ridge)
        self.gauge_ridge = float(gauge_ridge)
        self.gn_iters = max(1, int(gn_iters))
        self.inv_ridge = float(inv_ridge)

        # Learned OLS parameters (exact nominal identity at init!)
        self.m_fwd = torch.eye(self.action_dim, device=self.device, dtype=torch.float32)
        self.d_fwd = torch.zeros(self.action_dim, device=self.device, dtype=torch.float32)
        self.w_ctrl = torch.eye(self.action_dim, device=self.device, dtype=torch.float32)
        self.b_ctrl = torch.zeros(self.action_dim, device=self.device, dtype=torch.float32)
        self.a_dyn = torch.zeros(self.z_dim, self.z_dim, device=self.device, dtype=torch.float32)
        self.b_dyn = torch.zeros(self.z_dim, self.action_dim, device=self.device, dtype=torch.float32)
        self.c_dyn = torch.zeros(self.z_dim, device=self.device, dtype=torch.float32)
        self.fitted: bool = False

    def fit_unlabeled_batch(self, unlabeled_batch: Union[Dict[str, Any], Any]) -> Dict[str, float]:
        """Fit BOTH linear latent dynamics OLS AND Gauss-Newton affine action-gauge OLS."""
        t0 = time.perf_counter()
        data = _extract_unlabeled_tensors(unlabeled_batch, self.device)
        n = int(data["obs"].size(0))
        if n == 0:
            return {"elapsed_ms": 0.0, "n_transitions": 0.0}

        with torch.no_grad():
            z_t = _encode_any_obs(self.model, data["obs"]).double()
            z_n = _encode_any_obs(self.model, data["next_obs"]).double()
            a_t = data["action"].double()
            dz = z_n - z_t

            # 1) Direct linear latent dynamics OLS: dz ~ [z_t, a_t, 1] @ Theta
            ones = torch.ones(n, 1, device=self.device, dtype=torch.float64)
            x_lin = torch.cat([z_t, a_t, ones], dim=-1)  # [N, D+A+1]
            p_dim = x_lin.size(1)
            gram = x_lin.T @ x_lin + (self.ridge * float(n)) * torch.eye(p_dim, device=self.device, dtype=torch.float64)
            gram[-1, -1] -= self.ridge * float(n) - 1e-6  # do not heavily shrink bias
            theta = torch.linalg.solve(gram, x_lin.T @ dz)  # [D+A+1, D]
            self.a_dyn.copy_(theta[: self.z_dim].T.float())
            self.b_dyn.copy_(theta[self.z_dim : self.z_dim + self.action_dim].T.float())
            self.c_dyn.copy_(theta[-1].float())

            # 2) Gauss-Newton linearized Ridge OLS for affine action gauge a_src = M @ a_tgt + d
            m_cur = torch.eye(self.action_dim, device=self.device, dtype=torch.float64)
            d_cur = torch.zeros(self.action_dim, device=self.device, dtype=torch.float64)
            eps_fd = 1e-3
            eye_a = torch.eye(self.action_dim, device=self.device, dtype=torch.float64)
            n_g = self.action_dim * (self.action_dim + 1)
            theta_id = torch.cat([eye_a, torch.zeros(self.action_dim, 1, device=self.device, dtype=torch.float64)], dim=1).reshape(-1)
            eye_g = torch.eye(n_g, device=self.device, dtype=torch.float64)

            z_f = z_t.float()
            for _ in range(self.gn_iters):
                a_src = (a_t @ m_cur.T + d_cur.unsqueeze(0)).clamp(-1.5, 1.5)
                z_pred = _predict_next_any_model(self.model, z_f, a_src.float()).double()
                res = z_n - z_pred  # [N, D]
                # Central finite-difference action Jacobian J_a [N, D, A]
                jac_cols = []
                for j in range(self.action_dim):
                    da = torch.zeros_like(a_src)
                    da[:, j] = eps_fd
                    zp = _predict_next_any_model(self.model, z_f, (a_src + da).float()).double()
                    zm = _predict_next_any_model(self.model, z_f, (a_src - da).float()).double()
                    jac_cols.append((zp - zm) / (2.0 * eps_fd))
                jac = torch.stack(jac_cols, dim=-1)  # [N, D, A]
                # Parameter vector theta = vec([M, d]) of length A*(A+1)
                a_aug = torch.cat([a_t, ones], dim=-1)  # [N, A+1]
                # Design matrix H[n, d, (i, k)] = jac[n, d, i] * a_aug[n, k]
                h_mat = torch.einsum("ndi,nk->ndik", jac, a_aug).reshape(n * self.z_dim, n_g)
                r_vec = res.reshape(n * self.z_dim)
                theta_cur = torch.cat([m_cur, d_cur.unsqueeze(1)], dim=1).reshape(-1)
                reg = self.gauge_ridge * float(n)
                lhs = h_mat.T @ h_mat + reg * eye_g
                rhs = h_mat.T @ r_vec - reg * (theta_cur - theta_id)
                delta = torch.linalg.solve(lhs, rhs)
                theta_new = theta_cur + 0.75 * delta
                mat_new = theta_new.view(self.action_dim, self.action_dim + 1)
                m_cur = mat_new[:, : self.action_dim].clamp(-3.0, 3.0)
                d_cur = mat_new[:, -1].clamp(-1.2, 1.2)

            self.m_fwd.copy_(m_cur.float())
            self.d_fwd.copy_(d_cur.float())
            # Exact damped pseudoinverse for direct control mapping
            mtm = m_cur.T @ m_cur + self.inv_ridge * eye_a
            w_inv = torch.linalg.solve(mtm, m_cur.T)
            b_inv = -(w_inv @ d_cur)
            self.w_ctrl.copy_(w_inv.float())
            self.b_ctrl.copy_(b_inv.float())
            self.fitted = True

            # Evaluate residual improvement
            pred_nom = _predict_next_any_model(self.model, z_f, a_t.float()).double()
            pred_ols = _predict_next_any_model(self.model, z_f, self.forward_gauge(a_t.float())).double()
            nom_mse = float((pred_nom - z_n).square().mean().item())
            ols_mse = float((pred_ols - z_n).square().mean().item())
            lin_mse = float(((z_t + z_t @ self.a_dyn.double().T + a_t @ self.b_dyn.double().T + self.c_dyn.double()) - z_n).square().mean().item())

        return {
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "n_transitions": float(n),
            "nom_pred_mse": nom_mse,
            "ols_gauge_pred_mse": ols_mse,
            "ols_linear_pred_mse": lin_mse,
            "param_count": float(self.param_count()),
        }

    def forward_gauge(self, action_tgt: torch.Tensor, **_: Any) -> torch.Tensor:
        m = self.m_fwd.to(device=action_tgt.device, dtype=action_tgt.dtype)
        d = self.d_fwd.to(device=action_tgt.device, dtype=action_tgt.dtype)
        return (action_tgt @ m.T + d.unsqueeze(0)).clamp(-1.5, 1.5)

    def control_action(self, a_base: torch.Tensor, **_: Any) -> torch.Tensor:
        w = self.w_ctrl.to(device=a_base.device, dtype=a_base.dtype)
        b = self.b_ctrl.to(device=a_base.device, dtype=a_base.dtype)
        return (a_base @ w.T + b.unsqueeze(0)).clamp(-1.0, 1.0)

    def predict_next_gauge(self, z_t: torch.Tensor, action_tgt: torch.Tensor, *, mem: Optional[torch.Tensor] = None) -> torch.Tensor:
        return _predict_next_any_model(self.model, z_t, self.forward_gauge(action_tgt), mem=mem)

    def predict_next_linear(self, z_t: torch.Tensor, action_tgt: torch.Tensor) -> torch.Tensor:
        a = self.a_dyn.to(z_t.device, z_t.dtype)
        b = self.b_dyn.to(z_t.device, z_t.dtype)
        c = self.c_dyn.to(z_t.device, z_t.dtype)
        return z_t + z_t @ a.T + action_tgt @ b.T + c.unsqueeze(0)

    @torch.no_grad()
    def act_direct(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_base = _act_direct_any_model(self.model, z_t, z_goal, prev_action, mem=mem)
        return self.control_action(a_base)

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        mem: Optional[torch.Tensor] = None,
        use_linear_model: bool = False,
        horizon: int = 3,
        seed: int = 0,
    ) -> torch.Tensor:
        bsz = z_t.size(0)
        z_c = z_t
        pa_c = prev_action
        ref_list = []
        for _ in range(horizon):
            a_d = self.act_direct(z_c, z_goal, pa_c, mem=mem)
            ref_list.append(a_d)
            z_c = self.predict_next_linear(z_c, a_d) if use_linear_model else self.predict_next_gauge(z_c, a_d, mem=mem)
            pa_c = a_d
        ref_plan = torch.stack(ref_list, dim=1)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            zc = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            mc = mem.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if mem is not None else None
            for h_i in range(horizon):
                ah = cands[:, :, h_i, :].reshape(bsz * n_s, -1)
                zc = self.predict_next_linear(zc, ah) if use_linear_model else self.predict_next_gauge(zc, ah, mem=mc)
            return ((zc.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        best_plan, _, _ = official_guarded_cem_solve(
            ref_plan, cost_fn, num_samples=64, n_steps=3, topk=12, var_scale=0.25, action_bounds=(-1.0, 1.0), seed=seed
        )
        return best_plan[:, 0]

    def param_count(self) -> int:
        return int(self.m_fwd.numel() + self.d_fwd.numel() + self.w_ctrl.numel() + self.b_ctrl.numel())


# ---------------------------------------------------------------------------
# 6. Simple Non-Neural Audit Baselines (Anti-Shortcut & Capacity Controls)
# ---------------------------------------------------------------------------


def _downsample_rgb_8x8(rgb_seq: np.ndarray) -> np.ndarray:
    """Downsample ``[T, H, W, C]`` or ``[T, C, H, W]`` RGB frames to flattened ``[T, 192]`` float32."""
    x = normalize_rgb_tensor(rgb_seq, device=torch.device("cpu"), dtype=torch.float32)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(x, (8, 8))
    return pooled.reshape(pooled.size(0), -1).numpy()


def _extract_sequence_features(
    ep: Any,
    *,
    modality: str = "auto",
    channel_slice: Optional[slice] = None,
) -> np.ndarray:
    """Extract ``[T, D]`` prefix observation features from an episode object or raw array."""
    if isinstance(ep, np.ndarray):
        arr = ep.astype(np.float32)
        if arr.ndim == 4:
            return _downsample_rgb_8x8(arr)
        return arr[:, channel_slice] if channel_slice is not None else arr
    if modality == "rgb" or (
        modality == "auto"
        and (
            (isinstance(ep, dict) and ep.get("rgb_seq") is not None)
            or getattr(ep, "rgb_seq", None) is not None
        )
    ):
        rgb = ep["rgb_seq"] if isinstance(ep, dict) else getattr(ep, "rgb_seq")
        return _downsample_rgb_8x8(np.asarray(rgb))
    obs = np.asarray(_ep_field(ep, "obs_seq"), dtype=np.float32)
    return obs[:, channel_slice] if channel_slice is not None else obs


def _extract_episode_target(ep: Any, *, target_kind: str = "regime") -> np.ndarray:
    if isinstance(ep, dict):
        if target_kind in ep:
            return np.atleast_1d(np.asarray(ep[target_kind], dtype=np.float32))
        if "first_action" in ep:
            return np.atleast_1d(np.asarray(ep["first_action"], dtype=np.float32))
    if target_kind == "regime" and hasattr(ep, "regime"):
        return np.asarray([float(getattr(ep, "regime"))], dtype=np.float32)
    if hasattr(ep, "first_action") and getattr(ep, "first_action") is not None:
        return np.atleast_1d(np.asarray(getattr(ep, "first_action"), dtype=np.float32))
    if hasattr(ep, "nav_actions") and len(getattr(ep, "nav_actions")) > 0:
        return np.atleast_1d(np.asarray(getattr(ep, "nav_actions")[0], dtype=np.float32))
    return np.asarray([float(getattr(ep, "open_door", 0))], dtype=np.float32)


class _SimpleReadoutMixin:
    """Shared deterministic 1-NN and Ridge readout for non-neural audit baselines."""

    def __init__(self, readout: str = "ridge", ridge_alpha: float = 1.0) -> None:
        if readout not in ("ridge", "1nn"):
            raise ValueError(f"readout must be 'ridge' or '1nn', got {readout!r}")
        self.readout = str(readout)
        self.ridge_alpha = float(ridge_alpha)
        self._train_x: Optional[np.ndarray] = None
        self._train_y: Optional[np.ndarray] = None
        self._w_ridge: Optional[np.ndarray] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None

    def _fit_readout(self, feats: np.ndarray, targets: np.ndarray) -> None:
        x = np.asarray(feats, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        self._x_mean = x.mean(axis=0, keepdims=True)
        self._x_std = np.maximum(x.std(axis=0, keepdims=True), 1e-5)
        xn = (x - self._x_mean) / self._x_std
        self._train_x = xn
        self._train_y = y
        if self.readout == "ridge":
            x_aug = np.concatenate([xn, np.ones((xn.shape[0], 1), dtype=np.float64)], axis=1)
            p = x_aug.shape[1]
            reg = self.ridge_alpha * np.eye(p, dtype=np.float64)
            reg[-1, -1] = 1e-6
            self._w_ridge = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)

    def _predict_readout(self, feats: np.ndarray) -> np.ndarray:
        assert self._train_x is not None and self._train_y is not None
        assert self._x_mean is not None and self._x_std is not None
        x = np.asarray(feats, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        xn = (x - self._x_mean) / self._x_std
        if self.readout == "ridge":
            assert self._w_ridge is not None
            x_aug = np.concatenate([xn, np.ones((xn.shape[0], 1), dtype=np.float64)], axis=1)
            pred = x_aug @ self._w_ridge
        else:
            dists = ((xn[:, None, :] - self._train_x[None, :, :]) ** 2).sum(axis=-1)
            pred = self._train_y[np.argmin(dists, axis=1)]
        return pred[0] if single else pred


class FirstEventLatchBaseline(_SimpleReadoutMixin):
    """Non-neural First-Event-Latch audit baseline (state OR 8x8 RGB).

    Latches onto the FIRST step whose deviation from step-0/running median exceeds
    ``salience_threshold`` (or falls back to argmax deviation if none crosses threshold),
    concatenated with the final query observation ``o_T``.
    Designed so shortcut-free v4 benchmarks verify ``FirstEventLatch <= 0.55``!
    """

    def __init__(
        self,
        *,
        salience_threshold: float = 0.5,
        modality: str = "auto",
        channel_slice: Optional[slice] = None,
        readout: str = "ridge",
        ridge_alpha: float = 1.0,
    ) -> None:
        super().__init__(readout=readout, ridge_alpha=ridge_alpha)
        self.salience_threshold = float(salience_threshold)
        self.modality = str(modality)
        self.channel_slice = channel_slice

    def extract_feature(self, ep: Any) -> np.ndarray:
        seq = _extract_sequence_features(ep, modality=self.modality, channel_slice=self.channel_slice)
        t_len = seq.shape[0]
        if t_len <= 1:
            return np.concatenate([seq[0], seq[-1]], axis=-1)
        ref = np.median(seq, axis=0, keepdims=True)
        devs = np.linalg.norm(seq[:-1] - ref, axis=-1)
        med_dev = float(np.median(devs)) + 1e-6
        rel = devs / med_dev
        hits = np.nonzero(rel > (1.0 + self.salience_threshold))[0]
        latch_idx = int(hits[0]) if len(hits) > 0 else int(np.argmax(devs))
        return np.concatenate([seq[latch_idx], seq[-1]], axis=-1).astype(np.float32)

    def fit(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None, *, target_kind: str = "regime") -> "FirstEventLatchBaseline":
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        targets = (
            np.asarray(labels, dtype=np.float32)
            if labels is not None
            else np.stack([_extract_episode_target(ep, target_kind=target_kind) for ep in episodes], axis=0)
        )
        self._fit_readout(feats, targets)
        return self

    def predict(self, episodes: Sequence[Any]) -> np.ndarray:
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        return self._predict_readout(feats)

    def score_binary(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None) -> float:
        preds = self.predict(episodes).reshape(-1)
        y = (
            np.asarray(labels, dtype=np.float64).reshape(-1)
            if labels is not None
            else np.asarray([float(_extract_episode_target(ep)[0]) for ep in episodes], dtype=np.float64)
        )
        # Support {-1, +1} or {0, 1} labels transparently
        if np.min(y) < 0.0:
            return float(np.mean(np.sign(preds) == np.sign(y)))
        return float(np.mean((preds >= 0.5) == (y >= 0.5)))


class PixelTop2NoveltyBaseline(_SimpleReadoutMixin):
    """Non-neural 8x8 Pixel Top-2 k-NN Rarity Latch baseline (for v4 visual anti-shortcut gate!).

    Mirrors the v3 visual shortcut heuristic (top-2 rarest 8x8 frames by mean pairwise L2
    distance in the prefix) + final frame -> Ridge / 1-NN readout. Shortcut-free v4 RGB
    benchmarks MUST make this fail cleanly (``<= 0.55``)!
    """

    def __init__(self, *, top_k: int = 2, readout: str = "ridge", ridge_alpha: float = 1.0) -> None:
        super().__init__(readout=readout, ridge_alpha=ridge_alpha)
        self.top_k = max(1, int(top_k))

    def extract_feature(self, ep: Any) -> np.ndarray:
        seq = _extract_sequence_features(ep, modality="auto")  # [T, D]
        t_len = seq.shape[0]
        if t_len <= self.top_k:
            pad = np.repeat(seq[:1], self.top_k - t_len + 1, axis=0)
            seq = np.concatenate([pad, seq], axis=0)
            t_len = seq.shape[0]
        prefix = seq[:-1]
        # Pairwise L2 rarity (exact analog of 8x8 pixel k-NN novelty!)
        diff = prefix[:, None, :] - prefix[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        rarity = dists.mean(axis=-1)
        top_idx = np.sort(np.argsort(-rarity)[: self.top_k])
        picked = prefix[top_idx].reshape(-1)
        return np.concatenate([picked, seq[-1]], axis=-1).astype(np.float32)

    def fit(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None, *, target_kind: str = "regime") -> "PixelTop2NoveltyBaseline":
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        targets = (
            np.asarray(labels, dtype=np.float32)
            if labels is not None
            else np.stack([_extract_episode_target(ep, target_kind=target_kind) for ep in episodes], axis=0)
        )
        self._fit_readout(feats, targets)
        return self

    def predict(self, episodes: Sequence[Any]) -> np.ndarray:
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        return self._predict_readout(feats)

    def score_binary(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None) -> float:
        preds = self.predict(episodes).reshape(-1)
        y = (
            np.asarray(labels, dtype=np.float64).reshape(-1)
            if labels is not None
            else np.asarray([float(_extract_episode_target(ep)[0]) for ep in episodes], dtype=np.float64)
        )
        if np.min(y) < 0.0:
            return float(np.mean(np.sign(preds) == np.sign(y)))
        return float(np.mean((preds >= 0.5) == (y >= 0.5)))


class FixedCapacityEventBufferBaseline(_SimpleReadoutMixin):
    """Non-neural Fixed-Capacity Event Buffer (``K`` slots, FIFO or peak-salience eviction)."""

    def __init__(
        self,
        *,
        capacity: int = 2,
        eviction: str = "fifo",  # "fifo" (recent K salient events) or "top_salience"
        salience_threshold: float = 0.35,
        modality: str = "auto",
        channel_slice: Optional[slice] = None,
        readout: str = "ridge",
        ridge_alpha: float = 1.0,
    ) -> None:
        super().__init__(readout=readout, ridge_alpha=ridge_alpha)
        self.capacity = max(1, int(capacity))
        self.eviction = str(eviction)
        self.salience_threshold = float(salience_threshold)
        self.modality = str(modality)
        self.channel_slice = channel_slice

    def extract_feature(self, ep: Any) -> np.ndarray:
        seq = _extract_sequence_features(ep, modality=self.modality, channel_slice=self.channel_slice)
        t_len, dim = seq.shape
        prefix = seq[:-1] if t_len > 1 else seq
        ref = np.median(prefix, axis=0, keepdims=True)
        devs = np.linalg.norm(prefix - ref, axis=-1)
        med = float(np.median(devs)) + 1e-6
        if self.eviction == "top_salience":
            k_pick = min(self.capacity, prefix.shape[0])
            idxs = np.sort(np.argsort(-devs)[:k_pick])
            slots = [prefix[int(i)] for i in idxs]
        else:
            buf: deque[np.ndarray] = deque(maxlen=self.capacity)
            for t in range(prefix.shape[0]):
                if devs[t] / med > (1.0 + self.salience_threshold):
                    buf.append(prefix[t])
            if not buf:
                buf.append(prefix[int(np.argmax(devs))])
            slots = list(buf)
        while len(slots) < self.capacity:
            slots.insert(0, np.zeros(dim, dtype=np.float32))
        return np.concatenate([np.concatenate(slots, axis=-1), seq[-1]], axis=-1).astype(np.float32)

    def fit(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None, *, target_kind: str = "regime") -> "FixedCapacityEventBufferBaseline":
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        targets = (
            np.asarray(labels, dtype=np.float32)
            if labels is not None
            else np.stack([_extract_episode_target(ep, target_kind=target_kind) for ep in episodes], axis=0)
        )
        self._fit_readout(feats, targets)
        return self

    def predict(self, episodes: Sequence[Any]) -> np.ndarray:
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        return self._predict_readout(feats)

    def score_binary(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None) -> float:
        preds = self.predict(episodes).reshape(-1)
        y = (
            np.asarray(labels, dtype=np.float64).reshape(-1)
            if labels is not None
            else np.asarray([float(_extract_episode_target(ep)[0]) for ep in episodes], dtype=np.float64)
        )
        if np.min(y) < 0.0:
            return float(np.mean(np.sign(preds) == np.sign(y)))
        return float(np.mean((preds >= 0.5) == (y >= 0.5)))


class PlainEMABaseline(_SimpleReadoutMixin):
    """Non-neural Plain-EMA baseline: fixed-decay exponential moving average(s) + Ridge / 1-NN."""

    def __init__(
        self,
        *,
        alphas: Tuple[float, ...] = (0.10, 0.30),
        modality: str = "auto",
        channel_slice: Optional[slice] = None,
        readout: str = "ridge",
        ridge_alpha: float = 1.0,
    ) -> None:
        super().__init__(readout=readout, ridge_alpha=ridge_alpha)
        self.alphas = tuple(float(a) for a in alphas)
        self.modality = str(modality)
        self.channel_slice = channel_slice

    def extract_feature(self, ep: Any) -> np.ndarray:
        seq = _extract_sequence_features(ep, modality=self.modality, channel_slice=self.channel_slice)
        emas = []
        for alpha in self.alphas:
            s = seq[0].copy()
            for t in range(1, seq.shape[0]):
                s = (1.0 - alpha) * s + alpha * seq[t]
            emas.append(s)
        emas.append(seq[-1])
        return np.concatenate(emas, axis=-1).astype(np.float32)

    def fit(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None, *, target_kind: str = "regime") -> "PlainEMABaseline":
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        targets = (
            np.asarray(labels, dtype=np.float32)
            if labels is not None
            else np.stack([_extract_episode_target(ep, target_kind=target_kind) for ep in episodes], axis=0)
        )
        self._fit_readout(feats, targets)
        return self

    def predict(self, episodes: Sequence[Any]) -> np.ndarray:
        feats = np.stack([self.extract_feature(ep) for ep in episodes], axis=0)
        return self._predict_readout(feats)

    def score_binary(self, episodes: Sequence[Any], labels: Optional[Sequence[Any]] = None) -> float:
        preds = self.predict(episodes).reshape(-1)
        y = (
            np.asarray(labels, dtype=np.float64).reshape(-1)
            if labels is not None
            else np.asarray([float(_extract_episode_target(ep)[0]) for ep in episodes], dtype=np.float64)
        )
        if np.min(y) < 0.0:
            return float(np.mean(np.sign(preds) == np.sign(y)))
        return float(np.mean((preds >= 0.5) == (y >= 0.5)))


# ---------------------------------------------------------------------------
# 7. Matched-Parameter Recurrent & Ring-Capacity Memory Modules
#    (Unified fixed-width interface m_t in R^{mem_dim} for 1-variable isolation!)
# ---------------------------------------------------------------------------


class ParityMemoryBase(nn.Module):
    """Unified fixed-width memory interface shared across ALL Experiment 1 & 3 neural baselines.

    Every memory maps ``(state_prev, z_t, delta_jepa, prev_action) -> (state_next, m_t [B, mem_dim], diag)``.
    """

    def __init__(self, latent_dim: int, mem_dim: int, action_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.action_dim = int(action_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
        return torch.zeros(batch_size, self.mem_dim, device=device, dtype=dtype)

    def step(
        self,
        state: Any,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor]]:
        raise NotImplementedError

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        return 0.0

    @torch.no_grad()
    def spectral_radius(self) -> float:
        return 1.0

    def active_rings(self) -> int:
        return 0

    def runtime_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()) + sum(b.numel() * b.element_size() for b in self.buffers()))


class ZeroParityMemory(ParityMemoryBase):
    """Markovian zero-memory control (Pure JEPA / Pure INTACT without memory)."""

    def step(
        self,
        state: Any,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor]]:
        del delta_jepa, prev_action
        z_zero = z_t.new_zeros(z_t.size(0), self.mem_dim)
        return state, z_zero, {"g_mean": z_t.new_zeros(z_t.size(0), 1)}


class PlainEMAMemory(ParityMemoryBase):
    """Differentiable fixed-decay Plain-EMA memory cell inside the shared JEPA world model."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int = 2,
        *,
        alpha: float = 0.20,
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.alpha = float(alpha)
        self.in_proj = nn.Linear(self.latent_dim + self.action_dim, self.mem_dim)
        self.readout_norm = nn.LayerNorm(self.mem_dim)

    def step(
        self,
        state: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del delta_jepa
        u = self.in_proj(torch.cat([z_t, prev_action], dim=-1))
        h_next = (1.0 - self.alpha) * state + self.alpha * u
        return h_next, self.readout_norm(h_next), {"g_mean": z_t.new_full((z_t.size(0), 1), self.alpha)}

    @torch.no_grad()
    def spectral_radius(self) -> float:
        return 1.0 - self.alpha


class FixedCapacityEventBufferMemory(ParityMemoryBase):
    """Neural Fixed-Capacity Event Buffer (``K`` FIFO/attention-pooled slots, no recurrence)."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int = 2,
        *,
        capacity: int = 4,
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.capacity = max(1, int(capacity))
        self.slot_proj = nn.Linear(self.latent_dim, self.mem_dim)
        self.gate_head = nn.Linear(2 * self.latent_dim + 1, 1)
        self.readout_proj = nn.Linear(self.capacity * self.mem_dim, self.mem_dim)
        self.readout_norm = nn.LayerNorm(self.mem_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.capacity, self.mem_dim, device=device, dtype=dtype)

    def step(
        self,
        state: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del prev_action
        surp = torch.linalg.norm(delta_jepa, dim=-1, keepdim=True)
        g = torch.sigmoid(self.gate_head(torch.cat([z_t, delta_jepa, surp], dim=-1)))  # [B, 1]
        entry = self.slot_proj(z_t)  # [B, D]
        # Soft-gated FIFO shift: when g -> 1 shifts buffer & writes entry; when g -> 0 retains buffer
        shifted = torch.cat([state[:, 1:, :], entry.unsqueeze(1)], dim=1)
        g3 = g.unsqueeze(-1)
        next_buf = (1.0 - g3) * state + g3 * shifted
        m_t = self.readout_norm(self.readout_proj(next_buf.reshape(z_t.size(0), -1)))
        return next_buf, m_t, {"g_mean": g}


class MatchedGRUMemory(ParityMemoryBase):
    """Parameter-matched GRU memory (update-gate bias ``+1.0``) exposing fixed-width ``m_t``."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int = 2,
        *,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.hidden_dim = int(hidden_dim or mem_dim)
        self.cell = nn.GRUCell(self.latent_dim + self.action_dim, self.hidden_dim)
        with torch.no_grad():
            h_s = self.hidden_dim
            self.cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
        self.out_proj: nn.Module = (
            nn.Linear(self.hidden_dim, self.mem_dim) if self.hidden_dim != self.mem_dim else nn.Identity()
        )
        self.readout_norm = nn.LayerNorm(self.mem_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)

    def step(
        self,
        state: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del delta_jepa
        h_next = self.cell(torch.cat([z_t, prev_action], dim=-1), state)
        m_t = self.readout_norm(self.out_proj(h_next))
        return h_next, m_t, {"g_mean": z_t.new_ones(z_t.size(0), 1), "h_raw": h_next}


class MatchedLSTMMemory(ParityMemoryBase):
    """Parameter-matched LSTM memory (forget-gate bias ``+1.0``) exposing fixed-width ``m_t``."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int,
        action_dim: int = 2,
        *,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.hidden_dim = int(hidden_dim or mem_dim)
        self.cell = nn.LSTMCell(self.latent_dim + self.action_dim, self.hidden_dim)
        with torch.no_grad():
            h_s = self.hidden_dim
            self.cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
        self.out_proj: nn.Module = (
            nn.Linear(self.hidden_dim, self.mem_dim) if self.hidden_dim != self.mem_dim else nn.Identity()
        )
        self.readout_norm = nn.LayerNorm(self.mem_dim)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype),
        )

    def step(
        self,
        state: Tuple[torch.Tensor, torch.Tensor],
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        del delta_jepa
        h_next, c_next = self.cell(torch.cat([z_t, prev_action], dim=-1), state)
        m_t = self.readout_norm(self.out_proj(h_next))
        return (h_next, c_next), m_t, {"g_mean": z_t.new_ones(z_t.size(0), 1), "h_raw": h_next}


class NonOrthogonalRecurrentMemory(ParityMemoryBase):
    """Matched-Parameter Non-Orthogonal Recurrent Control (EXACT orthogonality isolation ablation!).

    Matches MQR's ``EventClockedOrthogonalRing`` structure 1-to-1:
    - Identical SwiGLU bilinear conjunction trunk ``[z_t, s*delta_jepa, s*||delta_jepa||]``.
    - Identical Hard-Zero deadzone write/transition gates, reset gate, candidate head,
      canonical ``h0``, and ``LayerNorm`` readout.
    - **THE SINGLE ISOLATED DIFFERENCE**: replaces the exact ``SO(d)`` orthogonal operator ``Q_t``
      with an **UNCONSTRAINED learned linear transition** ``W_t = W_base + U(feat) V(feat)^T``
      (initialized at step 0 to the exact same Givens matrix as MQR, but completely free to leave
      ``SO(d)`` during gradient descent — NO orthogonality constraint!).
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int = 16,
        action_dim: int = 2,
        *,
        ring_hidden_dim: int = 20,
        cond_rank: int = 2,
        write_leak: float = 1.0,
        gate_init_bias: float = -1.4,
        deadzone: float = 0.15,
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        if mem_dim < 2 or mem_dim % 2 != 0:
            raise ValueError("mem_dim must be a positive even integer")
        self.ring_hidden_dim = int(ring_hidden_dim)
        self.cond_rank = max(1, int(cond_rank))
        self.write_leak = float(write_leak)
        self.deadzone = float(deadzone)

        h0_init = torch.zeros(self.mem_dim, dtype=torch.float32)
        h0_init[0::2] = 1.0 / math.sqrt(float(self.mem_dim // 2))
        self.h0 = nn.Parameter(h0_init)
        self.surp_in_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        obs_in = 2 * self.latent_dim + 1
        self.in_gate = nn.Linear(obs_in, self.ring_hidden_dim)
        self.in_val = nn.Linear(obs_in, self.ring_hidden_dim)
        self.trunk_norm = nn.LayerNorm(self.ring_hidden_dim)

        fh_dim = self.ring_hidden_dim + self.mem_dim
        self.wr_gate_head = nn.Linear(fh_dim, self.mem_dim)
        self.trans_gate_head = nn.Linear(fh_dim, self.mem_dim)
        self.reset_head = nn.Linear(fh_dim, self.mem_dim)
        nn.init.constant_(self.wr_gate_head.bias, float(gate_init_bias))
        nn.init.constant_(self.trans_gate_head.bias, float(gate_init_bias) - 0.1)
        nn.init.constant_(self.reset_head.bias, 0.5)
        self.cand_head = nn.Linear(fh_dim, self.mem_dim)

        # UNCONSTRAINED transition matrix initialized identically to MQR's initial Givens matrix
        half = self.mem_dim // 2
        base_even = torch.linspace(0.15, 0.45, half, dtype=torch.float32).unsqueeze(0)
        base_odd = torch.linspace(0.10, 0.30, half, dtype=torch.float32).unsqueeze(0)
        w0 = cyclic_givens_matrix(base_even, base_odd)[0]
        self.w_base = nn.Parameter(w0.clone())
        # Unconstrained input-conditioned perturbation U(feat) V(feat)^T
        self.cond_u = nn.Linear(self.ring_hidden_dim, self.mem_dim * self.cond_rank)
        self.cond_v = nn.Linear(self.ring_hidden_dim, self.mem_dim * self.cond_rank)
        nn.init.normal_(self.cond_u.weight, std=0.05)
        nn.init.zeros_(self.cond_u.bias)
        nn.init.normal_(self.cond_v.weight, std=0.05)
        nn.init.zeros_(self.cond_v.bias)
        self.readout_norm = nn.LayerNorm(self.mem_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.h0.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, self.mem_dim).clone()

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

    def _transition_matrices(self, feat: torch.Tensor) -> torch.Tensor:
        bsz = feat.size(0)
        u = self.cond_u(feat).view(bsz, self.mem_dim, self.cond_rank)
        v = self.cond_v(feat).view(bsz, self.mem_dim, self.cond_rank)
        return self.w_base.unsqueeze(0) + torch.bmm(u, v.transpose(-1, -2)) / math.sqrt(float(self.mem_dim))

    def step(
        self,
        state: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del prev_action
        feat = self._encode_content(z_t, delta_jepa)
        fh = torch.cat([feat, state], dim=-1)
        g_wr, u_wr = self._hard_zero_gate(self.wr_gate_head(fh))
        g_tr, u_tr = self._hard_zero_gate(self.trans_gate_head(fh))
        r_reset = torch.sigmoid(self.reset_head(fh))

        w_t = self._transition_matrices(feat)
        h_lin = torch.einsum("bij,bj->bi", w_t, state)
        # Gated non-orthogonal transition (when g_tr == 0 -> identity, matching MQR's Q_t(0)=I!)
        h_rot = (1.0 - g_tr) * state + g_tr * h_lin

        cand = torch.tanh(self.cand_head(torch.cat([feat, r_reset * h_rot], dim=-1)))
        keep = (1.0 - self.write_leak * g_wr).clamp(0.0, 1.0) if self.write_leak > 0.0 else 1.0
        h_next = keep * h_rot + g_wr * cand
        m_t = self.readout_norm(h_next)
        g_m = 0.5 * (g_wr.mean(dim=-1, keepdim=True) + g_tr.mean(dim=-1, keepdim=True))
        u_m = 0.5 * (u_wr.mean(dim=-1, keepdim=True) + u_tr.mean(dim=-1, keepdim=True))
        return h_next, m_t, {"g_mean": g_m, "u_mean": u_m, "h_raw": h_next}

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        w = self.w_base.double()
        eye = torch.eye(self.mem_dim, dtype=torch.float64, device=w.device)
        return float((w.T @ w - eye).abs().max().item())

    @torch.no_grad()
    def spectral_radius(self) -> float:
        eigs = torch.linalg.eigvals(self.w_base.double())
        return float(eigs.abs().max().item())


@torch.no_grad()
def _ring_orthogonality_error_fp64(ring: EventClockedOrthogonalRing) -> float:
    """CUDA-safe fp64 ``||Q^T Q - I||_inf`` verification for ``EventClockedOrthogonalRing``."""
    dev = ring.h0.device
    dt = ring.h0.dtype
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(4, ring.latent_dim, generator=gen).to(device=dev, dtype=dt)
    dj = torch.randn(4, ring.latent_dim, generator=gen).to(device=dev, dtype=dt)
    pa = torch.randn(4, ring.action_dim, generator=gen).clamp(-1.0, 1.0).to(device=dev, dtype=dt)
    feat = ring._encode_content(z, dj, pa)
    rot_raw = (ring.base_rot.unsqueeze(0) + math.pi * torch.tanh(ring.rot_head(feat))).double()
    eye = torch.eye(ring.state_dim, dtype=torch.float64, device=dev)
    if ring.param_mode == "cyclic_givens":
        half = ring.state_dim // 2
        q_mat = cyclic_givens_matrix(rot_raw[:, :half], rot_raw[:, half:])
    else:
        q_mat = cayley_orthogonal(rot_raw, ring.state_dim)
    return float((q_mat.transpose(-1, -2) @ q_mat - eye).abs().max().item())


class Fixed1RingMemory(ParityMemoryBase):
    """Strictly Fixed 1-Ring Orthogonal Memory (cannot grow; control arm #1 in Exp 3)."""

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int = 16,
        action_dim: int = 2,
        *,
        ring_hidden_dim: int = 20,
        param_mode: str = "cyclic_givens",
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.ring = EventClockedOrthogonalRing(
            latent_dim=self.latent_dim,
            state_dim=self.mem_dim,
            hidden_dim=int(ring_hidden_dim),
            action_dim=self.action_dim,
            param_mode=param_mode,
        )

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.ring.init_state(batch_size, device=device, dtype=dtype)

    def step(
        self,
        state: torch.Tensor,
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        h_next, diag = self.ring.step(state, z_t, delta_jepa, prev_action)
        m_t = self.ring.readout(h_next)
        diag["h_raw"] = h_next
        return h_next, m_t, diag

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        return _ring_orthogonality_error_fp64(self.ring)

    def active_rings(self) -> int:
        return 1


class FixedFinalCapacityMultiRingMemory(ParityMemoryBase):
    """Fixed Final-Capacity Multi-Ring Orthogonal Memory (`N_final` rings active from step 0).

    Uses the exact fixed-width additive readout interface ``m_t = sum_{i=0..N-1} B_i LN(h_{i,t})``
    with incommensurate ring base frequencies (Control arm G4 in Exp 1 & arm #2 in Exp 3).
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int = 16,
        action_dim: int = 2,
        *,
        n_rings: int = 4,
        ring_dim: Optional[int] = None,
        ring_hidden_dim: int = 20,
        param_mode: str = "cyclic_givens",
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.n_rings = max(1, int(n_rings))
        self.ring_dim = int(ring_dim or mem_dim)
        self.rings = nn.ModuleList()
        self.readouts = nn.ModuleList()
        half = self.ring_dim // 2
        for r_idx in range(self.n_rings):
            ring = EventClockedOrthogonalRing(
                latent_dim=self.latent_dim,
                state_dim=self.ring_dim,
                hidden_dim=int(ring_hidden_dim),
                action_dim=self.action_dim,
                param_mode=param_mode,
            )
            # Incommensurate irrational frequency offsets breaking single-ring collisions
            if r_idx > 0 and param_mode == "cyclic_givens":
                with torch.no_grad():
                    offset = math.pi / (8.0 + 3.0 * float(r_idx - 1))
                    ring.base_rot[:half].add_(offset)
                    ring.base_rot[half:].add_(offset * 0.61803398875)
            self.rings.append(ring)
            proj = nn.Linear(self.ring_dim, self.mem_dim, bias=False)
            nn.init.orthogonal_(proj.weight)
            with torch.no_grad():
                proj.weight.mul_(1.0 / math.sqrt(float(self.n_rings)))
            self.readouts.append(proj)
        self.out_norm = nn.LayerNorm(self.mem_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
        return [ring.init_state(batch_size, device=device, dtype=dtype) for ring in self.rings]

    def step(
        self,
        state: List[torch.Tensor],
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        next_states: List[torch.Tensor] = []
        m_acc = z_t.new_zeros(z_t.size(0), self.mem_dim)
        g_list = []
        for h_i, ring, proj in zip(state, self.rings, self.readouts):
            hn, diag = ring.step(h_i, z_t, delta_jepa, prev_action)
            next_states.append(hn)
            m_acc = m_acc + proj(ring.readout(hn))
            g_list.append(diag["g_mean"])
        m_t = self.out_norm(m_acc)
        return next_states, m_t, {
            "g_mean": torch.stack(g_list, dim=0).mean(dim=0),
            "h_raw": torch.cat(next_states, dim=-1),
        }

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        return max(_ring_orthogonality_error_fp64(r) for r in self.rings)

    def active_rings(self) -> int:
        return self.n_rings


class PreAllocatedRingPoolMemory(ParityMemoryBase):
    """Pre-Allocated Static Ring Pool (`max_rings` allocated in RAM upfront, slots activated on demand).

    Control arm #3 in Exp 3: pays the FULL ``max_rings`` memory footprint from step 0 while
    activating rings ``0..n_active-1`` with exact zero-init ``B_i = 0`` for zero-disruption activation.
    """

    def __init__(
        self,
        latent_dim: int,
        mem_dim: int = 16,
        action_dim: int = 2,
        *,
        max_rings: int = 4,
        init_active: int = 1,
        ring_dim: Optional[int] = None,
        ring_hidden_dim: int = 20,
        param_mode: str = "cyclic_givens",
    ) -> None:
        super().__init__(latent_dim, mem_dim, action_dim)
        self.max_rings = max(1, int(max_rings))
        self.ring_dim = int(ring_dim or mem_dim)
        self.n_active = min(max(1, int(init_active)), self.max_rings)

        self.rings = nn.ModuleList()
        self.readouts = nn.ModuleList()
        half = self.ring_dim // 2
        for r_idx in range(self.max_rings):
            ring = EventClockedOrthogonalRing(
                latent_dim=self.latent_dim,
                state_dim=self.ring_dim,
                hidden_dim=int(ring_hidden_dim),
                action_dim=self.action_dim,
                param_mode=param_mode,
            )
            if r_idx > 0 and param_mode == "cyclic_givens":
                with torch.no_grad():
                    offset = math.pi / (8.0 + 3.0 * float(r_idx - 1))
                    ring.base_rot[:half].add_(offset)
                    ring.base_rot[half:].add_(offset * 0.61803398875)
            self.rings.append(ring)
            proj = nn.Linear(self.ring_dim, self.mem_dim, bias=False)
            if r_idx < self.n_active:
                nn.init.eye_(proj.weight) if self.ring_dim == self.mem_dim else nn.init.orthogonal_(proj.weight)
            else:
                nn.init.zeros_(proj.weight)  # Exact zero-disruption on slot activation!
            self.readouts.append(proj)

    def activate_next_slot(self) -> int:
        """Activate next pre-allocated ring slot (``B_{slot} == 0`` -> bit-exact 0.0 disruption)."""
        if self.n_active >= self.max_rings:
            return self.n_active
        slot = self.n_active
        nn.init.zeros_(self.readouts[slot].weight)
        self.n_active += 1
        return self.n_active

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
        return [ring.init_state(batch_size, device=device, dtype=dtype) for ring in self.rings]

    def step(
        self,
        state: List[torch.Tensor],
        z_t: torch.Tensor,
        delta_jepa: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        next_states: List[torch.Tensor] = list(state)
        m_acc = z_t.new_zeros(z_t.size(0), self.mem_dim)
        g_list = []
        for idx in range(self.n_active):
            hn, diag = self.rings[idx].step(state[idx], z_t, delta_jepa, prev_action)
            next_states[idx] = hn
            m_acc = m_acc + self.readouts[idx](self.rings[idx].readout(hn))
            g_list.append(diag["g_mean"])
        return next_states, m_acc, {
            "g_mean": torch.stack(g_list, dim=0).mean(dim=0),
            "h_raw": torch.cat([next_states[i] for i in range(self.n_active)], dim=-1),
        }

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        return max(_ring_orthogonality_error_fp64(self.rings[i]) for i in range(self.n_active))

    def active_rings(self) -> int:
        return self.n_active


class OnlineLoRAAdapter(nn.Module):
    """Compact low-rank action + latent residual adapter for Equal-Budget Multi-Slot Routing (Exp 3)."""

    def __init__(self, latent_dim: int, action_dim: int, *, rank: int = 3) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.rank = max(1, int(rank))
        in_dim = 2 * self.latent_dim + self.action_dim
        self.act_a = nn.Linear(in_dim, self.rank, bias=False)
        self.act_b = nn.Linear(self.rank, self.action_dim, bias=True)
        nn.init.normal_(self.act_a.weight, std=0.05)
        nn.init.zeros_(self.act_b.weight)
        nn.init.zeros_(self.act_b.bias)
        # Forward latent residual branch so equal-budget surprise router can score this LoRA slot!
        self.pred_a = nn.Linear(self.latent_dim + self.action_dim, self.rank, bias=False)
        self.pred_b = nn.Linear(self.rank, self.latent_dim, bias=True)
        nn.init.normal_(self.pred_a.weight, std=0.05)
        nn.init.zeros_(self.pred_b.weight)
        nn.init.zeros_(self.pred_b.bias)

    def predict_delta(self, z_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.pred_b(self.pred_a(torch.cat([z_t, action], dim=-1)))

    def control_action(self, a_base: torch.Tensor, z_t: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_t, z_goal.detach() - z_t, a_base], dim=-1)
        return (a_base + self.act_b(self.act_a(feat))).clamp(-1.0, 1.0)

    def param_count(self) -> int:
        return count_parameters(self)


# ---------------------------------------------------------------------------
# 8. Unified Strict-Parity World Model & Shared Training / Health Harness
# ---------------------------------------------------------------------------


PARITY_MEMORY_KINDS: Tuple[str, ...] = (
    "none",
    "ema",
    "event_buffer",
    "gru",
    "lstm",
    "non_orthogonal_recurrent",
    "mqr_1ring",
    "mqr_fixed_multiring",
    "mqr_prealloc_pool",
)


@dataclass
class SharedParityTrainConfig:
    """Single source of truth enforcing EXACT shared training loop / LR / batch / loss weights."""

    # Model dimensions & modality
    obs_dim: int = 16
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    mem_dim: int = 16
    hidden_dim: int = 64
    ring_hidden_dim: int = 20
    mem_hidden_dim: Optional[int] = None   # tuned by match_baseline_param_budget for GRU/LSTM
    n_rings: int = 4                       # for mqr_fixed_multiring / mqr_prealloc_pool
    buffer_capacity: int = 4
    modality: str = "state"                # "state" or "rgb"
    visual_cfg: Optional[VisualSharedConfig] = None
    projector_norm: str = "hidden_batch"   # "hidden_batch" (official), "layer", "batch", "none"
    # Isolated experimental factors
    memory_kind: str = "none"              # one of PARITY_MEMORY_KINDS
    regularizer: str = "official_sadl"     # "none", "sigreg", "official_sadl", "local_sadl"
    actor_mode: str = "direct_tanh_mse"    # "official_intact_nll", "direct_tanh_mse", "none"
    intent_mode: str = "goal_displacement" # "goal_displacement" or "waypoint"
    predict_residual: bool = True
    detach_pred_target: bool = True
    # Shared loss weights (IDENTICAL across all comparable arms!)
    w_pred: float = 1.0
    w_goal_act: float = 1.5
    w_local_act: float = 0.5
    w_erasure: float = 0.15
    erasure_prob: float = 0.15
    erasure_mode: str = "memjepa_suffix"   # "memjepa_suffix" or "iid"
    prev_action_dropout: float = 0.0
    # Regularizer hyperparams
    lambda_d: float = 0.015
    lambda_s: float = 0.01
    sadl_snr: float = 9.0
    sadl_ridge: float = 1e-3
    w_sigreg: float = 0.02
    sigreg_knots: int = 17
    sigreg_num_proj: int = 256
    # Shared optimizer & schedule (IDENTICAL across all comparable arms!)
    steps: int = 300
    batch_size: int = 32
    dense_batch_size: int = 256
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    lr_schedule: str = "cosine"            # "cosine" or "constant"
    warmup_frac: float = 0.05

    def recipe_hash(self) -> str:
        """SHA-256 over the shared training hyperparameters (excluding ``memory_kind``/``regularizer``)."""
        core = {
            k: getattr(self, k)
            for k in (
                "obs_dim", "action_dim", "enc_dim", "latent_dim", "mem_dim", "hidden_dim",
                "modality", "projector_norm", "actor_mode", "intent_mode", "w_pred",
                "w_goal_act", "w_local_act", "w_erasure", "erasure_prob", "erasure_mode",
                "prev_action_dropout", "steps", "batch_size", "dense_batch_size",
                "lr", "weight_decay", "grad_clip", "lr_schedule", "warmup_frac",
            )
        }
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


def build_parity_memory(cfg: SharedParityTrainConfig) -> ParityMemoryBase:
    """Instantiate any memory arm implementing ``ParityMemoryBase`` with fixed width ``cfg.mem_dim``."""
    kind = str(cfg.memory_kind).lower()
    if kind == "none":
        return ZeroParityMemory(cfg.latent_dim, cfg.mem_dim, cfg.action_dim)
    if kind == "ema":
        return PlainEMAMemory(cfg.latent_dim, cfg.mem_dim, cfg.action_dim)
    if kind == "event_buffer":
        return FixedCapacityEventBufferMemory(
            cfg.latent_dim, cfg.mem_dim, cfg.action_dim, capacity=cfg.buffer_capacity
        )
    if kind == "gru":
        return MatchedGRUMemory(cfg.latent_dim, cfg.mem_dim, cfg.action_dim, hidden_dim=cfg.mem_hidden_dim)
    if kind == "lstm":
        return MatchedLSTMMemory(cfg.latent_dim, cfg.mem_dim, cfg.action_dim, hidden_dim=cfg.mem_hidden_dim)
    if kind == "non_orthogonal_recurrent":
        return NonOrthogonalRecurrentMemory(
            cfg.latent_dim,
            cfg.mem_dim,
            cfg.action_dim,
            ring_hidden_dim=int(cfg.mem_hidden_dim or cfg.ring_hidden_dim),
        )
    if kind == "mqr_1ring":
        return Fixed1RingMemory(
            cfg.latent_dim, cfg.mem_dim, cfg.action_dim, ring_hidden_dim=cfg.ring_hidden_dim
        )
    if kind == "mqr_fixed_multiring":
        return FixedFinalCapacityMultiRingMemory(
            cfg.latent_dim, cfg.mem_dim, cfg.action_dim, n_rings=cfg.n_rings, ring_hidden_dim=cfg.ring_hidden_dim
        )
    if kind == "mqr_prealloc_pool":
        return PreAllocatedRingPoolMemory(
            cfg.latent_dim, cfg.mem_dim, cfg.action_dim, max_rings=cfg.n_rings, init_active=1, ring_hidden_dim=cfg.ring_hidden_dim
        )
    raise ValueError(f"Unknown memory_kind={cfg.memory_kind!r}; expected one of {PARITY_MEMORY_KINDS}")


class UnifiedParityWorldModel(nn.Module):
    """Strict-parity JEPA world model sharing ONE identical encoder/projector/predictor/actor across arms.

    Supports injecting an existing ``(encoder, projector)`` pair so Experiment 1 can initialize all
    arms from the EXACT same weights and isolate ONE variable (SADL vs None, MQR vs Non-Orthogonal
    vs GRU vs LSTM vs Fixed-Multi-Ring vs Pre-Allocated-Pool).
    """

    def __init__(
        self,
        cfg: SharedParityTrainConfig,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
        memory: Optional[ParityMemoryBase] = None,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        if encoder is not None and projector is not None:
            self.encoder = encoder
            self.projector = projector
        elif cfg.modality == "rgb":
            vcfg = copy.deepcopy(cfg.visual_cfg) if cfg.visual_cfg is not None else VisualSharedConfig(
                action_dim=cfg.action_dim, enc_dim=cfg.enc_dim, latent_dim=cfg.latent_dim, hidden_dim=cfg.hidden_dim
            )
            enc_b, proj_b = build_visual_encoder_projector(vcfg)
            if cfg.projector_norm == "hidden_batch" and projector is None:
                proj_b = build_official_projector(vcfg.enc_dim, vcfg.hidden_dim, vcfg.latent_dim, norm="hidden_batch")
            self.encoder = encoder or enc_b
            self.projector = projector or proj_b
        else:
            self.encoder = encoder or build_shared_encoder(cfg.obs_dim, cfg.hidden_dim, cfg.enc_dim)
            self.projector = projector or build_official_projector(
                cfg.enc_dim, cfg.hidden_dim, cfg.latent_dim, norm=cfg.projector_norm
            )

        self.memory: ParityMemoryBase = memory if memory is not None else build_parity_memory(cfg)

        # Shared fixed-width JEPA forward predictor P_phi(z_t, m_t, a_t) -> z_{t+1}
        self.predictor = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.mem_dim + cfg.action_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
        )

        # Shared INTACT action operator (4-slot official NLL OR direct tanh MSE)
        self.action_encoder: Optional[OfficialActionEmbedder] = None
        self.official_actor: Optional[OfficialIntentActionActor] = None
        self.action_operator: Optional[nn.Sequential] = None
        if cfg.actor_mode == "official_intact_nll":
            self.action_encoder = OfficialActionEmbedder(cfg.action_dim, cfg.latent_dim, mlp_scale=2)
            self.official_actor = OfficialIntentActionActor(
                latent_dim=cfg.latent_dim,
                action_emb_dim=cfg.latent_dim,
                action_dim=cfg.action_dim,
                mem_dim=cfg.mem_dim,
                hidden_dim=cfg.hidden_dim,
                depth=2,
                tanh_mean=True,
            )
        elif cfg.actor_mode == "direct_tanh_mse":
            # Exact 4-slot bilinear grammar [z_t, m_t, z_t * m_t, prev_action, mem]
            self.action_operator = nn.Sequential(
                nn.Linear(3 * cfg.latent_dim + cfg.mem_dim + cfg.action_dim, cfg.hidden_dim),
                nn.LayerNorm(cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.LayerNorm(cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, cfg.action_dim),
            )

        # Regularizer
        if cfg.regularizer == "official_sadl":
            self.regularizer: Optional[nn.Module] = OfficialSADL(
                output_regularizer="sigreg",
                lambda_d=cfg.lambda_d,
                lambda_s=cfg.lambda_s,
                snr=cfg.sadl_snr,
                ridge=cfg.sadl_ridge,
                sigreg_knots=cfg.sigreg_knots,
                sigreg_num_proj=cfg.sigreg_num_proj,
            )
        elif cfg.regularizer == "sigreg":
            self.regularizer = OfficialSIGReg(knots=cfg.sigreg_knots, num_proj=cfg.sigreg_num_proj)
        elif cfg.regularizer == "local_sadl":
            self.regularizer = SupplyAndDemandLoss(
                gamma=cfg.sadl_snr, rho=cfg.sadl_ridge, lambda_d=cfg.lambda_d, lambda_s=cfg.lambda_s
            )
        else:
            self.regularizer = None

    def encode(
        self,
        obs: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.modality == "rgb":
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
            rgb_chw = normalize_rgb_tensor(obs, device=dev, dtype=dt)
            if rgb_chw.ndim == 5:
                bsz, t_len, ch, h_im, w_im = rgb_chw.shape
                p_f = proprio.to(dev, dt).reshape(bsz * t_len, -1) if proprio is not None else None
                h = self.encoder(rgb_chw.reshape(bsz * t_len, ch, h_im, w_im), p_f)
                z = self.projector(h)
                return h.view(bsz, t_len, -1), z.view(bsz, t_len, -1)
            p_f = proprio.to(dev, dt).reshape(rgb_chw.size(0), -1) if proprio is not None else None
            h = self.encoder(rgb_chw, p_f)
            return h, self.projector(h)

        orig = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        h = self.encoder(flat)
        z = self.projector(h)
        return h.view(*orig, -1), z.view(*orig, -1)

    def predict_next(self, z_t: torch.Tensor, m_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        out = self.predictor(torch.cat([z_t, m_t, action], dim=-1))
        return (z_t + out) if self.cfg.predict_residual else out

    def apply_action_head(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.official_actor is not None and self.action_encoder is not None:
            pa_emb = self.action_encoder(prev_action)
            mean, log_std = self.official_actor(z_t, intent, pa_emb, mem=m_t)
            return mean, log_std
        if self.action_operator is not None:
            feat = torch.cat([z_t, intent, z_t * intent, m_t, prev_action], dim=-1)
            return torch.tanh(self.action_operator(feat)), None
        raise RuntimeError("World model has no direct action head (actor_mode='none')")

    def act_direct(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        intent = z_goal.detach() - z_t
        mean, _ = self.apply_action_head(z_t, m_t, intent, prev_action)
        return mean

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        horizon: int = 3,
        num_samples: int = 64,
        n_steps: int = 3,
        topk: int = 12,
        seed: int = 0,
    ) -> torch.Tensor:
        bsz = z_t.size(0)
        zc, pac = z_t, prev_action
        refs = []
        for _ in range(horizon):
            ad = self.act_direct(zc, m_t, z_goal, pac).clamp(-1.0, 1.0)
            refs.append(ad)
            zc = self.predict_next(zc, m_t, ad)
            pac = ad
        ref_plan = torch.stack(refs, dim=1)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            z_cur = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            m_rep = m_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            for h_i in range(horizon):
                z_cur = self.predict_next(z_cur, m_rep, cands[:, :, h_i, :].reshape(bsz * n_s, -1))
            return ((z_cur.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        best, _, _ = official_guarded_cem_solve(
            ref_plan, cost_fn, num_samples=num_samples, n_steps=n_steps, topk=topk, seed=seed
        )
        return best[:, 0]

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        horizon: int = 4,
        num_samples: int = 192,
        n_steps: int = 5,
        topk: int = 24,
        seed: int = 0,
    ) -> torch.Tensor:
        bsz = z_t.size(0)
        zg_det = z_goal.detach()

        def cost_fn(cands: torch.Tensor) -> torch.Tensor:
            n_s = cands.size(1)
            z_cur = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            m_rep = m_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
            for h_i in range(horizon):
                z_cur = self.predict_next(z_cur, m_rep, cands[:, :, h_i, :].reshape(bsz * n_s, -1))
            return ((z_cur.view(bsz, n_s, -1) - zg_det.unsqueeze(1)) ** 2).sum(dim=-1)

        plan, _, _ = official_pure_cem_solve(
            bsz, horizon, self.cfg.action_dim, cost_fn,
            num_samples=num_samples, n_steps=n_steps, topk=topk,
            device=z_t.device, dtype=z_t.dtype, seed=seed,
        )
        return plan[:, 0]

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Causal sequence forward returning ``h_enc``, ``z_seq``, ``m_seq``, ``z_pred_seq``, ``state_last``."""
        h_seq, z_seq = self.encode(obs_seq, proprio_seq)
        bsz, t_len, _ = z_seq.shape
        dev, dt = z_seq.device, z_seq.dtype
        z_in = z_seq * erasure_mask.unsqueeze(-1) if erasure_mask is not None else z_seq

        mem_state = self.memory.init_state(bsz, dev, dt)
        pa0 = torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)
        m_list, zpred_list, hraw_list, g_list = [], [], [], []
        prev_z: Optional[torch.Tensor] = None
        prev_m: Optional[torch.Tensor] = None

        for t in range(t_len):
            zt_in = z_in[:, t]
            pa = pa0 if t == 0 else act_seq[:, t - 1]
            if prev_z is None or prev_m is None:
                dj = torch.zeros_like(zt_in)
            else:
                with torch.no_grad():
                    z_hat_prev = self.predict_next(prev_z.detach(), prev_m.detach(), pa)
                dj = zt_in - z_hat_prev
            mem_state, m_t, diag = self.memory.step(mem_state, zt_in, dj, pa)
            m_list.append(m_t)
            hraw_list.append(diag.get("h_raw", m_t))
            g_list.append(diag["g_mean"])
            if t < t_len - 1:
                zpred_list.append(self.predict_next(z_seq[:, t], m_t, act_seq[:, t]))
            prev_z = z_seq[:, t]
            prev_m = m_t

        return {
            "h_enc": h_seq,
            "z_seq": z_seq,
            "m_seq": torch.stack(m_list, dim=1),
            "h_raw_seq": torch.stack(hraw_list, dim=1),
            "z_pred_seq": torch.stack(zpred_list, dim=1) if zpred_list else z_seq[:, :0],
            "g_mean_seq": torch.stack(g_list, dim=1),
            "state_last": mem_state,
        }

    def training_loss_on_batch(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        goal_obs: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        control_mask: Optional[torch.Tensor] = None,
        proprio_seq: Optional[torch.Tensor] = None,
        goal_proprio: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Unified loss shared identically across ALL comparable Experiment 1/3 models."""
        cfg = self.cfg
        roll = self.forward_sequence(obs_seq, act_seq, proprio_seq=proprio_seq)
        h_seq, z_seq, m_seq, z_pred = roll["h_enc"], roll["z_seq"], roll["m_seq"], roll["z_pred_seq"]
        h_goal, z_goal = self.encode(goal_obs, goal_proprio)
        bsz, t_len, _ = z_seq.shape
        t_trans = t_len - 1
        dev, dt = z_seq.device, z_seq.dtype

        vm = (
            valid_mask[:, :t_trans].to(dtype=dt)
            if valid_mask is not None
            else torch.ones(bsz, t_trans, device=dev, dtype=dt)
        )
        cm = (
            control_mask[:, :t_trans].to(dtype=dt)
            if control_mask is not None
            else vm
        )
        vm_sum = vm.sum().clamp_min(1.0)
        cm_sum = cm.sum().clamp_min(1.0)

        # 1) JEPA forward prediction loss
        z_tgt = z_seq[:, 1:].detach() if cfg.detach_pred_target else z_seq[:, 1:]
        pred_err = (z_pred - z_tgt).square().mean(dim=-1)
        loss_pred = (pred_err * vm).sum() / vm_sum

        # 2) INTACT Action losses (goal + local)
        if cfg.actor_mode != "none":
            pa0 = torch.zeros(bsz, 1, cfg.action_dim, device=dev, dtype=dt)
            pa_seq = torch.cat([pa0, act_seq[:, : max(t_trans - 1, 0)]], dim=1)
            if cfg.prev_action_dropout > 0.0:
                keep = (torch.rand(bsz, t_trans, 1, generator=rng, device=dev) > cfg.prev_action_dropout).to(dt)
                pa_seq = keep * pa_seq

            z_cur = z_seq[:, :-1]
            m_cur = m_seq[:, :-1]
            a_tgt = act_seq[:, :t_trans]
            zg_exp = z_goal.detach().unsqueeze(1).expand_as(z_cur)
            goal_intent = zg_exp - z_cur
            if cfg.intent_mode == "waypoint":
                rem = torch.arange(t_trans, 0, -1, device=dev, dtype=dt).view(1, -1, 1)
                goal_intent = goal_intent / rem
            local_intent = z_seq[:, 1:] - z_cur

            a_g, ls_g = self.apply_action_head(z_cur, m_cur, goal_intent, pa_seq)
            a_l, ls_l = self.apply_action_head(z_cur, m_cur, local_intent, pa_seq)

            if ls_g is not None and ls_l is not None:
                nll_g = 0.5 * ((a_tgt - a_g).square() * torch.exp(-2.0 * ls_g) + 2.0 * ls_g).mean(dim=-1)
                nll_l = 0.5 * ((a_tgt - a_l).square() * torch.exp(-2.0 * ls_l) + 2.0 * ls_l).mean(dim=-1)
                loss_goal = (nll_g * cm).sum() / cm_sum
                loss_local = (nll_l * cm).sum() / cm_sum
            else:
                loss_goal = ((a_g - a_tgt).square().mean(dim=-1) * cm).sum() / cm_sum
                loss_local = ((a_l - a_tgt).square().mean(dim=-1) * cm).sum() / cm_sum
        else:
            loss_goal = z_seq.new_zeros(())
            loss_local = z_seq.new_zeros(())

        # 3) Optional MemJEPA erasure regularization (clean targets!)
        if cfg.w_erasure > 0.0 and cfg.memory_kind != "none" and t_len > 2:
            if cfg.erasure_mode == "memjepa_suffix":
                _, e_mask = apply_memjepa_suffix_erasure(z_seq, k_vis=2, p_full=1.0 - cfg.erasure_prob, rng=rng)
            else:
                e_mask = (torch.rand(bsz, t_len, generator=rng, device=dev) > cfg.erasure_prob).to(dt)
                e_mask[:, 0] = 1.0
            roll_er = self.forward_sequence(obs_seq, act_seq, proprio_seq=proprio_seq, erasure_mask=e_mask)
            loss_er = ((roll_er["z_pred_seq"] - z_seq[:, 1:].detach()).square().mean(dim=-1) * vm).sum() / vm_sum
            if cfg.actor_mode != "none":
                a_er, _ = self.apply_action_head(
                    z_seq[:, :-1], roll_er["m_seq"][:, :-1], z_goal.detach().unsqueeze(1) - z_seq[:, :-1], pa_seq
                )
                loss_er = loss_er + ((a_er - act_seq[:, :t_trans]).square().mean(dim=-1) * cm).sum() / cm_sum
        else:
            loss_er = z_seq.new_zeros(())

        # 4) Representation anti-collapse regularizer (3D [B, T+1, D] exact parity with MQRJEPAGrowWorldModel)
        reg_diag: Dict[str, float] = {}
        if isinstance(self.regularizer, OfficialSADL):
            h_3d = torch.cat([h_seq, h_goal.unsqueeze(1)], dim=1)
            z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
            loss_reg, reg_diag = self.regularizer(h_3d, z_3d, z_time_first=False)
        elif isinstance(self.regularizer, OfficialSIGReg):
            z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
            loss_reg = float(cfg.w_sigreg) * self.regularizer(z_3d.transpose(0, 1))
        elif isinstance(self.regularizer, SupplyAndDemandLoss):
            h_pool = torch.cat([h_seq.reshape(-1, h_seq.size(-1)), h_goal], dim=0)
            z_pool = torch.cat([z_seq.reshape(-1, z_seq.size(-1)), z_goal], dim=0)
            loss_reg, reg_diag = self.regularizer(h_pool, z_pool)
        else:
            loss_reg = z_seq.new_zeros(())

        total = (
            float(cfg.w_pred) * loss_pred
            + float(cfg.w_goal_act) * loss_goal
            + float(cfg.w_local_act) * loss_local
            + float(cfg.w_erasure) * loss_er
            + loss_reg
        )
        metrics: Dict[str, float] = {
            "loss": float(total.detach()),
            "loss_pred": float(loss_pred.detach()),
            "loss_goal": float(loss_goal.detach()),
            "loss_local": float(loss_local.detach()),
            "loss_erasure": float(loss_er.detach()),
            "loss_reg": float(loss_reg.detach()),
        }
        metrics.update({k: v for k, v in reg_diag.items() if isinstance(v, (int, float))})
        return total, metrics

    # -- Online step-by-step control hook (compatible with continual_stream_v4 & closed-loop eval) --
    def reset_online_state(self, batch_size: int = 1) -> Dict[str, Any]:
        p = next(self.parameters())
        return {
            "mem_state": self.memory.init_state(batch_size, p.device, p.dtype),
            "prev_z": None,
            "prev_m": None,
            "last_m": torch.zeros(batch_size, self.cfg.mem_dim, device=p.device, dtype=p.dtype),
        }

    @torch.no_grad()
    def step_online(
        self,
        online_state: Dict[str, Any],
        obs: torch.Tensor,
        prev_action: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        proprio: Optional[torch.Tensor] = None,
        inference_mode: str = "direct",
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        _, z_t = self.encode(obs, proprio)
        if online_state["prev_z"] is None or online_state["prev_m"] is None:
            dj = torch.zeros_like(z_t)
        else:
            z_hat = self.predict_next(online_state["prev_z"], online_state["prev_m"], prev_action)
            dj = z_t - z_hat
        next_ms, m_t, _ = self.memory.step(online_state["mem_state"], z_t, dj, prev_action)
        online_state["mem_state"] = next_ms
        online_state["prev_z"] = z_t
        online_state["prev_m"] = m_t
        online_state["last_m"] = m_t

        if inference_mode == "direct":
            act = self.act_direct(z_t, m_t, z_goal, prev_action)
        elif inference_mode == "guarded":
            act = self.act_guarded(z_t, m_t, z_goal, prev_action, seed=seed)
        elif inference_mode == "pure_cem":
            act = self.act_pure_cem(z_t, m_t, z_goal, seed=seed)
        else:
            raise ValueError(f"Unknown inference_mode: {inference_mode!r}")
        return act, online_state


# ---------------------------------------------------------------------------
# 9. Parameter-Budget Matcher, Shared Trainer & Representation Health Probes
# ---------------------------------------------------------------------------


def match_baseline_param_budget(
    memory_kind: str,
    target_params: int,
    base_cfg: SharedParityTrainConfig,
    *,
    min_mem_hidden: int = 12,
    max_mem_hidden: int = 128,
) -> SharedParityTrainConfig:
    """Match ``memory_kind`` total parameter count to ``>= target_params`` (closest fair match)
    WITHOUT altering the shared encoder/projector/predictor/actor dimensions!
    """
    cfg_out = copy.deepcopy(base_cfg)
    cfg_out.memory_kind = str(memory_kind)
    if memory_kind not in ("gru", "lstm", "non_orthogonal_recurrent"):
        return cfg_out

    best_h = base_cfg.mem_dim
    best_diff = float("inf")
    found_ge = False
    for h in range(min_mem_hidden, max_mem_hidden + 1, 2):
        trial = copy.deepcopy(cfg_out)
        trial.mem_hidden_dim = h
        n_p = count_parameters(UnifiedParityWorldModel(trial))
        if n_p >= target_params:
            diff = n_p - target_params
            if not found_ge or diff < best_diff:
                best_diff = diff
                best_h = h
                found_ge = True
            break
        if not found_ge and abs(target_params - n_p) < best_diff:
            best_diff = abs(target_params - n_p)
            best_h = h
    cfg_out.mem_hidden_dim = best_h
    return cfg_out


@torch.no_grad()
def linear_probe_accuracy(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    eval_feats: np.ndarray,
    eval_labels: np.ndarray,
    *,
    ridge_alpha: float = 1.0,
) -> float:
    """Closed-form Ridge linear probe accuracy for history decodability (Experiment 1 metric)."""
    x_tr = np.asarray(train_feats, dtype=np.float64)
    y_tr = np.asarray(train_labels, dtype=np.float64).reshape(-1)
    x_ev = np.asarray(eval_feats, dtype=np.float64)
    y_ev = np.asarray(eval_labels, dtype=np.float64).reshape(-1)
    if len(x_tr) < 2 or len(x_ev) < 1:
        return 0.0
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-5)
    xn_tr = np.concatenate([(x_tr - mu) / sd, np.ones((len(x_tr), 1))], axis=1)
    xn_ev = np.concatenate([(x_ev - mu) / sd, np.ones((len(x_ev), 1))], axis=1)
    p = xn_tr.shape[1]
    reg = ridge_alpha * np.eye(p, dtype=np.float64)
    reg[-1, -1] = 1e-6
    classes = np.unique(y_tr)
    if len(classes) <= 2:
        w = np.linalg.solve(xn_tr.T @ xn_tr + reg, xn_tr.T @ y_tr)
        preds = xn_ev @ w
        if np.min(y_tr) < 0.0:
            return float(np.mean(np.sign(preds) == np.sign(y_ev)))
        thresh = 0.5 * (float(classes.min()) + float(classes.max()))
        return float(np.mean((preds >= thresh) == (y_ev >= thresh)))
    # Multi-class one-hot Ridge probe
    y_oh = (y_tr[:, None] == classes[None, :]).astype(np.float64)
    w = np.linalg.solve(xn_tr.T @ xn_tr + reg, xn_tr.T @ y_oh)
    pred_cls = classes[np.argmax(xn_ev @ w, axis=1)]
    return float(np.mean(pred_cls == y_ev))


def _infer_proprio_dim(cfg: Any, episodes: Sequence[Any]) -> int:
    """Infer ``proprio_dim`` from ``cfg.visual_cfg`` or the first visual episode."""
    vcfg = getattr(cfg, "visual_cfg", None)
    if vcfg is not None and getattr(vcfg, "proprio_dim", None) is not None:
        return int(vcfg.proprio_dim)
    if len(episodes) > 0:
        ep0 = episodes[0]
        for key in ("proprio_seq", "nav_proprio", "full_proprio", "traj_proprio", "goal_proprio"):
            val = _ep_field(ep0, key)
            if val is not None:
                arr = np.asarray(val)
                if arr.ndim >= 1 and arr.shape[-1] > 0:
                    return int(arr.shape[-1])
    return 0


@torch.no_grad()
def measure_representation_health(
    model: UnifiedParityWorldModel,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    *,
    proprio_seq: Optional[torch.Tensor] = None,
    labels: Optional[np.ndarray] = None,
    collapse_rank_thresh: float = 2.0,
) -> Dict[str, float]:
    """Measure all 6 Experiment-1 representation health diagnostics cleanly (CPU & CUDA safe)."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    obs_d = obs_seq.to(dev) if model.cfg.modality != "rgb" else obs_seq
    act_d = act_seq.to(dev)
    prop_d = proprio_seq.to(dev) if proprio_seq is not None else None
    roll = model.forward_sequence(obs_d, act_d, proprio_seq=prop_d)
    h_flat = roll["h_enc"].reshape(-1, roll["h_enc"].size(-1)).float()
    z_flat = roll["z_seq"].reshape(-1, roll["z_seq"].size(-1)).float()
    m_flat = roll["m_seq"].reshape(-1, roll["m_seq"].size(-1)).float()
    hr_flat = roll["h_raw_seq"].reshape(-1, roll["h_raw_seq"].size(-1)).float()

    er_h = effective_rank(h_flat)
    er_z = effective_rank(z_flat)
    er_m = effective_rank(m_flat)
    er_hr = effective_rank(hr_flat)
    exc_h, _ = official_relative_excitation(h_flat)
    exc_z, _ = official_relative_excitation(z_flat)
    tr_hz, _ = official_canonical_transmission(h_flat, z_flat.detach())

    probe_acc = float("nan")
    if labels is not None and len(labels) >= 6:
        m_last = roll["m_seq"][:, -1].detach().cpu().numpy()
        split = max(2, int(0.7 * len(labels)))
        probe_acc = linear_probe_accuracy(m_last[:split], labels[:split], m_last[split:], labels[split:])

    model.train(was_train)
    return {
        "eff_rank_h": float(er_h),
        "eff_rank_z": float(er_z),
        "eff_rank_m": float(er_m),
        "eff_rank_h_raw": float(er_hr),
        "exc_h": float(exc_h.item()),
        "exc_z": float(exc_z.item()),
        "transmission_hz": float(tr_hz.item()),
        "collapsed_h": float(er_h < collapse_rank_thresh),
        "collapsed_z": float(er_z < collapse_rank_thresh),
        "ortho_err": float(model.memory.orthogonality_error()),
        "spectral_radius": float(model.memory.spectral_radius()),
        "linear_history_decodability": probe_acc,
        "param_count": float(count_parameters(model)),
        "memory_param_count": float(count_parameters(model.memory)),
        "memory_runtime_bytes": float(model.memory.runtime_bytes()),
    }


@dataclass
class TrainingAuditRecord:
    """Auditable record proving exact recipe/seed/param parity across trained arms."""

    memory_kind: str
    regularizer: str
    recipe_hash: str
    param_count: int
    memory_param_count: int
    steps: int
    elapsed_ms: float
    final_loss: float
    health: Dict[str, float]


def train_parity_world_model(
    model: UnifiedParityWorldModel,
    train_episodes: Sequence[Any],
    cfg: Optional[SharedParityTrainConfig] = None,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> Tuple[UnifiedParityWorldModel, TrainingAuditRecord]:
    """EXACT shared training loop enforcing identical LR / schedule / batching / loss weights across arms.

    Keeps RGB datasets as CPU ``uint8`` tensors and streams only indexed minibatches to ``device``
    so CUDA VRAM stays strictly bounded.
    """
    t0 = time.perf_counter()
    use_cfg = cfg if cfg is not None else model.cfg
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = model.to(dev)

    if use_cfg.modality == "rgb":
        prop_dim = _infer_proprio_dim(use_cfg, train_episodes)
        data = collate_visual_trajectories(train_episodes, action_dim=use_cfg.action_dim, proprio_dim=prop_dim)
        obs_all = data["rgb_seq"]
        prop_all: Optional[torch.Tensor] = data.get("proprio_seq")
        act_all = data["act_seq"]
        goal_all = data["goal_rgb"]
        goal_prop: Optional[torch.Tensor] = data.get("goal_proprio")
        vm_all = data["valid_mask"]
        cm_all = data["control_mask"]
    else:
        data = collate_full_trajectories(train_episodes, action_dim=use_cfg.action_dim, device=dev)
        obs_all = data["obs_seq"]
        prop_all = None
        act_all = data["act_seq"]
        goal_all = data["goal_obs"]
        goal_prop = None
        vm_all = data["valid_mask"]
        cm_all = data["control_mask"]

    src_dev = obs_all.device
    n_eps = int(obs_all.size(0))
    n_steps = max(1, int(use_cfg.steps))
    mb = min(max(1, int(use_cfg.batch_size)), n_eps)

    opt = torch.optim.AdamW(model.parameters(), lr=float(use_cfg.lr), weight_decay=float(use_cfg.weight_decay))
    warmup_steps = max(1, int(round(use_cfg.warmup_frac * n_steps))) if use_cfg.warmup_frac > 0 else 0

    def _lr_mult(step_i: int) -> float:
        if warmup_steps > 0 and step_i < warmup_steps:
            return 0.1 + 0.9 * float(step_i + 1) / float(warmup_steps)
        if use_cfg.lr_schedule == "constant":
            return 1.0
        prog = float(step_i - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    rng_idx = torch.Generator(device=src_dev).manual_seed(int(seed) + 1009)
    rng_dev = torch.Generator(device=dev).manual_seed(int(seed) + 1009)

    model.train()
    last_loss = 0.0
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        idx = (
            torch.randint(0, n_eps, (mb,), generator=rng_idx, device=src_dev)
            if mb < n_eps
            else torch.arange(n_eps, device=src_dev)
        )
        obs_b = obs_all[idx].to(dev, non_blocking=True)
        act_b = act_all[idx].to(dev, non_blocking=True)
        goal_b = goal_all[idx].to(dev, non_blocking=True)
        vm_b = vm_all[idx].to(dev, non_blocking=True)
        cm_b = cm_all[idx].to(dev, non_blocking=True)
        prop_b = prop_all[idx].to(dev, non_blocking=True) if prop_all is not None else None
        gprop_b = goal_prop[idx].to(dev, non_blocking=True) if goal_prop is not None else None

        loss, _ = model.training_loss_on_batch(
            obs_b,
            act_b,
            goal_b,
            valid_mask=vm_b,
            control_mask=cm_b,
            proprio_seq=prop_b,
            goal_proprio=gprop_b,
            rng=rng_dev,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(use_cfg.grad_clip))
        opt.step()
        sched.step()
        last_loss = float(loss.detach().item())

    model.eval()
    eval_n = min(n_eps, 32 if use_cfg.modality == "rgb" else 64)
    labels = np.asarray([float(getattr(ep, "regime", 0)) for ep in train_episodes[:eval_n]], dtype=np.float64)
    health = measure_representation_health(
        model,
        obs_all[:eval_n].to(dev),
        act_all[:eval_n].to(dev),
        proprio_seq=prop_all[:eval_n].to(dev) if prop_all is not None else None,
        labels=labels if len(np.unique(labels)) >= 2 else None,
    )
    record = TrainingAuditRecord(
        memory_kind=use_cfg.memory_kind,
        regularizer=use_cfg.regularizer,
        recipe_hash=use_cfg.recipe_hash(),
        param_count=count_parameters(model),
        memory_param_count=count_parameters(model.memory),
        steps=n_steps,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        final_loss=last_loss,
        health=health,
    )
    return model, record


def train_official_model(
    model: Union[OfficialINTACTModel, OfficialLeWMModel, OfficialVJEPA2ACModel],
    train_episodes: Sequence[Any],
    *,
    steps: int = 300,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    grad_clip: float = 1.0,
    lr_schedule: str = "cosine",
    bias_control_windows: bool = True,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> Tuple[Union[OfficialINTACTModel, OfficialLeWMModel, OfficialVJEPA2ACModel], Dict[str, float]]:
    """Shared deterministic training loop for Official INTACT, Official LeWM, and Official V-JEPA 2-AC.

    - Keeps RGB datasets as CPU ``uint8`` and transfers only indexed ``[mb, win_len, ...]`` slices to ``device``.
    - When ``bias_control_windows=True`` (default) and episodes have a pre-decision memory prefix
      (``ctrl_starts > 0``), fits ``ActionStandardizer`` on active control actions and samples
      training windows from ``[ctrl_lo, max_start]`` so official baselines focus on real control transitions.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = model.to(dev)
    cfg = model.cfg

    if cfg.modality == "rgb":
        prop_dim = _infer_proprio_dim(cfg, train_episodes)
        data = collate_visual_trajectories(train_episodes, action_dim=cfg.action_dim, proprio_dim=prop_dim)
        obs_all = data["rgb_seq"]
        prop_all: Optional[torch.Tensor] = data.get("proprio_seq")
        act_all = data["act_seq"]
        goal_all = data["goal_rgb"]
        goal_prop: Optional[torch.Tensor] = data.get("goal_proprio")
        cm_all: Optional[torch.Tensor] = data.get("control_mask")
        cs_all: Optional[torch.Tensor] = data.get("ctrl_starts")
    else:
        data = collate_full_trajectories(train_episodes, action_dim=cfg.action_dim, device=dev)
        obs_all = data["obs_seq"]
        prop_all = None
        act_all = data["act_seq"]
        goal_all = data["goal_obs"]
        goal_prop = None
        cm_all = data.get("control_mask")
        cs_all = data.get("ctrl_starts")

    src_dev = obs_all.device

    # Fit official ActionStandardizer (ddof=1) on active control actions when present
    if hasattr(model, "action_std") and isinstance(model.action_std, ActionStandardizer):
        if bias_control_windows and cm_all is not None and bool((cm_all > 0.5).any().item()):
            act_for_std = act_all[cm_all > 0.5].to(dev)
        else:
            act_for_std = act_all.to(dev)
        model.action_std.fit(act_for_std)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    n_steps = max(1, int(steps))
    warmup = max(1, int(0.01 * n_steps)) if lr_schedule == "cosine" else 0

    def _lrm(s: int) -> float:
        if lr_schedule == "constant":
            return 1.0
        if warmup > 0 and s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, n_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lrm)
    n_eps = int(obs_all.size(0))
    mb = min(max(2, int(batch_size)), n_eps)
    t_full = int(obs_all.size(1))
    win_len = min(t_full, max(cfg.history_size + 1, 8))
    max_start = max(0, t_full - win_len)
    ctrl_lo = 0
    if bias_control_windows and cs_all is not None and cs_all.numel() > 0:
        min_cs = int(cs_all.min().item())
        if min_cs > 0 and t_full - min_cs >= 2:
            ctrl_lo = min(max_start, min_cs)
    elif bias_control_windows and cm_all is not None and bool((cm_all > 0.5).any().item()):
        active_t = torch.nonzero(cm_all.any(dim=0), as_tuple=False).squeeze(-1)
        if active_t.numel() > 0:
            first_c = int(active_t[0].item())
            if first_c > 0 and t_full - first_c >= 2:
                ctrl_lo = min(max_start, first_c)

    rng_idx = torch.Generator(device=src_dev).manual_seed(int(seed) + 2027)

    model.train()
    last_metrics: Dict[str, float] = {}
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        idx = (
            torch.randint(0, n_eps, (mb,), generator=rng_idx, device=src_dev)
            if mb < n_eps
            else torch.arange(n_eps, device=src_dev)
        )
        if max_start > ctrl_lo:
            start = int(torch.randint(ctrl_lo, max_start + 1, (1,), generator=rng_idx, device=src_dev).item())
        else:
            start = ctrl_lo

        o_w = obs_all[idx, start : start + win_len].to(dev, non_blocking=True)
        a_w = act_all[idx, start : start + win_len - 1].to(dev, non_blocking=True)
        p_w = prop_all[idx, start : start + win_len].to(dev, non_blocking=True) if prop_all is not None else None
        g_o = goal_all[idx].to(dev, non_blocking=True)
        g_p = goal_prop[idx].to(dev, non_blocking=True) if goal_prop is not None else None

        if isinstance(model, OfficialINTACTModel):
            loss, last_metrics = model.compute_loss(o_w, a_w, proprio_seq=p_w, goal_obs=g_o, goal_proprio=g_p)
        elif isinstance(model, OfficialLeWMModel):
            loss, last_metrics = model.compute_loss(o_w, a_w, proprio_seq=p_w)
        else:
            s_w = p_w if p_w is not None else (o_w if cfg.modality == "state" else None)
            loss, last_metrics = model.compute_loss(o_w, a_w, state_seq=s_w, proprio_seq=p_w)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
        opt.step()
        sched.step()

    model.eval()
    last_metrics["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    last_metrics["param_count"] = float(count_parameters(model))
    last_metrics["window_start_lo"] = float(ctrl_lo)
    return model, last_metrics


def _unpack_policy_args(*args: Any) -> Tuple[np.ndarray, Optional[np.ndarray], int, np.ndarray]:
    """Support both state ``(obs, step_idx, prev_a)`` and visual ``(rgb, proprio, step_idx, prev_a)``."""
    if len(args) == 3:
        return np.asarray(args[0]), None, int(args[1]), np.asarray(args[2], dtype=np.float32)
    if len(args) == 4:
        return (
            np.asarray(args[0]),
            np.asarray(args[1], dtype=np.float32) if args[1] is not None else None,
            int(args[2]),
            np.asarray(args[3], dtype=np.float32),
        )
    raise TypeError(f"Expected 3 (state) or 4 (visual) policy arguments, got {len(args)}")


@torch.no_grad()
def make_closed_loop_policy(
    agent: Union[
        UnifiedParityWorldModel,
        OfficialINTACTModel,
        OfficialLeWMModel,
        OfficialVJEPA2ACModel,
        OfficialPersistentReplayPredictorTTT,
        JEPATTTSec14ActionCorrectionMLP,
        PlainOLSSystemIDBaseline,
    ],
    ep: Any,
    *,
    inference_mode: str = "direct",
    seed: int = 0,
) -> Callable[..., np.ndarray]:
    """Build a MuJoCo closed-loop policy auto-dispatching state ``(obs, step, prev_a)`` & visual ``(rgb, prop, step, prev_a)``."""
    is_rgb = bool(getattr(getattr(agent, "cfg", None), "modality", "state") == "rgb")
    pre_act = _ep_field(ep, "hist_actions", None)

    if isinstance(agent, UnifiedParityWorldModel):
        dev = next(agent.parameters()).device
        dt = next(agent.parameters()).dtype
        agent.eval()
        if is_rgb:
            g_rgb = _ep_field(ep, "goal_rgb")
            g_prop = _ep_field(ep, "goal_proprio")
            g_prop_t = torch.as_tensor(g_prop, device=dev, dtype=dt).unsqueeze(0) if g_prop is not None else None
            _, z_goal = agent.encode(torch.as_tensor(np.asarray(g_rgb)), proprio=g_prop_t)
            pre_r = _ep_field(ep, "rgb_seq", None)
            pre_p = _ep_field(ep, "proprio_seq", None)
            state = agent.reset_online_state(batch_size=1)
            if pre_r is not None and len(pre_r) > 1:
                for t in range(len(pre_r) - 1):
                    pa_np = (
                        pre_act[min(t - 1, len(pre_act) - 1)]
                        if (pre_act is not None and t > 0 and len(pre_act) > 0)
                        else np.zeros(agent.cfg.action_dim, dtype=np.float32)
                    )
                    pa_t = torch.as_tensor(pa_np, device=dev, dtype=dt).unsqueeze(0)
                    pr_t = torch.as_tensor(pre_p[t], device=dev, dtype=dt).unsqueeze(0) if pre_p is not None else None
                    _, state = agent.step_online(
                        state, torch.as_tensor(np.asarray(pre_r[t])), pa_t, z_goal, proprio=pr_t,
                        inference_mode="direct" if agent.cfg.actor_mode != "none" else "pure_cem", seed=seed + t,
                    )
        else:
            goal_obs_np = np.asarray(_ep_field(ep, "goal_obs"), dtype=np.float32)
            pre_obs = _ep_field(ep, "obs_seq", None)
            _, z_goal = agent.encode(torch.as_tensor(goal_obs_np, device=dev, dtype=dt).unsqueeze(0))
            state = agent.reset_online_state(batch_size=1)
            if pre_obs is not None and len(pre_obs) > 1:
                p_obs_t = torch.as_tensor(pre_obs[:-1], device=dev, dtype=dt)
                for t in range(p_obs_t.size(0)):
                    pa_np = (
                        pre_act[min(t - 1, len(pre_act) - 1)]
                        if (pre_act is not None and t > 0 and len(pre_act) > 0)
                        else np.zeros(agent.cfg.action_dim, dtype=np.float32)
                    )
                    pa_t = torch.as_tensor(pa_np, device=dev, dtype=dt).unsqueeze(0)
                    _, state = agent.step_online(
                        state, p_obs_t[t : t + 1], pa_t, z_goal,
                        inference_mode="direct" if agent.cfg.actor_mode != "none" else "pure_cem", seed=seed + t,
                    )

        def _pol_parity(*args: Any) -> np.ndarray:
            obs_np, prop_np, step_idx, prev_a_np = _unpack_policy_args(*args)
            o_t = torch.as_tensor(obs_np) if is_rgb else torch.as_tensor(obs_np, device=dev, dtype=dt).unsqueeze(0)
            pr_t = torch.as_tensor(prop_np, device=dev, dtype=dt).unsqueeze(0) if (is_rgb and prop_np is not None) else None
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).unsqueeze(0)
            mode = "pure_cem" if agent.cfg.actor_mode == "none" else inference_mode
            act_t, _ = agent.step_online(state, o_t, pa_t, z_goal, proprio=pr_t, inference_mode=mode, seed=seed + step_idx * 17)
            return act_t[0].detach().cpu().numpy().astype(np.float32)

        return _pol_parity

    if isinstance(agent, (OfficialINTACTModel, OfficialLeWMModel, OfficialVJEPA2ACModel)):
        dev = next(agent.parameters()).device
        dt = next(agent.parameters()).dtype
        agent.eval()
        if is_rgb:
            g_rgb = _ep_field(ep, "goal_rgb")
            g_prop = _ep_field(ep, "goal_proprio")
            g_prop_t = torch.as_tensor(g_prop, device=dev, dtype=dt).unsqueeze(0) if g_prop is not None else None
            z_goal = (
                agent.encode_frozen(torch.as_tensor(np.asarray(g_rgb)), proprio=g_prop_t)
                if isinstance(agent, OfficialVJEPA2ACModel)
                else agent.encode(torch.as_tensor(np.asarray(g_rgb)), proprio=g_prop_t)[1]
            )
        else:
            goal_obs_np = np.asarray(_ep_field(ep, "goal_obs"), dtype=np.float32)
            go_t = torch.as_tensor(goal_obs_np, device=dev, dtype=dt).unsqueeze(0)
            z_goal = agent.encode_frozen(go_t) if isinstance(agent, OfficialVJEPA2ACModel) else agent.encode(go_t)[1]

        hs = int(agent.cfg.history_size)
        z_buf: deque[torch.Tensor] = deque(maxlen=hs)
        s_buf: deque[torch.Tensor] = deque(maxlen=hs)
        a_buf: deque[torch.Tensor] = deque(maxlen=max(1, hs - 1))

        def _pol_official(*args: Any) -> np.ndarray:
            obs_np, prop_np, step_idx, prev_a_np = _unpack_policy_args(*args)
            o_t = torch.as_tensor(obs_np) if is_rgb else torch.as_tensor(obs_np, device=dev, dtype=dt).unsqueeze(0)
            pr_t = torch.as_tensor(prop_np, device=dev, dtype=dt).unsqueeze(0) if (is_rgb and prop_np is not None) else None
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).unsqueeze(0)
            if isinstance(agent, OfficialVJEPA2ACModel):
                z_c = agent.encode_frozen(o_t, proprio=pr_t)
                s_c = pr_t if pr_t is not None else (o_t if not is_rgb else None)
                z_buf.append(z_c)
                if s_c is not None:
                    s_buf.append(s_c)
                z_hist = torch.stack(list(z_buf), dim=1)
                s_hist = torch.stack(list(s_buf), dim=1) if len(s_buf) == len(z_buf) else None
                plan, _ = agent.act_cem(z_hist, z_goal, state_hist=s_hist, horizon=2, seed=seed + step_idx * 17)
                return plan[0, 0].detach().cpu().numpy().astype(np.float32)
            _, z_c = agent.encode(o_t, proprio=pr_t)
            z_buf.append(z_c)
            if step_idx > 0:
                a_buf.append(pa_t)
            z_hist = torch.stack(list(z_buf), dim=1)
            p_acts = torch.stack(list(a_buf), dim=1) if len(a_buf) > 0 else None
            if isinstance(agent, OfficialLeWMModel) or inference_mode == "pure_cem":
                if isinstance(agent, OfficialLeWMModel):
                    plan, _ = agent.act_pure_cem(z_hist, z_goal, past_actions=p_acts, seed=seed + step_idx * 17)
                else:
                    plan, _ = agent.act_guarded_plan(z_hist, z_goal, pa_t, past_actions=p_acts, seed=seed + step_idx * 17)
                return plan[0, 0].detach().cpu().numpy().astype(np.float32)
            if inference_mode == "guarded":
                plan, _ = agent.act_guarded_plan(z_hist, z_goal, pa_t, past_actions=p_acts, seed=seed + step_idx * 17)
                return plan[0, 0].detach().cpu().numpy().astype(np.float32)
            plan = agent.act_direct_plan(z_hist, z_goal, pa_t, horizon=1)
            return plan[0, 0].detach().cpu().numpy().astype(np.float32)

        return _pol_official

    # TTT / Section 14.1 Action-Correction MLP / Plain OLS System-ID adapters
    goal_obs_np = np.asarray(_ep_field(ep, "goal_obs"), dtype=np.float32)
    dev = agent.device
    z_goal = _encode_any_obs(agent.model, torch.as_tensor(goal_obs_np, device=dev, dtype=torch.float32).unsqueeze(0))
    past_a: deque[torch.Tensor] = deque(maxlen=4)

    def _pol_adapter(*args: Any) -> np.ndarray:
        obs_np, _, step_idx, prev_a_np = _unpack_policy_args(*args)
        z_c = _encode_any_obs(agent.model, torch.as_tensor(obs_np, device=dev, dtype=torch.float32).unsqueeze(0))
        pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=torch.float32).unsqueeze(0)
        if step_idx > 0:
            past_a.append(pa_t)
        p_hist = torch.stack(list(past_a), dim=1) if len(past_a) > 0 else None
        if isinstance(agent, PlainOLSSystemIDBaseline):
            if inference_mode == "direct":
                act_t = agent.act_direct(z_c, z_goal, pa_t)
            else:
                act_t = agent.act_guarded(z_c, z_goal, pa_t, seed=seed + step_idx * 17)
        elif isinstance(agent, JEPATTTSec14ActionCorrectionMLP):
            if inference_mode == "pure_cem":
                act_t = agent.act_pure_cem(z_c, z_goal, past_actions=p_hist, seed=seed + step_idx * 17)
            else:
                act_t = agent.act_guarded(z_c, z_goal, pa_t, past_actions=p_hist, seed=seed + step_idx * 17)
        else:
            if inference_mode == "pure_cem":
                act_t = agent.act_pure_cem(z_c, z_goal, seed=seed + step_idx * 17)
            else:
                act_t = agent.act_guarded(z_c, z_goal, pa_t, seed=seed + step_idx * 17)
        return act_t[0].detach().cpu().numpy().astype(np.float32)

    return _pol_adapter


__all__ = [
    # 1. Official Regularizers & Projectors
    "OfficialSIGReg",
    "OfficialGaussianQQRegularizer",
    "OfficialVISRegularizer",
    "OfficialSADL",
    "official_relative_excitation",
    "official_canonical_transmission",
    "build_official_projector",
    "OfficialActionEmbedder",
    "OfficialAdaLNARPredictor",
    "OfficialIntentActionActor",
    "ActionStandardizer",
    # 2. Official Solvers
    "official_guarded_cem_solve",
    "official_pure_cem_solve",
    "official_vjepa2_ac_cem_solve",
    # 3. Official World Models
    "OfficialWorldModelConfig",
    "OfficialINTACTModel",
    "OfficialLeWMModel",
    "OfficialVJEPA2ACModel",
    "OfficialMemJEPARSSMModel",
    "apply_memjepa_suffix_erasure",
    "generate_counterfactual_action_branches",
    # 4. Official TTT & Dynamics Calibration
    "PersistentTTTConfig",
    "OfficialPersistentReplayPredictorTTT",
    "JEPATTTSec14ActionCorrectionMLP",
    "PlainOLSSystemIDBaseline",
    # 5. Simple Non-Neural Baselines
    "FirstEventLatchBaseline",
    "PixelTop2NoveltyBaseline",
    "FixedCapacityEventBufferBaseline",
    "PlainEMABaseline",
    # 6. Matched-Param Neural & Ring-Capacity Controls
    "ParityMemoryBase",
    "ZeroParityMemory",
    "PlainEMAMemory",
    "FixedCapacityEventBufferMemory",
    "MatchedGRUMemory",
    "MatchedLSTMMemory",
    "NonOrthogonalRecurrentMemory",
    "Fixed1RingMemory",
    "FixedFinalCapacityMultiRingMemory",
    "PreAllocatedRingPoolMemory",
    "OnlineLoRAAdapter",
    # 7. Unified Parity Harness & Health Diagnostics
    "PARITY_MEMORY_KINDS",
    "SharedParityTrainConfig",
    "UnifiedParityWorldModel",
    "TrainingAuditRecord",
    "build_parity_memory",
    "match_baseline_param_budget",
    "linear_probe_accuracy",
    "measure_representation_health",
    "train_parity_world_model",
    "train_official_model",
    "make_closed_loop_policy",
]

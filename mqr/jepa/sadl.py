"""Supply-And-Demand Loss (SADL) and representation geometry diagnostics.

Implements the exact definitions analyzed in ``docs/MQR-JEPA.html`` Section 03 & 05:
- Excitation ``F_exc(U)`` normalized by ``m_U * log(1 + gamma * d_U / m_U)`` with
  uncentered mean-square coordinate energy ``e_U = max(||U||_F^2 / (N * d_U), eps)``.
- Whitened cross-covariance transmission ``F_tr(H, Z)`` via exact SPD Schur-complement
  ``slogdet`` identity so gradients are smooth and exact without SVD degeneracies.
- Supply ``k = min(F_exc(H), F_tr(H, Z))``, stop-gradient demand target ``q``, and
  asymmetric log-hinge supply penalty ``L_S = [log(q + eps) - log(k + eps)]_+^2``.
- Small-batch shuffled-correspondence null control to detect finite-sample saturation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def _validate_matrix(u: torch.Tensor, name: str) -> Tuple[int, int]:
    if u.ndim != 2:
        raise ValueError(f"{name} must be a 2D [N, d] tensor, got shape {tuple(u.shape)}")
    n, d = int(u.shape[0]), int(u.shape[1])
    if n < 2 or d < 1:
        raise ValueError(f"{name} requires N >= 2 and d >= 1, got ({n}, {d})")
    return n, d


def excitation(
    u: torch.Tensor,
    *,
    gamma: float = 9.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Normalized log-det excitation F_exc(U) in [0, 1].

    Args:
        u: Tensor of shape ``[N, d]``.
        gamma: Spectral scaling parameter (default 9.0).
        eps: Positive lower floor on uncentered mean-square energy ``e_U``.
    """
    n, d = _validate_matrix(u, "u")
    if gamma <= 0.0 or eps <= 0.0:
        raise ValueError("gamma and eps must be positive")
    uc = u - u.mean(dim=0, keepdim=True)
    cov = (uc.T @ uc) / float(n)
    energy = (u * u).mean().clamp_min(eps)
    m = min(d, n - 1)
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    mat = eye + (gamma / energy) * cov
    # Symmetrize for numerical stability in float32/float64.
    mat = 0.5 * (mat + mat.T)
    _, logdet = torch.linalg.slogdet(mat)
    denom = float(m) * math.log(1.0 + gamma * float(d) / float(m))
    return (logdet / denom).clamp(min=0.0, max=1.0 + 1e-6)


def transmission(
    h: torch.Tensor,
    z: torch.Tensor,
    *,
    gamma: float = 9.0,
    rho: float = 1e-3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Whitened second-order cross-covariance transmission F_tr(H, Z) in [0, 1].

    Uses the exact determinant identity for SPD matrices A_H, A_Z:
        log det(I + gamma K^T K) = log det(A_Z + gamma Sigma_ZH A_H^{-1} Sigma_HZ) - log det(A_Z)
    (selecting the smaller side between d_H and d_Z), which matches SVD(K) to machine
    precision while remaining smooth under PyTorch autograd.
    """
    n_h, d_h = _validate_matrix(h, "h")
    n_z, d_z = _validate_matrix(z, "z")
    if n_h != n_z:
        raise ValueError(f"Batch sizes must match: {n_h} vs {n_z}")
    if gamma <= 0.0 or rho <= 0.0 or eps <= 0.0:
        raise ValueError("gamma, rho and eps must be positive")
    n = n_h
    hc = h - h.mean(dim=0, keepdim=True)
    zc = z - z.mean(dim=0, keepdim=True)
    sig_h = (hc.T @ hc) / float(n)
    sig_z = (zc.T @ zc) / float(n)
    sig_hz = (hc.T @ zc) / float(n)

    tau_h = (torch.diagonal(sig_h).sum() / float(d_h)).clamp_min(eps)
    tau_z = (torch.diagonal(sig_z).sum() / float(d_z)).clamp_min(eps)

    eye_h = torch.eye(d_h, device=h.device, dtype=h.dtype)
    eye_z = torch.eye(d_z, device=z.device, dtype=z.dtype)
    a_h = 0.5 * (sig_h + sig_h.T) + (rho * tau_h) * eye_h
    a_z = 0.5 * (sig_z + sig_z.T) + (rho * tau_z) * eye_z

    if d_h <= d_z:
        # logdet(A_H + gamma * Sigma_HZ @ A_Z^{-1} @ Sigma_ZH) - logdet(A_H)
        chol_z = torch.linalg.cholesky(a_z)
        inv_az_szh = torch.cholesky_solve(sig_hz.T, chol_z)
        coupled = a_h + gamma * (sig_hz @ inv_az_szh)
        coupled = 0.5 * (coupled + coupled.T)
        _, ld_coupled = torch.linalg.slogdet(coupled)
        _, ld_base = torch.linalg.slogdet(a_h)
    else:
        chol_h = torch.linalg.cholesky(a_h)
        inv_ah_shz = torch.cholesky_solve(sig_hz, chol_h)
        coupled = a_z + gamma * (sig_hz.T @ inv_ah_shz)
        coupled = 0.5 * (coupled + coupled.T)
        _, ld_coupled = torch.linalg.slogdet(coupled)
        _, ld_base = torch.linalg.slogdet(a_z)

    m = min(d_h, d_z, n - 1)
    denom = float(m) * math.log(1.0 + gamma)
    return ((ld_coupled - ld_base) / denom).clamp(min=0.0, max=1.0 + 1e-6)


@torch.no_grad()
def effective_rank(u: torch.Tensor, *, eps: float = 1e-12) -> float:
    """Roy-Vetterli exponential-entropy effective rank of centered covariance Sigma_U."""
    n, _ = _validate_matrix(u, "u")
    uc = u.double() - u.double().mean(dim=0, keepdim=True)
    cov = (uc.T @ uc) / float(n)
    cov = 0.5 * (cov + cov.T)
    eigs = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = float(eigs.sum())
    if total <= eps:
        return 0.0
    probs = (eigs / total).clamp_min(eps)
    entropy = float(-(probs * probs.log()).sum())
    return math.exp(entropy)


def demand_regularizer(z: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Isotropic zero-mean unit-covariance demand regularizer D(Z) (VICReg/SIGReg-style)."""
    n, d = _validate_matrix(z, "z")
    mean = z.mean(dim=0)
    zc = z - mean.unsqueeze(0)
    cov = (zc.T @ zc) / float(max(n - 1, 1))
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    mean_loss = (mean * mean).mean()
    cov_loss = ((cov - eye) ** 2).mean()
    # Small variance floor to prevent zero-gradient collapse at z=0.
    std = torch.sqrt(torch.diagonal(cov).clamp_min(0.0) + eps)
    std_loss = torch.relu(1.0 - std).pow(2).mean()
    return mean_loss + cov_loss + std_loss


class SupplyAndDemandLoss(nn.Module):
    """Differentiable SADL module coupling demand regularizer D(Z) and supply loss L_S.

    Args:
        gamma: Spectral scaling for F_exc and F_tr (default 9.0).
        rho: Whitening ridge ratio for A_H and A_Z (default 1e-3).
        lambda_d: Weight on projector demand regularizer D(Z).
        lambda_s: Weight on encoder-to-projector supply penalty L_S.
        demand_decay: Sensitivity mapping D(Z) satisfaction into demand q.
        eps: Numerical stability floor in log(q + eps) - log(k + eps).
    """

    def __init__(
        self,
        *,
        gamma: float = 9.0,
        rho: float = 1e-3,
        lambda_d: float = 0.05,
        lambda_s: float = 0.1,
        demand_decay: float = 0.5,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.lambda_d = float(lambda_d)
        self.lambda_s = float(lambda_s)
        self.demand_decay = float(demand_decay)
        self.eps = float(eps)

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        demand_override: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute ``lambda_d * D(Z) + lambda_s * L_S`` and scalar diagnostics.

        Uses float64 internally for log-det stability when batch size is small, then casts
        loss back to input dtype.
        """
        orig_dtype = h.dtype
        h64 = h.double()
        z64 = z.double()

        f_exc_h = excitation(h64, gamma=self.gamma)
        f_exc_z = excitation(z64, gamma=self.gamma)
        f_tr = transmission(h64, z64, gamma=self.gamma, rho=self.rho)
        d_loss = demand_override.double() if demand_override is not None else demand_regularizer(z64)

        k_supply = torch.minimum(f_exc_h, f_tr)
        # Demand q is stop-gradient: higher regularization satisfaction on Z raises demand
        # toward F_exc(Z), enforcing encoder supply k >= q.
        q_demand = (f_exc_z * torch.exp(-self.demand_decay * d_loss.clamp_min(0.0))).detach()
        log_gap = torch.relu(
            torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps)
        )
        l_supply = log_gap * log_gap
        total = (self.lambda_d * d_loss + self.lambda_s * l_supply).to(orig_dtype)

        bottleneck = "excitation" if float(f_exc_h) <= float(f_tr) else "transmission"
        info = {
            "exc_h": float(f_exc_h.detach()),
            "exc_z": float(f_exc_z.detach()),
            "tr": float(f_tr.detach()),
            "supply_k": float(k_supply.detach()),
            "demand_q": float(q_demand.detach()),
            "loss_d": float(d_loss.detach()),
            "loss_s": float(l_supply.detach()),
            "loss_total": float(total.detach()),
            "eff_rank_h": effective_rank(h64.detach()),
            "eff_rank_z": effective_rank(z64.detach()),
            "bottleneck": bottleneck,
        }
        return total, info


@torch.no_grad()
def shuffled_transmission_null(
    h: torch.Tensor,
    z: torch.Tensor,
    *,
    n_shuffles: int = 128,
    seed: int = 0,
    gamma: float = 9.0,
    rho: float = 1e-3,
) -> Dict[str, float]:
    """Compute exact SADL diagnostics alongside a row-shuffled correspondence null control.

    Reproduces the small-batch audit protocol of ``docs/MQR-JEPA.html`` Section 05 & 10:
    holds H fixed, permutes rows of Z ``n_shuffles`` times using ``np.random.default_rng(seed)``,
    and reports true vs shuffled transmission, centered ranks, and excitation.
    """
    h64 = h.detach().cpu().double()
    z64 = z.detach().cpu().double()
    n = int(h64.shape[0])
    hc = h64 - h64.mean(dim=0, keepdim=True)
    zc = z64 - z64.mean(dim=0, keepdim=True)
    rank_h = int(torch.linalg.matrix_rank(hc).item())
    rank_z = int(torch.linalg.matrix_rank(zc).item())

    exc_h = float(excitation(h64, gamma=gamma))
    exc_z = float(excitation(z64, gamma=gamma))
    tr_true = float(transmission(h64, z64, gamma=gamma, rho=rho))

    rng = np.random.default_rng(int(seed))
    shuf_vals = []
    for _ in range(n_shuffles):
        perm = torch.from_numpy(rng.permutation(n))
        shuf_vals.append(float(transmission(h64, z64[perm], gamma=gamma, rho=rho)))
    shuf_arr = np.asarray(shuf_vals, dtype=np.float64)
    p_value = float((np.sum(shuf_arr >= tr_true) + 1) / (len(shuf_arr) + 1))

    return {
        "rank_h": rank_h,
        "rank_z": rank_z,
        "exc_h": exc_h,
        "exc_z": exc_z,
        "tr": tr_true,
        "shuffled_mean": float(shuf_arr.mean()),
        "shuffled_std": float(shuf_arr.std()),
        "tr_excess": float(tr_true - shuf_arr.mean()),
        "p_value": p_value,
        "eff_rank_h": effective_rank(h64),
        "eff_rank_z": effective_rank(z64),
        "saturated_null": bool(shuf_arr.mean() > 0.95),
    }

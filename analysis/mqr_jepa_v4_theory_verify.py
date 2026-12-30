#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rigorous mathematical and empirical verification for Phase 4 MQR-JEPA-Grow.

Moves strictly beyond trivial ``||Q^T Q - I|| <= 1e-15`` orthogonality checks to
prove and numerically verify (in CPU ``float64`` and ``float32``) the four core
equations governing gated-write, dynamically growing, OGD-protected MQR-JEPA:

Theorem 1 — Gated-Write Memory Retention & Distractor-Attenuation Bounds
------------------------------------------------------------------------
For the gated orthogonal ring recurrence

    h_{t+1} = (1 - lam * g_t) * (Q_t h_t) + g_t * c_t,   Q_t in SO(d),
    lam in [0, 1],   g_t in [0, 1] (scalar) or [0, 1]^d (coordinatewise).

1A. **Exact Scalar-Gate Contraction / Retention Envelope & Tight Distractor SNR**:
    For scalar gates g_t in [0, 1] and event time t_0 < T, define cumulative
    retention R(a -> T) = prod_{u=a}^{T-1} (1 - lam * g_u) (R(T -> T) = 1).
    Then:
    - Paired-twin exact retention identity (matched post-event stream):
          ||Delta h_T||_2 == R(t_0+1 -> T) * ||Delta h_{t_0+1}||_2.
    - Telescoping worst-case matched-amplitude (||c_s||_2 <= A) distractor bound:
          ||d_T||_2 <= (A / lam) * (1 - R(t_0+1 -> T))   (lam > 0),
          ||d_T||_2 <= A * sum_{s=t_0+1}^{T-1} g_s       (lam = 0),
      with EXACT equality attained by coherently back-rotated distractors
      c_s^adv = A * U_{T, s+1}^T u^*, where U_{T, k} = Q_{T-1} ... Q_k in SO(d).
    - Exact worst-case amplitude SNR lower bound (lam > 0, R < 1):
          ||s_T||_2 / ||d_T||_2 >= lam * g_{t_0} * R(t_0+1 -> T) / (1 - R(t_0+1 -> T)).
    - Exact uncorrelated / zero-mean isotropic distractor power SNR:
          ||s_T||_2^2 / E[||d_T||_2^2]
            = (g_{t_0}^2 * R(t_0+1 -> T)^2) / sum_{s>t_0} g_s^2 * R(s+1 -> T)^2.
    - Hard-Zero Deadzone Corollary: if g_s == 0 on all distractors s > t_0, then
      R(t_0+1 -> T) == 1, ||d_T||_2 == 0, and SNR == +inf for arbitrary T - t_0.

1B. **Vector-Gate Two-Sided Singular Value Envelope & Norm-Ball Audit**:
    For per-dimension gates g_t in [0, 1]^d, D_t = diag(1 - lam * g_t) does NOT
    commute with Q_t in SO(d). The exact linear propagator
    Phi_{T, t_0+1} = prod_{s=t_0+1}^{T-1} (D_s Q_s) satisfies:
        R_min := prod_{s>t_0} (1 - lam * max_j g_{s,j})
              <= sigma_min(Phi_{T, t_0+1}) <= sigma_max(Phi_{T, t_0+1})
              <= prod_{s>t_0} (1 - lam * min_j g_{s,j}) =: R_max,
    and ||d_T||_2 <= sum_{s>t_0} R_max(s+1 -> T) * ||g_s * c_s||_2.
    We also prove (and give an explicit 2D counterexample) that while scalar
    convex gating (lam = 1) strictly preserves ||h_t||_2 <= max(||h_0||_2, C),
    coordinatewise vector gating can exceed max(||h_{t-1}||_2, sqrt(d)) unless
    g_{t,j} >= g_min > 0 (yielding steady-state bound sqrt(d / g_min)) or
    readout normalization is applied.

1C. **Trained Model Empirical Gate Distributions & Empirical SNR vs Bound**:
    Trains a real live MQRJEPAGrowWorldModel (GrowableOrthogonalRing) AND an
    ungated leaky control on a shortcut-free randomized-arrival delayed-event
    task with exact matched-amplitude unit-norm distractors (||x_t||_2 == 1.0
    at every step t), comparing realized gate distributions, retention envelopes,
    and empirical paired-twin SNR against the theoretical bounds (in-dist T=32
    and OOD delay T=64).

Theorem 2 — Multi-Ring History Distinguishability & Effective Capacity Bounds
-----------------------------------------------------------------------------
For N orthogonal rings of even dimension d = 2m with history map
Phi_{1:N} = [Phi_1; ...; Phi_N] in R^{(N d) x K} and Gram matrix
G_{1:N} = Phi_{1:N}^T Phi_{1:N} = sum_{r=1}^N Phi_r^T Phi_r:

2A. Single-ring collisions: for K > d (e.g., d=6, K=7 with Q^6 = -I giving exact
    null vector v_0 = (e_0 + e_6)/sqrt(2)), or intra-ring frequency degeneracy
    even for K <= d, rank(Phi_1) < K and sigma_min(G_1) == 0.
2B. Frequency-diversity lifting, Weyl monotonicity & Spectral Packing Conditioning:
    - Adding a commensurate ring (theta_2 = 0 or 2*pi/d) leaves sigma_min(G) == 0.
    - Adding ring R_{N+1} with incommensurate shift theta_{N+1} strictly preserves
      Weyl monotonicity lambda_k(G_{1:N+1}) >= lambda_k(G_{1:N}), satisfies the
      exact nullspace lift identity v_0^T G_{1:2} v_0 == 2 * sin^2(d * theta_2 / 2)
      for K = d + 1, lifts rank(G_{1:N}) = min(N * d, K) with sigma_min(G) > 0
      once N * d >= K, collapses linear decoding error to < 1e-10, and enforces
      Proposition 3 separation ||Phi Delta u||_2 >= sqrt(sigma_min(G)) ||Delta u||_2.
    - Compares MQR offsets pi/(8+3(r-1)), online signed van der Corput offsets
      inside (-pi/d, +pi/d), and exact equispaced odd-root tight frames (G = N*I),
      PLUS audits live MQRJEPAGrowWorldModel.grow_ring() frequencies directly.

Theorem 3 — Exact Zero-Disruption Ring Growth Invariance (B_{N+1} = 0)
----------------------------------------------------------------------
On live MQRJEPAGrowWorldModel (float64 & float32, state MLP & visual RGB,
cyclic_givens & cayley, single-step & closed-loop rollouts, N=1 -> 2 -> 3):
- Initializing B_{N+1} = 0 with decoupled RingCausalGate guarantees bit-exact:
      max |m_after - m_before| == 0.0,
      max |P_phi_after - P_phi_before| == 0.0,
      max |act_after - act_before| == 0.0,
      max |delta_jepa_after - delta_jepa_before| == 0.0,
  while retaining non-vanishing plasticity ||dL / dB_{N+1}||_F > 0.
- Also verifies add_readout() and add_dynamics_slot() exact 0.0 disruption,
  and demonstrates via counterexample why cross-ring softmax breaks invariance.

Theorem 4 — OGD Preconditioned First-Order Non-Interference & Second-Order Drift
--------------------------------------------------------------------------------
For diagonal positive step-size preconditioner D and whitened orthonormal basis
U spanning {D^{1/2} g_old^(k)}, the OGD step delta_theta(tau) = -tau D^{1/2}(I - U^T U) D^{1/2} g_new
satisfies:
- Exact first-order non-interference: |<g_old^(k), delta_theta(tau)>| <= 1e-12
  (full layout & allowed_names block-restricted, heterogeneous LRs) in float64.
- Exact first-order new-task descent: <g_new, delta_theta(tau)> == -tau ||w_perp||_2^2.
- Exact second-order finite-step Taylor drift directly on live float64
  MQRJEPAGrowWorldModel JEPA + action losses:
      L_old(theta_0 + tau * delta) - L_old(theta_0)
        = (1/2) * tau^2 * (delta^T H_old delta) + O(tau^3)   (slope ~ 2.0),
  versus O(tau) linear interference (slope ~ 1.0) for unprojected SGD.
- Finite-step breakdown beyond curvature radius tau* = sqrt(2*eps / (delta^T H_old delta)):
  first-order orthogonality still holds to <= 1e-12 while actual old-task loss /
  behavioral return breaches tolerance eps; verified against project_halfspaces,
  behavioral trust-region backtracking, atomic snapshot/restore rollback, and
  live OnlineJEPAWindowLearner (when mqr.jepa.grow_online is present).
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mqr.go_cone import project_halfspaces  # noqa: E402
from mqr.jepa.grow_world_model import (  # noqa: E402
    GrowableOrthogonalRing,
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    ring_frequency_offset,
    ring_impulse_response_matrix,
)
from mqr.jepa.memory import block_rotation_matrix, cayley_orthogonal  # noqa: E402
from mqr.jepa.zero_fusion import apply_cyclic_givens, cyclic_givens_matrix  # noqa: E402
from mqr.online import OrthogonalGradientMemory  # noqa: E402

try:
    from mqr.jepa import grow_online as _grow_online_mod  # noqa: E402
except ImportError:
    _grow_online_mod = None


# ---------------------------------------------------------------------------
# Shared Mathematical Helpers
# ---------------------------------------------------------------------------


def _sample_so_matrices(
    steps: int,
    dim: int,
    mode: str,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample deterministic sequence of exact float64 SO(dim) matrices [steps, dim, dim]."""
    if mode == "cyclic_givens":
        half = dim // 2
        th_e = (2.0 * math.pi) * torch.rand((steps, half), generator=gen, dtype=torch.float64) - math.pi
        th_o = (2.0 * math.pi) * torch.rand((steps, half), generator=gen, dtype=torch.float64) - math.pi
        return cyclic_givens_matrix(th_e, th_o)
    if mode == "cayley":
        n_skew = dim * (dim - 1) // 2
        skew = torch.randn((steps, n_skew), generator=gen, dtype=torch.float64) * 0.7
        return cayley_orthogonal(skew, dim)
    raise ValueError(f"Unknown SO(d) mode: {mode}")


def _cumulative_retention(lam: float, gates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute R(0 -> L) and suffix products R(s+1 -> L) = prod_{u=s+1}^{L-1} (1 - lam * g_u)."""
    alphas = 1.0 - float(lam) * gates
    L = int(gates.numel())
    suffix = torch.ones(L, dtype=torch.float64)
    running = 1.0
    for s in range(L - 1, -1, -1):
        suffix[s] = running
        running *= float(alphas[s].item())
    return torch.tensor(running, dtype=torch.float64), suffix


def _build_fourier_ring_phi(
    dim: int,
    horizon: int,
    freq_offset: float,
    *,
    custom_omega: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact float64 [dim, horizon] history matrix Phi = [Q^{K-1} e, ..., Q e, e]."""
    assert dim % 2 == 0 and dim >= 2
    m = dim // 2
    if custom_omega is None:
        omega = torch.arange(1, 2 * m, 2, dtype=torch.float64) * (math.pi / float(dim)) + float(freq_offset)
    else:
        omega = custom_omega.to(dtype=torch.float64)
    Q = block_rotation_matrix(omega)
    e = torch.zeros(dim, dtype=torch.float64)
    e[0::2] = 1.0 / math.sqrt(float(m))
    cols: List[torch.Tensor] = []
    cur = e.clone()
    for _ in range(horizon):
        cols.append(cur)
        cur = Q @ cur
    phi = torch.stack(list(reversed(cols)), dim=1)
    return Q, phi


def _build_general_ring_phi(Q: torch.Tensor, e: torch.Tensor, horizon: int) -> torch.Tensor:
    """Build exact float64 [dim, horizon] history matrix [Q^{K-1} e, ..., e] for arbitrary Q."""
    cols: List[torch.Tensor] = []
    cur = e.to(dtype=torch.float64).clone()
    Q64 = Q.to(dtype=torch.float64)
    for _ in range(horizon):
        cols.append(cur)
        cur = Q64 @ cur
    return torch.stack(list(reversed(cols)), dim=1)


def _signed_vdc(r: int) -> float:
    """Online incremental signed van der Corput shift in (-1, 1) (0, +1/2, -1/2, +1/4, -1/4, ...)."""
    if r <= 0:
        return 0.0
    k = (r + 1) // 2
    sgn = 1.0 if (r % 2 == 1) else -1.0
    v, f = 0.0, 0.5
    while k > 0:
        v += f * (k & 1)
        k >>= 1
        f *= 0.5
    return sgn * v


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert non-finite floats to RFC-8259 JSON-safe strings for serialization."""
    if isinstance(obj, float):
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        if math.isnan(obj):
            return "nan"
        return obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _fit_loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    slope, _intercept = np.polyfit(lx, ly, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# Theorem 1: Gated-Write Memory Retention & Distractor-Attenuation Bounds
# ---------------------------------------------------------------------------


def _make_matched_amplitude_memory_batch(
    batch_size: int,
    seq_len: int,
    input_dim: int,
    t0_range: Tuple[int, int],
    basis: torch.Tensor,
    gen: torch.Generator,
) -> Dict[str, torch.Tensor]:
    """Generate shortcut-free randomized-arrival event + matched-amplitude distractor batch.

    Every step t in 0..seq_len-1 has EXACT unit Euclidean norm ||x_t||_2 == 1.0:
    - basis[:, 0]: signal trigger direction
    - basis[:, 1]: signed payload direction encoding y in {-1, +1}
    - basis[:, 2]: high-novelty irrelevant distractor at random t_d != t_0
    - basis[:, 3:]: background matched-amplitude distractor subspace
    """
    u_trig = basis[:, 0]
    u_pay = basis[:, 1]
    u_irrel = basis[:, 2]
    v_bg = basis[:, 3:]

    coeff = torch.randn((batch_size, seq_len, v_bg.shape[1]), generator=gen, dtype=torch.float32)
    x = torch.einsum("btk,dk->btd", coeff, v_bg)
    x = F.normalize(x, dim=-1)

    t0_lo, t0_hi = t0_range
    t0 = torch.randint(t0_lo, t0_hi + 1, (batch_size,), generator=gen)
    y_bin = torch.randint(0, 2, (batch_size,), generator=gen)
    y_sign = (2 * y_bin - 1).to(torch.float32)

    td = torch.randint(1, min(seq_len - 1, t0_hi + 6), (batch_size,), generator=gen)
    td = torch.where(td == t0, (td + 1) % (seq_len - 1), td)

    b_idx = torch.arange(batch_size)
    irrel_sign = (2 * torch.randint(0, 2, (batch_size,), generator=gen) - 1).to(torch.float32)
    x[b_idx, td] = irrel_sign[:, None] * u_irrel[None, :]

    ev_vec = (1.0 / math.sqrt(2.0)) * u_trig[None, :] + (1.0 / math.sqrt(2.0)) * (
        y_sign[:, None] * u_pay[None, :]
    )
    x[b_idx, t0] = ev_vec

    norm_err = float((torch.linalg.norm(x, dim=-1) - 1.0).abs().max().item())
    assert norm_err < 1e-5, f"Matched-amplitude invariant broken: {norm_err}"

    return {"x": x, "t0": t0, "td": td, "y_bin": y_bin, "y_sign": y_sign}


def _train_and_measure_grow_ring_snr(
    *,
    force_ungated: bool = False,
    seed: int = 4101,
    steps: int = 200,
    batch_size: int = 64,
    latent_dim: int = 16,
    state_dim: int = 16,
    train_len: int = 32,
    ood_len: int = 64,
) -> Dict[str, Any]:
    """Train actual GrowableOrthogonalRing (from MQRJEPAGrowWorldModel) & audit empirical SNR vs theory."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen_basis = torch.Generator(device="cpu").manual_seed(9001)
    q_basis, _ = torch.linalg.qr(torch.randn((latent_dim, latent_dim), generator=gen_basis, dtype=torch.float32))

    # Construct via live MQRJEPAGrowWorldModel so we audit the exact v4 ring class & defaults!
    cfg = MQRJEPAGrowConfig(
        obs_dim=latent_dim,
        action_dim=2,
        enc_dim=24,
        latent_dim=latent_dim,
        hidden_dim=32,
        mem_dim=state_dim,
        ring_dim=state_dim,
        ring_hidden_dim=24,
        param_mode="cyclic_givens",
        write_leak=1.0 if not force_ungated else 0.20,
        gate_init_bias=-1.4 if not force_ungated else 2.0,
        gate_deadzone=0.15 if not force_ungated else 0.0,
    )
    wm = MQRJEPAGrowWorldModel(cfg)
    ring: GrowableOrthogonalRing = wm.belief_ring
    readout = nn.Linear(state_dim, 1)
    opt = torch.optim.AdamW(list(ring.parameters()) + list(readout.parameters()), lr=7e-3, weight_decay=1e-4)

    gen_train = torch.Generator(device="cpu").manual_seed(seed + 17)
    ring.train()
    for step_i in range(steps):
        batch = _make_matched_amplitude_memory_batch(
            batch_size, train_len, latent_dim, (2, 12), q_basis, gen_train
        )
        x = batch["x"]
        y = batch["y_bin"].to(torch.float32)
        h = ring.init_state(batch_size)
        dj_zero = torch.zeros(batch_size, latent_dim)
        g_acc = 0.0
        for t in range(train_len):
            if force_ungated:
                feat = ring._encode_content(x[:, t], dj_zero)
                fh = torch.cat([feat, h], dim=-1)
                r_reset = torch.sigmoid(ring.reset_head(fh))
                assert ring.rot_head is not None
                rot_raw = ring.base_rot.unsqueeze(0) + math.pi * torch.tanh(ring.rot_head(feat))
                half = state_dim // 2
                h_rot = apply_cyclic_givens(h, rot_raw[:, :half], rot_raw[:, half:])
                cand = torch.tanh(ring.cand_head(torch.cat([feat, r_reset * h_rot], dim=-1)))
                h = (1.0 - ring.write_leak) * h_rot + cand
            else:
                h, diag = ring.step(h, x[:, t], dj_zero)
                g_acc = g_acc + (diag["g_mean"].mean() + 0.5 * F.relu(diag["u_mean"] - 0.10).mean())
        logits = readout(ring.readout(h)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if not force_ungated:
            w_reg = 0.08 * min(1.0, float(step_i) / 70.0)
            loss = loss + w_reg * (g_acc / float(train_len))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(ring.parameters()) + list(readout.parameters()), 2.0)
        opt.step()

    ring.eval()

    @torch.no_grad()
    def _eval_horizon(eval_len: int, eval_seed: int) -> Dict[str, Any]:
        n_eval = 192
        g_eval = torch.Generator(device="cpu").manual_seed(eval_seed)
        batch = _make_matched_amplitude_memory_batch(
            n_eval, eval_len, latent_dim, (2, 12), q_basis, g_eval
        )
        batch_alt_dist = _make_matched_amplitude_memory_batch(
            n_eval, eval_len, latent_dim, (2, 12), q_basis, g_eval
        )
        x_pos = batch["x"].clone()
        x_neg = batch["x"].clone()
        x_dist2 = batch_alt_dist["x"].clone()
        t0 = batch["t0"]
        b_idx = torch.arange(n_eval)
        u_trig = q_basis[:, 0]
        u_pay = q_basis[:, 1]
        ev_pos = (1.0 / math.sqrt(2.0)) * (u_trig + u_pay)
        ev_neg = (1.0 / math.sqrt(2.0)) * (u_trig - u_pay)
        x_pos[b_idx, t0] = ev_pos
        x_neg[b_idx, t0] = ev_neg
        x_dist2[b_idx, t0] = ev_pos

        def _roll(x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz, T, _ = x_in.shape
            h = ring.init_state(bsz)
            dj = torch.zeros(bsz, latent_dim)
            g_wr_all, g_rot_all, h_all = [], [], []
            for t in range(T):
                if force_ungated:
                    feat = ring._encode_content(x_in[:, t], dj)
                    fh = torch.cat([feat, h], dim=-1)
                    r_reset = torch.sigmoid(ring.reset_head(fh))
                    assert ring.rot_head is not None
                    rot_raw = ring.base_rot.unsqueeze(0) + math.pi * torch.tanh(ring.rot_head(feat))
                    half = state_dim // 2
                    h_rot = apply_cyclic_givens(h, rot_raw[:, :half], rot_raw[:, half:])
                    cand = torch.tanh(ring.cand_head(torch.cat([feat, r_reset * h_rot], dim=-1)))
                    h = (1.0 - ring.write_leak) * h_rot + cand
                    g_wr_all.append(torch.ones(bsz, state_dim))
                    g_rot_all.append(torch.ones(bsz, state_dim))
                else:
                    h, diag = ring.step(h, x_in[:, t], dj)
                    g_wr_all.append(diag["g_wr_vec"])
                    g_rot_all.append(diag["g_rot_vec"])
                h_all.append(h)
            return h, torch.stack(g_wr_all, dim=1), torch.stack(g_rot_all, dim=1), torch.stack(h_all, dim=1)

        h_pos, g_wr_seq, g_rot_seq, h_seq_pos = _roll(x_pos)
        h_neg, _, _, h_seq_neg = _roll(x_neg)
        h_d2, _, _, _ = _roll(x_dist2)

        logits_pos = readout(ring.readout(h_pos)).squeeze(-1)
        logits_neg = readout(ring.readout(h_neg)).squeeze(-1)
        acc = 0.5 * float((logits_pos > 0).float().mean().item() + (logits_neg < 0).float().mean().item())

        lam = float(ring.write_leak)
        ev_gwr = g_wr_seq[b_idx, t0]
        ev_grot = g_rot_seq[b_idx, t0]

        dist_gwr_list, dist_grot_list = [], []
        r_mean_list, r_min_list, r_max_list = [], [], []
        theo_adv_snr_list, theo_iid_snr_list = [], []
        emp_sig_list, emp_dist_list, emp_ret_ratio_list = [], [], []

        for i in range(n_eval):
            ti = int(t0[i].item())
            post_g = g_wr_seq[i, ti + 1 :]
            post_gr = g_rot_seq[i, ti + 1 :]
            ev_g_mean = float(ev_gwr[i].mean().item())
            dist_gwr_list.append(post_g.reshape(-1))
            dist_grot_list.append(post_gr.reshape(-1))

            g_step_mean = post_g.mean(dim=-1).double()
            g_step_max = post_g.max(dim=-1).values.double()
            g_step_min = post_g.min(dim=-1).values.double()
            r_mean, r_suf = _cumulative_retention(lam, g_step_mean)
            r_min, _ = _cumulative_retention(lam, g_step_max)
            r_max, _ = _cumulative_retention(lam, g_step_min)
            r_mean_f = float(r_mean.item())
            r_mean_list.append(r_mean_f)
            r_min_list.append(float(r_min.item()))
            r_max_list.append(float(r_max.item()))

            sig_init = float(torch.linalg.norm(h_seq_pos[i, ti] - h_seq_neg[i, ti]).item())
            sig_final = float(torch.linalg.norm(h_pos[i] - h_neg[i]).item())
            dist_final = float(torch.linalg.norm(h_pos[i] - h_d2[i]).item())
            emp_sig_list.append(sig_final)
            emp_dist_list.append(dist_final)
            if sig_init > 1e-8:
                emp_ret_ratio_list.append(sig_final / sig_init)

            if r_mean_f >= 1.0 - 1e-12:
                theo_adv_snr_list.append(float("inf"))
                theo_iid_snr_list.append(float("inf"))
            else:
                denom_adv = (1.0 - r_mean_f) / max(lam, 1e-12) if lam > 0 else float(g_step_mean.sum().item())
                theo_adv_snr_list.append(ev_g_mean * r_mean_f / max(denom_adv, 1e-15))
                denom_iid_sq = float(((r_suf * g_step_mean) ** 2).sum().item())
                theo_iid_snr_list.append(ev_g_mean * r_mean_f / math.sqrt(max(denom_iid_sq, 1e-30)))

        all_dist_gwr = torch.cat(dist_gwr_list)
        all_dist_grot = torch.cat(dist_grot_list)
        mean_sig = float(np.mean(emp_sig_list))
        mean_dist = float(np.mean(emp_dist_list))
        emp_amp_snr = mean_sig / max(mean_dist, 1e-12)
        finite_adv = [v for v in theo_adv_snr_list if math.isfinite(v)]
        finite_iid = [v for v in theo_iid_snr_list if math.isfinite(v)]

        return {
            "eval_len": int(eval_len),
            "accuracy": acc,
            "event_g_write_mean": float(ev_gwr.mean().item()),
            "event_g_write_p90": float(torch.quantile(ev_gwr.reshape(-1), 0.90).item()),
            "event_g_rot_mean": float(ev_grot.mean().item()),
            "distractor_g_write_mean": float(all_dist_gwr.mean().item()),
            "distractor_g_write_median": float(all_dist_gwr.median().item()),
            "distractor_g_write_p90": float(torch.quantile(all_dist_gwr, 0.90).item()),
            "distractor_g_write_hardzero_frac": float((all_dist_gwr == 0.0).float().mean().item()),
            "distractor_g_rot_mean": float(all_dist_grot.mean().item()),
            "distractor_g_rot_hardzero_frac": float((all_dist_grot == 0.0).float().mean().item()),
            "theoretical_R_mean": float(np.mean(r_mean_list)),
            "theoretical_R_min_env": float(np.mean(r_min_list)),
            "theoretical_R_max_env": float(np.mean(r_max_list)),
            "empirical_signal_retention_ratio": float(np.mean(emp_ret_ratio_list)) if emp_ret_ratio_list else 0.0,
            "empirical_signal_sep_mean": mean_sig,
            "empirical_distractor_drift_mean": mean_dist,
            "empirical_amp_snr": emp_amp_snr,
            "empirical_power_snr_db": float(20.0 * math.log10(max(emp_amp_snr, 1e-12))),
            "theoretical_adv_amp_snr_median": float(np.median(finite_adv)) if finite_adv else float("inf"),
            "theoretical_iid_amp_snr_median": float(np.median(finite_iid)) if finite_iid else float("inf"),
            "infinite_snr_exact_zero_drift_frac": float(np.mean([not math.isfinite(v) for v in theo_adv_snr_list])),
        }

    return {
        "mode": "ungated_leaky_control" if force_ungated else "gated_GrowableOrthogonalRing",
        "write_leak": float(ring.write_leak),
        "deadzone": float(ring.deadzone),
        "ortho_err_fp64": ring.orthogonality_error(),
        "in_dist_T32": _eval_horizon(train_len, seed + 1001),
        "ood_delay_T64": _eval_horizon(ood_len, seed + 2002),
    }


def verify_theorem1_gated_retention_and_snr() -> Dict[str, Any]:
    """Verify Theorem 1: exact gated-write retention envelopes, tight distractor SNR, & trained model audit."""
    gen = torch.Generator(device="cpu").manual_seed(1101)
    dim = 16
    A = 1.0
    g_ev = 0.85

    max_twin_rel_err = 0.0
    max_adv_bound_err = 0.0
    max_rand_bound_viol = 0.0
    max_snr_tight_err = 0.0
    max_rademacher_power_err = 0.0
    mc_snr_ratios: List[float] = []

    for mode in ("cyclic_givens", "cayley"):
        for lam in (0.0, 0.25, 0.5, 1.0):
            for L in (8, 16, 32, 64):
                g_post = 0.005 + 0.145 * torch.rand((L,), generator=gen, dtype=torch.float64)
                Qs = _sample_so_matrices(L, dim, mode, gen)
                R_tot, R_suf = _cumulative_retention(lam, g_post)
                R_tot_f = float(R_tot.item())

                c0_pos = F.normalize(torch.randn((dim,), generator=gen, dtype=torch.float64), dim=0) * A
                c0_neg = F.normalize(torch.randn((dim,), generator=gen, dtype=torch.float64), dim=0) * A
                c_post = F.normalize(torch.randn((L, dim), generator=gen, dtype=torch.float64), dim=-1) * A
                h_p = g_ev * c0_pos
                h_n = g_ev * c0_neg
                init_diff = float(torch.linalg.norm(h_p - h_n).item())
                for s in range(L):
                    alpha_s = 1.0 - lam * float(g_post[s].item())
                    g_s = float(g_post[s].item())
                    h_p = alpha_s * (Qs[s] @ h_p) + g_s * c_post[s]
                    h_n = alpha_s * (Qs[s] @ h_n) + g_s * c_post[s]
                final_diff = float(torch.linalg.norm(h_p - h_n).item())
                expected_diff = R_tot_f * init_diff
                max_twin_rel_err = max(max_twin_rel_err, abs(final_diff - expected_diff) / max(expected_diff, 1e-30))

                U_suf = torch.zeros((L, dim, dim), dtype=torch.float64)
                U_cur = torch.eye(dim, dtype=torch.float64)
                for s in range(L - 1, -1, -1):
                    U_suf[s] = U_cur
                    U_cur = U_cur @ Qs[s]

                u_star = F.normalize(torch.randn((dim,), generator=gen, dtype=torch.float64), dim=0)
                d_adv = torch.zeros(dim, dtype=torch.float64)
                for s in range(L):
                    c_adv_s = A * (U_suf[s].T @ u_star)
                    alpha_s = 1.0 - lam * float(g_post[s].item())
                    d_adv = alpha_s * (Qs[s] @ d_adv) + float(g_post[s].item()) * c_adv_s

                theo_dist_bound = (A / lam) * (1.0 - R_tot_f) if lam > 0.0 else A * float(g_post.sum().item())
                adv_norm = float(torch.linalg.norm(d_adv).item())
                max_adv_bound_err = max(max_adv_bound_err, abs(adv_norm - theo_dist_bound))

                sig_norm = g_ev * A * R_tot_f
                theo_snr_adv = sig_norm / theo_dist_bound
                actual_snr_adv = sig_norm / adv_norm
                max_snr_tight_err = max(
                    max_snr_tight_err, abs(actual_snr_adv - theo_snr_adv) / max(theo_snr_adv, 1e-30)
                )

                n_rand = 64
                c_rand = F.normalize(torch.randn((n_rand, L, dim), generator=gen, dtype=torch.float64), dim=-1) * A
                d_rand = torch.zeros((n_rand, dim), dtype=torch.float64)
                for s in range(L):
                    alpha_s = 1.0 - lam * float(g_post[s].item())
                    d_rand = alpha_s * (d_rand @ Qs[s].T) + float(g_post[s].item()) * c_rand[:, s]
                max_rand_bound_viol = max(
                    max_rand_bound_viol,
                    float((torch.linalg.norm(d_rand, dim=-1) - theo_dist_bound).clamp_min(0.0).max().item()),
                )

                if L == 8:
                    signs = torch.tensor(
                        [[1.0 if ((mask >> j) & 1) else -1.0 for j in range(L)] for mask in range(1 << L)],
                        dtype=torch.float64,
                    )
                    w_vecs = torch.stack(
                        [R_suf[s] * g_post[s] * (U_suf[s] @ c_post[s]) for s in range(L)], dim=0
                    )
                    d_all = signs @ w_vecs
                    exact_mean_energy = float(d_all.square().sum(dim=-1).mean().item())
                    theo_iid_energy = float((A ** 2) * ((R_suf * g_post) ** 2).sum().item())
                    max_rademacher_power_err = max(
                        max_rademacher_power_err,
                        abs(exact_mean_energy - theo_iid_energy) / max(theo_iid_energy, 1e-30),
                    )

                if L == 32 and mode == "cyclic_givens" and lam in (0.5, 1.0):
                    n_mc = 4000
                    c_mc = F.normalize(torch.randn((n_mc, L, dim), generator=gen, dtype=torch.float64), dim=-1) * A
                    weights = (R_suf * g_post).view(1, L, 1)
                    rot_mc = torch.einsum("nld,led->nle", c_mc, U_suf)
                    d_mc = (weights * rot_mc).sum(dim=1)
                    emp_e = float(d_mc.square().sum(dim=-1).mean().item())
                    theo_e = float((A ** 2) * ((R_suf * g_post) ** 2).sum().item())
                    mc_snr_ratios.append(emp_e / theo_e)

    assert max_twin_rel_err < 1e-13
    assert max_adv_bound_err < 1e-13
    assert max_rand_bound_viol < 1e-13
    assert max_snr_tight_err < 1e-13
    assert max_rademacher_power_err < 1e-13
    assert all(abs(r - 1.0) < 0.05 for r in mc_snr_ratios)

    attenuation_sweep: List[Dict[str, Any]] = []
    L_sweep = 64
    for g_dist in (0.0, 0.005, 0.02, 0.05, 0.15, 0.5, 1.0):
        lam_s = 1.0
        alpha = 1.0 - lam_s * g_dist
        R_val = alpha ** L_sweep
        if g_dist == 0.0:
            adv_snr = float("inf")
            iid_power_snr = float("inf")
            half_life = float("inf")
        elif R_val == 0.0:
            adv_snr = 0.0
            iid_power_snr = 0.0
            half_life = 0.0
        else:
            adv_snr = lam_s * g_ev * R_val / (1.0 - R_val)
            iid_power_snr = (
                (g_ev ** 2) * lam_s * (2.0 - lam_s * g_dist) / g_dist * (R_val ** 2) / (1.0 - R_val ** 2)
            )
            half_life = -math.log(2.0) / math.log(alpha)
        attenuation_sweep.append(
            {
                "g_dist": g_dist,
                "retention_L64": R_val,
                "worst_case_amp_snr": adv_snr,
                "iid_power_snr": iid_power_snr,
                "half_life_steps": half_life,
            }
        )

    # Hard-zero deadzone exact identity on actual GrowableOrthogonalRing in float64
    hz_ring = GrowableOrthogonalRing(latent_dim=16, state_dim=16, deadzone=0.15).double().eval()
    with torch.no_grad():
        hz_ring.wr_gate_head.weight.zero_()
        hz_ring.wr_gate_head.bias.fill_(-5.0)   # sigmoid(-5) = 0.0067 < deadzone=0.15 => g_wr == 0.0 exact!
        hz_ring.rot_gate_head.weight.zero_()
        hz_ring.rot_gate_head.bias.fill_(-5.0)  # g_rot == 0.0 exact!
        h_hz_init = hz_ring.init_state(4, dtype=torch.float64)
        h_hz = h_hz_init.clone()
        for _ in range(64):
            z_d = torch.randn((4, 16), generator=gen, dtype=torch.float64)
            dj_d = torch.randn((4, 16), generator=gen, dtype=torch.float64)
            h_hz, diag_hz = hz_ring.step(h_hz, z_d, dj_d)
            assert float(diag_hz["g_wr_vec"].abs().max().item()) == 0.0
            assert float(diag_hz["g_rot_vec"].abs().max().item()) == 0.0
        hardzero_drift = float((h_hz - h_hz_init).abs().max().item())
    assert hardzero_drift == 0.0

    # --- 1B. Vector-gate two-sided singular value envelope & scalar vs vector norm-ball audit ---
    max_sv_lower_viol = 0.0
    max_sv_upper_viol = 0.0
    max_vec_dist_viol = 0.0
    for lam in (0.25, 0.5, 1.0):
        L_v = 24
        g_vec = 0.01 + 0.19 * torch.rand((L_v, dim), generator=gen, dtype=torch.float64)
        Qs_v = _sample_so_matrices(L_v, dim, "cyclic_givens", gen)
        Phi = torch.eye(dim, dtype=torch.float64)
        for s in range(L_v):
            Phi = (torch.diag(1.0 - lam * g_vec[s]) @ Qs_v[s]) @ Phi
        sv = torch.linalg.svdvals(Phi)
        s_min, s_max = float(sv.min().item()), float(sv.max().item())
        R_min, _ = _cumulative_retention(lam, g_vec.max(dim=-1).values)
        R_max, R_max_suf = _cumulative_retention(lam, g_vec.min(dim=-1).values)
        max_sv_lower_viol = max(max_sv_lower_viol, max(0.0, float(R_min.item()) - s_min))
        max_sv_upper_viol = max(max_sv_upper_viol, max(0.0, s_max - float(R_max.item())))

        c_v = F.normalize(torch.randn((64, L_v, dim), generator=gen, dtype=torch.float64), dim=-1) * A
        d_v = torch.zeros((64, dim), dtype=torch.float64)
        bound_v = torch.zeros(64, dtype=torch.float64)
        for s in range(L_v):
            keep_s = 1.0 - lam * g_vec[s]
            term_s = g_vec[s][None, :] * c_v[:, s]
            d_v = keep_s[None, :] * (d_v @ Qs_v[s].T) + term_s
            bound_v = bound_v + float(R_max_suf[s].item()) * torch.linalg.norm(term_s, dim=-1)
        max_vec_dist_viol = max(
            max_vec_dist_viol, float((torch.linalg.norm(d_v, dim=-1) - bound_v).clamp_min(0.0).max().item())
        )

    assert max_sv_lower_viol < 1e-13
    assert max_sv_upper_viol < 1e-13
    assert max_vec_dist_viol < 1e-13

    # Scalar convex norm-ball invariance vs vector convex 2D counterexample & positive-floor steady bound
    h_sc = torch.zeros(dim, dtype=torch.float64)
    max_sc_norm = 0.0
    sqrt_d = math.sqrt(float(dim))
    for _ in range(100):
        Q_t = _sample_so_matrices(1, dim, "cyclic_givens", gen)[0]
        g_t = float(torch.rand((), generator=gen, dtype=torch.float64).item())
        c_t = torch.tanh(torch.randn((dim,), generator=gen, dtype=torch.float64) * 2.0)
        h_sc = (1.0 - g_t) * (Q_t @ h_sc) + g_t * c_t
        max_sc_norm = max(max_sc_norm, float(torch.linalg.norm(h_sc).item()))
    assert max_sc_norm <= sqrt_d + 1e-13

    y_ce = torch.tensor([math.sqrt(2.0), 0.0], dtype=torch.float64)
    c_ce = torch.tensor([1.0, 1.0], dtype=torch.float64)
    g_ce = torch.tensor([0.0, 1.0], dtype=torch.float64)
    ce_norm = float(torch.linalg.norm((1.0 - g_ce) * y_ce + g_ce * c_ce).item())
    assert abs(ce_norm - math.sqrt(3.0)) < 1e-14 and ce_norm > math.sqrt(2.0)

    g_min = 0.10
    h_fl = torch.zeros(dim, dtype=torch.float64)
    max_fl_norm = 0.0
    steady_bound = math.sqrt(float(dim) / g_min)
    for _ in range(200):
        Q_t = _sample_so_matrices(1, dim, "cyclic_givens", gen)[0]
        g_t = g_min + (1.0 - g_min) * torch.rand((dim,), generator=gen, dtype=torch.float64)
        c_t = torch.sign(torch.randn((dim,), generator=gen, dtype=torch.float64))
        h_fl = (1.0 - g_t) * (Q_t @ h_fl) + g_t * c_t
        max_fl_norm = max(max_fl_norm, float(torch.linalg.norm(h_fl).item()))
    assert max_fl_norm <= steady_bound + 1e-12

    # --- 1C. Actual trained GrowableOrthogonalRing vs ungated leaky control ---
    trained_gated = _train_and_measure_grow_ring_snr(force_ungated=False, seed=4101)
    trained_ungated = _train_and_measure_grow_ring_snr(force_ungated=True, seed=4101)
    assert trained_gated["in_dist_T32"]["accuracy"] >= 0.95
    assert trained_gated["ood_delay_T64"]["accuracy"] >= 0.90
    assert (
        trained_gated["in_dist_T32"]["distractor_g_write_mean"]
        < 0.25 * trained_gated["in_dist_T32"]["event_g_write_mean"]
    )
    assert trained_gated["ood_delay_T64"]["empirical_amp_snr"] > 5.0 * trained_ungated["ood_delay_T64"]["empirical_amp_snr"]

    return {
        "passed": True,
        "scalar_exact_checks_fp64": {
            "max_paired_twin_retention_rel_err": max_twin_rel_err,
            "max_adversarial_telescoping_bound_err": max_adv_bound_err,
            "max_random_distractor_bound_violation": max_rand_bound_viol,
            "max_worst_case_snr_tightness_rel_err": max_snr_tight_err,
            "max_rademacher_exact_power_snr_rel_err": max_rademacher_power_err,
            "mc_L32_energy_over_theory_ratios": mc_snr_ratios,
            "hardzero_deadzone_L64_max_drift": hardzero_drift,
        },
        "attenuation_sweep_L64": attenuation_sweep,
        "vector_gate_and_norm_audit_fp64": {
            "max_sv_lower_envelope_violation": max_sv_lower_viol,
            "max_sv_upper_envelope_violation": max_sv_upper_viol,
            "max_vector_distractor_bound_violation": max_vec_dist_viol,
            "scalar_convex_max_norm_over_sqrt_d": max_sc_norm / sqrt_d,
            "vector_convex_counterexample_norm_2d": ce_norm,
            "vector_convex_counterexample_sqrt_2": math.sqrt(2.0),
            "vector_positive_floor_max_norm": max_fl_norm,
            "vector_positive_floor_theoretical_bound": steady_bound,
        },
        "trained_model_empirical_vs_theory": {
            "gated_GrowableOrthogonalRing": trained_gated,
            "ungated_leaky_control": trained_ungated,
        },
    }


# ---------------------------------------------------------------------------
# Theorem 2: Multi-Ring History Distinguishability & Effective Capacity Bounds
# ---------------------------------------------------------------------------


def verify_theorem2_multiring_capacity_and_lifting() -> Dict[str, Any]:
    """Verify Theorem 2 in float64: single-ring collision, incommensurate lifting, packing & live rings."""
    dim = 6
    # --- 2A. Single-ring collisions ---
    Q1, phi_k6 = _build_fourier_ring_phi(dim, 6, 0.0)
    G_k6 = phi_k6.T @ phi_k6
    k6_ortho_err = float((G_k6 - torch.eye(6, dtype=torch.float64)).abs().max().item())
    assert k6_ortho_err < 1e-14

    _, phi_k7 = _build_fourier_ring_phi(dim, 7, 0.0)
    G_k7 = phi_k7.T @ phi_k7
    sv_k7 = torch.linalg.svdvals(G_k7)
    rank_k7 = int((sv_k7 > 1e-12).sum().item())
    q6_plus_i_err = float((torch.linalg.matrix_power(Q1, 6) + torch.eye(dim, dtype=torch.float64)).abs().max().item())
    v0 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64) / math.sqrt(2.0)
    null_residual = float(torch.linalg.norm(phi_k7 @ v0).item())
    assert rank_k7 == 6 and float(sv_k7.min().item()) < 1e-13
    assert q6_plus_i_err < 1e-14 and null_residual < 1e-14

    u_pos = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    u_neg = torch.tensor([-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    collision_state_diff = float(torch.linalg.norm(phi_k7 @ (u_pos - u_neg)).item())
    assert collision_state_diff < 1e-14

    # Intra-ring spectral degeneracy EVEN WHEN K == d (duplicate frequency plane)
    omega_deg = torch.tensor([math.pi / 6.0, math.pi / 6.0, 5.0 * math.pi / 6.0], dtype=torch.float64)
    _, phi_deg = _build_fourier_ring_phi(dim, 6, 0.0, custom_omega=omega_deg)
    sv_deg = torch.linalg.svdvals(phi_deg.T @ phi_deg)
    phi_smin_deg_sq = float(torch.linalg.svdvals(phi_deg).min().item()) ** 2
    rank_deg = int((sv_deg > 1e-12).sum().item())
    assert rank_deg == 4 < 6 and float(sv_deg.min().item()) < 1e-13 and phi_smin_deg_sq < 1e-26

    # Dense Cayley SO(8) ring collision at K = 9 > d = 8
    gen = torch.Generator(device="cpu").manual_seed(2202)
    Q_cay = _sample_so_matrices(1, 8, "cayley", gen)[0]
    e_cay = F.normalize(torch.randn((8,), generator=gen, dtype=torch.float64), dim=0)
    phi_cay9 = _build_general_ring_phi(Q_cay, e_cay, 9)
    sv_cay9 = torch.linalg.svdvals(phi_cay9.T @ phi_cay9)
    rank_cay9 = int((sv_cay9 > 1e-12).sum().item())
    assert rank_cay9 == 8 < 9 and float(sv_cay9.min().item()) < 1e-13

    # --- 2B. Commensurate negative control & exact closed-form nullspace lift formula ---
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    offset_checks: List[Dict[str, Any]] = []
    max_null_lift_formula_err = 0.0
    for label, theta2 in (
        ("duplicate_zero", 0.0),
        ("commensurate_pi_over_3", math.pi / 3.0),
        ("incommensurate_pi_over_12", math.pi / 12.0),
        ("mqr_default_pi_over_8", math.pi / 8.0),
        ("optimal_half_period_pi_over_6", math.pi / 6.0),
        ("golden_ratio_shift", math.pi / golden),
    ):
        _, phi2 = _build_fourier_ring_phi(dim, 7, theta2)
        phi_12 = torch.cat([phi_k7, phi2], dim=0)
        G_12 = phi_12.T @ phi_12
        sv_12 = torch.linalg.svdvals(G_12)
        rank_12 = int((sv_12 > 1e-12).sum().item())
        s_min_12 = float(sv_12.min().item())
        rayleigh = float((v0 @ G_12 @ v0).item())
        exact_formula = 2.0 * (math.sin(0.5 * dim * theta2) ** 2)
        formula_err = abs(rayleigh - exact_formula)
        max_null_lift_formula_err = max(max_null_lift_formula_err, formula_err)
        is_commensurate = abs(math.sin(0.5 * dim * theta2)) < 1e-12
        if is_commensurate:
            assert rank_12 == 6 and s_min_12 < 1e-13
        else:
            assert rank_12 == 7 and s_min_12 > 1e-3
            assert s_min_12 <= rayleigh + 1e-13
        offset_checks.append(
            {
                "label": label,
                "theta2": theta2,
                "commensurate": is_commensurate,
                "rank": rank_12,
                "sigma_min_G": s_min_12,
                "nullspace_rayleigh_v0TGv0": rayleigh,
                "closed_form_2sin2": exact_formula,
                "formula_abs_err": formula_err,
            }
        )
    assert max_null_lift_formula_err < 1e-14

    # --- 2C. Progressive multi-ring scaling (N = 1..4), Weyl monotonicity & spectral packing comparison ---
    base_om = torch.arange(1, dim, 2, dtype=torch.float64) * (math.pi / float(dim))
    mqr_omegas = [base_om + ring_frequency_offset(r) for r in range(4)]
    signed_vdc_omegas = [base_om + _signed_vdc(r) * (math.pi / float(dim)) * 0.9 for r in range(4)]
    equispaced_omegas = [
        torch.tensor([1, 9, 17], dtype=torch.float64) * (math.pi / 24.0),
        torch.tensor([3, 11, 19], dtype=torch.float64) * (math.pi / 24.0),
        torch.tensor([5, 13, 21], dtype=torch.float64) * (math.pi / 24.0),
        torch.tensor([7, 15, 23], dtype=torch.float64) * (math.pi / 24.0),
    ]

    max_weyl_viol = 0.0
    max_prop3_viol = 0.0
    progressive_tables: Dict[str, List[Dict[str, Any]]] = {}

    for family_name, om_list in (
        ("mqr_grow_offsets", mqr_omegas),
        ("online_signed_vdc", signed_vdc_omegas),
        ("exact_equispaced_tight_frame", equispaced_omegas),
    ):
        rows: List[Dict[str, Any]] = []
        for K in (7, 12, 18, 24):
            prev_eigs: Optional[torch.Tensor] = None
            phis: List[torch.Tensor] = []
            u_true = torch.randn((K,), generator=gen, dtype=torch.float64)
            for n_rings in range(1, 5):
                _, phi_r = _build_fourier_ring_phi(dim, K, 0.0, custom_omega=om_list[n_rings - 1])
                phis.append(phi_r)
                Phi_cat = torch.cat(phis, dim=0)
                G = Phi_cat.T @ Phi_cat
                eigs = torch.linalg.eigvalsh(G)
                if prev_eigs is not None:
                    max_weyl_viol = max(max_weyl_viol, float((prev_eigs - eigs).clamp_min(0.0).max().item()))
                prev_eigs = eigs
                s_min = float(eigs.min().item())
                s_max = float(eigs.max().item())
                sv_phi = torch.linalg.svdvals(Phi_cat)
                rank = int((sv_phi > 1e-10).sum().item())
                expected_rank = min(n_rings * dim, K)
                assert rank == expected_rank, f"{family_name} K={K} N={n_rings}: rank {rank} != {expected_rank}"

                h_K = Phi_cat @ u_true
                u_hat = torch.linalg.lstsq(Phi_cat, h_K).solution
                decode_err = float((u_hat - u_true).abs().max().item())
                if n_rings * dim >= K:
                    assert s_min > 0.0
                    assert decode_err < 1e-10
                else:
                    assert abs(s_min) < 1e-13

                # Proposition 3 separation lower bound: ||Phi du||_2 >= sqrt(max(s_min, 0)) ||du||_2
                du = torch.randn((32, K), generator=gen, dtype=torch.float64)
                lhs = torch.linalg.norm(du @ Phi_cat.T, dim=-1)
                rhs = math.sqrt(max(s_min, 0.0)) * torch.linalg.norm(du, dim=-1)
                max_prop3_viol = max(max_prop3_viol, float((rhs - lhs).clamp_min(0.0).max().item()))

                cond_phi = float(sv_phi.max().item() / max(float(sv_phi.min().item()), 1e-30))
                rows.append(
                    {
                        "K": K,
                        "n_rings": n_rings,
                        "capacity_Nd": n_rings * dim,
                        "rank": rank,
                        "sigma_min_G": s_min,
                        "sigma_max_G": s_max,
                        "cond_Phi": cond_phi,
                        "decode_max_err": decode_err,
                    }
                )
        progressive_tables[family_name] = rows

    assert max_weyl_viol < 1e-13
    assert max_prop3_viol < 1e-13

    # Verify exact tight-frame property for exact_equispaced_tight_frame at N=4, K=24: G == 4 * I_24!
    eq_k24_n4 = [r for r in progressive_tables["exact_equispaced_tight_frame"] if r["K"] == 24 and r["n_rings"] == 4][0]
    assert abs(eq_k24_n4["sigma_min_G"] - 4.0) < 1e-12 and abs(eq_k24_n4["cond_Phi"] - 1.0) < 1e-12

    # --- 2D. Live MQRJEPAGrowWorldModel ring-growth spectral lifting audit ---
    torch.manual_seed(2210)
    cfg_live = MQRJEPAGrowConfig(
        obs_dim=8, action_dim=2, enc_dim=16, latent_dim=8, hidden_dim=24, mem_dim=6, ring_dim=6, param_mode="cyclic_givens"
    )
    wm_live = MQRJEPAGrowWorldModel(cfg_live).double().eval()
    offsets_live = [float(wm_live.rings[0].freq_offset)]
    F1 = ring_impulse_response_matrix(offsets_live, n_steps=7, state_dim=6, dtype=torch.float64)
    G1_live = F1.T @ F1
    ev1_live = torch.linalg.eigvalsh(G1_live)
    assert int((ev1_live > 1e-12).sum().item()) == 6 and abs(float(ev1_live.min().item())) < 1e-13

    wm_live.grow_ring(seed=201)
    offsets_live.append(float(wm_live.rings[1].freq_offset))
    F2 = ring_impulse_response_matrix(offsets_live, n_steps=7, state_dim=6, dtype=torch.float64)
    G2_live = F2.T @ F2
    ev2_live = torch.linalg.eigvalsh(G2_live)
    assert int((ev2_live > 1e-12).sum().item()) == 7 and float(ev2_live.min().item()) > 0.1

    wm_live.grow_ring(seed=202)
    offsets_live.append(float(wm_live.rings[2].freq_offset))
    F3_k15 = ring_impulse_response_matrix(offsets_live, n_steps=15, state_dim=6, dtype=torch.float64)
    ev3_k15 = torch.linalg.eigvalsh(F3_k15.T @ F3_k15)
    assert int((ev3_k15 > 1e-12).sum().item()) == 15 and float(ev3_k15.min().item()) > 1e-4

    # Also verify actual live cyclic-Givens rotation matrices Q_r extracted from MQRJEPAGrowWorldModel lift rank!
    z_probe = torch.zeros(1, 8, dtype=torch.float64)
    dj_probe = torch.zeros(1, 8, dtype=torch.float64)
    e6 = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float64) / math.sqrt(3.0)
    live_q_phis = []
    live_q_ortho_errs = []
    for r in wm_live.rings:
        Qr = r.compute_rotation_matrix(z_probe, dj_probe, dtype=torch.float64)[0]
        live_q_ortho_errs.append(float((Qr.T @ Qr - torch.eye(6, dtype=torch.float64)).abs().max().item()))
        live_q_phis.append(_build_general_ring_phi(Qr, e6, 10))
    ev_q1 = torch.linalg.eigvalsh(live_q_phis[0].T @ live_q_phis[0])
    Phi_q12 = torch.cat(live_q_phis[:2], dim=0)
    ev_q12 = torch.linalg.eigvalsh(Phi_q12.T @ Phi_q12)
    assert max(live_q_ortho_errs) < 1e-14
    assert int((ev_q1 > 1e-12).sum().item()) == 6 and abs(float(ev_q1.min().item())) < 1e-13
    assert int((ev_q12 > 1e-12).sum().item()) == 10 and float(ev_q12.min().item()) > 1e-6

    return {
        "passed": True,
        "single_ring_collisions_fp64": {
            "d6_K6_gram_identity_err": k6_ortho_err,
            "d6_K7_Q6_plus_I_err": q6_plus_i_err,
            "d6_K7_rank": rank_k7,
            "d6_K7_sigma_min_G": float(sv_k7.min().item()),
            "d6_K7_null_vector_residual": null_residual,
            "d6_K7_colliding_pair_state_diff": collision_state_diff,
            "intra_ring_degenerate_d6_K6_rank": rank_deg,
            "intra_ring_degenerate_d6_K6_sigma_min_G": float(sv_deg.min().item()),
            "intra_ring_degenerate_phi_smin_sq": phi_smin_deg_sq,
            "cayley_d8_K9_rank": rank_cay9,
            "cayley_d8_K9_sigma_min_G": float(sv_cay9.min().item()),
        },
        "offset_lifting_and_commensurate_control_fp64": {
            "max_nullspace_formula_err": max_null_lift_formula_err,
            "cases": offset_checks,
        },
        "progressive_multiring_scaling_fp64": {
            "max_weyl_monotonicity_violation": max_weyl_viol,
            "max_prop3_separation_violation": max_prop3_viol,
            "k24_n4_conditioning_summary": {
                fam: [r for r in rows if r["K"] == 24 and r["n_rings"] == 4][0]
                for fam, rows in progressive_tables.items()
            },
            "tables": progressive_tables,
        },
        "live_MQRJEPAGrowWorldModel_lifting_fp64": {
            "ring_offsets": offsets_live,
            "fourier_1ring_K7_sigma_min_G": float(ev1_live.min().item()),
            "fourier_2ring_K7_sigma_min_G": float(ev2_live.min().item()),
            "fourier_3ring_K15_sigma_min_G": float(ev3_k15.min().item()),
            "live_Q_max_ortho_err": max(live_q_ortho_errs),
            "live_Q_1ring_K10_rank": int((ev_q1 > 1e-12).sum().item()),
            "live_Q_1ring_K10_sigma_min_G": float(ev_q1.min().item()),
            "live_Q_2ring_K10_rank": int((ev_q12 > 1e-12).sum().item()),
            "live_Q_2ring_K10_sigma_min_G": float(ev_q12.min().item()),
        },
    }


# ---------------------------------------------------------------------------
# Theorem 3: Exact Zero-Disruption Ring Growth Invariance (B_{N+1} = 0)
# ---------------------------------------------------------------------------


def verify_theorem3_zero_disruption_ring_growth() -> Dict[str, Any]:
    """Verify Theorem 3: exact bit-identical B_{N+1}=0 growth invariance on live MQRJEPAGrowWorldModel."""
    gen = torch.Generator(device="cpu").manual_seed(3303)
    # --- 3A. Abstract decoupled vs cross-ring softmax counterexample (float64) ---
    d_m, d_h = 16, 12
    m0 = torch.randn((4, d_m), generator=gen, dtype=torch.float64)
    h1 = torch.randn((4, d_h), generator=gen, dtype=torch.float64)
    h2 = torch.randn((4, d_h), generator=gen, dtype=torch.float64)
    B1 = torch.randn((d_m, d_h), generator=gen, dtype=torch.float64)
    B2 = torch.zeros((d_m, d_h), dtype=torch.float64, requires_grad=True)
    s1 = torch.randn((4, 1), generator=gen, dtype=torch.float64)
    s2 = torch.randn((4, 1), generator=gen, dtype=torch.float64)

    alpha1 = torch.sigmoid(s1)
    alpha2 = torch.sigmoid(s2)
    m_before = m0 + alpha1 * (h1 @ B1.T)
    m_after = m0 + alpha1 * (h1 @ B1.T) + alpha2 * (h2 @ B2.T)
    decoupled_diff = float((m_after - m_before).abs().max().item())
    assert decoupled_diff == 0.0

    target = torch.randn((4, d_m), generator=gen, dtype=torch.float64)
    F.mse_loss(m_after, target).backward()
    grad_B2_norm = float(torch.linalg.matrix_norm(B2.grad).item())
    assert grad_B2_norm > 1e-3

    # Counterexample: cross-ring softmax coupling breaks invariance even when B2 == 0!
    w_before = F.softmax(s1, dim=-1)
    w_after = F.softmax(torch.cat([s1, s2], dim=-1), dim=-1)
    m_sm_before = m0 + w_before[:, 0:1] * (h1 @ B1.T)
    m_sm_after = m0 + w_after[:, 0:1] * (h1 @ B1.T) + w_after[:, 1:2] * (h2 @ torch.zeros_like(B1).T)
    softmax_disruption = float((m_sm_after - m_sm_before).abs().max().item())
    assert softmax_disruption > 0.1

    # --- 3B. Live MQRJEPAGrowWorldModel across float64 & float32, cyclic_givens & cayley, State/CNN/ViT, N=1->2->3 ---
    live_cases: Dict[str, Any] = {}
    for case_name, dtype, param_mode, obs_mode, vis_backbone in (
        ("state_cyclic_givens_fp64", torch.float64, "cyclic_givens", "state", "cnn"),
        ("state_cyclic_givens_fp32", torch.float32, "cyclic_givens", "state", "cnn"),
        ("state_cayley_fp64", torch.float64, "cayley", "state", "cnn"),
        ("visual_cnn_fp32", torch.float32, "cyclic_givens", "visual", "cnn"),
        ("visual_vit_fp32", torch.float32, "cyclic_givens", "visual", "vit"),
    ):
        torch.manual_seed(3310)
        if obs_mode == "state":
            cfg = MQRJEPAGrowConfig(
                obs_dim=14,
                action_dim=3,
                enc_dim=24,
                latent_dim=16,
                hidden_dim=32,
                mem_dim=16,
                ring_dim=12,
                param_mode=param_mode,
            )
            obs_seq = torch.randn((3, 10, 14), generator=gen, dtype=dtype)
            goal_obs = torch.randn((3, 14), generator=gen, dtype=dtype)
            proprio_seq = None
            goal_proprio = None
        else:
            cfg = MQRJEPAGrowConfig.for_visual(
                backbone=vis_backbone,
                action_dim=2,
                proprio_dim=4,
                enc_dim=24,
                latent_dim=16,
                hidden_dim=32,
                mem_dim=16,
                ring_dim=12,
                param_mode=param_mode,
            )
            obs_seq = torch.rand((2, 6, 3, 64, 64), generator=gen, dtype=dtype)
            goal_obs = torch.rand((2, 3, 64, 64), generator=gen, dtype=dtype)
            proprio_seq = torch.randn((2, 6, 4), generator=gen, dtype=dtype)
            goal_proprio = torch.randn((2, 4), generator=gen, dtype=dtype)

        act_seq = torch.tanh(torch.randn((obs_seq.shape[0], obs_seq.shape[1], cfg.action_dim), generator=gen, dtype=dtype))
        model = MQRJEPAGrowWorldModel(cfg).to(dtype=dtype).eval()

        def _capture_outputs(m: MQRJEPAGrowWorldModel) -> Dict[str, torch.Tensor]:
            with torch.no_grad():
                roll = m.forward_sequence(obs_seq, act_seq, proprio_seq=proprio_seq)
                _, z_goal = m.encode(goal_obs, goal_proprio, update_bn=False)
                # Direct action across ALL timesteps
                acts_direct = []
                acts_guarded = []
                for t in range(obs_seq.shape[1]):
                    pa = torch.zeros_like(act_seq[:, 0]) if t == 0 else act_seq[:, t - 1]
                    ro_t = [r[:, t] for r in roll["ring_readouts_seq"]]
                    acts_direct.append(
                        m.act_direct(
                            roll["z_seq"][:, t],
                            roll["m_seq"][:, t],
                            roll["h_dyn_seq"][:, t],
                            z_goal,
                            pa,
                            ring_readouts=ro_t,
                            readout_idx=0,
                            dynamics_slot=0,
                        )
                    )
                # Also verify guarded planning at terminal step with fixed seed
                t_last = obs_seq.shape[1] - 1
                ro_last = [r[:, t_last] for r in roll["ring_readouts_seq"]]
                acts_guarded.append(
                    m.act_guarded(
                        roll["z_seq"][:, t_last],
                        roll["m_seq"][:, t_last],
                        roll["h_dyn_seq"][:, t_last],
                        z_goal,
                        act_seq[:, t_last - 1],
                        ring_readouts=ro_last,
                        readout_idx=0,
                        dynamics_slot=0,
                        seed=777,
                    )
                )
                # Also test step_control closed-loop trajectory
                st = m.reset_episode_memory(obs_seq.shape[0], dtype=dtype)
                step_acts = []
                step_deltas = []
                pa_live = torch.zeros_like(act_seq[:, 0])
                for t in range(min(4, obs_seq.shape[1])):
                    p_t = proprio_seq[:, t] if proprio_seq is not None else None
                    a_live, info_live = m.step_control(
                        obs_seq[:, t], goal_obs, pa_live, state=st, proprio_t=p_t, goal_proprio=goal_proprio, mode="direct"
                    )
                    st = info_live["state"]
                    pa_live = a_live
                    step_acts.append(a_live)
                    step_deltas.append(info_live["delta_jepa"])
                return {
                    "m_seq": roll["m_seq"].clone(),
                    "z_hat_seq": roll["z_hat_seq"].clone(),
                    "act_direct_seq": torch.stack(acts_direct, dim=1),
                    "act_guarded_last": acts_guarded[0].clone(),
                    "closed_loop_acts": torch.stack(step_acts, dim=1),
                    "closed_loop_delta_jepa": torch.stack(step_deltas, dim=1),
                }

        before = _capture_outputs(model)
        # Sequential ring growth N=1 -> 2 -> 3
        new_r1 = model.grow_ring(seed=101)
        after_r1 = _capture_outputs(model)
        new_r2 = model.grow_ring(seed=102)
        after_r2 = _capture_outputs(model)

        # Also test add_readout() and add_dynamics_slot() exact 0.0 disruption (both slot 0 AND new slot!)
        ro_idx = model.add_readout(seed=103)
        dyn_idx = model.add_dynamics_slot(seed=104)
        with torch.no_grad():
            roll_after = model.forward_sequence(obs_seq, act_seq, proprio_seq=proprio_seq, dynamics_slot=dyn_idx)
            _, z_goal = model.encode(goal_obs, goal_proprio, update_bn=False)
            ro_last = [r[:, -1] for r in roll_after["ring_readouts_seq"]]
            act_new_ro = model.act_direct(
                roll_after["z_seq"][:, -1],
                roll_after["m_seq"][:, -1],
                roll_after["h_dyn_seq"][:, -1],
                z_goal,
                act_seq[:, -2],
                ring_readouts=ro_last,
                readout_idx=ro_idx,
                dynamics_slot=dyn_idx,
            )
        new_ro_act_diff = float((act_new_ro - before["act_direct_seq"][:, -1]).abs().max().item())
        new_dyn_pred_diff = float((roll_after["z_hat_seq"] - before["z_hat_seq"]).abs().max().item())

        # Verify exact 0.0 bit-identical invariance for BOTH N=1->2 and N=2->3
        diffs_r1 = {k: float((after_r1[k] - before[k]).abs().max().item()) for k in before}
        diffs_r2 = {k: float((after_r2[k] - before[k]).abs().max().item()) for k in before}
        for k, v in diffs_r1.items():
            assert v == 0.0, f"{case_name} grow_ring(1->2) broke exact 0.0 invariance on {k}: {v}"
        for k, v in diffs_r2.items():
            assert v == 0.0, f"{case_name} grow_ring(2->3) broke exact 0.0 invariance on {k}: {v}"
        assert new_ro_act_diff == 0.0, f"{case_name} add_readout broke exact 0.0 invariance: {new_ro_act_diff}"
        assert new_dyn_pred_diff == 0.0, f"{case_name} add_dynamics_slot broke exact 0.0 invariance: {new_dyn_pred_diff}"

        # Verify NON-VANISHING PLASTICITY: dL / dB_{N+1} != 0 despite B_{N+1} == 0!
        model.zero_grad()
        roll_g = model.forward_sequence(obs_seq, act_seq, proprio_seq=proprio_seq)
        pred_loss = F.mse_loss(roll_g["z_hat_seq"], roll_g["z_seq"][:, 1:].detach())
        pred_loss.backward()
        b_new1_grad = float(torch.linalg.matrix_norm(model.ring_projections[new_r1].weight.grad).item())
        b_new2_grad = float(torch.linalg.matrix_norm(model.ring_projections[new_r2].weight.grad).item())
        assert b_new1_grad > 1e-6 and b_new2_grad > 1e-6

        # Also verify exact 0.0 sleep-isolation: even AFTER B_1, B_2 become non-zero, sleeping them restores exact 0.0!
        with torch.no_grad():
            model.ring_projections[new_r1].weight.normal_(0.0, 0.5)
            model.ring_projections[new_r2].weight.normal_(0.0, 0.5)
        model.sleep_ring(new_r1)
        model.sleep_ring(new_r2)
        after_sleep = _capture_outputs(model)
        sleep_diffs = {k: float((after_sleep[k] - before[k]).abs().max().item()) for k in before}
        for k, v in sleep_diffs.items():
            assert v == 0.0, f"{case_name} sleep_ring broke exact 0.0 nominal invariance on {k}: {v}"
        model.wake_ring(new_r1)
        model.wake_ring(new_r2)

        live_cases[case_name] = {
            "n_rings_after": model.n_rings,
            "grow_1_to_2_max_abs_diffs": diffs_r1,
            "grow_2_to_3_max_abs_diffs": diffs_r2,
            "sleep_nonzero_rings_max_abs_diffs": sleep_diffs,
            "add_readout_max_act_diff": new_ro_act_diff,
            "add_dynamics_slot_max_pred_diff": new_dyn_pred_diff,
            "new_B1_grad_frobenius_norm": b_new1_grad,
            "new_B2_grad_frobenius_norm": b_new2_grad,
        }

    return {
        "passed": True,
        "decoupled_interface_theory_fp64": {
            "max_abs_m_diff": decoupled_diff,
            "new_B_grad_frobenius_norm": grad_B2_norm,
            "softmax_antipattern_disruption": softmax_disruption,
        },
        "live_MQRJEPAGrowWorldModel": live_cases,
    }


# ---------------------------------------------------------------------------
# Theorem 4: OGD Preconditioned First-Order Non-Interference & Second-Order Drift
# ---------------------------------------------------------------------------


def verify_theorem4_ogd_noninterference_and_trust_region() -> Dict[str, Any]:
    """Verify Theorem 4 in float64: OGD <g_old, delta> <= 1e-12, O(tau^2) drift on live GrowWM vs rollback."""
    gen = torch.Generator(device="cpu").manual_seed(4404)

    # --- 4A. Exact heterogeneous-LR preconditioned OGD (full + allowed_names + snapshot/restore) ---
    blocks = [("ring_write", (8, 6), 0.04), ("readout_B", (12, 8), 0.015), ("dyn_res", (6, 4), 0.005)]
    mem = OrthogonalGradientMemory(max_rank=8, tolerance=1e-12).double()

    old_grad_sets: List[List[Tuple[str, torch.Tensor, float]]] = []
    for _ in range(5):
        entries = [
            (name, torch.randn(shape, generator=gen, dtype=torch.float64), lr)
            for name, shape, lr in blocks
        ]
        assert mem.observe(entries)
        old_grad_sets.append(entries)

    basis_ortho_err = mem.orthogonality_error()
    assert basis_ortho_err < 1e-13

    new_entries = [
        (name, torch.randn(shape, generator=gen, dtype=torch.float64), lr)
        for name, shape, lr in blocks
    ]
    proj_full, stats_full = mem.project_preconditioned(new_entries)
    max_old_ip_full = max(
        abs(sum(float((g_o * (-lr * proj_full[n])).sum().item()) for n, g_o, lr in old_e))
        for old_e in old_grad_sets
    )
    new_desc_full = sum(float((g_n * (-lr * proj_full[n])).sum().item()) for n, g_n, lr in new_entries)
    desc_identity_err_full = abs(new_desc_full + stats_full["projected_norm"] ** 2)

    allowed = ["ring_write", "readout_B"]
    proj_sub, stats_sub = mem.project_preconditioned(new_entries, allowed_names=allowed)
    assert float(proj_sub["dyn_res"].abs().max().item()) == 0.0
    max_old_ip_sub = max(
        abs(sum(float((g_o * (-lr * proj_sub[n])).sum().item()) for n, g_o, lr in old_e))
        for old_e in old_grad_sets
    )
    new_desc_sub = sum(float((g_n * (-lr * proj_sub[n])).sum().item()) for n, g_n, lr in new_entries)
    desc_identity_err_sub = abs(new_desc_sub + stats_sub["projected_norm"] ** 2)

    snap = mem.snapshot()
    extra_entries = [
        (name, torch.randn(shape, generator=gen, dtype=torch.float64), lr)
        for name, shape, lr in blocks
    ]
    assert mem.observe(extra_entries) and mem.rank == 6
    mem.restore(snap)
    assert mem.rank == 5
    proj_after_restore, _ = mem.project_preconditioned(new_entries)
    restore_diff = max(float((proj_after_restore[n] - proj_full[n]).abs().max().item()) for n, _, _ in blocks)

    assert max_old_ip_full <= 1e-12
    assert max_old_ip_sub <= 1e-12
    assert desc_identity_err_full <= 1e-12
    assert desc_identity_err_sub <= 1e-12
    assert restore_diff == 0.0

    # --- 4B. Exact finite-step second-order curvature scaling O(tau^2) vs O(tau) on LIVE MQRJEPAGrowWorldModel ---
    torch.manual_seed(4405)
    cfg = MQRJEPAGrowConfig(
        obs_dim=10,
        action_dim=2,
        enc_dim=16,
        latent_dim=12,
        hidden_dim=24,
        mem_dim=12,
        ring_dim=8,
        param_mode="cyclic_givens",
    )
    wm = MQRJEPAGrowWorldModel(cfg).double().eval()
    wm.grow_ring(seed=4406)  # 2 rings: test OGD across grown ring projection B_1 + predictor + action!
    with torch.no_grad():
        wm.ring_projections[1].weight.normal_(0.0, 0.2)

    obs_old = torch.randn((4, 6, 10), generator=gen, dtype=torch.float64)
    act_old = torch.tanh(torch.randn((4, 6, 2), generator=gen, dtype=torch.float64))
    goal_old = torch.randn((4, 10), generator=gen, dtype=torch.float64)
    obs_new = torch.randn((4, 6, 10), generator=gen, dtype=torch.float64)
    act_new = torch.tanh(torch.randn((4, 6, 2), generator=gen, dtype=torch.float64))
    goal_new = torch.randn((4, 10), generator=gen, dtype=torch.float64)

    # Heterogeneous per-module learning rates across ring_projections.1, predictor, and action_operator
    named_params = (
        wm.named_ring_projection_parameters(1)
        + wm.named_predictor_parameters()
        + wm.named_action_head_parameters()
    )
    lrs: Dict[str, float] = {}
    for n, _ in named_params:
        if n.startswith("ring_projections"):
            lrs[n] = 0.05
        elif n.startswith("predictor") or n.startswith("dyn_pred_residual"):
            lrs[n] = 0.02
        else:
            lrs[n] = 0.03

    # Precompute frozen ring/encoder features for the exact differentiable head/projection/predictor path
    with torch.no_grad():
        roll_old_ref = wm.forward_sequence(obs_old, act_old)
        roll_new_ref = wm.forward_sequence(obs_new, act_new)
        _, z_g_old = wm.encode(goal_old, update_bn=False)
        _, z_g_new = wm.encode(goal_new, update_bn=False)

    def _wm_exact_diff_loss(
        roll_ref: Dict[str, Any], act_s: torch.Tensor, z_g: torch.Tensor
    ) -> torch.Tensor:
        """Exact differentiable JEPA + action loss with no broken stop-grad along tested params."""
        t = roll_ref["z_seq"].shape[1] - 2
        h_rings_t = [hs[:, t] for hs in roll_ref["h_rings_seq"]]
        dj_t = roll_ref["z_seq"][:, t] - roll_ref["z_hat_seq"][:, t - 1]
        m_t, _, ro_t = wm.aggregate_memory(h_rings_t, roll_ref["z_seq"][:, t], dj_t)
        z_hat = wm.predict_next(roll_ref["z_seq"][:, t], m_t, act_s[:, t])
        a_hat = wm.act_direct(
            roll_ref["z_seq"][:, t],
            m_t,
            roll_ref["h_dyn_seq"][:, t],
            z_g,
            act_s[:, t - 1],
            ring_readouts=ro_t,
        )
        return F.mse_loss(z_hat, roll_ref["z_seq"][:, t + 1]) + F.mse_loss(a_hat, act_s[:, t])

    # Run 25 quick float64 steps on L_old so theta_0 sits in a genuine positive-curvature old-task basin (c2 > 0)!
    opt_pre = torch.optim.SGD([p for _, p in named_params], lr=0.15)
    for _ in range(25):
        opt_pre.zero_grad()
        _wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).backward()
        opt_pre.step()

    params_only = [p for _, p in named_params]
    loss_old_0 = _wm_exact_diff_loss(roll_old_ref, act_old, z_g_old)
    g_old_tuple = torch.autograd.grad(loss_old_0, params_only, create_graph=True, allow_unused=True)
    used_mask = [g is not None for g in g_old_tuple]
    named_used = [np_item for np_item, u in zip(named_params, used_mask) if u]
    params_used = [p for _, p in named_used]
    g_old_graph = [g for g, u in zip(g_old_tuple, used_mask) if u]
    g_old_det = [g.detach().clone() for g in g_old_graph]

    loss_new_0 = _wm_exact_diff_loss(roll_new_ref, act_new, z_g_new)
    g_new_det = [g.detach().clone() for g in torch.autograd.grad(loss_new_0, params_used)]

    ogd = OrthogonalGradientMemory(max_rank=4, tolerance=1e-12).double()
    assert ogd.observe([(n, g, lrs[n]) for (n, _), g in zip(named_used, g_old_det)])
    proj_map, _ = ogd.project_preconditioned([(n, g, lrs[n]) for (n, _), g in zip(named_used, g_new_det)])

    delta_ogd = [-lrs[n] * proj_map[n] for n, _ in named_used]
    delta_raw = [-lrs[n] * g for (n, _), g in zip(named_used, g_new_det)]

    ip_ogd = abs(sum(float((go * d).sum().item()) for go, d in zip(g_old_det, delta_ogd)))
    ip_raw = sum(float((go * d).sum().item()) for go, d in zip(g_old_det, delta_raw))
    assert ip_ogd <= 1e-12

    # Exact directional curvature c2 = delta_ogd^T H_old delta_ogd via autograd HVP!
    dot_g_delta = sum((g * d).sum() for g, d in zip(g_old_graph, delta_ogd))
    hvp = torch.autograd.grad(dot_g_delta, params_used)
    c2_exact = sum(float((hv.detach() * d).sum().item()) for hv, d in zip(hvp, delta_ogd))
    assert c2_exact > 1e-6, f"Expected positive curvature in trained old-task basin, got {c2_exact}"

    wm_snap_0 = wm.snapshot_state()
    theta_0 = [p.detach().clone() for p in params_used]
    loss_old_base = float(loss_old_0.item())
    loss_new_base = float(loss_new_0.item())
    taus = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0]
    sweep_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for tau in taus:
            for p, p0, d in zip(params_used, theta_0, delta_ogd):
                p.copy_(p0 + tau * d)
            dL_old_ogd = float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base
            dL_new_ogd = float(_wm_exact_diff_loss(roll_new_ref, act_new, z_g_new).item()) - loss_new_base
            quad_pred = 0.5 * (tau ** 2) * c2_exact

            for p, p0, d in zip(params_used, theta_0, delta_raw):
                p.copy_(p0 + tau * d)
            dL_old_raw = float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base

            sweep_rows.append(
                {
                    "tau": tau,
                    "dL_old_ogd": dL_old_ogd,
                    "quad_taylor_pred": quad_pred,
                    "ogd_over_quad_ratio": dL_old_ogd / max(quad_pred, 1e-30),
                    "dL_old_raw_sgd": dL_old_raw,
                    "dL_new_ogd": dL_new_ogd,
                }
            )
        wm.restore_state(wm_snap_0)

    small_rows = [r for r in sweep_rows if r["tau"] <= 1e-2]
    slope_ogd = _fit_loglog_slope([r["tau"] for r in small_rows], [abs(r["dL_old_ogd"]) for r in small_rows])
    slope_raw = _fit_loglog_slope([r["tau"] for r in small_rows], [abs(r["dL_old_raw_sgd"]) for r in small_rows])
    asymptotic_ratio = sweep_rows[0]["ogd_over_quad_ratio"]
    assert 1.98 <= slope_ogd <= 2.02, f"Expected exact O(tau^2) slope ~2.0, got {slope_ogd}"
    assert 0.98 <= slope_raw <= 1.02, f"Expected exact O(tau) slope ~1.0, got {slope_raw}"
    assert abs(asymptotic_ratio - 1.0) < 1e-3

    # Also quantify the multi-step stop-gradient delta_jepa feedback discrepancy:
    # In forward_sequence(), delta_jepa = z_t - z_hat_prev.detach() omits dL/d(delta_jepa) * d(delta_jepa)/d(phi),
    # leaving a nonzero O(tau) semi-gradient leak when predictor moves — proving trust-region rollback is doubly essential!
    def _wm_multistep_sg_loss(obs_s: torch.Tensor, act_s: torch.Tensor, goal_o: torch.Tensor) -> torch.Tensor:
        roll = wm.forward_sequence(obs_s, act_s)
        l_pred = F.mse_loss(roll["z_hat_seq"], roll["z_seq"][:, 1:].detach())
        _, z_g = wm.encode(goal_o, update_bn=False)
        a_hat = wm.act_direct(roll["z_seq"][:, -1], roll["m_seq"][:, -1], roll["h_dyn_seq"][:, -1], z_g, act_s[:, -2])
        return l_pred + F.mse_loss(a_hat, act_s[:, -1])

    loss_sg_0 = _wm_multistep_sg_loss(obs_old, act_old, goal_old)
    g_sg_old = [g.detach().clone() for g in torch.autograd.grad(loss_sg_0, params_used)]
    g_sg_new = [g.detach().clone() for g in torch.autograd.grad(_wm_multistep_sg_loss(obs_new, act_new, goal_new), params_used)]
    ogd_sg = OrthogonalGradientMemory(max_rank=4, tolerance=1e-12).double()
    assert ogd_sg.observe([(n, g, lrs[n]) for (n, _), g in zip(named_used, g_sg_old)])
    pm_sg, _ = ogd_sg.project_preconditioned([(n, g, lrs[n]) for (n, _), g in zip(named_used, g_sg_new)])
    delta_sg = [-lrs[n] * pm_sg[n] for n, _ in named_used]
    ip_sg = abs(sum(float((go * d).sum().item()) for go, d in zip(g_sg_old, delta_sg)))
    assert ip_sg <= 1e-12
    with torch.no_grad():
        tau_sg_probe = 1e-4
        for p, p0, d in zip(params_used, theta_0, delta_sg):
            p.copy_(p0 + tau_sg_probe * d)
        dL_sg_plus = float(_wm_multistep_sg_loss(obs_old, act_old, goal_old).item()) - float(loss_sg_0.item())
        for p, p0, d in zip(params_used, theta_0, delta_sg):
            p.copy_(p0 - tau_sg_probe * d)
        dL_sg_minus = float(_wm_multistep_sg_loss(obs_old, act_old, goal_old).item()) - float(loss_sg_0.item())
        wm.restore_state(wm_snap_0)
    # Central finite-difference directional derivative along delta_sg isolates the omitted sg(z_hat) indirect gradient!
    sg_indirect_first_order_leak = abs((dL_sg_plus - dL_sg_minus) / (2.0 * tau_sg_probe))

    # --- 4C. Large-step second-order breakdown vs project_halfspaces & behavioral trust-region rollback ---
    eps_tol = 1e-3
    tau_star = math.sqrt(2.0 * eps_tol / c2_exact)
    tau_unsafe = max(3.0 * tau_star, 0.5)
    with torch.no_grad():
        for _ in range(8):
            for p, p0, d in zip(params_used, theta_0, delta_ogd):
                p.copy_(p0 + tau_unsafe * d)
            drift_unsafe = float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base
            if drift_unsafe > eps_tol:
                break
            tau_unsafe *= 2.0
        wm.restore_state(wm_snap_0)

    ip_unsafe = abs(sum(float((go * (tau_unsafe * d)).sum().item()) for go, d in zip(g_old_det, delta_ogd)))
    assert ip_unsafe <= 1e-11
    assert drift_unsafe > eps_tol

    flat_delta_raw = torch.cat([d.reshape(-1) for d in delta_raw]) * tau_unsafe
    flat_g_old = torch.cat([g.reshape(-1) for g in g_old_det])
    hs_step, hs_info = project_halfspaces(
        flat_delta_raw,
        (-flat_g_old).unsqueeze(0),
        torch.tensor([-0.5 * eps_tol], dtype=torch.float64),
        tolerance=1e-10,
    )
    assert hs_info["converged"]

    accepted_bt = None
    drift_after_guard = 0.0
    dL_new_after_guard = 0.0
    with torch.no_grad():
        for bt in range(20):
            scale = 0.5 ** bt
            for p, p0, d in zip(params_used, theta_0, delta_ogd):
                p.copy_(p0 + (scale * tau_unsafe) * d)
            drift_try = float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base
            if drift_try <= eps_tol:
                accepted_bt = bt
                drift_after_guard = drift_try
                dL_new_after_guard = float(_wm_exact_diff_loss(roll_new_ref, act_new, z_g_new).item()) - loss_new_base
                break
        wm.restore_state(wm_snap_0)

        for p, p0, d in zip(params_used, theta_0, delta_ogd):
            p.copy_(p0 + tau_unsafe * d)
        drift_strict_try = float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base
        rolled_back = False
        if drift_strict_try > 1e-9:
            wm.restore_state(wm_snap_0)
            rolled_back = True
        post_rollback_param_err = max(float((p - p0).abs().max().item()) for p, p0 in zip(params_used, theta_0))
        post_rollback_loss_err = abs(float(_wm_exact_diff_loss(roll_old_ref, act_old, z_g_old).item()) - loss_old_base)

    assert accepted_bt is not None and drift_after_guard <= eps_tol and dL_new_after_guard < 0.0
    assert rolled_back and post_rollback_param_err == 0.0 and post_rollback_loss_err == 0.0

    # --- 4D. Live OnlineJEPAWindowLearner verification (when mqr.jepa.grow_online is present) ---
    live_online_res = _audit_live_grow_online_learner()

    return {
        "passed": True,
        "preconditioned_ogd_fp64": {
            "basis_orthogonality_err": basis_ortho_err,
            "max_old_inner_product_full": max_old_ip_full,
            "new_descent_identity_err_full": desc_identity_err_full,
            "max_old_inner_product_allowed_subset": max_old_ip_sub,
            "new_descent_identity_err_allowed_subset": desc_identity_err_sub,
            "snapshot_restore_max_diff": restore_diff,
        },
        "live_MQRJEPAGrowWorldModel_curvature_scaling_fp64": {
            "n_used_param_tensors": len(named_used),
            "ogd_first_order_ip": ip_ogd,
            "raw_sgd_first_order_ip": ip_raw,
            "exact_hvp_curvature_c2": c2_exact,
            "loglog_slope_ogd": slope_ogd,
            "loglog_slope_raw_sgd": slope_raw,
            "asymptotic_ogd_over_quad_ratio": asymptotic_ratio,
            "multistep_sg_ogd_ip": ip_sg,
            "multistep_sg_indirect_first_order_leak": sg_indirect_first_order_leak,
            "tau_sweep": sweep_rows,
        },
        "trust_region_and_rollback_fp64": {
            "eps_tol": eps_tol,
            "theoretical_curvature_radius_tau_star": tau_star,
            "tau_unsafe": tau_unsafe,
            "unsafe_first_order_ip": ip_unsafe,
            "unsafe_second_order_drift": drift_unsafe,
            "halfspace_projection_converged": bool(hs_info["converged"]),
            "halfspace_active_constraints": int(hs_info["active"]),
            "backtrack_steps_needed": int(accepted_bt),
            "post_backtrack_old_drift": drift_after_guard,
            "post_backtrack_new_loss_delta": dL_new_after_guard,
            "strict_rollback_triggered": rolled_back,
            "post_rollback_param_max_diff": post_rollback_param_err,
            "post_rollback_old_loss_diff": post_rollback_loss_err,
        },
        "live_OnlineJEPAWindowLearner": live_online_res,
    }


def _audit_live_grow_online_learner() -> Dict[str, Any]:
    """Audit live OnlineJEPAWindowLearner (mqr/jepa/grow_online.py): fp64 OGD, cross-ep growth & atomic rollback."""
    if _grow_online_mod is None:
        return {"available": False, "status": "waiting_for_grow_online_py"}

    OnlineJEPAWindowLearner = _grow_online_mod.OnlineJEPAWindowLearner
    OnlineLearnerConfig = _grow_online_mod.OnlineLearnerConfig
    OnlineWindowBatch = _grow_online_mod.OnlineWindowBatch

    def _make_win(
        seed: int,
        *,
        batch_size: int = 3,
        seq_len: int = 6,
        obs_dim: int = 12,
        act_dim: int = 2,
        sign: float = 1.0,
        dtype: torch.dtype = torch.float64,
    ) -> Any:
        g = torch.Generator(device="cpu").manual_seed(seed)
        obs = torch.randn((batch_size, seq_len, obs_dim), generator=g, dtype=dtype) * 0.5
        act = torch.tanh(torch.randn((batch_size, seq_len - 1, act_dim), generator=g, dtype=dtype))
        goal = torch.randn((batch_size, obs_dim), generator=g, dtype=dtype) * 0.5
        tgt = sign * torch.tanh(obs[:, :-1, :act_dim] * 1.4 + 0.3 * act)
        return OnlineWindowBatch(
            obs_seq=obs,
            act_seq=act,
            goal_obs=goal,
            target_act_seq=tgt,
            valid_mask=torch.ones((batch_size, seq_len - 1), dtype=dtype),
            control_mask=torch.ones((batch_size, seq_len - 1), dtype=dtype),
        )

    # 1) Exact float64 OGD + halfspace verification (<g_old, delta_theta_ogd> <= 1e-12)
    torch.manual_seed(4501)
    cfg64 = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=12,
        action_dim=2,
        enc_dim=16,
        latent_dim=8,
        hidden_dim=24,
        mem_dim=8,
        ring_dim=8,
        dyn_dim=4,
        ring_hidden_dim=12,
        projector_norm="layer",
        sigreg_num_proj=64,
    )
    model64 = MQRJEPAGrowWorldModel(cfg64).double()
    w_old_a = _make_win(4511, sign=+1.0, dtype=torch.float64)
    w_old_b = _make_win(4512, sign=+1.0, dtype=torch.float64)
    w_new64 = _make_win(4521, batch_size=4, sign=-1.0, dtype=torch.float64)
    learner64 = OnlineJEPAWindowLearner(
        model64,
        OnlineLearnerConfig(
            lr=0.05,
            ogd_mode="joint",
            ogd_max_rank=16,
            ogd_tolerance=1e-12,
            use_ogd=True,
            use_halfspaces=True,
            use_trust_region=True,
            halfspace_tolerance=1e-10,
            anchor_loss_slack=1e-4,
            old_score_tolerance=0.05,
            l_old=0.0,
            n_steps=3,
        ),
    )
    cons64 = learner64.consolidate_anchors([w_old_a, w_old_b], scope="ring_local")
    upd64 = learner64.update_window(w_new64, scope="ring_local")
    assert cons64["ogd_rank_total"] >= 2 and cons64["ogd_basis_ortho_error"] <= 1e-13
    assert upd64["accepted"] and upd64["param_delta_norm"] > 1e-6
    assert upd64["ogd_max_abs_inner_product"] <= 1e-12
    assert upd64["ogd_max_basis_overlap"] <= 1e-12
    assert upd64["ogd_basis_ortho_error"] <= 1e-13
    assert upd64["anchor_violations"] == 0

    # 2) Real float32 cross-episode online learning + dynamic grow_ring() + atomic behavioral rollback
    torch.manual_seed(4502)
    cfg32 = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=12,
        action_dim=2,
        enc_dim=16,
        latent_dim=8,
        hidden_dim=28,
        mem_dim=8,
        ring_dim=8,
        dyn_dim=4,
        ring_hidden_dim=12,
        projector_norm="hidden_batch",
        sigreg_num_proj=64,
    )
    model32 = MQRJEPAGrowWorldModel(cfg32)
    bn_before = model32.projector[1].running_mean.detach().clone()
    w_old32 = _make_win(4531, batch_size=4, seq_len=8, sign=+1.0, dtype=torch.float32)
    w_new32 = _make_win(4532, batch_size=4, seq_len=8, sign=-1.0, dtype=torch.float32)
    learner32 = OnlineJEPAWindowLearner(
        model32,
        OnlineLearnerConfig(
            lr=0.05,
            ogd_mode="per_group",
            n_steps=5,
            l_old=0.5,
            l_sadl=0.2,
            old_score_tolerance=0.05,
        ),
    )
    learner32.consolidate_anchors([w_old32], scope="online_default")
    r_new = model32.grow_ring(seed=4533)
    assert r_new == 1 and float(model32.ring_projections[1].weight.abs().max().item()) == 0.0

    ep_losses: List[Tuple[float, float]] = []
    last_rep: Dict[str, Any] = {}
    for _ in range(3):
        last_rep = learner32.update_window(w_new32, scope="online_default")
        assert last_rep["accepted"]
        ep_losses.append((float(last_rep["loss_before"]), float(last_rep["loss_after"])))
    b1_learned_norm = float(model32.ring_projections[1].weight.detach().norm().item())
    bn_drift = float((model32.projector[1].running_mean - bn_before).abs().max().item())
    assert b1_learned_norm > 1e-4 and ep_losses[-1][1] < ep_losses[0][0]
    assert bn_drift == 0.0 and last_rep["ogd_max_abs_inner_product"] <= 1e-5

    # 3) Behavioral trust-region atomic rollback on forced R_old violation (1.0 -> 0.50)
    sd_pre_rb = {k: v.detach().clone() for k, v in model32.state_dict().items()}
    ogd_pre_rb = learner32.ogd.snapshot()
    calls = {"n": 0}

    def _violating_old_eval(_m: MQRJEPAGrowWorldModel) -> float:
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 0.50

    rb_rep = learner32.update_window(
        w_new32, scope="online_default", old_eval_fn=_violating_old_eval, n_steps=2
    )
    assert rb_rep["rolled_back"] and not rb_rep["accepted"]
    rb_param_diff = max(float((v - sd_pre_rb[k]).abs().max().item()) for k, v in model32.state_dict().items())
    rb_ogd_diff = 0.0
    for k, snap_m in ogd_pre_rb["memories"].items():
        cur_b = learner32.ogd.memories[k]._basis  # type: ignore[attr-defined]
        assert cur_b.shape == snap_m["basis"].shape
        if cur_b.numel() > 0:
            rb_ogd_diff = max(rb_ogd_diff, float((cur_b - snap_m["basis"]).abs().max().item()))
    assert rb_param_diff == 0.0 and rb_ogd_diff == 0.0

    # 4) Candidate shadow trial rollback restores exact topology & weights
    n_rings_pre = model32.n_rings
    cand_rep = learner32.try_candidate_update(
        w_new32,
        mutate_fn=lambda m: {"ring_ids": [m.grow_ring(seed=4534)]},
        scope="new_ring",
        n_steps=2,
        commit=False,
    )
    assert model32.n_rings == n_rings_pre and cand_rep["candidate_snapshot"] is not None

    return {
        "available": True,
        "fp64_ogd_rank_total": int(cons64["ogd_rank_total"]),
        "fp64_ogd_basis_ortho_err": float(upd64["ogd_basis_ortho_error"]),
        "fp64_ogd_max_abs_inner_product": float(upd64["ogd_max_abs_inner_product"]),
        "fp64_ogd_max_basis_overlap": float(upd64["ogd_max_basis_overlap"]),
        "fp64_param_delta_norm": float(upd64["param_delta_norm"]),
        "fp64_second_order_drift_max": float(upd64["second_order_drift_max"]),
        "fp64_anchor_violations": int(upd64["anchor_violations"]),
        "fp32_cross_episode_loss_start": ep_losses[0][0],
        "fp32_cross_episode_loss_end": ep_losses[-1][1],
        "fp32_grown_B1_learned_norm": b1_learned_norm,
        "fp32_bn_running_mean_drift": bn_drift,
        "fp32_ogd_max_abs_inner_product": float(last_rep["ogd_max_abs_inner_product"]),
        "rollback_triggered": bool(rb_rep["rolled_back"]),
        "rollback_param_max_diff": rb_param_diff,
        "rollback_ogd_basis_max_diff": rb_ogd_diff,
        "shadow_trial_topology_restored": (model32.n_rings == n_rings_pre),
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def run_all_v4_theory_checks(save_json: bool = True) -> Dict[str, Any]:
    """Run all four Phase 4 mathematical & empirical theory verifications on CPU."""
    torch.set_num_threads(1)
    report: Dict[str, Any] = {
        "theorem_1_gated_retention_and_snr": verify_theorem1_gated_retention_and_snr(),
        "theorem_2_multiring_capacity_and_lifting": verify_theorem2_multiring_capacity_and_lifting(),
        "theorem_3_zero_disruption_ring_growth": verify_theorem3_zero_disruption_ring_growth(),
        "theorem_4_ogd_noninterference_and_trust_region": verify_theorem4_ogd_noninterference_and_trust_region(),
    }
    report["all_passed"] = all(bool(v["passed"]) for v in report.values())
    if save_json:
        out_dir = ROOT / "analysis" / "results" / "mqr_jepa_v4"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "theory_verify_v4.json"
        out_path.write_text(json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    report = run_all_v4_theory_checks(save_json=True)
    for key, val in report.items():
        if key == "all_passed":
            continue
        print(f"[{key}] passed={val['passed']}")
    t1 = report["theorem_1_gated_retention_and_snr"]
    tg = t1["trained_model_empirical_vs_theory"]["gated_GrowableOrthogonalRing"]
    tu = t1["trained_model_empirical_vs_theory"]["ungated_leaky_control"]
    print(
        f"  T1 fp64 twin_err={t1['scalar_exact_checks_fp64']['max_paired_twin_retention_rel_err']:.2e} "
        f"adv_err={t1['scalar_exact_checks_fp64']['max_adversarial_telescoping_bound_err']:.2e} "
        f"rademacher_err={t1['scalar_exact_checks_fp64']['max_rademacher_exact_power_snr_rel_err']:.2e} "
        f"hz_drift={t1['scalar_exact_checks_fp64']['hardzero_deadzone_L64_max_drift']:.1e}"
    )
    print(
        f"  T1 trained gated T32/T64 acc={tg['in_dist_T32']['accuracy']:.3f}/{tg['ood_delay_T64']['accuracy']:.3f} "
        f"g_ev={tg['in_dist_T32']['event_g_write_mean']:.3f} g_dist={tg['in_dist_T32']['distractor_g_write_mean']:.4f} "
        f"hz_frac={tg['in_dist_T32']['distractor_g_write_hardzero_frac']:.3f} "
        f"SNR_T64={tg['ood_delay_T64']['empirical_amp_snr']:.2f} vs ungated={tu['ood_delay_T64']['empirical_amp_snr']:.2f}"
    )
    t2 = report["theorem_2_multiring_capacity_and_lifting"]
    l2 = t2["live_MQRJEPAGrowWorldModel_lifting_fp64"]
    print(
        f"  T2 null_err={t2['offset_lifting_and_commensurate_control_fp64']['max_nullspace_formula_err']:.2e} "
        f"weyl_viol={t2['progressive_multiring_scaling_fp64']['max_weyl_monotonicity_violation']:.2e} "
        f"live_1r->2r_K7 smin={l2['fourier_1ring_K7_sigma_min_G']:.2e}->{l2['fourier_2ring_K7_sigma_min_G']:.4f}"
    )
    t3 = report["theorem_3_zero_disruption_ring_growth"]
    print(
        f"  T3 live GrowWM zero-disruption cases={list(t3['live_MQRJEPAGrowWorldModel'].keys())} "
        f"(all max_diffs == 0.0, softmax_counterexample={t3['decoupled_interface_theory_fp64']['softmax_antipattern_disruption']:.3f})"
    )
    t4 = report["theorem_4_ogd_noninterference_and_trust_region"]
    c4 = t4["live_MQRJEPAGrowWorldModel_curvature_scaling_fp64"]
    r4 = t4["trust_region_and_rollback_fp64"]
    o4 = t4["live_OnlineJEPAWindowLearner"]
    print(
        f"  T4 OGD ip={t4['preconditioned_ogd_fp64']['max_old_inner_product_full']:.2e} "
        f"live_WM_ip={c4['ogd_first_order_ip']:.2e} "
        f"slope_ogd={c4['loglog_slope_ogd']:.4f} slope_raw={c4['loglog_slope_raw_sgd']:.4f} "
        f"sg_leak={c4['multistep_sg_indirect_first_order_leak']:.2e} "
        f"unsafe_drift={r4['unsafe_second_order_drift']:.4e} post_bt={r4['post_backtrack_old_drift']:.4e} "
        f"rollback_err={r4['post_rollback_param_max_diff']:.1e}"
    )
    if o4.get("available"):
        print(
            f"  T4 live OnlineJEPAWindowLearner fp64_ip={o4['fp64_ogd_max_abs_inner_product']:.2e} "
            f"fp64_2nd_drift={o4['fp64_second_order_drift_max']:.2e} "
            f"fp32_loss={o4['fp32_cross_episode_loss_start']:.3f}->{o4['fp32_cross_episode_loss_end']:.3f} "
            f"B1_norm={o4['fp32_grown_B1_learned_norm']:.3f} rb_diff={o4['rollback_param_max_diff']:.1e}"
        )
    assert report["all_passed"]
    print("ALL Phase 4 MQR-JEPA-Grow theoretical & empirical checks passed!")


if __name__ == "__main__":
    main()

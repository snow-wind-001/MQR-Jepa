"""Float64 mathematical proof verification for all theoretical claims in docs/MQR-JEPA.html.

Verifies to tight float64 tolerances:
1. Proposition 1 (Section 06): First-action accuracy <= 1/2 (paired both-correct = 0 for
   deterministic policies) whenever observable inputs X are identical across opposite-answer
   paired histories and memory is absent or wired only to the forward predictor.
2. Proposition 2 (Section 06): Exact non-negative decision risk decomposition
   L(pi_hat) - H(A | X, T) = Delta_memory + Delta_readout + Delta_learning.
3. Proposition 3 (Section 06): Necessary state separation ||h_1 - h_2|| >= [D_A - 2*eps]_+ / L
   for any L-Lipschitz readout achieving distribution error <= eps.
4. Orthogonal Ring Conservation & 6-Write Invertibility vs 7-Write Collision (Section 04):
   - Q^T Q = I, ||Delta h_n||_2 = ||Delta h_t||_2, singular values of linear path Jacobian == 1.
   - 6-write Fourier column matrix F^T F = I; 7th write satisfies Q^6 = -I => e*(b_7 - b_1) collision.
5. Rotation-Compensated Displacement Identity (Section 07):
   h_{t+1} - h_t = (Q_t - I) h_t + B u_t, and delta_t = h_{t+1} - Q_t h_t = B u_t.
6. SADL Orthogonal Invariance & Small-Batch Saturation Theorem (Sections 03 & 05):
   - F_exc(H Q) == F_exc(H) for all orthogonal Q.
   - When N = 16, rank(Z_c) = 15, and rank(H_c) = 12, U_H^T U_Z has all 12 singular values == 1
     even after arbitrary row permutations of Z (explaining shuffled transmission -> 1 as rho -> 0).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from mqr.jepa.memory import OrthogonalRingMemory, decompose_decision_risk, pair_separation_loss
from mqr.jepa.sadl import excitation, transmission


def verify_proposition_1() -> dict:
    """Verify randomized and deterministic first-action upper bounds on identical-X twin pairs."""
    rng = np.random.default_rng(1001)
    # Any policy p(a=+1 | X) produces identical probability p on both twins (+1 and -1).
    probs = rng.uniform(0.0, 1.0, size=1000)
    # Expected single-sample accuracy = 0.5 * p + 0.5 * (1 - p) == 0.5 identically!
    expected_acc = 0.5 * probs + 0.5 * (1.0 - probs)
    max_acc_err = float(np.max(np.abs(expected_acc - 0.5)))
    # Deterministic policy (p in {0, 1}): paired both-correct probability p*(1-p) == 0 identically!
    det_p = rng.integers(0, 2, size=1000).astype(np.float64)
    det_paired = det_p * (1.0 - det_p)
    max_det_paired = float(np.max(det_paired))
    # Randomized policy: paired both-correct = p*(1-p) <= 0.25!
    max_rand_paired = float(np.max(probs * (1.0 - probs)))
    assert max_acc_err < 1e-15
    assert max_det_paired == 0.0
    assert max_rand_paired <= 0.25 + 1e-15
    return {
        "max_expected_acc_deviation_from_half": max_acc_err,
        "deterministic_paired_both_correct": max_det_paired,
        "max_randomized_paired_both_correct": max_rand_paired,
    }


def verify_proposition_2() -> dict:
    """Verify exact entropy / cross-entropy decomposition on a discrete joint (T, X, R, A)."""
    # 7-write history T in {-1,+1}^7 (128 uniform histories), A = b_1 (deterministic given T => H(A|X,T)=0).
    # Zero-offset 6D ring collapses (b_1, b_7) into b_7 - b_1 in {-2, 0, +2}:
    # - When b_7 - b_1 = -2 => b_1=+1 (certain), +2 => b_1=-1 (certain), 0 => 50/50 (entropy ln 2)!
    # Probability of collision (b_1 == b_7) is 1/2 => H(A | X, R) = 0.5 * ln(2)!
    bits = torch.tensor([[1 if (m >> j) & 1 else -1 for j in range(7)] for m in range(128)], dtype=torch.float64)
    a_true = (bits[:, 0] > 0).double()  # {0, 1}
    diff = bits[:, 6] - bits[:, 0]  # -2, 0, +2
    # Exact Bayes posterior p*(A=1 | R)
    p_bayes_r = torch.where(
        diff < -1.0,
        torch.ones_like(diff),
        torch.where(diff > 1.0, torch.zeros_like(diff), torch.full_like(diff, 0.5)),
    )
    # Exact 0 * log 0 = 0 conditional entropy (no eps bias)
    h_terms = torch.where(
        (p_bayes_r > 0.0) & (p_bayes_r < 1.0),
        -(a_true * p_bayes_r.clamp_min(1e-30).log() + (1.0 - a_true) * (1.0 - p_bayes_r).clamp_min(1e-30).log()),
        torch.zeros_like(diff),
    )
    h_a_given_r = float(h_terms.mean())
    theoretical_delta_mem = 0.5 * math.log(2.0)

    # Restricted readout class Pi: linear logistic model on scalar feature z = diff, slope fixed to w=0.5 (suboptimal!)
    # True optimal in linear logistic class p = sigmoid(w * (-diff)) achieves H(A|X,R) as w -> +inf;
    # restrict Pi to |w| <= 1.0 so inf_{pi in Pi} L(pi) > H(A | X, R) => Delta_readout > 0!
    p_best_pi = torch.sigmoid(-1.0 * diff)
    l_best_pi = float(-(a_true * p_best_pi.log() + (1 - a_true) * (1 - p_best_pi).log()).mean())
    # Learned suboptimal policy w_hat = 0.4 in Pi => Delta_learning > 0!
    p_hat = torch.sigmoid(-0.4 * diff)
    l_hat = float(-(a_true * p_hat.log() + (1 - a_true) * (1 - p_hat).log()).mean())

    dec = decompose_decision_risk(l_hat, l_best_pi, h_a_given_r, bayes_from_history_nll=0.0)
    assert abs(dec["delta_memory"] - theoretical_delta_mem) < 1e-14
    assert dec["delta_memory"] > 0 and dec["delta_readout"] > 0 and dec["delta_learning"] > 0
    assert dec["identity_residual"] < 1e-15
    return {
        "delta_memory": dec["delta_memory"],
        "theoretical_half_ln2": theoretical_delta_mem,
        "delta_readout": dec["delta_readout"],
        "delta_learning": dec["delta_learning"],
        "identity_residual": dec["identity_residual"],
    }


def verify_proposition_3() -> dict:
    """Verify action-gap lower bound ||h1 - h2|| >= [D_A - 2*eps]_+ / L for L-Lipschitz readouts."""
    torch.manual_seed(3003)
    lipschitz = 2.5
    # Construct 200 random L-Lipschitz linear readouts (spectral norm <= L)
    w = torch.randn(200, 4, 8, dtype=torch.float64)
    sv = torch.linalg.matrix_norm(w, ord=2)
    w = w * (lipschitz / sv)[:, None, None]
    h1 = torch.randn(200, 8, dtype=torch.float64)
    h2 = torch.randn(200, 8, dtype=torch.float64)
    y1 = torch.einsum("nij,nj->ni", w, h1)
    y2 = torch.einsum("nij,nj->ni", w, h2)
    # Perturb targets within eps of predictions
    eps = 0.08
    dir1 = torch.randn_like(y1)
    dir2 = torch.randn_like(y2)
    t1 = y1 + eps * dir1 / torch.linalg.norm(dir1, dim=-1, keepdim=True)
    t2 = y2 + eps * dir2 / torch.linalg.norm(dir2, dim=-1, keepdim=True)
    d_a = torch.linalg.norm(t1 - t2, dim=-1)
    h_dist = torch.linalg.norm(h1 - h2, dim=-1)
    lower_bound = torch.relu(d_a - 2.0 * eps) / lipschitz
    max_violation = float(torch.relu(lower_bound - h_dist).max())
    assert max_violation < 1e-13
    # Verify pair_separation_loss vanishes when bound satisfied
    lp_sat = float(pair_separation_loss(h1, h2, d_a, eps_err=eps, lipschitz=lipschitz))
    assert lp_sat < 1e-26
    return {
        "max_bound_violation": max_violation,
        "pair_loss_when_satisfied": lp_sat,
    }


def verify_orthogonal_ring_and_collision() -> dict:
    """Verify 6-write exact orthogonality, linear Jacobian singular values == 1, and 7-write Q^6=-I."""
    omega = torch.tensor([1.0, 3.0, 5.0], dtype=torch.float64) * (math.pi / 6.0)
    # Build 6x6 block rotation Q
    q = torch.zeros(6, 6, dtype=torch.float64)
    for p, ang in enumerate(omega.tolist()):
        c, s = math.cos(ang), math.sin(ang)
        q[2 * p : 2 * p + 2, 2 * p : 2 * p + 2] = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    ortho_err = float((q.T @ q - torch.eye(6, dtype=torch.float64)).abs().max())
    e = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float64) / math.sqrt(3.0)
    # F = [Q^5 e, Q^4 e, ..., Q e, e]
    cols = []
    cur = e.clone()
    for _ in range(6):
        cols.append(cur)
        cur = q @ cur
    f_mat = torch.stack(list(reversed(cols)), dim=1)  # [6, 6]
    f_ortho_err = float((f_mat.T @ f_mat - torch.eye(6, dtype=torch.float64)).abs().max())
    q6_err = float((torch.linalg.matrix_power(q, 6) + torch.eye(6, dtype=torch.float64)).abs().max())
    # Linear path Jacobian over 30 steps is Q^30 -> all singular values == 1
    q30 = torch.linalg.matrix_power(q, 30)
    sv_err = float((torch.linalg.svdvals(q30) - 1.0).abs().max())

    # Verify rotation-compensated displacement identity in OrthogonalRingMemory
    mem = OrthogonalRingMemory(input_dim=6, ring_dim=6, param_mode="cayley", input_conditioned=True).double()
    h0 = torch.randn(4, 6, dtype=torch.float64)
    u = torch.randn(4, 6, dtype=torch.float64)
    h1, delta = mem.step(h0, u)
    prop = mem.propagate_only(h0, u)
    comp_err = float(((h1 - prop) - delta).abs().max())
    bu_err = float((delta - mem.write_proj(u)).abs().max())

    assert ortho_err < 1e-15
    assert f_ortho_err < 1e-14
    assert q6_err < 1e-14
    assert sv_err < 1e-14
    assert comp_err < 1e-14 and bu_err < 1e-14
    return {
        "Q_ortho_error": ortho_err,
        "F_6write_ortho_error": f_ortho_err,
        "Q6_plus_I_error": q6_err,
        "Q30_singular_value_error": sv_err,
        "compensated_residual_error": comp_err,
        "compensated_equals_Bu_error": bu_err,
    }


def verify_sadl_invariance_and_small_batch_saturation() -> dict:
    """Verify SADL orthogonal invariance and exact small-batch saturation (N=16, rank(Z)=15)."""
    torch.manual_seed(5005)
    h = torch.randn(16, 12, dtype=torch.float64)
    z = torch.randn(16, 48, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
    invariance_err = abs(float(excitation(h)) - float(excitation(h @ q)))

    # Centered column spaces: rank(H_c)=12, rank(Z_c)=15 inside the 15-dim orthogonal complement of 1
    hc = h - h.mean(0, keepdim=True)
    zc = z - z.mean(0, keepdim=True)
    uh, _, _ = torch.linalg.svd(hc, full_matrices=False)
    uz, sz, _ = torch.linalg.svd(zc, full_matrices=False)
    uz15 = uz[:, :15]
    # Even after random row permutation of Z, column space of Z_c still spans all 15 zero-sum vectors!
    perm = torch.randperm(16)
    zcp = z[perm] - z[perm].mean(0, keepdim=True)
    uzp, _, _ = torch.linalg.svd(zcp, full_matrices=False)
    sv_true = torch.linalg.svdvals(uh.T @ uz15)
    sv_perm = torch.linalg.svdvals(uh.T @ uzp[:, :15])
    sv_true_err = float((sv_true - 1.0).abs().max())
    sv_perm_err = float((sv_perm - 1.0).abs().max())

    # As ridge rho -> 0, both true and shuffled transmission approach 1.0!
    tr_small_rho = float(transmission(h, z, gamma=9.0, rho=1e-9))
    tr_perm_small_rho = float(transmission(h, z[perm], gamma=9.0, rho=1e-9))

    assert invariance_err < 1e-14
    assert sv_true_err < 1e-13 and sv_perm_err < 1e-13
    assert tr_small_rho > 0.999999 and tr_perm_small_rho > 0.999999
    return {
        "F_exc_orthogonal_invariance_error": invariance_err,
        "U_H_T_U_Z_sv_error_true": sv_true_err,
        "U_H_T_U_Z_sv_error_permuted": sv_perm_err,
        "tr_true_rho_1e-9": tr_small_rho,
        "tr_shuffled_rho_1e-9": tr_perm_small_rho,
    }


def main() -> None:
    report = {
        "proposition_1": verify_proposition_1(),
        "proposition_2": verify_proposition_2(),
        "proposition_3": verify_proposition_3(),
        "orthogonal_ring_and_collision": verify_orthogonal_ring_and_collision(),
        "sadl_invariance_and_saturation": verify_sadl_invariance_and_small_batch_saturation(),
    }
    out_dir = Path("analysis/results/mqr_jepa")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "proof_verify.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(f"[{k}] {v}")
    print("all MQR-JEPA float64 proof checks passed")


if __name__ == "__main__":
    main()

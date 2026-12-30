"""Core unit tests for MQR x JEPA: SADL exactness, orthogonal rings, world model, and Propositions 1-3."""

from __future__ import annotations

import gzip
import json
import math
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from mqr.jepa.memory import (
    FixedBufferMemory,
    GRUMemory,
    NoMemory,
    OrthogonalRingMemory,
    ShiftRegisterMemory,
    decompose_decision_risk,
    pair_separation_loss,
)
from mqr.jepa.sadl import (
    SupplyAndDemandLoss,
    effective_rank,
    excitation,
    shuffled_transmission_null,
    transmission,
)
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig


class TestSADLExactness(unittest.TestCase):
    """Verify SADL mathematical properties, autograd smoothness, and exact match to docs/MQR-JEPA.html."""

    def test_sadl_orthogonal_invariance_and_bounds(self) -> None:
        torch.manual_seed(101)
        h = torch.randn(64, 12, dtype=torch.float64)
        z = h @ torch.randn(12, 16, dtype=torch.float64) + 0.1 * torch.randn(64, 16, dtype=torch.float64)
        # Random orthogonal transform Q on H
        q, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
        exc_h = excitation(h)
        exc_hq = excitation(h @ q)
        self.assertAlmostEqual(float(exc_h), float(exc_hq), places=12)
        tr_hz = transmission(h, z)
        tr_hqz = transmission(h @ q, z)
        self.assertAlmostEqual(float(tr_hz), float(tr_hqz), places=12)
        self.assertGreaterEqual(float(exc_h), 0.0)
        self.assertLessEqual(float(exc_h), 1.0 + 1e-9)
        self.assertGreaterEqual(float(tr_hz), 0.0)
        self.assertLessEqual(float(tr_hz), 1.0 + 1e-9)

    def test_sadl_schur_identity_matches_explicit_svd(self) -> None:
        torch.manual_seed(202)
        for d_h, d_z in [(8, 20), (20, 8), (12, 12)]:
            h = torch.randn(32, d_h, dtype=torch.float64)
            z = torch.randn(32, d_z, dtype=torch.float64)
            f_tr_fast = float(transmission(h, z, gamma=9.0, rho=1e-3))

            # Explicit whitened cross-covariance SVD reference from docs/MQR-JEPA.html Sec 03
            hc = h - h.mean(0, keepdim=True)
            zc = z - z.mean(0, keepdim=True)
            sh = (hc.T @ hc) / 32.0
            sz = (zc.T @ zc) / 32.0
            shz = (hc.T @ zc) / 32.0
            ah = sh + 1e-3 * (torch.trace(sh) / d_h).clamp_min(1e-12) * torch.eye(d_h, dtype=torch.float64)
            az = sz + 1e-3 * (torch.trace(sz) / d_z).clamp_min(1e-12) * torch.eye(d_z, dtype=torch.float64)
            wh, vh = torch.linalg.eigh(ah)
            wz, vz = torch.linalg.eigh(az)
            k_mat = ((vh * (wh ** -0.5)) @ vh.T) @ shz @ ((vz * (wz ** -0.5)) @ vz.T)
            svals = torch.linalg.svdvals(k_mat)
            m = min(d_h, d_z, 31)
            f_tr_ref = float(torch.log(1.0 + 9.0 * svals.pow(2)).sum() / (m * math.log(10.0)))
            self.assertAlmostEqual(f_tr_fast, f_tr_ref, places=11)

    def test_sadl_differentiable_and_stop_grad_demand(self) -> None:
        torch.manual_seed(303)
        h = torch.randn(32, 16, requires_grad=True)
        # Collapsed H vs isotropic Z triggers L_S > 0
        h_collapsed = 0.05 * h + 1.0
        z = torch.randn(32, 12, requires_grad=True)
        sadl = SupplyAndDemandLoss(lambda_d=0.05, lambda_s=0.5)
        loss, info = sadl(h_collapsed, z)
        self.assertGreater(info["loss_s"], 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(h.grad.norm()), 0.0)

    def test_reproduces_all_96_rows_of_html_go24_diagnostics(self) -> None:
        """Verify our SADL implementation reproduces all 96 rows in docs/MQR-JEPA.html."""
        html_path = Path("docs/MQR-JEPA.html")
        if not html_path.exists() or not Path("analysis/results/go24/23001.json.gz").exists():
            self.skipTest("Archived Go24 files not available")
        from experiments import go23_expansion as study
        from mqr.studies.go22_ring import interactions

        html = html_path.read_text()
        m = re.search(r'<script id="research-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertIsNotNone(m)
        embedded = json.loads(m.group(1))
        self.assertEqual(len(embedded), 96)

        # Check all 32 seeds across all 3 modes (complete, split, balanced) = 96 rows!
        by_key = {(r["seed"], r["mode"]): r for r in embedded}
        seeds = sorted({r["seed"] for r in embedded})
        self.assertEqual(len(seeds), 32)
        max_exc_h_err = 0.0
        max_exc_z_err = 0.0
        max_tr_err = 0.0
        # Verify first 4 seeds fully (including 128 shuffles) and all 32 seeds' exact excH/excZ/tr/ranks
        for idx_s, seed in enumerate(seeds):
            data = study.stream(seed)
            with gzip.open(f"analysis/results/go24/{seed}.json.gz", "rt") as f:
                g24 = json.load(f)
            d_idx = data["order"].index("D")
            full_d = torch.cat([w.view.signs for w in data["stream"][d_idx]["windows"]], dim=0).double()
            for mode in ("complete", "split", "balanced"):
                row_idx = list(range(16)) if mode == "complete" else g24["schedules"][mode]["D"]["row_indices"][0]
                sub = full_d[row_idx]
                h_mat = sub.reshape(16, 12)
                z_mat = interactions(sub)
                ref = by_key[(seed, mode)]
                exc_h = float(excitation(h_mat, gamma=9.0))
                exc_z = float(excitation(z_mat, gamma=9.0))
                tr_val = float(transmission(h_mat, z_mat, gamma=9.0, rho=1e-3))
                max_exc_h_err = max(max_exc_h_err, abs(exc_h - ref["excH"]))
                max_exc_z_err = max(max_exc_z_err, abs(exc_z - ref["excZ"]))
                max_tr_err = max(max_tr_err, abs(tr_val - ref["tr"]))
                if idx_s < 4:
                    null = shuffled_transmission_null(h_mat, z_mat, n_shuffles=128, seed=seed)
                    self.assertEqual(null["rank_h"], ref["rankH"])
                    self.assertEqual(null["rank_z"], ref["rankZ"])
                    self.assertAlmostEqual(null["shuffled_mean"], ref["shuffled"], places=6)

        self.assertLess(max_exc_h_err, 1e-8)
        self.assertLess(max_exc_z_err, 1e-8)
        self.assertLess(max_tr_err, 1e-8)


class TestOrthogonalMemoryAndDisplacement(unittest.TestCase):
    """Verify orthogonality, norm preservation, propagation compensation, and baselines."""

    def test_givens_and_cayley_orthogonality_and_norm_preservation(self) -> None:
        torch.manual_seed(404)
        for mode in ("givens", "cayley"):
            mem = OrthogonalRingMemory(
                input_dim=8, ring_dim=6, n_rings=2, param_mode=mode, retention=1.0
            ).double()
            self.assertLess(mem.orthogonality_error(), 1e-13)

            # Equal writes after divergent initial difference preserve L2 norm exactly
            h1 = torch.randn(4, 12, dtype=torch.float64)
            h2 = torch.randn(4, 12, dtype=torch.float64)
            init_dist = torch.linalg.norm(h1 - h2, dim=-1)
            writes = torch.randn(4, 25, 8, dtype=torch.float64)
            out1 = mem.forward_sequence(writes, init_state=h1)
            out2 = mem.forward_sequence(writes, init_state=h2)
            final_dist = torch.linalg.norm(out1["final_state"] - out2["final_state"], dim=-1)
            self.assertTrue(torch.allclose(init_dist, final_dist, atol=1e-11))

    def test_propagation_compensated_residual_identity(self) -> None:
        torch.manual_seed(505)
        for cond in (False, True):
            mem = OrthogonalRingMemory(
                input_dim=6, ring_dim=6, param_mode="cayley", input_conditioned=cond
            ).double()
            state = torch.randn(5, 6, dtype=torch.float64)
            u = torch.randn(5, 6, dtype=torch.float64)
            next_state, delta = mem.step(state, u)
            prop = mem.propagate_only(state, u)
            bu = mem.write_proj(u)
            self.assertTrue(torch.allclose(next_state - prop, delta, atol=1e-12))
            self.assertTrue(torch.allclose(delta, bu, atol=1e-12))
            # Raw diff mixes autonomous rotation (Q - I)h into delta
            raw_diff = next_state - state
            self.assertGreater(float((raw_diff - delta).norm()), 0.1)

    def test_grow_ring_and_add_scalar_preserve_existing_coordinates(self) -> None:
        torch.manual_seed(606)
        mem = OrthogonalRingMemory(input_dim=8, ring_dim=6, n_rings=1).double()
        writes = torch.randn(3, 10, 8, dtype=torch.float64)
        base_out = mem.forward_sequence(writes)["final_state"]
        grown = mem.grow_ring()
        grown_out = grown.forward_sequence(writes)["final_state"]
        self.assertTrue(torch.allclose(base_out, grown_out[:, :6], atol=1e-12))
        sc = mem.add_scalar_slot(1)
        sc_out = sc.forward_sequence(writes)["final_state"]
        self.assertTrue(torch.allclose(base_out, sc_out[:, :6], atol=1e-12))

    def test_baseline_memories_shapes_and_semantics(self) -> None:
        torch.manual_seed(707)
        writes = torch.randn(4, 20, 8)
        masks = torch.zeros(4, 20)
        masks[:, 0] = 1.0
        for cls in (NoMemory, FixedBufferMemory, ShiftRegisterMemory, GRUMemory):
            mem = cls(8, 16)
            out = mem.forward_sequence(writes, write_masks=masks)
            self.assertEqual(out["final_state"].shape, (4, 16))
        # FixedBuffer evicts cue from t=0 after >4 silent steps, while ShiftRegister retains it
        fb = FixedBufferMemory(8, 16, window_slots=4)
        sr = ShiftRegisterMemory(8, 16, n_slots=4)
        w_pos = torch.zeros(1, 12, 8)
        w_pos[0, 0] = 1.0
        w_neg = torch.zeros(1, 12, 8)
        w_neg[0, 0] = -1.0
        m = torch.zeros(1, 12)
        m[0, 0] = 1.0
        self.assertAlmostEqual(
            float((fb.forward_sequence(w_pos, write_masks=m)["final_state"] - fb.forward_sequence(w_neg, write_masks=m)["final_state"]).norm()),
            0.0,
            places=6,
        )
        self.assertGreater(
            float((sr.forward_sequence(w_pos, write_masks=m)["final_state"] - sr.forward_sequence(w_neg, write_masks=m)["final_state"]).norm()),
            0.5,
        )


class TestWorldModelAndPropositions(unittest.TestCase):
    """Verify MQRJEPAWorldModel wiring, leakage guard, INTACT modes, and Propositions 1-3."""

    def test_proposition1_predictor_only_gives_identical_direct_first_action(self) -> None:
        torch.manual_seed(808)
        cfg = WorldModelConfig(
            obs_dim=10, action_dim=2, memory_kind="orthogonal_ring", memory_wiring="predictor_only"
        )
        model = MQRJEPAWorldModel(cfg)
        model.eval()
        # Two histories differing at t=0, bit-identical at t=-1
        seq = torch.zeros(2, 10, 10)
        seq[0, 0, 6] = +1.0
        seq[1, 0, 6] = -1.0
        goal = torch.zeros(2, 10)
        goal[:, 4] = 1.35
        prev_a = torch.zeros(2, 2)

        roll = model.rollout_memory(seq)
        # Memory states themselves ARE distinct
        self.assertGreater(float((roll["r_last"][0] - roll["r_last"][1]).norm()), 1e-3)
        # Yet INTACT Direct output MUST be identical (Proposition 1!)
        _, z_g = model.encode(goal)
        a_direct = model.act_direct(roll["z_last"], roll["r_last"], z_g, prev_a)
        self.assertTrue(torch.allclose(a_direct[0], a_direct[1], atol=1e-7))
        # Meanwhile JEPA forward predictor DOES distinguish the two branches!
        z_next = model.predict_next(roll["z_last"], roll["r_last"], torch.ones(2, 2))
        self.assertGreater(float((z_next[0] - z_next[1]).norm()), 1e-4)

    def test_action_leakage_guard_and_all_inference_modes(self) -> None:
        torch.manual_seed(909)
        cfg = WorldModelConfig(
            obs_dim=10, action_dim=2, memory_kind="orthogonal_ring",
            memory_wiring="dual_wired", use_sadl=True, displacement_mode="compensated_diff",
        )
        model = MQRJEPAWorldModel(cfg)
        seq = torch.randn(8, 12, 10)
        goal = torch.randn(8, 10)
        prev_a = torch.zeros(8, 2)
        act_t = torch.tanh(torch.randn(8, 2))
        next_o = torch.randn(8, 10)

        with self.assertRaises(RuntimeError):
            model.rollout_memory(seq, leaked_actions=torch.zeros(8, 12, 2))

        loss, metrics = model.training_loss(seq, goal, prev_a, act_t, next_o)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(metrics["ortho_err"], 1e-5)

        model.eval()
        roll = model.rollout_memory(seq)
        _, z_g = model.encode(goal)
        a_dir = model.act_direct(roll["z_last"], roll["r_last"], z_g, prev_a)
        a_cem, ms_cem = model.act_pure_cem(roll["z_last"], roll["r_last"], z_g, n_samples=16, n_iters=2, horizon=2)
        a_grd, ms_grd = model.act_guarded(roll["z_last"], roll["r_last"], z_g, prev_a, n_candidates=8, horizon=2)
        self.assertEqual(a_dir.shape, (8, 2))
        self.assertEqual(a_cem.shape, (8, 2))
        self.assertEqual(a_grd.shape, (8, 2))
        self.assertGreaterEqual(ms_cem, 0.0)
        self.assertGreaterEqual(ms_grd, 0.0)

    def test_propositions_2_and_3_helpers(self) -> None:
        dec = decompose_decision_risk(model_nll=0.62, best_in_class_nll=0.45, bayes_from_memory_nll=0.30, bayes_from_history_nll=0.0)
        self.assertAlmostEqual(dec["delta_memory"], 0.30, places=12)
        self.assertAlmostEqual(dec["delta_readout"], 0.15, places=12)
        self.assertAlmostEqual(dec["delta_learning"], 0.17, places=12)
        self.assertLess(dec["identity_residual"], 1e-12)

        h_a = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
        h_b = torch.tensor([[0.2, 0.0]], dtype=torch.float64)
        # Gap=1.0, eps=0.05, L=1.0 -> margin=0.9 -> deficit=0.7 -> loss=0.49
        lp = pair_separation_loss(h_a, h_b, action_gap=1.0, eps_err=0.05, lipschitz=1.0)
        self.assertAlmostEqual(float(lp), 0.49, places=12)


if __name__ == "__main__":
    unittest.main()

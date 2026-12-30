"""Deterministic red-team invariants for Phase 4 MQR-JEPA-Grow (Wave-1 modules).

Covers only modules whose contracts were independently audited and are not under active P0 patching:

1. ``grow_world_model``: official SADL (detached-Z supply, ``D(0)``-calibrated demand, 3D ``[T,B,D]`` SIGReg
   scale that is O(1) and independent of ``T``), multi-ring spectral collision lift, bit-exact ``0.0``
   disruption of ``grow_ring`` / ``add_readout`` / ``add_dynamics_slot`` (state + visual CNN), exact nominal
   equivalence after mutating extra slots, strict causality, causal ``pre_act_seq`` indexing, and topology-
   changing ``snapshot_state`` / ``restore_state``.
2. ``grow_online``: first-order OGD non-interference in float64, atomic behavioral rollback, and SADL
   parity with ``compute_online_window_loss``.
3. ``official_baselines``: SADL default/scale parity with ``grow_world_model``, matched-parameter budgets,
   and frozen-world-model immutability of Sec.14 action MLP, persistent predictor-TTT, and plain OLS.
4. ``continual_v4`` / ``calibration_v4``: exact slot-0 nominal equivalence and strict-K=0 expert scrubbing.

Stream/contact benchmark tests (``continual_stream_v4`` / ``contact_benchmark_v4``) are intentionally
excluded until the P0-2/P0-3 learnability patches land and are re-audited.

Seeds ``9951..9999`` are disjoint from every v1-v4 dev/holdout/fresh/experiment split.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

import mqr.jepa.benchmark_v2 as b2
import mqr.jepa.calibration_v4 as cal4
import mqr.jepa.continual_v4 as cv4
import mqr.jepa.grow_online as go
import mqr.jepa.official_baselines as ob
from mqr.jepa.grow_world_model import (
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    OfficialSADLLoss,
    ring_impulse_response_matrix,
)


def _snap(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _max_diff(model: torch.nn.Module, snap: dict[str, torch.Tensor], prefix: tuple[str, ...] = ()) -> float:
    vals = [
        float((v.detach() - snap[k]).abs().max().item())
        for k, v in model.state_dict().items()
        if not prefix or k.startswith(prefix)
    ]
    return max(vals) if vals else 0.0


class TestGrowWorldModel(unittest.TestCase):
    def test_official_sadl_detached_supply_calibrated_demand_and_t_invariant_scale(self) -> None:
        torch.manual_seed(9951)
        sadl = OfficialSADLLoss(lambda_d=0.0, lambda_s=1.0)
        self.assertEqual((OfficialSADLLoss().lambda_d, OfficialSADLLoss().lambda_s), (0.015, 0.01))
        h = torch.randn(32, 16, dtype=torch.float64, requires_grad=True)
        z = torch.randn(32, 8, dtype=torch.float64, requires_grad=True)
        loss, _ = sadl(h, z)
        loss.backward()
        self.assertTrue(z.grad is None or float(z.grad.abs().max()) == 0.0)
        self.assertGreater(float(h.grad.abs().max()), 0.0)
        _, info0 = sadl(h.detach(), torch.zeros_like(z))
        self.assertEqual(info0["demand_q"], 0.0)

        # 3D [B, T, D] SIGReg must be O(1) and independent of T on iid N(0, I) (official le-wm/SADL scaling by B).
        demand = []
        for t_len in (4, 16, 65):
            gen = torch.Generator().manual_seed(9952 + t_len)
            _, info = OfficialSADLLoss()(torch.randn(32, t_len, 32, generator=gen), torch.randn(32, t_len, 16, generator=gen))
            demand.append(info["loss_d"])
        self.assertLess(max(demand), 3.0)
        self.assertLess(max(demand) / min(demand), 1.35)

        # Caller-level: the full window loss must not grow with T.
        model = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=16, action_dim=2))
        vals = []
        for t_len in (6, 40):
            obs = torch.randn(16, t_len, 16)
            act = torch.randn(16, t_len - 1, 2).clamp(-1, 1)
            _, m = model.compute_online_window_loss(obs, act, obs[:, -1])
            vals.append(m["loss_sadl"])
        self.assertLess(max(vals), 0.5)
        self.assertLess(max(vals) / min(vals), 1.5)

    def test_spectral_collision_lift_by_incommensurate_ring(self) -> None:
        f1 = ring_impulse_response_matrix([0.0], n_steps=7, state_dim=6)
        f2 = ring_impulse_response_matrix([0.0, np.pi / 8.0], n_steps=7, state_dim=6)
        self.assertLess(float(torch.linalg.eigvalsh(f1.T @ f1).min()), 1e-12)
        self.assertGreater(float(torch.linalg.eigvalsh(f2.T @ f2).min()), 0.5)

    def test_zero_disruption_growth_and_exact_nominal_equivalence(self) -> None:
        for cfg in (
            MQRJEPAGrowConfig(obs_mode="state", obs_dim=16, action_dim=4, mem_dim=12, ring_dim=12),
            MQRJEPAGrowConfig.for_visual(backbone="cnn", proprio_dim=6, action_dim=2),
        ):
            torch.manual_seed(9953)
            m = MQRJEPAGrowWorldModel(cfg).eval()
            if cfg.obs_mode == "state":
                obs, goal, prop, gprop = torch.randn(2, 16), torch.randn(2, 16), None, None
            else:
                obs = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)
                goal = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)
                prop, gprop = torch.randn(2, 6), torch.randn(2, 6)
            pa = torch.zeros(2, cfg.action_dim)
            kw = dict(proprio_t=prop, goal_proprio=gprop, seed=7)
            ref = {mode: m.step_control(obs, goal, pa, mode=mode, **kw) for mode in ("direct", "guarded", "mppi")}
            p0 = m.predict_next(ref["direct"][1]["z_t"], ref["direct"][1]["m_t"], ref["direct"][0], h_dyn=ref["direct"][1]["h_dyn"])

            snap = m.snapshot_state()
            r1, ro1, ds1 = m.grow_ring(seed=11), m.add_readout(seed=12), m.add_dynamics_slot(seed=13)
            for mode in ("direct", "guarded", "mppi"):
                a1, i1 = m.step_control(obs, goal, pa, mode=mode, readout_idx=ro1, dynamics_slot=ds1, **kw)
                self.assertEqual(float((a1 - ref[mode][0]).abs().max()), 0.0, f"{cfg.obs_mode}/{mode} growth drift")
                if mode == "direct":
                    p1 = m.predict_next(i1["z_t"], i1["m_t"], a1, h_dyn=i1["h_dyn"], dynamics_slot=ds1)
                    self.assertEqual(float((p1 - p0).abs().max()), 0.0)

            with torch.no_grad():
                for mod in (m.ring_projections[r1], m.readout_slots[ro1 - 1], m.dynamics_slots[ds1 - 1]):
                    for p in mod.parameters():
                        p.fill_(0.5)
            m.sleep_ring(r1)
            a2, _ = m.step_control(obs, goal, pa, mode="direct", readout_idx=0, dynamics_slot=0, **kw)
            self.assertEqual(float((a2 - ref["direct"][0]).abs().max()), 0.0)

            m.restore_state(snap)
            self.assertEqual((m.n_rings, m.n_readout_slots, m.n_dynamics_slots), (1, 1, 1))
            self.assertLess(m.orthogonality_error()["max_ortho_err"], 1e-12)

    def test_causality_pre_act_indexing_and_topology_restore(self) -> None:
        torch.manual_seed(9954)
        m = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=8, action_dim=2, mem_dim=8, ring_dim=8)).eval()
        obs, act = torch.randn(2, 10, 8), torch.randn(2, 10, 2)
        obs2, act2 = obs.clone(), act.clone()
        obs2[:, 5:], act2[:, 5:] = 77.0, -1.0
        r_a, r_b = m.forward_sequence(obs, act), m.forward_sequence(obs2, act2)
        self.assertEqual(float((r_a["m_seq"][:, :5] - r_b["m_seq"][:, :5]).abs().max()), 0.0)

        # pre_act_seq of length n_frames (padded) must not leak the action taken at step t_p.
        pre_o = obs[0, :6].numpy()
        p_exact = m.make_live_closed_loop_policy(obs[0, -1].numpy(), pre_obs_seq=pre_o, pre_act_seq=act[0, :5].numpy())
        p_pad = m.make_live_closed_loop_policy(obs[0, -1].numpy(), pre_obs_seq=pre_o, pre_act_seq=act[0, :6].numpy())
        a_e = p_exact(obs[0, 5].numpy(), 0, act[0, 4].numpy())
        a_p = p_pad(obs[0, 5].numpy(), 0, act[0, 4].numpy())
        self.assertEqual(float(np.abs(a_e - a_p).max()), 0.0)

        # Same slot count, different bound rings: restore must rebuild, not crash.
        m.grow_ring(seed=1)
        m.add_readout(target_ring_ids=[0], seed=2)
        snap = m.snapshot_state()
        m.readout_slots = torch.nn.ModuleList()
        m._readout_names = ["readout_0_nominal"]
        m.add_readout(target_ring_ids=[0, 1], seed=3)
        m.restore_state(snap)
        self.assertEqual(m.readout_slots[0].bound_ring_ids, (0,))

    def test_memory_free_purity_when_ring_disabled(self) -> None:
        torch.manual_seed(9955)
        m = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=12, action_dim=2, use_ring=False))
        obs, act = torch.randn(4, 8, 12), torch.randn(4, 7, 2).clamp(-1, 1)
        loss, _ = m.compute_online_window_loss(obs, act, obs[:, -1])
        loss.backward()
        leaked = [
            n
            for n, p in m.named_parameters()
            if n.startswith(("rings.", "ring_projections.", "ring_gates.", "surprise_ring.", "dyn_pred_residual."))
            and p.grad is not None
            and float(p.grad.abs().max()) > 0.0
        ]
        self.assertEqual(leaked, [])


class TestGrowOnline(unittest.TestCase):
    def test_float64_ogd_noninterference_rollback_and_sadl_parity(self) -> None:
        torch.manual_seed(9956)
        cfg = MQRJEPAGrowConfig(obs_mode="state", obs_dim=10, action_dim=2, mem_dim=8, ring_dim=8)
        m = MQRJEPAGrowWorldModel(cfg).double()
        learner = go.OnlineJEPAWindowLearner(
            m, go.OnlineLearnerConfig(lr=1e-2, use_ogd=True, use_halfspaces=True, use_trust_region=True, old_score_tolerance=0.01)
        )

        def _win(seed: int) -> go.OnlineWindowBatch:
            g = torch.Generator().manual_seed(seed)
            o = torch.randn(4, 8, 10, generator=g, dtype=torch.float64)
            a = torch.randn(4, 7, 2, generator=g, dtype=torch.float64).clamp(-1, 1)
            return go.OnlineWindowBatch(obs_seq=o, act_seq=a, goal_obs=o[:, -1], target_act_seq=a)

        learner.consolidate_anchors([_win(9957)], old_eval_fn=lambda _m: 0.90)
        rep = learner.update_window(_win(9958), n_steps=2, old_eval_fn=lambda _m: 0.90)
        self.assertTrue(rep["accepted"])
        self.assertFalse(rep["rolled_back"])
        self.assertLess(rep["loss_after"], rep["loss_before"])
        if "ogd_max_abs_overlap" in rep:
            self.assertLessEqual(float(rep["ogd_max_abs_overlap"]), 1e-11)

        snap = _snap(m)
        rep_rb = learner.update_window(_win(9958), n_steps=2, old_eval_fn=lambda _m: 0.80)
        self.assertTrue(rep_rb["rolled_back"])
        self.assertEqual(_max_diff(m, snap), 0.0)

        m32 = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=12, action_dim=2))
        l32 = go.OnlineJEPAWindowLearner(m32, go.OnlineLearnerConfig(l_sadl=1.0))
        for t_len in (6, 40):
            o = torch.randn(16, t_len, 12)
            a = torch.randn(16, t_len - 1, 2).clamp(-1, 1)
            _, om = l32.compute_online_loss(
                go.OnlineWindowBatch(obs_seq=o, act_seq=a, goal_obs=o[:, -1], target_act_seq=a), include_old_loss=False
            )
            _, wm = m32.compute_online_window_loss(o, a, o[:, -1])
            self.assertLess(abs(om["loss_sadl"] - wm["loss_sadl"]) / max(wm["loss_sadl"], 1e-12), 1e-4)


class TestOfficialBaselines(unittest.TestCase):
    def test_sadl_parity_param_budgets_and_frozen_wm_adapters(self) -> None:
        torch.manual_seed(9959)
        o_sadl, g_sadl = ob.OfficialSADL(), OfficialSADLLoss()
        self.assertEqual((o_sadl.lambda_d, o_sadl.lambda_s), (g_sadl.lambda_d, g_sadl.lambda_s))
        h, z = torch.randn(32, 16, 32), torch.randn(32, 16, 16)
        _, oi = o_sadl(h, z, z_time_first=False)
        _, gi = g_sadl(h, z)
        self.assertLess(abs(oi["loss_d"] - gi["loss_d"]), 0.1)

        base_cfg = ob.SharedParityTrainConfig(obs_dim=16, action_dim=2, memory_kind="mqr_1ring")
        mqr = ob.UnifiedParityWorldModel(base_cfg)
        p_mqr = sum(p.numel() for p in mqr.parameters())
        self.assertLess(mqr.memory.orthogonality_error(), 1e-12)
        for kind in ("gru", "lstm", "non_orthogonal_recurrent"):
            b = ob.UnifiedParityWorldModel(ob.match_baseline_param_budget(kind, p_mqr, base_cfg))
            self.assertGreaterEqual(sum(p.numel() for p in b.parameters()), p_mqr, kind)

        gm = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=12, action_dim=2)).eval()
        snap = _snap(gm)
        obs, act = torch.randn(4, 12, 12), torch.randn(4, 11, 2).clamp(-1, 1)
        batch = {"obs": obs[:, :-1].reshape(-1, 12), "action": act.reshape(-1, 2), "next_obs": obs[:, 1:].reshape(-1, 12)}

        sec14 = ob.JEPATTTSec14ActionCorrectionMLP(gm, batch_steps=5)
        _, z0 = gm.encode(obs[:2, 0])
        a_cur = torch.randn(2, 2).clamp(-1, 1)
        self.assertEqual(float((sec14.forward_gauge(a_cur, z_t=z0) - a_cur).abs().max()), 0.0)
        sec14.fit_unlabeled_batch(batch)
        self.assertEqual(_max_diff(gm, snap), 0.0)

        pttt = ob.OfficialPersistentReplayPredictorTTT(gm)
        pttt.fit_unlabeled_batch(batch, steps=5)
        self.assertEqual(_max_diff(gm, snap), 0.0)
        inner_snap = {k: snap[k] for k in snap}
        nonpred = [
            float((v - inner_snap[k]).abs().max())
            for k, v in pttt.model.state_dict().items()
            if k in inner_snap and not k.startswith(("predictor.", "dyn_pred_residual."))
        ]
        self.assertEqual(max(nonpred), 0.0)

        ols = ob.PlainOLSSystemIDBaseline(gm)
        ols.fit_unlabeled_batch(batch)
        self.assertEqual(_max_diff(gm, snap), 0.0)


class TestContinualAndCalibrationV4(unittest.TestCase):
    def test_slot0_nominal_equivalence_and_strict_k0_scrub(self) -> None:
        torch.manual_seed(9960)
        env = b2.PushCubeV2Env()
        eps = b2.generate_pushcube_v2_dataset(n_episodes=4, seed=9961)
        gm = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(obs_mode="state", obs_dim=eps[0].obs_seq.shape[-1], action_dim=2)).eval()
        snap = _snap(gm)

        bank = cv4.NominalEquivalenceContinualBank(gm)
        bank.calibrate_nominal_surprise(eps[:2])
        eq = cv4.verify_nominal_equivalence(bank, env, eps[2:], seed=9962)
        self.assertEqual(eq["nominal_action_max_diff"], 0.0)
        self.assertEqual(eq["closed_loop_unswitched_max_diff"], 0.0)
        self.assertEqual(sum(eq["nom_interventions"].values()), 0)
        self.assertEqual(_max_diff(gm, snap), 0.0)

        for s_ep in cal4.scrub_expert_labels_v4(eps[:2]):
            for attr in ("nav_actions", "first_action_target", "next_obs_target", "nav_obs"):
                val = getattr(s_ep, attr, None)
                self.assertIsNotNone(val)
                self.assertTrue(bool(np.isnan(val).all()), attr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

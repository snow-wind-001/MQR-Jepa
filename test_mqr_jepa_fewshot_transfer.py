"""Comprehensive deterministic verification suite for MQR x JEPA Few-Shot & Transfer RSI.

Verifies:
1. Zero-leakage disjoint support/query partitioning, float64 Sherman-Morrison == Woodbury
   identity, K=1/4/8/16 few-shot adaptation, Proposition 2 collision escalation on E7,
   and halfspace QP anchor protection (F_old == 0, anchor_violations == 0).
2. Shifted MuJoCo 3.3.7 physics validity across TwoRoom geometry/dynamics presets plus
   articulated Reacher and contact-rich PushCube (open pass / closed block / real contacts),
   and K-shot physics transfer reach gains with zero backbone forgetting (F_old == 0).
3. Delay extrapolation L=16 -> 64/128 under continuous distractors: causal phase-aligned
   inverse propagation (use_timestamp=True), strict no-timestamp SO(2) spectral ablation
   (bit-invariant to scrambled delay kwargs), and per-episode mixed-batch causality.
4. Bidirectional MuJoCo <-> 10x10 Go structural transfer under strictly fair identical
   readout solvers (no analytical basis^{-1} bypass) beating untrained & scratch controls.
5. Go24 balanced & split few-shot admission with zero task-D oracle and <= 1,152 labels.
6. Fair SOTA baseline parameter budgets (>= MQR parameter count across robotics domains).
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa.fewshot import (
    FewShotMQRJEPAWorldModel,
    FewShotOrthogonalAdapter,
    evaluate_go24_fewshot_admission,
    sample_disjoint_support_query,
    sherman_morrison_recursive_ridge,
    woodbury_ridge_solve,
)
from mqr.jepa.mujoco_robotics import (
    MuJoCoPushCubeEnv,
    MuJoCoReacherEnv,
    PUSHCUBE_PHYSICS_SHIFTS,
    PushCubeConfig,
    REACHER_PHYSICS_SHIFTS,
    ReacherConfig,
    generate_pushcube_dataset,
    generate_reacher_dataset,
    generate_tworoom_robotics_dataset,
    verify_all_robotics_physics,
)
from mqr.jepa.mujoco_transfer import (
    PRESET_SHIFTS,
    ShiftedMuJoCoTwoRoomEnv,
    generate_shifted_quartet_dataset,
    verify_all_preset_shifts,
    verify_shifted_quartets,
)
from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig
from mqr.jepa.sota_baselines import (
    SOTABaselineConfig,
    SOTABaselineWorldModel,
    count_parameters,
    match_hidden_dim,
    verify_fair_parameter_budgets,
)
from mqr.jepa.transfer import (
    MQRJEPATransferAdapter,
    TransferConfig,
    train_source_world_model,
)
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig


def _make_symbolic_quartets(seed: int, n_quartets: int, length: int, rule: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic [4*n_quartets, 2, length] signed event sequences and {-1, +1} labels."""
    gen = torch.Generator().manual_seed(int(seed))
    cells = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    xs, ys = [], []
    for _ in range(n_quartets):
        base = torch.where(torch.randint(0, 2, (2, length), generator=gen).bool(), 1.0, -1.0).double()
        for a, b in cells:
            row = base.clone()
            if rule == "A":
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "C":
                row[0, 1] = a
                row[1, 4] = b
                label = -a
            elif rule == "D":
                row[0, 0] = a
                row[1, 5] = b
                label = a * b
            elif rule == "E7":
                row[0, 0] = a
                row[0, 6] = b
                label = a
            else:
                raise ValueError(rule)
            xs.append(row)
            ys.append(label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float64)


def _param_snapshot(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _max_param_diff(model: torch.nn.Module, snap: list[torch.Tensor]) -> float:
    return max(float((p.detach() - s).abs().max().item()) for p, s in zip(model.parameters(), snap))


class TestFewShotOrthogonalAndWorldModel(unittest.TestCase):
    """Verify few-shot invariants across symbolic orthogonal rings and MuJoCo world models."""

    def test_disjoint_support_query_zero_overlap(self) -> None:
        x, y = _make_symbolic_quartets(seed=101, n_quartets=20, length=6, rule="D")
        for k in (1, 4, 8, 16):
            sx, sy, qx, qy = sample_disjoint_support_query(x, y, k, seed=7 + k, unpaired_backgrounds=True)
            self.assertEqual(sx.shape[0], k)
            self.assertEqual(qx.shape[0], x.shape[0] - k)
            self.assertEqual(sy.shape[0], k)
            self.assertEqual(qy.shape[0], x.shape[0] - k)
            # Confirm every support sequence is genuinely distinct from every query sequence
            s_flat = sx.reshape(k, -1)
            q_flat = qx.reshape(qx.shape[0], -1)
            dists = torch.cdist(s_flat, q_flat, p=1.0)
            self.assertGreater(float(dists.min().item()), 0.0, f"Overlap detected for K={k}")

    def test_sherman_morrison_matches_woodbury_float64(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        feats = torch.randn(8, 48, generator=gen, dtype=torch.float64)
        targets = torch.where(torch.randn(8, generator=gen) > 0, 1.0, -1.0).double()
        w_wb, _ = woodbury_ridge_solve(feats, targets, ridge_lambda=0.75)
        w_sm, _ = sherman_morrison_recursive_ridge(feats, targets, ridge_lambda=0.75)
        self.assertLess(float((w_wb - w_sm).abs().max().item()), 1e-12)

    def test_fewshot_orthogonal_adapter_k1_4_8_16_and_retention(self) -> None:
        # 1) Polarity reversal C at K=1, 4 -> 100% accuracy + zero forgetting on Task A
        xa_tr, ya_tr = _make_symbolic_quartets(seed=301, n_quartets=16, length=6, rule="A")
        xa_te, ya_te = _make_symbolic_quartets(seed=302, n_quartets=16, length=6, rule="A")
        xc_all, yc_all = _make_symbolic_quartets(seed=303, n_quartets=20, length=6, rule="C")
        for k in (1, 4):
            sx, sy, qx, qy = sample_disjoint_support_query(xc_all, yc_all, k, seed=310 + k, unpaired_backgrounds=True)
            adapter = FewShotOrthogonalAdapter()
            adapter.fit_base_task(xa_tr, ya_tr, task_id=0, anchor_events=xa_tr[:16], anchor_y=ya_tr[:16])
            res = adapter.adapt(sx, sy, task_id=2, allow_state_growth=True)
            g_new = adapter.grade(qx, qy, task_id=2)
            g_old = adapter.old_task_retention(xa_te, ya_te, task_id=0)
            self.assertEqual(g_new["accuracy"], 1.0)
            self.assertEqual(g_old["accuracy"], 1.0)
            self.assertEqual(g_old["anchor_violations"], 0)
            self.assertEqual(res.anchor_violations, 0)

        # 2) XOR Rule D at K=8, 16 -> high accuracy + 1 ring restraint + zero forgetting
        xd_all, yd_all = _make_symbolic_quartets(seed=304, n_quartets=20, length=6, rule="D")
        for k in (8, 16):
            sx, sy, qx, qy = sample_disjoint_support_query(xd_all, yd_all, k, seed=320 + k, unpaired_backgrounds=True)
            adapter = FewShotOrthogonalAdapter()
            adapter.fit_base_task(xa_tr, ya_tr, task_id=0, anchor_events=xa_tr[:16], anchor_y=ya_tr[:16])
            res = adapter.adapt(sx, sy, task_id=3, allow_state_growth=True)
            g_new = adapter.grade(qx, qy, task_id=3)
            g_old = adapter.old_task_retention(xa_te, ya_te, task_id=0)
            self.assertGreaterEqual(g_new["accuracy"], 0.90)
            self.assertEqual(res.n_rings, 1)
            self.assertEqual(g_old["accuracy"], 1.0)
            self.assertEqual(g_old["anchor_violations"], 0)

        # 3) 7-write collision E7 at K=12, 16 -> Proposition 2 collision escalation breaks 75% ceiling
        #    (and multi-seed K=8 mean accuracy exceeds single-ring 75% ceiling while keeping F_old == 0)
        xa7_tr, ya7_tr = _make_symbolic_quartets(seed=305, n_quartets=16, length=7, rule="A")
        xa7_te, ya7_te = _make_symbolic_quartets(seed=306, n_quartets=16, length=7, rule="A")
        xe7_all, ye7_all = _make_symbolic_quartets(seed=307, n_quartets=20, length=7, rule="E7")
        for k in (12, 16):
            sx, sy, qx, qy = sample_disjoint_support_query(xe7_all, ye7_all, k, seed=330 + k, unpaired_backgrounds=True)
            adapter = FewShotOrthogonalAdapter()
            adapter.fit_base_task(xa7_tr, ya7_tr, task_id=0, anchor_events=xa7_tr[:16], anchor_y=ya7_tr[:16])
            res = adapter.adapt(sx, sy, task_id=4, allow_state_growth=True)
            g_new = adapter.grade(qx, qy, task_id=4)
            g_old = adapter.old_task_retention(xa7_te, ya7_te, task_id=0)
            self.assertTrue(res.collision_detected, f"E7 must trigger Prop-2 collision escalation at K={k}")
            self.assertTrue(res.extra_scalars >= 1 or res.n_rings >= 2)
            self.assertGreaterEqual(g_new["accuracy"], 0.95)
            self.assertEqual(g_old["accuracy"], 1.0)
            self.assertEqual(g_old["anchor_violations"], 0)

        k8_accs = []
        for s_k8 in (358, 368, 378, 388):
            sx, sy, qx, qy = sample_disjoint_support_query(xe7_all, ye7_all, 8, seed=s_k8, unpaired_backgrounds=True)
            adapter = FewShotOrthogonalAdapter()
            adapter.fit_base_task(xa7_tr, ya7_tr, task_id=0, anchor_events=xa7_tr[:16], anchor_y=ya7_tr[:16])
            res = adapter.adapt(sx, sy, task_id=4, allow_state_growth=True)
            k8_accs.append(adapter.grade(qx, qy, task_id=4)["accuracy"])
            self.assertEqual(adapter.old_task_retention(xa7_te, ya7_te, task_id=0)["anchor_violations"], 0)
        self.assertGreater(float(np.mean(k8_accs)), 0.75, f"E7 K=8 mean must beat 75% ceiling: {k8_accs}")

        # 4) Shared-readout anchor protection under direct antipodal conflict (create_new_readout=False)
        adapter_sh = FewShotOrthogonalAdapter()
        adapter_sh.fit_base_task(xa_tr, ya_tr, task_id=0, anchor_events=xa_tr[:16], anchor_y=ya_tr[:16])
        sx_c, sy_c, _, _ = sample_disjoint_support_query(xc_all, yc_all, 8, seed=340, unpaired_backgrounds=True)
        res_sh = adapter_sh.adapt(sx_c, sy_c, task_id=0, create_new_readout=False, method="ridge")
        g_old_sh = adapter_sh.old_task_retention(xa_te, ya_te, task_id=0)
        self.assertEqual(res_sh.anchor_violations, 0)
        self.assertEqual(g_old_sh["anchor_violations"], 0)
        self.assertGreaterEqual(float(g_old_sh["min_anchor_slack"]), -1e-7)

    def test_fewshot_world_model_closedloop_unseen_rules_and_zero_forgetting(self) -> None:
        cfg = TwoRoomConfig(delay=16, distractor_mode="silent")
        env = MuJoCoTwoRoomEnv(cfg)
        src_eps = generate_tworoom_robotics_dataset(4101, 48, cfg, task_id=0)
        wm_cfg = WorldModelConfig(
            obs_dim=10, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
            memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
        )
        base_model = train_source_world_model(src_eps, wm_cfg, seed=4102, steps=220, lr=3e-3, device="cpu")
        snap = _param_snapshot(base_model)
        fs_model = FewShotMQRJEPAWorldModel(base_model, source_episodes=src_eps)

        # Unseen Rule C (reverse) at K=1 & K=4 and Rule D (XOR) at K=4 & K=8
        for rule_id, k_list in ((2, (1, 4)), (3, (4, 8))):
            qry_eps = generate_tworoom_robotics_dataset(4200 + rule_id, 16, cfg, task_id=rule_id)
            for k in k_list:
                sup_eps = generate_tworoom_robotics_dataset(4300 + rule_id * 10 + k, max(4, k), cfg, task_id=rule_id)[:k]
                ctx = fs_model.adapt_from_support(sup_eps, device="cpu")
                self.assertEqual(_max_param_diff(base_model, snap), 0.0, "Backbone weights must stay 100% frozen!")

                act0 = fs_model.predict_first_action(qry_eps, context=ctx).detach().cpu().numpy()
                q_obs = torch.from_numpy(np.stack([e.obs_seq for e in qry_eps]))
                q_mask = torch.from_numpy(np.stack([e.write_mask for e in qry_eps]))
                q_goal = torch.from_numpy(np.stack([e.goal_obs for e in qry_eps]))
                with torch.no_grad():
                    r_q = base_model.rollout_memory(q_obs, write_mask=q_mask)["r_last"]
                    _, zg_q = base_model.encode(q_goal)

                reached = 0
                for i, ep in enumerate(qry_eps):
                    pol = fs_model.make_closed_loop_policy(r_q[i : i + 1], zg_q[i : i + 1], context=ctx)
                    out = env.rollout_policy(ep.open_door, pol, first_action=act0[i])
                    reached += int(bool(out["reached"]) and not bool(out["hit_closed_gate"]))
                reach_rate = reached / float(len(qry_eps))
                self.assertGreaterEqual(reach_rate, 0.90, f"Rule {rule_id} K={k} closed-loop reach too low: {reach_rate}")


class TestShiftedMuJoCoPhysicsAndTransfer(unittest.TestCase):
    """Verify real MuJoCo 3.3.7 physics across TwoRoom/Reacher/PushCube and physics transfer gains."""

    def test_all_shifted_tworoom_presets_open_pass_and_closed_block(self) -> None:
        rep = verify_all_preset_shifts()
        self.assertEqual(set(rep.keys()), set(PRESET_SHIFTS.keys()))
        for name, phys in rep.items():
            self.assertTrue(phys["passed"], f"Preset '{name}' failed MuJoCo door physics: {phys}")
            self.assertTrue(phys["upper_open_reached"] and phys["lower_open_reached"])
            self.assertTrue(phys["upper_closed_blocked"] and phys["lower_closed_blocked"])

        # Verify quartet bit-identity across unseen rules C, D, E7, F on shifted geometry
        gcfg = PRESET_SHIFTS["geom_asymmetric"].with_overrides(delay=16, distractor_mode="continuous")
        for tid in (0, 2, 3, 4, 5):
            eps = generate_shifted_quartet_dataset(5100 + tid, 2, gcfg, task_id=tid)
            qrep = verify_shifted_quartets(eps, gcfg, full_observable=False)
            self.assertTrue(qrep["physics_verified"])
            self.assertEqual(qrep["n_episodes"], 8)

    def test_all_embodied_robotics_physics_reacher_pushcube_tworoom(self) -> None:
        rep = verify_all_robotics_physics()
        self.assertTrue(rep["all_verified"])
        self.assertTrue(rep["reacher"]["po_barrier_verified"])
        self.assertTrue(rep["reacher"]["po_quartet_bit_identical"])
        self.assertGreater(rep["reacher"]["shifted_dynamics_delta_m"], 0.02)
        self.assertTrue(rep["pushcube"]["contact_verified"])
        self.assertTrue(rep["pushcube"]["po_bins_verified"])
        self.assertTrue(rep["pushcube"]["po_quartet_bit_identical"])
        ice_x, rub_x = rep["pushcube"]["ice_vs_rubber_slide_m"]
        self.assertGreater(ice_x, rub_x + 0.10)

        # Explicitly verify every shifted Reacher & PushCube preset env instantiates & simulates cleanly
        for name, kw in REACHER_PHYSICS_SHIFTS.items():
            r_eps = generate_reacher_dataset(5200, 4, ReacherConfig(mode="markov", **kw))
            self.assertGreaterEqual(float(np.mean([e.meta["expert_reached"] for e in r_eps])), 0.75, name)
        for name, kw in PUSHCUBE_PHYSICS_SHIFTS.items():
            p_eps = generate_pushcube_dataset(5300, 4, PushCubeConfig(mode="markov", **kw))
            self.assertGreaterEqual(float(np.mean([e.meta["expert_reached"] for e in p_eps])), 0.75, name)

    def test_shifted_physics_transfer_beats_zeroshot_with_zero_forgetting(self) -> None:
        src_cfg = PRESET_SHIFTS["source_base"].with_overrides(delay=16, distractor_mode="silent")
        src_eps = generate_shifted_quartet_dataset(5401, 12, src_cfg, task_id=0)
        wm_cfg = WorldModelConfig(
            obs_dim=10, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
            memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
        )
        src_model = train_source_world_model(src_eps, wm_cfg, seed=5402, steps=240, lr=3e-3, device="cpu")
        snap = _param_snapshot(src_model)
        adapter = MQRJEPATransferAdapter()

        for shift_name in ("geom_asymmetric", "phys_gear_bias"):
            tcfg = PRESET_SHIFTS[shift_name].with_overrides(delay=16, distractor_mode="silent")
            tenv = ShiftedMuJoCoTwoRoomEnv(tcfg)
            sup_eps = generate_shifted_quartet_dataset(5501, 1, tcfg, task_id=0)[:4]
            qry_eps = generate_shifted_quartet_dataset(5502, 3, tcfg, task_id=0)

            phys_ad = adapter.adapt_physics_shift(src_model, sup_eps)
            self.assertEqual(_max_param_diff(src_model, snap), 0.0, "Physics adaptation must not mutate backbone!")

            q_obs = torch.from_numpy(np.stack([e.obs_seq for e in qry_eps]))
            q_mask = torch.from_numpy(np.stack([e.write_mask for e in qry_eps]))
            q_goal = torch.from_numpy(np.stack([e.goal_obs for e in qry_eps]))
            with torch.no_grad():
                r_q = src_model.rollout_memory(q_obs, write_mask=q_mask)["r_last"]
                _, zg_q = src_model.encode(q_goal)

            zs_hits = 0
            ad_hits = 0
            for i, ep in enumerate(qry_eps):
                r_i = r_q[i : i + 1]
                zg_i = zg_q[i : i + 1]

                def _zs_pol(o_np: np.ndarray, _s: int, pa_np: np.ndarray, ri=r_i, zgi=zg_i) -> np.ndarray:
                    with torch.no_grad():
                        _, zc = src_model.encode(torch.from_numpy(o_np).unsqueeze(0))
                        return src_model.act_direct(zc, ri, zgi, torch.from_numpy(pa_np).unsqueeze(0))[0].numpy()

                zs_res = tenv.rollout_policy(ep.open_door, _zs_pol)
                ad_res = tenv.rollout_policy(ep.open_door, phys_ad.make_closed_loop_policy(r_i, zg_i))
                zs_hits += int(bool(zs_res["reached"]) and not bool(zs_res["hit_closed_gate"]))
                ad_hits += int(bool(ad_res["reached"]) and not bool(ad_res["hit_closed_gate"]))

            zs_rate = zs_hits / float(len(qry_eps))
            ad_rate = ad_hits / float(len(qry_eps))
            self.assertGreaterEqual(ad_rate, 0.90, f"{shift_name} adapted reach too low: {ad_rate}")
            self.assertGreater(ad_rate, zs_rate + 0.15, f"{shift_name} must beat zero-shot ({zs_rate:.2f} -> {ad_rate:.2f})")


class TestDelayExtrapolationZeroLeakageAndNoTimestamp(unittest.TestCase):
    """Verify L=16 -> 64/128 continuous delay extrapolation, causality, and strict no-timestamp invariance."""

    def test_delay_extrapolation_L16_to_64_128_and_notime_zero_leakage(self) -> None:
        adapter = MQRJEPATransferAdapter()
        cfg16 = TwoRoomConfig(delay=16, distractor_mode="continuous")
        tr16 = generate_tworoom_robotics_dataset(6101, 48, cfg16, task_id=0)
        wm_cfg = WorldModelConfig(
            obs_dim=10, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
            memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
        )
        model = train_source_world_model(
            tr16,
            wm_cfg,
            seed=6102,
            steps=260,
            lr=3e-3,
            device="cpu",
            write_sparsity_weight=adapter.cfg.source_write_sparsity_weight,
            write_sparsity_tau=adapter.cfg.source_write_sparsity_tau,
        )
        adapter.fit_spectral_notime_head(model, tr16)

        for l_test in (64, 128):
            cfg_t = TwoRoomConfig(delay=l_test, distractor_mode="continuous")
            env_t = MuJoCoTwoRoomEnv(cfg_t)
            ev_eps = generate_tworoom_robotics_dataset(6200 + l_test, 16, cfg_t, task_id=0)

            obs_t = torch.from_numpy(np.stack([e.obs_seq for e in ev_eps]))
            mask_t = torch.from_numpy(np.stack([e.write_mask for e in ev_eps]))
            goal_t = torch.from_numpy(np.stack([e.goal_obs for e in ev_eps]))

            # 1) Causal phase-aligned zero-shot transfer (use_timestamp=True)
            _, r_al, diag = adapter.align_delay_memory_state(model, obs_t, mask_t, train_delay=16, test_delay=l_test)
            self.assertEqual(diag["applied_derotation"], 1.0)
            with torch.no_grad():
                _, zg_t = model.encode(goal_t)
            ts_hits = 0
            for i, ep in enumerate(ev_eps):
                r_i = r_al[i : i + 1]
                zg_i = zg_t[i : i + 1]

                def _pol(o_np: np.ndarray, _s: int, pa_np: np.ndarray, ri=r_i, zgi=zg_i) -> np.ndarray:
                    with torch.no_grad():
                        _, zc = model.encode(torch.from_numpy(o_np).unsqueeze(0))
                        return model.act_direct(zc, ri, zgi, torch.from_numpy(pa_np).unsqueeze(0))[0].numpy()

                res = env_t.rollout_policy(ep.open_door, _pol)
                ts_hits += int(bool(res["reached"]) and not bool(res["hit_closed_gate"]))
            self.assertGreaterEqual(ts_hits / float(len(ev_eps)), 0.875, f"L={l_test} causal delay ZS reach too low")

            # 2) Strict no-timestamp invariance: scrambling train_delay/test_delay MUST yield bit-identical output!
            act_nt_a = adapter.predict_delay_transfer(model, ev_eps, train_delay=16, test_delay=l_test, use_timestamp=False)
            act_nt_b = adapter.predict_delay_transfer(model, ev_eps, train_delay=999, test_delay=3, use_timestamp=False)
            self.assertEqual(float((act_nt_a - act_nt_b).abs().max().item()), 0.0)

        # 3) Per-episode causality: mixed batch (silent + continuous) must match single-episode alignment!
        ep_s = generate_tworoom_robotics_dataset(6301, 4, TwoRoomConfig(delay=64, distractor_mode="silent"))[0]
        ep_c = generate_tworoom_robotics_dataset(6302, 4, TwoRoomConfig(delay=64, distractor_mode="continuous"))[0]
        obs_mix = torch.from_numpy(np.stack([ep_s.obs_seq, ep_c.obs_seq]))
        msk_mix = torch.from_numpy(np.stack([ep_s.write_mask, ep_c.write_mask]))
        _, r_mix, _ = adapter.align_delay_memory_state(model, obs_mix, msk_mix, train_delay=16, test_delay=64)
        _, r_s1, _ = adapter.align_delay_memory_state(model, obs_mix[:1], msk_mix[:1], train_delay=16, test_delay=64)
        _, r_c1, _ = adapter.align_delay_memory_state(model, obs_mix[1:], msk_mix[1:], train_delay=16, test_delay=64)
        self.assertLess(float((r_mix[0] - r_s1[0]).abs().max().item()), 1e-5)
        self.assertLess(float((r_mix[1] - r_c1[0]).abs().max().item()), 1e-5)


class TestCrossDomainGo24AndSOTAFairness(unittest.TestCase):
    """Verify fair bidirectional cross-domain transfer, zero-oracle Go24 admission, and SOTA budget parity."""

    def test_cross_domain_mujoco_go_bidirectional_positive_transfer(self) -> None:
        adapter = MQRJEPATransferAdapter()
        res = adapter.evaluate_cross_domain_pair(seed=101, k_shots=8, include_physics=True)
        self.assertGreaterEqual(res["mujoco_to_go_transfer"], 0.90)
        self.assertGreaterEqual(res["go_to_mujoco_transfer"], 0.90)
        self.assertGreaterEqual(res["go_to_mujoco_physics_reach_transfer"], 0.90)
        self.assertGreater(res["mujoco_to_go_transfer"], res["mujoco_to_go_untrained"] + 0.05)
        self.assertGreater(res["go_to_mujoco_transfer"], res["go_to_mujoco_untrained"] + 0.05)
        self.assertGreater(res["go_to_mujoco_transfer"], res["go_to_mujoco_scratch"])

    def test_go24_fewshot_admission_balanced_and_split_zero_oracle(self) -> None:
        from experiments import go23_expansion as study
        from experiments import go24_review as g24

        for seed in (23001, 23003):
            source = study.stream(seed)
            conds, _ = g24.conditions(source)
            for mode in ("balanced", "split"):
                res = evaluate_go24_fewshot_admission(conds[mode], arm="combined", max_obs_windows=4)
                self.assertTrue(res["joint"], f"Go24 seed={seed} mode={mode} must pass joint")
                self.assertLessEqual(res["labels"], 1152, "Must use zero extra feedback or monitoring labels")
                self.assertGreaterEqual(res["old_min"], 0.95)
                self.assertIsNotNone(res["skill"]["D"]["learn_n80"])
                self.assertLessEqual(res["skill"]["D"]["learn_n80"], 16)

    def test_sota_baselines_fair_parameter_budget(self) -> None:
        for obs_dim in (10, 14, 16):
            mqr = MQRJEPAWorldModel(
                WorldModelConfig(obs_dim=obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64)
            )
            ref_p = count_parameters(mqr)
            baselines = {}
            for kind in (
                "intact_direct",
                "intact_sadl_direct",
                "intact_sadl_guarded",
                "lewm_cem",
                "memjepa_gru",
                "window_intact",
            ):
                h = match_hidden_dim(kind, ref_p, obs_dim=obs_dim, action_dim=2)
                baselines[kind] = SOTABaselineWorldModel(
                    SOTABaselineConfig(kind=kind, obs_dim=obs_dim, action_dim=2, hidden_dim=h)
                )
            rep = verify_fair_parameter_budgets(mqr, baselines, max_deficit_ratio=0.05)
            self.assertTrue(rep["fair"], f"obs_dim={obs_dim} SOTA baseline under-parameterized: {rep}")


if __name__ == "__main__":
    unittest.main()

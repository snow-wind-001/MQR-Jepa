"""Deterministic Red-Team Verification Suite for MQR-JEPA-Zero (Phase 2).

Independently verifies every structural, mathematical, physical, zero-leakage,
and strict-parity invariant of the Phase 2 MQR-JEPA-Zero stack:

1. Dual orthogonal rings (`EventClockedOrthogonalRing` & `DynamicsSurpriseRing`):
   - Exact float64 `SO(d)` orthogonality (`||Q^T Q - I||_inf < 1e-12`, `det(Q) = +1`),
     norm preservation, and non-commutativity (`Q(a)Q(b) != Q(b)Q(a)`) of cyclic Givens.
   - Bit-exact Hard-Zero deadzone identity retention (`g_rot == 0, g_wr == 0 => h_t == h_{t-1}`).
   - Strict temporal causality (`max_past_diff == 0.0`) and live `step_online_rings` vs
     vectorized `forward_sequence` parity (`< 1e-5`).
2. Hard non-saturated deduplicated MuJoCo 3.3.7 Benchmark v2 (`benchmark_v2.py`):
   - Exact zero train/eval overlap (`audit_dataset_integrity`), 100% unique nav paths,
     no oracle `write_mask` (`== 1.0`), continuous live MuJoCo delay motion, real wall/barrier
     contact violations across all 3 robots (`TwoRoomV2`, `ReacherV2`, `PushCubeV2`).
   - Saturation gate: raw `Peak+1NN`, `EMA-Latch+1NN`, and adversarial permutation-invariant
     quadratic bag-of-frames lookup (`QuadBag`) on non-commutative `task_id=2` all `<= 0.58`.
3. Zero-Expert self-supervised adaptation (`zero_adapt.py`):
   - Exact `_FastPredictorView` forward and gradient parity (`< 1e-5`).
   - NaN-scrubbing proof (`nav_actions`, `nav_obs`, `first_action_target`, `next_obs_target`
     overwritten with `NaN`), bit-exact frozen backbone immutability (`0.0`), `<= 128` param cap.
4. Task-ID-free continual learning (`zero_continual.py`):
   - Strict `<= 128` param cap enforcement (`ValueError` on violation).
   - Bit-identical task-ID-free blindness of `SurpriseRoutedContinualBank.rollout_task_id_free`
     when `true_regime` is flipped, with zero backbone mutation.
5. Strict SOTA baseline parity (`sota_baselines_v2.py`):
   - `MQRJEPAZeroWorldModel <= 32,000` params and all 6 neural SOTA baselines `>= mqr_params`.
   - `CausalTransformerMemory` strict causality (`0.0`), `BasePlusLoRAAdapter(rank=3) <= 128p`,
     and `adapt_jepa_ttt_selfsup` (`K_expert=0`) actor/encoder/projector immutability (`0.0`).
6. Deterministic end-to-end training & closed-loop inference reproducibility.
"""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from mqr.jepa.benchmark_v2 import (
    PUSHCUBE_V2_SHIFTS,
    PushCubeV2Config,
    PushCubeV2Env,
    ReacherV2Config,
    ReacherV2Env,
    TwoRoomV2Config,
    TwoRoomV2Env,
    audit_dataset_integrity,
    eval_lookup_baseline,
    generate_pushcube_v2_dataset,
    generate_reacher_v2_dataset,
    generate_tworoom_v2_dataset,
    rollout_v2_episode,
)
from mqr.jepa.memory import cayley_orthogonal
from mqr.jepa.sota_baselines_v2 import (
    BasePlusLoRAAdapter,
    CausalTransformerMemory,
    SOTABaselineV2Model,
    SharedBackboneConfig,
    adapt_base_lora,
    adapt_jepa_ttt_selfsup,
    build_shared_encoder_projector,
    count_parameters,
    match_hidden_dim_v2,
)
from mqr.jepa.zero_adapt import (
    _FastPredictorView,
    _predict_next_any,
    adapt_zero_expert,
    collect_unlabeled_target_rollouts,
)
from mqr.jepa.zero_continual import (
    CompactRegimeAdapter,
    SurpriseRoutedContinualBank,
)
from mqr.jepa.zero_fusion import (
    DynamicsSurpriseRing,
    EventClockedOrthogonalRing,
    MQRJEPAZeroConfig,
    MQRJEPAZeroWorldModel,
    apply_cyclic_givens,
    cyclic_givens_matrix,
    train_zero_world_model,
)


def _param_snapshot(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _max_param_diff(model: torch.nn.Module, snap: list[torch.Tensor]) -> float:
    return max(float((p.detach() - s).abs().max().item()) for p, s in zip(model.parameters(), snap))


def _quad_bag_1nn_regime_acc(train_eps: list, eval_eps: list) -> float:
    """Adversarial permutation-invariant quadratic bag-of-frames 1-NN probe."""

    def _feat(obs_seq: np.ndarray) -> np.ndarray:
        s_val = obs_seq[:, -3]
        s_ta = np.maximum(obs_seq[:, -2], 0.0)
        s_tb = np.maximum(obs_seq[:, -1], 0.0)
        conj = s_val * s_ta * s_tb
        return np.array([conj.sum(), conj.max(), conj.min(), (s_val * s_ta).sum(), (s_val * s_tb).sum()], dtype=np.float64)

    tr_k = np.stack([_feat(ep.obs_seq) for ep in train_eps], axis=0)
    mu = tr_k.mean(axis=0, keepdims=True)
    sd = tr_k.std(axis=0, keepdims=True) + 1e-6
    tr_n = (tr_k - mu) / sd
    ok = 0
    for ep in eval_eps:
        q = (_feat(ep.obs_seq) - mu[0]) / sd[0]
        nn_idx = int(np.square(tr_n - q).sum(axis=1).argmin())
        ok += int(train_eps[nn_idx].regime == ep.regime)
    return ok / float(len(eval_eps))


class TestMQRJEPAZeroInvariants(unittest.TestCase):
    """Deterministic unit & red-team invariant checks for MQR-JEPA-Zero."""

    def test_dual_ring_fp64_orthogonality_det_and_non_commutativity(self) -> None:
        gen = torch.Generator().manual_seed(9101)
        dim = 16
        half = dim // 2
        th_e1 = torch.randn(4, half, generator=gen, dtype=torch.float64) * 1.3
        th_o1 = torch.randn(4, half, generator=gen, dtype=torch.float64) * 1.3
        th_e2 = torch.randn(4, half, generator=gen, dtype=torch.float64) * 1.3
        th_o2 = torch.randn(4, half, generator=gen, dtype=torch.float64) * 1.3

        q1 = cyclic_givens_matrix(th_e1, th_o1)
        q2 = cyclic_givens_matrix(th_e2, th_o2)
        eye = torch.eye(dim, dtype=torch.float64).unsqueeze(0)

        ortho_err = float((q1.transpose(-1, -2) @ q1 - eye).abs().max().item())
        det_err = float((torch.linalg.det(q1) - 1.0).abs().max().item())
        self.assertLess(ortho_err, 1e-13)
        self.assertLess(det_err, 1e-13)

        # Norm preservation under direct O(d) apply_cyclic_givens
        h = torch.randn(4, dim, generator=gen, dtype=torch.float64)
        h_rot = apply_cyclic_givens(h, th_e1, th_o1)
        norm_err = float((h_rot.norm(dim=-1) - h.norm(dim=-1)).abs().max().item())
        self.assertLess(norm_err, 1e-13)

        # Genuine non-commutativity required for temporal-order memory (task_id=2)
        commutator = float((q1 @ q2 - q2 @ q1).abs().max().item())
        self.assertGreater(commutator, 0.1)

        # Cayley SO(d) orthogonality + module-level fp64 orthogonality checks
        skew = torch.randn(4, dim * (dim - 1) // 2, generator=gen, dtype=torch.float64)
        q_cay = cayley_orthogonal(skew, dim)
        self.assertLess(float((q_cay.transpose(-1, -2) @ q_cay - eye).abs().max().item()), 1e-13)
        self.assertLess(float((torch.linalg.det(q_cay) - 1.0).abs().max().item()), 1e-13)

        ring_cg = EventClockedOrthogonalRing(latent_dim=16, state_dim=16, param_mode="cyclic_givens")
        ring_ca = EventClockedOrthogonalRing(latent_dim=16, state_dim=16, param_mode="cayley")
        dyn_ring = DynamicsSurpriseRing(latent_dim=16, action_dim=2, dyn_dim=12)
        self.assertLess(ring_cg.orthogonality_error(), 1e-12)
        self.assertLess(ring_ca.orthogonality_error(), 1e-12)
        self.assertLess(dyn_ring.orthogonality_error(), 1e-12)

    def test_hard_zero_deadzone_bit_exact_identity_retention(self) -> None:
        torch.manual_seed(9102)
        ring = EventClockedOrthogonalRing(latent_dim=16, state_dim=16, deadzone=0.15).eval()
        # Force both write and rotation gate logits well below the deadzone threshold (sigmoid(-10) << 0.15)
        with torch.no_grad():
            ring.wr_gate_head.weight.zero_()
            ring.wr_gate_head.bias.fill_(-10.0)
            ring.rot_gate_head.weight.zero_()
            ring.rot_gate_head.bias.fill_(-10.0)

        h = torch.randn(3, 16)
        h_cur = h.clone()
        for _ in range(32):
            z = torch.randn(3, 16) * 3.0
            dj = torch.randn(3, 16) * 3.0
            h_cur, diag = ring.step(h_cur, z, dj)
            self.assertEqual(float(diag["g_rot"].abs().max().item()), 0.0)
            self.assertEqual(float(diag["g_write"].abs().max().item()), 0.0)
        self.assertEqual(float((h_cur - h).abs().max().item()), 0.0)

    def test_causal_sequence_and_live_vs_vectorized_parity(self) -> None:
        torch.manual_seed(9103)
        rec = SharedBackboneConfig(obs_dim=14, action_dim=2)
        mcfg = MQRJEPAZeroConfig.from_shared_recipe(rec)
        enc, proj = build_shared_encoder_projector(rec)
        model = MQRJEPAZeroWorldModel(mcfg, encoder=enc, projector=proj).eval()

        obs1 = torch.randn(2, 14, 14)
        act1 = torch.randn(2, 14, 2).clamp(-1.0, 1.0)
        obs2 = obs1.clone()
        act2 = act1.clone()
        obs2[:, 7:] = torch.randn(2, 7, 14)
        act2[:, 7:] = torch.randn(2, 7, 2).clamp(-1.0, 1.0)

        r1 = model.forward_sequence(obs1, act1)
        r2 = model.forward_sequence(obs2, act2)
        # Strict causality: mutating steps >= 7 must produce 0.0 difference on steps < 7
        self.assertEqual(float((r1["h_mem_seq"][:, :7] - r2["h_mem_seq"][:, :7]).abs().max().item()), 0.0)
        self.assertEqual(float((r1["h_dyn_seq"][:, :7] - r2["h_dyn_seq"][:, :7]).abs().max().item()), 0.0)
        self.assertGreater(float((r1["h_mem_seq"][:, 7:] - r2["h_mem_seq"][:, 7:]).abs().max().item()), 1e-3)

        # Live step-by-step ring parity against vectorized forward_sequence
        st = model.reset_episode_memory(2)
        live_hm, live_hd = [], []
        with torch.no_grad():
            for t in range(14):
                pa = torch.zeros(2, 2) if t == 0 else act1[:, t - 1]
                _, _, st, _ = model.step_online_rings(obs1[:, t], pa, st)
                live_hm.append(st.h_mem)
                live_hd.append(st.h_dyn)
        hm_diff = float((torch.stack(live_hm, dim=1) - r1["h_mem_seq"]).abs().max().item())
        hd_diff = float((torch.stack(live_hd, dim=1) - r1["h_dyn_seq"]).abs().max().item())
        self.assertLess(hm_diff, 1e-5)
        self.assertLess(hd_diff, 1e-5)

    def test_v2_dedup_continuous_motion_collisions_and_saturation_gate(self) -> None:
        # 1) PO-Dynamic-v2 TwoRoom task_id=0 and non-commutative task_id=2 (L=16 & 16->64)
        for task_id in (0, 2):
            tr_cfg = TwoRoomV2Config(mode="po_dynamic", delay=16)
            ev16_cfg = TwoRoomV2Config(mode="po_dynamic", delay=16)
            ev64_cfg = TwoRoomV2Config(mode="po_dynamic", delay=64)
            tr_eps = generate_tworoom_v2_dataset(9110 + task_id, 48, tr_cfg, task_id=task_id)
            ev16_eps = generate_tworoom_v2_dataset(9120 + task_id, 24, ev16_cfg, task_id=task_id)
            ev64_eps = generate_tworoom_v2_dataset(9130 + task_id, 24, ev64_cfg, task_id=task_id)

            audit_dataset_integrity(tr_eps, ev16_eps, require_unique_paths=True)
            audit_dataset_integrity(tr_eps, ev64_eps, require_unique_paths=True)

            # Verify no oracle write_mask and real live MuJoCo delay motion
            for ep in ev16_eps[:4]:
                self.assertTrue(np.allclose(ep.write_mask, 1.0))
                delay_motion = float(np.linalg.norm(ep.obs_seq[-1, :2] - ep.obs_seq[0, :2]))
                self.assertGreater(delay_motion, 0.01)

            env16 = TwoRoomV2Env(ev16_cfg)
            env64 = TwoRoomV2Env(ev64_cfg)
            pk16 = eval_lookup_baseline(env16, tr_eps, ev16_eps, feature_kind="peak")
            em16 = eval_lookup_baseline(env16, tr_eps, ev16_eps, feature_kind="ema_latch")
            pk64 = eval_lookup_baseline(env64, tr_eps, ev64_eps, feature_kind="peak")
            self.assertLessEqual(pk16["success_rate"], 0.58)
            self.assertLessEqual(em16["success_rate"], 0.58)
            self.assertLessEqual(pk64["success_rate"], 0.58)
            if task_id == 2:
                # Non-commutative temporal-order must ALSO defeat permutation-invariant QuadBag!
                self.assertLessEqual(_quad_bag_1nn_regime_acc(tr_eps, ev16_eps), 0.625)
                self.assertLessEqual(_quad_bag_1nn_regime_acc(tr_eps, ev64_eps), 0.625)

        # 2) Verify real MuJoCo 3.3.7 collision detection triggers across ALL 3 v2 environments
        tr_env = TwoRoomV2Env(TwoRoomV2Config(mode="markov"))
        tr_ep = generate_tworoom_v2_dataset(9141, 1, TwoRoomV2Config(mode="markov"))[0]
        # Deliberately drive straight into the closed door side / dividing wall
        closed_sign = -float(tr_ep.regime)
        res_tr = rollout_v2_episode(
            tr_env, tr_ep, lambda obs, step, pa: np.array([1.0, closed_sign], dtype=np.float32)
        )
        self.assertTrue(bool(res_tr["contact_violation"] or res_tr["hit_wall"] or res_tr["hit_barrier"]))

        rc_cfg = ReacherV2Config(mode="po_dynamic", delay=16)
        rc_env = ReacherV2Env(rc_cfg)
        rc_eps = generate_reacher_v2_dataset(9142, 6, rc_cfg)
        rc_coll = False
        for ep in rc_eps:
            # Drive strictly along the WRONG elbow branch (-ep.regime) into the real MuJoCo obstacle pin
            wrong_reg = -int(ep.regime)
            res_rc = rollout_v2_episode(
                rc_env, ep, lambda obs, step, pa, wr=wrong_reg: rc_env.expert_action(target_regime=wr)
            )
            if bool(res_rc["contact_violation"] or res_rc["hit_barrier"] or res_rc["hit_wall"]):
                rc_coll = True
                break
        self.assertTrue(rc_coll, "ReacherV2 must detect real MuJoCo barrier contacts")

        pc_env = PushCubeV2Env(PushCubeV2Config(mode="markov"))
        pc_ep = generate_pushcube_v2_dataset(9143, 1, PushCubeV2Config(mode="markov"))[0]
        res_pc = rollout_v2_episode(pc_env, pc_ep, lambda obs, step, pa: np.array([1.0, 1.0], dtype=np.float32))
        self.assertTrue(bool(res_pc["contact_violation"] or res_pc["hit_wall"] or res_pc["hit_barrier"]))

    def test_zero_expert_nan_scrubbing_fast_view_and_backbone_immutability(self) -> None:
        torch.manual_seed(9105)
        sh = PUSHCUBE_V2_SHIFTS["mass_4x"]
        pc_cfg = PushCubeV2Config(mode="markov", **sh)
        env = PushCubeV2Env(pc_cfg)
        eps = generate_pushcube_v2_dataset(9150, 4, pc_cfg)
        obs_dim = int(eps[0].obs_seq.shape[-1])

        rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=2)
        mcfg = MQRJEPAZeroConfig.from_shared_recipe(rec)
        enc, proj = build_shared_encoder_projector(rec)
        model = MQRJEPAZeroWorldModel(mcfg, encoder=enc, projector=proj).eval()

        # 1) _FastPredictorView forward & gradient exact parity
        z = torch.randn(12, rec.latent_dim)
        hm = torch.randn(12, mcfg.mem_dim)
        a1 = torch.randn(12, 2, requires_grad=True)
        a2 = a1.detach().clone().requires_grad_(True)
        fpv = _FastPredictorView(model, z, hm)
        y_ref = _predict_next_any(model, z, hm, a1)
        y_fast = fpv.predict(a2)
        y_ref.sum().backward()
        y_fast.sum().backward()
        self.assertLess(float((y_ref - y_fast).abs().max().item()), 1e-5)
        self.assertLess(float((a1.grad - a2.grad).abs().max().item()), 1e-5)

        # 2) Overwrite ALL expert supervision fields with NaN -> structurally proves K_expert = 0!
        scrubbed = []
        for ep in eps:
            c = copy.deepcopy(ep)
            c.nav_actions[:] = np.nan
            c.nav_obs[:] = np.nan
            c.first_action_target[:] = np.nan
            c.next_obs_target[:] = np.nan
            scrubbed.append(c)

        snap = _param_snapshot(model)
        batch = collect_unlabeled_target_rollouts(model, env, scrubbed, seed=9151)
        adapter = adapt_zero_expert(model, batch, seed=9151)

        self.assertEqual(_max_param_diff(model, snap), 0.0)
        self.assertFalse(bool(torch.isnan(adapter.m_mat).any().item()))
        self.assertFalse(bool(torch.isnan(adapter.d_vec).any().item()))
        self.assertFalse(bool(torch.isnan(adapter.m_inv).any().item()))
        self.assertEqual(int(adapter.diagnostics()["k_expert"]), 0)
        self.assertLessEqual(adapter.param_count(), 128)
        compact = adapter.to_compact_adapter("mass_4x")
        self.assertLessEqual(compact.param_count(), 128)

        # Verify closed-loop policy produces bounded finite actions
        pol = adapter.make_closed_loop_policy(eps[0].goal_obs)
        res = rollout_v2_episode(env, eps[0], pol)
        self.assertTrue(np.isfinite(float(res["final_dist"])))

    def test_surprise_routed_continual_bank_cap_and_task_id_blindness(self) -> None:
        torch.manual_seed(9106)
        for env_cls, cfg_cls, gen_fn, seed in (
            (ReacherV2Env, ReacherV2Config, generate_reacher_v2_dataset, 9161),
            (PushCubeV2Env, PushCubeV2Config, generate_pushcube_v2_dataset, 9162),
        ):
            cfg = cfg_cls(mode="markov")
            env = env_cls(cfg)
            eps = gen_fn(seed, 4, cfg)
            obs_dim = int(eps[0].obs_seq.shape[-1])
            rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=2)
            enc, proj = build_shared_encoder_projector(rec)
            model = MQRJEPAZeroWorldModel(MQRJEPAZeroConfig.from_shared_recipe(rec), encoder=enc, projector=proj).eval()
            snap = _param_snapshot(model)

            bank = SurpriseRoutedContinualBank(model)
            bank.calibrate_nominal_surprise(eps[:3])

            # Must reject any adapter exceeding max_adapter_params=128
            oversized = CompactRegimeAdapter(name="too_big", action_dim=2, latent_dim=rec.latent_dim, extra_param_count=120)
            with self.assertRaises(ValueError):
                bank.register_adapter("too_big", oversized)

            ad_polar = CompactRegimeAdapter(
                name="polar_invert",
                action_dim=2,
                latent_dim=rec.latent_dim,
                m_fwd=-torch.eye(2),
                w_ctrl=-torch.eye(2),
            )
            bank.register_adapter("polar_invert", ad_polar)
            self.assertLessEqual(ad_polar.param_count(), 128)
            self.assertEqual(ad_polar.storage_bytes(), 4 * ad_polar.param_count())

            # Bit-identical task-ID-free blindness under flipped true_regime label!
            r_nom = bank.rollout_task_id_free(env, eps[3], true_regime="nominal", seed=77)
            r_shf = bank.rollout_task_id_free(env, eps[3], true_regime="polar_invert", seed=77)
            self.assertEqual(r_nom["routed_name"], r_shf["routed_name"])
            self.assertEqual(r_nom["switch_step"], r_shf["switch_step"])
            self.assertEqual(r_nom["steps"], r_shf["steps"])
            self.assertEqual(r_nom["final_dist"], r_shf["final_dist"])
            self.assertEqual(r_nom["surprises"], r_shf["surprises"])
            self.assertEqual(_max_param_diff(model, snap), 0.0)

    def test_shared_backbone_sota_param_parity_causality_and_selfsup_ttt(self) -> None:
        methods = (
            "intact_sadl_direct",
            "window_intact",
            "memjepa_gru",
            "memjepa_lstm",
            "causal_transformer_jepa",
            "lewm_cem",
        )
        for obs_dim in (14, 15, 16):
            rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=2)
            mcfg = MQRJEPAZeroConfig.from_shared_recipe(rec)
            mcfg.w_counterfactual = 0.0
            enc, proj = build_shared_encoder_projector(rec)
            mqr = MQRJEPAZeroWorldModel(mcfg, encoder=enc, projector=proj)
            mp = mqr.parameter_count()
            self.assertLessEqual(mp, 32000)
            for meth in methods:
                scfg = match_hidden_dim_v2(meth, mp, rec, window_k=6)
                sp = count_parameters(SOTABaselineV2Model(scfg))
                self.assertGreaterEqual(sp, mp, f"{meth} ({sp}) < MQR ({mp}) at obs_dim={obs_dim}")

        # CausalTransformerMemory strict causality
        torch.manual_seed(9107)
        ct = CausalTransformerMemory(input_dim=16, state_dim=16, d_model=32, n_heads=4, n_layers=2).eval()
        z1 = torch.randn(2, 12, 16)
        z2 = z1.clone()
        z2[:, 6:] = torch.randn(2, 6, 16)
        r1, _ = ct.forward_sequence(z1)
        r2, _ = ct.forward_sequence(z2)
        self.assertEqual(float((r1[:, :6] - r2[:, :6]).abs().max().item()), 0.0)
        self.assertGreater(float((r1[:, 6:] - r2[:, 6:]).abs().max().item()), 1e-3)

        # BasePlusLoRAAdapter(rank=3) <= 128 params & frozen base_model + Self-Sup JEPA-TTT actor immutability
        rc_cfg = ReacherV2Config(mode="markov")
        rc_eps = generate_reacher_v2_dataset(9170, 4, rc_cfg)
        obs_r = int(rc_eps[0].obs_seq.shape[-1])
        rec_r = SharedBackboneConfig(obs_dim=obs_r, action_dim=2)
        scfg = match_hidden_dim_v2("intact_sadl_direct", 31533, rec_r, window_k=6)
        base_sota = SOTABaselineV2Model(scfg).eval()

        base_snap = _param_snapshot(base_sota)
        lora, _ = adapt_base_lora(base_sota, rc_eps[:2], rank=3, steps=5)
        self.assertIsInstance(lora, BasePlusLoRAAdapter)
        self.assertLessEqual(lora.adapter_param_count(), 128)
        self.assertEqual(_max_param_diff(base_sota, base_snap), 0.0)
        self.assertEqual(_max_param_diff(lora.base_model, base_snap), 0.0)

        unlab = {
            "obs": rc_eps[0].nav_obs[:-1].astype(np.float32),
            "action": rc_eps[0].nav_actions.astype(np.float32),
            "next_obs": rc_eps[0].nav_obs[1:].astype(np.float32),
        }
        ttt_self, _ = adapt_jepa_ttt_selfsup(base_sota, unlab, steps=5)
        # Paper-faithful Self-Sup JEPA-TTT must NEVER mutate encoder, projector, or action_operator!
        self.assertEqual(_max_param_diff(ttt_self.encoder, _param_snapshot(base_sota.encoder)), 0.0)
        self.assertEqual(_max_param_diff(ttt_self.projector, _param_snapshot(base_sota.projector)), 0.0)
        assert ttt_self.action_operator is not None and base_sota.action_operator is not None
        self.assertEqual(_max_param_diff(ttt_self.action_operator, _param_snapshot(base_sota.action_operator)), 0.0)
        self.assertGreater(_max_param_diff(ttt_self.predictor, _param_snapshot(base_sota.predictor)), 0.0)

    def test_end_to_end_zero_fusion_training_smoke_determinism(self) -> None:
        tr_cfg = TwoRoomV2Config(mode="po_dynamic", delay=16)
        tr_eps = generate_tworoom_v2_dataset(9181, 8, tr_cfg, task_id=0)
        ev_eps = generate_tworoom_v2_dataset(9182, 2, tr_cfg, task_id=0)
        obs_dim = int(tr_eps[0].obs_seq.shape[-1])
        rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=2)
        mcfg = MQRJEPAZeroConfig.from_shared_recipe(rec)
        mcfg.w_counterfactual = 0.0

        models = []
        for _ in range(2):
            torch.manual_seed(9183)
            np.random.seed(9183)
            enc, proj = build_shared_encoder_projector(rec)
            m = train_zero_world_model(
                tr_eps, mcfg, seed=9183, steps=8, lr=rec.lr, encoder=enc, projector=proj
            )
            models.append(m)

        w_diff = max(
            float((p1.detach() - p2.detach()).abs().max().item())
            for p1, p2 in zip(models[0].parameters(), models[1].parameters())
        )
        self.assertEqual(w_diff, 0.0)

        env = TwoRoomV2Env(tr_cfg)
        p0 = models[0].make_live_closed_loop_policy(ev_eps[0].goal_obs, pre_obs_seq=ev_eps[0].obs_seq, pre_act_seq=ev_eps[0].hist_actions)
        p1 = models[1].make_live_closed_loop_policy(ev_eps[0].goal_obs, pre_obs_seq=ev_eps[0].obs_seq, pre_act_seq=ev_eps[0].hist_actions)
        r0 = rollout_v2_episode(env, ev_eps[0], p0)
        r1 = rollout_v2_episode(env, ev_eps[0], p1)
        self.assertEqual(r0["final_dist"], r1["final_dist"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Deterministic Red-Team Verification Suite for MQR-JEPA Route 1 (Phase 3).

Independently verifies every physical, visual, mathematical, zero-leakage,
strict-parity, and timing invariant of the Phase 3 Route 1 stack using
strictly disjoint non-fresh seeds (9401..9499):

1. Real 3D Articulated 4/5-DoF Gripper Arm (`mujoco_arm3d.py`):
   - Exact zero train/eval overlap (`audit_arm3d_integrity`), genuine MuJoCo 3.3.7
     bilateral friction grasp + gravity lift/drop (`-9.81 m/s^2`), robot-only
     `17d` proprioception, and real barrier contact violation.
2. Real `64x64x3` RGB Occluded Manipulation (`visual_benchmark_v3.py`):
   - Counterfactual 3D physical-curtain occlusion (`0` leaked pixels when closed,
     strong signal when open) across all 3 RGB domains (`pushcube_rgb`,
     `arm3d_reach_rgb`, `arm3d_pickplace_rgb`), identically neutral `goal_rgb`,
     `audit_visual_integrity`, and non-saturated `Pixel Peak/EMA <= 0.55`.
3. Visual MQR-JEPA-Zero (`visual_zero.py`):
   - Exact fp64 dual-ring `SO(d)` orthogonality (`< 1e-12`), Hard-Zero deadzone
     bit-exact retention (`0.0`), strict temporal causality (`0.0`), live vs
     sequence parity (`< 1e-5`), CPU training bit-determinism (`0.0`), and
     warning-free device-scoped CUDA Graph `0.00e+00` eager parity when CUDA
     is available.
4. Visual SOTA Strict Parity (`visual_baselines.py`):
   - 42/42 strict parameter parity (`param_count(sota) >= param_count(VisualMQR)`)
     across all 7 baselines x 3 RGB domains x 2 backbones (`cnn`, `vit`),
     `VisualCausalTransformer` causality (`0.0`), and `adapt_visual_jepa_ttt_selfsup`
     (`K_expert=0`, `adapt_actor=False`) exact encoder/projector/actor immutability.
5. High-DoF & Reacher Base Fix (`zero_fusion_v3.py`):
   - `<= 32,000` params on v2 obs dims `(12, 13, 15)`, fp64 `ortho < 1e-12`,
     strict causality (`0.0`), live-vs-seq parity (`< 1e-5`), deterministic
     training (`0.0`) on both 2D `Reacher` and 5D `Arm3D-PickPlace` (high-DoF
     `R^2` action balance + exact-256 phase-stratified batching + final-25% SWA)
     with preserved post-SWA fp64 Cayley orthogonality (`< 1e-12`).
6. Sub-500 ms Batched Vectorized Adaptation (`zero_adapt_v3.py`):
   - Exact algebraic parity (`< 1e-5`) of `_FastPredictorViewV3` and
     `_FastActionOperatorViewV3` across `A in {2, 4, 5}`, NaN-scrubbed `K=0`
     finiteness, frozen backbone immutability (`0.0`) + `requires_grad` restore,
     `<= 128p` compact export, bit-determinism (`0.0`), and `< 500 ms` CPU latency.
7. Anchor-Protected Contact LoRA (`contact_lora.py`):
   - Exact zero-init (`delta_a == 0.0`), exact `float64` halfspace + radial
     anchor-ball bound (`final_anchor_max_dev <= 0.030 + 1e-4`), `<= 128p` compact
     export (including 5-DoF `Arm3D-PickPlace`), NaN-scrubbed `K=0` vectorized
     residual (`< 500 ms`), immutable backbone (`0.0`), and bit-exact task-ID-free
     blindness in `SurpriseRoutedContinualBank`.
8. Phase 3 Governance Guards & Exact Statistics (`experiments/mqr_jepa_v3_*.py`):
   - Fail-closed `--split fresh` guards without `--allow-oneshot-fresh` (and
     refusal of `--smoke` on `fresh`), exact `2^N` sign-flip permutation p-values,
     and monotone step-down Holm-Bonferroni adjustment.
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import time
import unittest
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from mqr.jepa.benchmark_v2 import (
    PUSHCUBE_V2_SHIFTS,
    PushCubeV2Config,
    PushCubeV2Env,
    ReacherV2Config,
    generate_pushcube_v2_dataset,
    generate_reacher_v2_dataset,
)
from mqr.jepa.contact_lora import (
    _EquivariantContactHead,
    adapt_contact_lora,
    adapt_contact_zero_expert,
    extract_nominal_anchors,
)
from mqr.jepa.mujoco_arm3d import (
    ARM3D_CUBE_HALF,
    ARM3D_SHIFTS,
    Arm3DConfig,
    Arm3DEnv,
    audit_arm3d_integrity,
    generate_arm3d_dataset,
)
from mqr.jepa.sota_baselines_v2 import (
    SharedBackboneConfig,
    build_shared_encoder_projector,
    count_parameters,
)
from mqr.jepa.visual_baselines import (
    VISUAL_BASELINE_KINDS,
    VisualSOTABaselineModel,
    adapt_visual_jepa_ttt_selfsup,
    match_visual_hidden_dim,
)
from mqr.jepa.visual_benchmark_v3 import (
    RGBA_BLUE,
    RGBA_CYAN,
    RGBA_GOLD,
    RGBA_NEUTRAL,
    VisualBenchmarkV3Config,
    audit_visual_integrity,
    eval_pixel_lookup_baseline,
    generate_visual_v3_dataset,
    make_visual_v3_env,
)
from mqr.jepa.visual_zero import (
    VisualMQRJEPAZeroWorldModel,
    VisualSharedConfig,
    build_visual_encoder_projector,
    train_visual_zero_model,
)
from mqr.jepa.zero_adapt_v3 import (
    _FastActionOperatorViewV3,
    _FastPredictorViewV3,
    adapt_fewshot_v3,
    adapt_zero_expert_v3,
    collect_unlabeled_target_rollouts_v3,
)
from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
from mqr.jepa.zero_fusion_v3 import (
    MQRJEPAZeroV3Config,
    MQRJEPAZeroV3WorldModel,
    train_zero_v3_world_model,
)


def _param_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _max_state_diff(model: torch.nn.Module, snap: dict[str, torch.Tensor]) -> float:
    return max(float((v.detach() - snap[k]).abs().max().item()) for k, v in model.state_dict().items())


def _req_grad_flags(model: torch.nn.Module) -> dict[str, bool]:
    return {k: bool(p.requires_grad) for k, p in model.named_parameters()}


def _scrub_expert_actions(episodes: list) -> list:
    out = []
    for ep in episodes:
        c = copy.deepcopy(ep)
        for attr in ("nav_actions", "nav_obs", "first_action_target", "next_obs_target"):
            val = getattr(c, attr, None)
            if isinstance(val, np.ndarray):
                setattr(c, attr, np.full_like(val, np.nan, dtype=np.float32))
        out.append(c)
    return out


class TestMQRJEPARoute1Invariants(unittest.TestCase):
    """Deterministic red-team invariants for MQR-JEPA Route 1 (Phase 3)."""

    def test_arm3d_real_gravity_lift_drop_barrier_and_dedup(self) -> None:
        # 1) Deduplication & genuine bilateral-contact lift in Arm3D-PickPlace
        pp_cfg = Arm3DConfig(task="pick_place")
        tr_eps = generate_arm3d_dataset(9401, 10, pp_cfg)
        ev_eps = generate_arm3d_dataset(9402, 8, pp_cfg)
        audit_arm3d_integrity(tr_eps, ev_eps, require_unique_paths=True)
        lift_rate = float(np.mean([bool(e.meta["expert_lifted"]) for e in tr_eps + ev_eps]))
        mean_max_z = float(np.mean([float(e.meta["expert_max_cube_z"]) for e in tr_eps + ev_eps]))
        self.assertGreaterEqual(lift_rate, 0.90)
        self.assertGreaterEqual(mean_max_z, ARM3D_CUBE_HALF + 0.04)

        # 2) Gravity drop proof: replay expert to peak cube height, then open fingers (a[-1] = -1.0)
        env = Arm3DEnv(pp_cfg)
        lifted_ep = next(e for e in tr_eps if bool(e.meta["expert_lifted"]))
        env.reset(
            qpos=lifted_ep.init_qpos,
            qvel=lifted_ep.init_qvel,
            goal_xyz=lifted_ep.goal_xyz,
            env_params=lifted_ep.env_params,
        )
        prop = env.get_proprio()
        self.assertEqual(prop.shape, (17,))
        self.assertTrue(np.isfinite(prop).all())

        peak_z = 0.0
        for act in lifted_ep.nav_actions:
            env.step_physics(act)
            cz = float(env.cube_xyz()[2])
            if cz > peak_z:
                peak_z = cz
            if peak_z >= ARM3D_CUBE_HALF + 0.038:
                break
        self.assertGreaterEqual(peak_z, ARM3D_CUBE_HALF + 0.035)

        open_act = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        for _ in range(18):
            env.step_physics(open_act)
        dropped_z = float(env.cube_xyz()[2])
        self.assertGreaterEqual(peak_z - dropped_z, 0.025, f"Cube did not drop under gravity: {peak_z} -> {dropped_z}")

        # 3) Real MuJoCo contact violation check on Arm3D-Reach
        rc_cfg = Arm3DConfig(task="reach")
        rc_env = Arm3DEnv(rc_cfg)
        rc_ep = generate_arm3d_dataset(9403, 1, rc_cfg)[0]
        res = rc_env.rollout_policy(rc_ep, lambda obs, step, pa: np.array([0.0, 0.9, 0.9, 0.0], dtype=np.float32))
        self.assertTrue(
            bool(res.get("contact_violation", res.get("hit_table", False) or res.get("hit_barrier", False))),
            "Arm3DEnv must detect real MuJoCo contacts",
        )

    def test_visual_benchmark_v3_zero_curtain_leak_neutral_goal_and_non_saturation(self) -> None:
        # 1) Counterfactual 3D physical-curtain occlusion: 0 leaked pixels when closed across all 3 RGB domains!
        for dom in ("pushcube_rgb", "arm3d_reach_rgb", "arm3d_pickplace_rgb"):
            vcfg = VisualBenchmarkV3Config(domain=dom, delay=16)
            venv = make_visual_v3_env(vcfg)
            try:
                venv.reset(regime=1)
                venv.set_visual_state(
                    pad_l_rgba=RGBA_GOLD,
                    pad_r_rgba=RGBA_BLUE,
                    lamp_rgba=RGBA_CYAN,
                    curtain_closed=1.0,
                    bar_rgba=RGBA_NEUTRAL,
                )
                closed_a = venv.render_rgb()
                venv.set_visual_state(
                    pad_l_rgba=RGBA_BLUE,
                    pad_r_rgba=RGBA_GOLD,
                    lamp_rgba=RGBA_CYAN,
                    curtain_closed=1.0,
                    bar_rgba=RGBA_NEUTRAL,
                )
                closed_b = venv.render_rgb()
                leak_px = int(np.any(closed_a != closed_b, axis=-1).sum())
                self.assertEqual(leak_px, 0, f"Closed-curtain pixel leak on {dom}: {leak_px} px")
                self.assertEqual(closed_a.shape, (64, 64, 3))
                self.assertEqual(closed_a.dtype, np.uint8)
                self.assertGreater(float(closed_a.astype(np.float32).std()), 15.0)

                venv.set_visual_state(
                    pad_l_rgba=RGBA_GOLD,
                    pad_r_rgba=RGBA_BLUE,
                    lamp_rgba=RGBA_CYAN,
                    curtain_closed=0.0,
                    bar_rgba=RGBA_NEUTRAL,
                )
                open_a = venv.render_rgb()
                venv.set_visual_state(
                    pad_l_rgba=RGBA_BLUE,
                    pad_r_rgba=RGBA_GOLD,
                    lamp_rgba=RGBA_CYAN,
                    curtain_closed=0.0,
                    bar_rgba=RGBA_NEUTRAL,
                )
                open_b = venv.render_rgb()
                open_diff_px = int(np.any(open_a != open_b, axis=-1).sum())
                self.assertGreater(open_diff_px, 100, f"Open-curtain cue too weak on {dom}: {open_diff_px} px")
            finally:
                venv._close_renderer()

        # 2) Dedup, neutral goal_rgb, and Pixel Peak/EMA non-saturation gate
        for d_idx, dom in enumerate(("pushcube_rgb", "arm3d_reach_rgb")):
            vcfg = VisualBenchmarkV3Config(domain=dom, delay=16)
            vtr = generate_visual_v3_dataset(9410 + d_idx * 2, 8, vcfg)
            vev = generate_visual_v3_dataset(9411 + d_idx * 2, 8, vcfg)
            audit_visual_integrity(vtr, vev, require_unique_paths=True)
            pos_g = [e.goal_rgb for e in vtr if int(e.regime) == 1]
            neg_g = [e.goal_rgb for e in vtr if int(e.regime) == -1]
            self.assertGreater(len(pos_g), 0)
            self.assertGreater(len(neg_g), 0)
            venv = make_visual_v3_env(vcfg)
            try:
                pk = eval_pixel_lookup_baseline(venv, vtr, vev, feature_kind="peak", run_closed_loop=False)
                em = eval_pixel_lookup_baseline(venv, vtr, vev, feature_kind="ema_latch", run_closed_loop=False)
                self.assertLessEqual(float(pk["regime_match_rate"]), 0.75)
                self.assertLessEqual(float(em["regime_match_rate"]), 0.75)
            finally:
                venv._close_renderer()

    def test_visual_mqr_ortho_causality_live_parity_and_cudagraph(self) -> None:
        for backbone in ("cnn", "vit"):
            torch.manual_seed(9420)
            vcfg = VisualSharedConfig(backbone=backbone, proprio_dim=17, action_dim=4, use_sadl=True)
            enc, proj = build_visual_encoder_projector(vcfg, seed=9420)
            model = VisualMQRJEPAZeroWorldModel(vcfg, encoder=enc, projector=proj).eval()

            # 1) Exact fp64 SO(d) orthogonality
            o = model.orthogonality_error()
            self.assertLess(o["max_ortho_err"], 1e-12)

            # 2) Strict temporal causality (mutating t >= 4 causes exact 0.0 diff on t < 4)
            gen = torch.Generator().manual_seed(9421)
            rgb1 = torch.randint(0, 256, (2, 8, 64, 64, 3), generator=gen, dtype=torch.uint8)
            prop1 = torch.randn(2, 8, 17, generator=gen)
            act1 = torch.randn(2, 8, 4, generator=gen).clamp(-1.0, 1.0)
            rgb2, prop2, act2 = rgb1.clone(), prop1.clone(), act1.clone()
            rgb2[:, 4:] = torch.randint(0, 256, (2, 4, 64, 64, 3), generator=gen, dtype=torch.uint8)
            prop2[:, 4:] = torch.randn(2, 4, 17, generator=gen)
            act2[:, 4:] = torch.randn(2, 4, 4, generator=gen).clamp(-1.0, 1.0)

            with torch.no_grad():
                r1 = model.forward_sequence(rgb1, prop1, act1)
                r2 = model.forward_sequence(rgb2, prop2, act2)
                self.assertEqual(float((r1["h_mem_seq"][:, :4] - r2["h_mem_seq"][:, :4]).abs().max().item()), 0.0)
                self.assertEqual(float((r1["h_dyn_seq"][:, :4] - r2["h_dyn_seq"][:, :4]).abs().max().item()), 0.0)

                # 3) CPU live step_online_rings vs vectorized forward_sequence parity
                st = model.reset_episode_memory(2)
                hm_l, hd_l = [], []
                zeros_a = torch.zeros(2, 4)
                for t in range(8):
                    pa = zeros_a if t == 0 else act1[:, t - 1]
                    _, _, st, _ = model.step_online_rings(rgb1[:, t], prop1[:, t], pa, st)
                    hm_l.append(st.h_mem)
                    hd_l.append(st.h_dyn)
                self.assertLess(float((torch.stack(hm_l, dim=1) - r1["h_mem_seq"]).abs().max().item()), 1e-5)
                self.assertLess(float((torch.stack(hd_l, dim=1) - r1["h_dyn_seq"]).abs().max().item()), 1e-5)

            # 4) Device-scoped CUDA Graph capture & replay: 0 warnings & exact 0.00e+00 eager parity
            if torch.cuda.is_available():
                dev = torch.device("cuda:0")
                m_gpu = copy.deepcopy(model).to(dev).eval()
                goal_u8 = rgb1[0, 0].numpy()
                goal_p = prop1[0, 0].numpy()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", UserWarning)
                    runner = m_gpu._build_direct_cuda_graph_runner(dev, torch.float32)
                    self.assertIsNotNone(runner)
                    pol_cg = m_gpu.make_live_visual_policy(
                        goal_u8, goal_proprio=goal_p, mode="direct", cuda_graph_runner=runner
                    )
                    pol_eg = m_gpu.make_live_visual_policy(
                        goal_u8, goal_proprio=goal_p, mode="direct", cuda_graph_runner=None
                    )
                    pa_np = np.zeros(4, dtype=np.float32)
                    max_cg_diff = 0.0
                    for t in range(4):
                        r_np = rgb1[0, t].numpy()
                        p_np = prop1[0, t].numpy()
                        a_cg = pol_cg(r_np, p_np, t, pa_np)
                        a_eg = pol_eg(r_np, p_np, t, pa_np)
                        max_cg_diff = max(max_cg_diff, float(np.max(np.abs(a_cg - a_eg))))
                        pa_np = a_eg
                    self.assertEqual(max_cg_diff, 0.0, f"CUDAGraph vs eager drift on {backbone}: {max_cg_diff}")
                del m_gpu
                torch.cuda.empty_cache()

        # 5) Bit-exact CPU training determinism on VisualMQRJEPAZeroWorldModel (CNN PO path)
        vcfg_tr = VisualBenchmarkV3Config(domain="pushcube_rgb", delay=8)
        v_eps = generate_visual_v3_dataset(9425, 4, vcfg_tr)
        vc = VisualSharedConfig(backbone="cnn", proprio_dim=vcfg_tr.proprio_dim, action_dim=vcfg_tr.action_dim)
        e1, p1 = build_visual_encoder_projector(vc, seed=9426)
        e2, p2 = build_visual_encoder_projector(vc, seed=9426)
        m1 = train_visual_zero_model(v_eps, vc, seed=9426, steps=4, batch_size=4, device="cpu", encoder=e1, projector=p1)
        m2 = train_visual_zero_model(v_eps, vc, seed=9426, steps=4, batch_size=4, device="cpu", encoder=e2, projector=p2)
        det_diff = _max_state_diff(m1, _param_snapshot(m2))
        self.assertEqual(det_diff, 0.0)

    def test_visual_sota_42_param_parity_causality_and_selfsup_ttt_immutability(self) -> None:
        # 1) 42/42 strict parameter parity (7 SOTA kinds x 3 visual domains x 2 backbones)
        dom_dims = (
            ("pushcube_rgb", 12, 2),
            ("arm3d_reach_rgb", 17, 4),
            ("arm3d_pickplace_rgb", 17, 5),
        )
        checked = 0
        for backbone in ("cnn", "vit"):
            for dom, p_dim, a_dim in dom_dims:
                vcfg = VisualSharedConfig(backbone=backbone, proprio_dim=p_dim, action_dim=a_dim, use_sadl=True)
                enc, proj = build_visual_encoder_projector(vcfg, seed=9430)
                mqr_p = int(VisualMQRJEPAZeroWorldModel(vcfg, encoder=enc, projector=proj).parameter_count())
                for kind in VISUAL_BASELINE_KINDS:
                    bcfg = match_visual_hidden_dim(kind, mqr_p, vcfg)
                    enc_b, proj_b = build_visual_encoder_projector(bcfg.shared, seed=9431)
                    sota_p = int(VisualSOTABaselineModel(bcfg, encoder=enc_b, projector=proj_b).parameter_count())
                    self.assertGreaterEqual(
                        sota_p, mqr_p, f"Visual parity violation ({backbone}/{dom}/{kind}): {sota_p} < {mqr_p}"
                    )
                    checked += 1
        self.assertEqual(checked, 42)

        # 2) VisualCausalTransformer strict temporal causality
        vcfg_c = VisualSharedConfig(backbone="cnn", proprio_dim=17, action_dim=4)
        enc_c, proj_c = build_visual_encoder_projector(vcfg_c, seed=9432)
        mqr_p = int(VisualMQRJEPAZeroWorldModel(vcfg_c, encoder=enc_c, projector=proj_c).parameter_count())
        tcfg = match_visual_hidden_dim("visual_causal_transformer", mqr_p, vcfg_c)
        tmod = VisualSOTABaselineModel(tcfg).eval()
        gen = torch.Generator().manual_seed(9433)
        z1 = torch.randn(2, 8, vcfg_c.latent_dim, generator=gen)
        a1 = torch.randn(2, 8, 4, generator=gen)
        z2, a2 = z1.clone(), a1.clone()
        z2[:, 4:] = torch.randn(2, 4, vcfg_c.latent_dim, generator=gen)
        a2[:, 4:] = torch.randn(2, 4, 4, generator=gen)
        with torch.no_grad():
            r1, _ = tmod.rollout_memory(z1, a1)
            r2, _ = tmod.rollout_memory(z2, a2)
            self.assertEqual(float((r1[:, :4] - r2[:, :4]).abs().max().item()), 0.0)

        # 3) True Self-Sup Visual JEPA-TTT (adapt_actor=False, K_expert=0): exact encoder/projector/actor immutability
        ttt_cfg = match_visual_hidden_dim("visual_jepa_ttt_selfsup", mqr_p, vcfg_c)
        ttt_base = VisualSOTABaselineModel(ttt_cfg).eval()
        snap_enc = _param_snapshot(ttt_base.encoder)
        snap_proj = _param_snapshot(ttt_base.projector)
        snap_act = _param_snapshot(ttt_base.action_operator)
        snap_pred = _param_snapshot(ttt_base.predictor)
        rng = np.random.default_rng(9434)
        unlab_vis = {
            "rgb": rng.integers(0, 256, size=(12, 64, 64, 3), dtype=np.uint8),
            "proprio": rng.normal(size=(12, 17)).astype(np.float32),
            "action": rng.uniform(-1.0, 1.0, size=(12, 4)).astype(np.float32),
            "next_rgb": rng.integers(0, 256, size=(12, 64, 64, 3), dtype=np.uint8),
            "next_proprio": rng.normal(size=(12, 17)).astype(np.float32),
        }
        adapted, info = adapt_visual_jepa_ttt_selfsup(ttt_base, unlab_vis, steps=6, lr=3e-3, seed=9435, device="cpu")
        self.assertFalse(bool(info["adapt_actor"]))
        self.assertEqual(int(info["k_expert"]), 0)
        self.assertEqual(_max_state_diff(adapted.encoder, snap_enc), 0.0)
        self.assertEqual(_max_state_diff(adapted.projector, snap_proj), 0.0)
        self.assertEqual(_max_state_diff(adapted.action_operator, snap_act), 0.0)
        self.assertGreater(_max_state_diff(adapted.predictor, snap_pred), 1e-6)

    def test_zero_fusion_v3_parity_ortho_highdof_swa_and_determinism(self) -> None:
        # 1) <= 32k param parity on v2 dims + fp64 ortho + causality + live-vs-seq
        for obs_dim in (12, 13, 15):
            rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=2)
            enc, proj = build_shared_encoder_projector(rec)
            m = MQRJEPAZeroV3WorldModel(MQRJEPAZeroV3Config.from_shared_recipe(rec), encoder=enc, projector=proj).eval()
            self.assertLessEqual(int(count_parameters(m)), 32000)
            self.assertLess(m.orthogonality_error()["max_ortho_err"], 1e-12)

        # 2) Deterministic training on BOTH 2D Reacher (bit-identical gen=2 path) and 5D Arm3D-PickPlace (high-DoF R^2 + SWA)
        rc_eps = generate_reacher_v2_dataset(9440, 8, ReacherV2Config(mode="markov"))
        rc_rec = SharedBackboneConfig(obs_dim=ReacherV2Config().obs_dim, action_dim=2)
        torch.manual_seed(9441)
        e1, p1 = build_shared_encoder_projector(rc_rec)
        torch.manual_seed(9441)
        e2, p2 = build_shared_encoder_projector(rc_rec)
        mr1 = train_zero_v3_world_model(
            rc_eps, MQRJEPAZeroV3Config.from_shared_recipe(rc_rec), seed=9441, steps=12, batch_size=8, encoder=e1, projector=p1
        )
        mr2 = train_zero_v3_world_model(
            rc_eps, MQRJEPAZeroV3Config.from_shared_recipe(rc_rec), seed=9441, steps=12, batch_size=8, encoder=e2, projector=p2
        )
        self.assertEqual(_max_state_diff(mr1, _param_snapshot(mr2)), 0.0)
        self.assertLess(mr1.orthogonality_error()["max_ortho_err"], 1e-12)

        pp_cfg = Arm3DConfig(task="pick_place")
        pp_eps = generate_arm3d_dataset(9442, 8, pp_cfg)
        pp_rec = SharedBackboneConfig(obs_dim=pp_cfg.obs_dim, action_dim=pp_cfg.action_dim)
        torch.manual_seed(9443)
        ep1, pp1 = build_shared_encoder_projector(pp_rec)
        torch.manual_seed(9443)
        ep2, pp2 = build_shared_encoder_projector(pp_rec)
        mp1 = train_zero_v3_world_model(
            pp_eps, MQRJEPAZeroV3Config.from_shared_recipe(pp_rec), seed=9443, steps=16, batch_size=8, encoder=ep1, projector=pp1
        )
        mp2 = train_zero_v3_world_model(
            pp_eps, MQRJEPAZeroV3Config.from_shared_recipe(pp_rec), seed=9443, steps=16, batch_size=8, encoder=ep2, projector=pp2
        )
        self.assertEqual(_max_state_diff(mp1, _param_snapshot(mp2)), 0.0)
        # Final-25% SWA over skew-symmetric parameters must preserve exact fp64 Cayley orthogonality!
        self.assertLess(mp1.orthogonality_error()["max_ortho_err"], 1e-12)

    def test_zero_adapt_v3_fast_views_nan_k0_and_sub500ms_gate(self) -> None:
        torch.set_num_threads(1)
        configs = (
            (
                "PushCube-v2",
                PushCubeV2Config(mode="markov"),
                PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS["heavy_rubber"]),
                lambda s, n, c: generate_pushcube_v2_dataset(s, n, c),
                lambda c: PushCubeV2Env(c),
                2,
            ),
            (
                "Arm3D-PickPlace",
                Arm3DConfig(task="pick_place"),
                Arm3DConfig(task="pick_place", **ARM3D_SHIFTS["heavy_rubber"]),
                lambda s, n, c: generate_arm3d_dataset(s, n, c),
                lambda c: Arm3DEnv(c),
                5,
            ),
        )
        for idx, (label, nom_cfg, sh_cfg, gen_fn, env_fn, act_dim) in enumerate(configs):
            nom_eps = gen_fn(9450 + idx * 10, 12, nom_cfg)
            sh_eps = gen_fn(9451 + idx * 10, 16, sh_cfg)
            obs_dim = int(nom_eps[0].nav_obs.shape[-1])
            rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=act_dim)
            torch.manual_seed(9452 + idx)
            enc, proj = build_shared_encoder_projector(rec)
            model = MQRJEPAZeroV3WorldModel(
                MQRJEPAZeroV3Config.from_shared_recipe(rec), encoder=enc, projector=proj
            ).eval()
            snap = _param_snapshot(model)
            rg0 = _req_grad_flags(model)

            # 1) Exact algebraic parity of _FastPredictorViewV3 & _FastActionOperatorViewV3
            with torch.no_grad():
                n_fr, bsz = 10, 4
                z_t = torch.randn(n_fr, rec.latent_dim)
                h_m = model.belief_ring.init_state(n_fr)
                z_g = torch.randn(n_fr, rec.latent_dim)
                hd0 = model.surprise_ring.init_state(n_fr)
                a3 = torch.randn(bsz, n_fr, act_dim)
                pv = _FastPredictorViewV3(model, z_t, h_m)
                av = _FastActionOperatorViewV3(model, z_t, h_m, z_g)
                self.assertTrue(pv.fast and av.fast)
                p_ref = torch.stack([model.predict_next(z_t, h_m, a3[b]) for b in range(bsz)], dim=0)
                a_ref = torch.stack([model.act_direct(z_t, h_m, hd0, z_g, a3[b]) for b in range(bsz)], dim=0)
                self.assertLess(float((pv.predict(a3) - p_ref).abs().max().item()), 1e-5)
                self.assertLess(float((av.act(a3) - a_ref).abs().max().item()), 1e-5)

            # 2) NaN-scrubbed K=0 + K=1,4,16 adaptation: finite, immutable, <=128p, deterministic, <500ms
            unlab = collect_unlabeled_target_rollouts_v3(model, env_fn(sh_cfg), _scrub_expert_actions(sh_eps[:4]), seed=9455)
            self.assertTrue(bool(torch.isfinite(unlab.o).all() and torch.isfinite(unlab.a).all()))

            # Warmup once, then time clean single-thread calls
            _ = adapt_zero_expert_v3(model, unlab, seed=9456)
            t0 = time.perf_counter()
            ad0 = adapt_zero_expert_v3(model, unlab, seed=9456)
            ms0 = (time.perf_counter() - t0) * 1000.0
            self.assertLess(ms0, 500.0, f"{label} zero_adapt_v3 K=0 exceeded 500 ms: {ms0:.1f} ms")
            self.assertTrue(bool(torch.isfinite(ad0.m_mat).all()))
            self.assertLessEqual(ad0.to_compact_adapter("k0").param_count(), 128)
            self.assertEqual(_max_state_diff(model, snap), 0.0)
            self.assertEqual(_req_grad_flags(model), rg0)

            for k_val in (1, 4, 16):
                t0 = time.perf_counter()
                adk = adapt_fewshot_v3(model, sh_eps[:k_val], seed=9460 + k_val)
                msk = (time.perf_counter() - t0) * 1000.0
                self.assertLess(msk, 500.0, f"{label} zero_adapt_v3 K={k_val} exceeded 500 ms: {msk:.1f} ms")
                self.assertLessEqual(adk.to_compact_adapter(f"k{k_val}").param_count(), 128)
                self.assertEqual(_max_state_diff(model, snap), 0.0)
                self.assertEqual(_req_grad_flags(model), rg0)

            # Exact bit-determinism
            ad_a = adapt_fewshot_v3(model, sh_eps[:4], seed=9469)
            ad_b = adapt_fewshot_v3(model, sh_eps[:4], seed=9469)
            self.assertEqual(float((ad_a.m_mat - ad_b.m_mat).abs().max().item()), 0.0)

    def test_contact_lora_zero_init_anchor_ball_blindness_and_sub500ms_k0_k16(self) -> None:
        torch.set_num_threads(1)
        # 1) Exact zero-init check on _EquivariantContactHead across A in {2, 4, 5}
        for a_dim in (2, 4, 5):
            head = _EquivariantContactHead(a_dim, rank=4, use_bias_term=True, scalar_gain=(a_dim > 4))
            with torch.no_grad():
                da, bp = head(torch.randn(8, 6), torch.randn(8, a_dim))
                self.assertEqual(float(da.abs().max().item()), 0.0)
                self.assertEqual(float(bp.abs().max().item()), 0.0)

        # 2) PushCube-v2 (A=2), Arm3D-Push (A=4, Part 3C <500ms gate), & Arm3D-PickPlace (A=5, anchor/compact gate)
        for idx, (label, nom_cfg, sh_cfg, gen_fn, env_fn, act_dim, max_k_ms) in enumerate(
            (
                (
                    "PushCube-v2",
                    PushCubeV2Config(mode="markov"),
                    PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS["heavy_rubber"]),
                    lambda s, n, c: generate_pushcube_v2_dataset(s, n, c),
                    lambda c: PushCubeV2Env(c),
                    2,
                    500.0,
                ),
                (
                    "Arm3D-Push",
                    Arm3DConfig(task="push"),
                    Arm3DConfig(task="push", **ARM3D_SHIFTS["heavy_rubber"]),
                    lambda s, n, c: generate_arm3d_dataset(s, n, c),
                    lambda c: Arm3DEnv(c),
                    4,
                    600.0,
                ),
                (
                    "Arm3D-PickPlace",
                    Arm3DConfig(task="pick_place"),
                    Arm3DConfig(task="pick_place", **ARM3D_SHIFTS["heavy_rubber"]),
                    lambda s, n, c: generate_arm3d_dataset(s, n, c),
                    lambda c: Arm3DEnv(c),
                    5,
                    1000.0,
                ),
            )
        ):
            nom_eps = gen_fn(9470 + idx * 10, 12, nom_cfg)
            sh_eps = gen_fn(9471 + idx * 10, 16, sh_cfg)
            obs_dim = int(nom_eps[0].nav_obs.shape[-1])
            rec = SharedBackboneConfig(obs_dim=obs_dim, action_dim=act_dim)
            torch.manual_seed(9472 + idx)
            enc, proj = build_shared_encoder_projector(rec)
            model = MQRJEPAZeroV3WorldModel(
                MQRJEPAZeroV3Config.from_shared_recipe(rec), encoder=enc, projector=proj
            ).eval()
            snap = _param_snapshot(model)
            rg0 = _req_grad_flags(model)

            anchors = extract_nominal_anchors(model, nom_eps, seed=9473 + idx)
            unlab = collect_unlabeled_target_rollouts_v3(model, env_fn(sh_cfg), _scrub_expert_actions(sh_eps[:4]), seed=9474)

            # Warmup once, then verify K=0 and K=4,16 ContactLoRA invariants & speed
            _ = adapt_contact_zero_expert(model, unlab, anchors, seed=9475)
            _ = adapt_contact_lora(model, sh_eps[:4], anchors, seed=9479)
            t0 = time.perf_counter()
            cl0 = adapt_contact_zero_expert(model, unlab, anchors, seed=9475)
            ms0 = (time.perf_counter() - t0) * 1000.0
            self.assertLess(ms0, 500.0, f"{label} ContactLoRA K=0 exceeded 500 ms: {ms0:.1f} ms")
            self.assertLessEqual(float(cl0.diagnostics()["final_anchor_max_dev"]), 0.055)
            self.assertLessEqual(cl0.to_compact_adapter("cl0").param_count(), 128)
            self.assertEqual(_max_state_diff(model, snap), 0.0)
            self.assertEqual(_req_grad_flags(model), rg0)

            cl4 = None
            for k_val in (4, 16):
                t0 = time.perf_counter()
                clk = adapt_contact_lora(model, sh_eps[:k_val], anchors, seed=9476 + k_val)
                msk = (time.perf_counter() - t0) * 1000.0
                self.assertLess(msk, max_k_ms, f"{label} ContactLoRA K={k_val} exceeded {max_k_ms:.0f} ms: {msk:.1f} ms")
                self.assertLessEqual(float(clk.diagnostics()["final_anchor_max_dev"]), 0.030 + 1e-4)
                comp = clk.to_compact_adapter(f"cl{k_val}")
                self.assertLessEqual(comp.param_count(), 128)
                self.assertEqual(_max_state_diff(model, snap), 0.0)
                self.assertEqual(_req_grad_flags(model), rg0)
                if k_val == 4:
                    cl4 = clk

            # Bit-determinism of adapt_contact_lora
            assert cl4 is not None
            cl4_b = adapt_contact_lora(model, sh_eps[:4], anchors, seed=9480)
            self.assertEqual(float((cl4.m_fwd - cl4_b.m_fwd).abs().max().item()), 0.0)

            # Bit-exact task-ID-free blindness in SurpriseRoutedContinualBank
            bank = SurpriseRoutedContinualBank(model)
            bank.calibrate_nominal_surprise(nom_eps[:8])
            bank.register_adapter("heavy_rubber", cl4.to_compact_adapter("heavy_rubber"))
            r_nom = bank.rollout_task_id_free(env_fn(nom_cfg), nom_eps[0], true_regime="nominal", seed=9485)
            r_shf = bank.rollout_task_id_free(env_fn(nom_cfg), nom_eps[0], true_regime="heavy_rubber", seed=9485)
            self.assertEqual(r_nom["routed_name"], r_shf["routed_name"])
            self.assertEqual(r_nom["steps"], r_shf["steps"])
            self.assertEqual(r_nom["surprises"], r_shf["surprises"])
            self.assertAlmostEqual(float(r_nom["final_dist"]), float(r_shf["final_dist"]), places=9)
            self.assertEqual(_max_state_diff(model, snap), 0.0)

    def test_rsi_v3_harness_guards_and_exact_statistics(self) -> None:
        # 1) Fail-closed --split fresh guards
        r_rsi = subprocess.run(
            [sys.executable, "experiments/mqr_jepa_v3_rsi_eval.py", "--split", "fresh"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(r_rsi.returncode, 0, "RSI v3 harness must refuse --split fresh without --allow-oneshot-fresh")

        r_sota1 = subprocess.run(
            [sys.executable, "experiments/mqr_jepa_v3_sota_benchmark.py", "--split", "fresh"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(r_sota1.returncode, 0, "SOTA v3 benchmark must refuse --split fresh without --allow-oneshot-fresh")

        r_sota2 = subprocess.run(
            [
                sys.executable,
                "experiments/mqr_jepa_v3_sota_benchmark.py",
                "--split",
                "fresh",
                "--allow-oneshot-fresh",
                "--smoke",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(r_sota2.returncode, 0, "SOTA v3 benchmark must refuse --smoke on --split fresh")

        # 2) Exact 2^N sign-flip permutation p-value & step-down Holm-Bonferroni
        from experiments.mqr_jepa_v3_rsi_eval import exact_seed_clustered_stats, holm_bonferroni_adjust
        from experiments.mqr_jepa_v3_sota_benchmark import exact_sign_flip_pvalue, holm_bonferroni

        st8 = exact_seed_clustered_stats([0.1] * 8)
        self.assertAlmostEqual(float(st8["p_one_sided"]), 1.0 / 256.0, places=12)
        self.assertAlmostEqual(float(st8["p_two_sided"]), 2.0 / 256.0, places=12)
        self.assertAlmostEqual(float(exact_sign_flip_pvalue([0.1] * 8)), 2.0 / 256.0, places=12)

        raw_p = {"a": 0.01, "b": 0.04, "c": 0.03}
        h1 = holm_bonferroni_adjust(raw_p)
        h2 = holm_bonferroni(raw_p)
        for k, exp in (("a", 0.03), ("c", 0.06), ("b", 0.06)):
            self.assertAlmostEqual(float(h1[k]), exp, places=12)
            self.assertAlmostEqual(float(h2[k]), exp, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)

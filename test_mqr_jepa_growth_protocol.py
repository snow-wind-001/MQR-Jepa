"""Regression tests for v4 delayed feedback, held-out admission and zero-label growth."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_exp1_anticollapse as exp1
from experiments import mqr_jepa_ring_revisit as revisit
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa.grow_admission import (
    AutonomousAdmissionConfig,
    AutonomousMQRJEPAController,
    fit_dynamics_slot_self_supervised,
)
from mqr.jepa.grow_online import OnlineWindowBatch
from mqr.jepa.grow_prediction import audit_prediction_ring, open_loop_errors
from mqr.jepa.grow_world_model import (
    MQRJEPAGrowConfig, MQRJEPAGrowWorldModel, actor_training_inputs, control_feature_balance,
)


class _OneStepEnv:
    def __init__(self, **kwargs):
        self.max_steps = 1

    def reset_episode_state(self, **kwargs):
        return kwargs["goal_xy"]

    def expert_action(self, target_xy):
        return target_xy.copy()

    def step_physics(self, act, mem_4d):
        return act.copy(), {"goal_dist": 0.5}


class _DeferredAgent:
    def __init__(self):
        self.handlers = []
        self.labels = []

    def get_state_summary(self):
        # The second update commits a ring AND a readout. The first revisit
        # uses an unrelated slot, the second actually uses the D ring.
        n = len(self.handlers)
        return {"active_slot_idx": int(n >= 2), "active_ring_ids": [0, 1] if n == 3 else [0],
                "total_rings": 1 + int(n >= 2), "active_readouts": int(n >= 2),
                "active_gauges": int(n >= 1), "grew_this_episode": n in (1, 2)}

    def reset_episode(self, *args, **kwargs):
        pass

    def act(self, *args):
        return np.zeros(2)

    def observe_transition(self, *args):
        return {}

    def observe_episode_end(self, *args, **kwargs):
        self.handlers.append(kwargs["feedback_oracle"])
        if len(self.handlers) == 2:
            self.labels = [f()["expert_actions"][0, 0] for f in self.handlers]
            self.handlers[0]()  # repeated query costs nothing


class TestStreamProtocol(unittest.TestCase):
    def _run(self, agent, *, feedback=True, phases=("B", "D", "D_revisit", "D_revisit")):
        episodes = []
        for i, phase in enumerate(phases):
            z = np.array([(-1.0) ** i, 0.0], dtype=np.float32)
            episodes.append(SimpleNamespace(
                episode_idx=i, phase_name=phase, goal_xy=z, obs_goal_xy=z, init_qpos=z,
                is_revisit_of="D" if phase == "D_revisit" else None,
                init_qvel=z, physics_shift="nominal", env_params={}, obs_noise_std=0,
                act_noise_std=0, noise_seed=1, goal_obs=z, obs_seq=z[None],
                hist_actions=z[None], query_bit=1, prev_action=z,
                nav_obs=np.stack([z, z]), nav_actions=z[None], first_action_target=z,
            ))
        data = SimpleNamespace(
            cfg=SimpleNamespace(domain="pushcube", obs_protocol="full_state", max_steps=1,
                                substeps=1, goal_radius=0.1),
            episodes=episodes, phase_slices=lambda: {}, integrity={},
        )
        base = dict(A_revisit={"success_rate": 0}, E={"success_rate": 0, "first_half_success": 0},
                    non_noise_success=0)
        with patch.object(stream, "ContinualRobotEnvWrapper", _OneStepEnv):
            return stream.run_continual_stream_v4(
                data, agent, torch.nn.Identity(), base_reference_cache=base, provide_feedback=feedback
            )

    def test_deferred_labels_and_resource_counts_are_episode_local(self):
        agent = _DeferredAgent()
        result = self._run(agent)
        self.assertEqual(agent.labels, [1, -1])
        self.assertEqual((result.cumulative_feedback, result.cumulative_feedback_steps), (2, 2))
        self.assertEqual(result.per_phase["B"]["feedback_episodes"], 1)
        self.assertEqual(result.per_phase["D"]["feedback_episodes"], 1)
        self.assertEqual(result.per_phase["B"]["dynamics_slots_added"], 1)
        self.assertEqual(result.per_phase["D"]["rings_added"], 1)
        self.assertEqual(result.per_phase["D"]["readouts_added"], 1)
        self.assertEqual(result.per_phase["D_revisit"]["D_ring_active_steps"], 1)
        self.assertEqual(result.per_phase["D_revisit"]["action_steps"], 2)
        # The ring had not yet executed at creation. First use is not a reactivation.
        self.assertFalse(result.episode_trace[-1]["reactivated"])

    def test_no_feedback_stream_never_computes_action_labels(self):
        with patch.object(_OneStepEnv, "expert_action", side_effect=AssertionError):
            with self.assertRaisesRegex(RuntimeError, "feedback is disabled"):
                self._run(_DeferredAgent(), feedback=False)

    def test_revisit_requires_prior_execution_sleep_and_identical_weights(self):
        class Reuser(_DeferredAgent):
            def get_state_summary(self):
                n = len(self.handlers)
                return {**super().get_state_summary(), "active_ring_ids": [0, 1] if n in (2, 4) else [0]}

        phases = ("B", "D", "D", "N", "D_revisit")
        for version in ("original", "updated"):
            with patch.object(stream, "_ring_version", side_effect=["original", version]), \
                    patch.object(stream, "_ring_schedule_replay", return_value={"on": True, "off": False}) as replay:
                result = self._run(Reuser(), phases=phases)
            row = result.episode_trace[-1]["reactivated"][0]
            self.assertTrue(row["matched"])
            self.assertEqual(row["inactive_episodes"], 1)
            self.assertEqual(row["unchanged"], version == "original")
            self.assertEqual(replay.call_count, int(version == "original"))

    def test_intervening_use_does_not_count_as_clean_revisit(self):
        class Reuser(_DeferredAgent):
            def get_state_summary(self):
                live = len(self.handlers) in (2, 3, 5)
                return {**super().get_state_summary(), "active_ring_ids": [0, 1] if live else [0]}

        with patch.object(stream, "_ring_version", return_value="original"), \
                patch.object(stream, "_ring_schedule_replay", return_value={}) as replay:
            result = self._run(Reuser(), phases=("B", "D", "D", "N", "N", "D_revisit"))
        row = result.episode_trace[-1]["reactivated"][0]
        self.assertFalse(row["matched"])
        self.assertFalse(row["same_task_reuse"])
        self.assertTrue(row["intervening_use"] and row["unchanged_since_task"])
        self.assertEqual((row["original_task_episode"], row["prior_episode"]), (2, 3))
        replay.assert_called_once()


class TestAdmission(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9401)
        self.rng = np.random.default_rng(9401)
        cfg = MQRJEPAGrowConfig(
            obs_mode="state", obs_dim=12, action_dim=2, enc_dim=16, latent_dim=8,
            hidden_dim=32, mem_dim=8, ring_dim=8, dyn_dim=4, ring_hidden_dim=12, sigreg_num_proj=32,
        )
        self.base = MQRJEPAGrowWorldModel(cfg).eval()
        self.ctrl = AutonomousMQRJEPAController(
            self.base, AutonomousAdmissionConfig(
                seed=9401, allow_behavior_feedback=False, enable_self_supervised_growth=True
            ),
        )

    def _window(self, n=9, sign=None):
        obs = self.rng.normal(0, 0.04, (n + 1, 12)).astype(np.float32)
        acts = self.rng.normal(0, 0.1, (n, 2)).astype(np.float32)
        labels = None if sign is None else np.full_like(acts, sign)
        return OnlineWindowBatch.from_trajectory(obs[:-1], acts, obs[1:], obs[-1], target_actions=labels)

    def test_validation_split_covers_opposite_directions(self):
        wins = [self._window(sign=s) for s in (1, -1, 1, -1)]
        tr, va = self.ctrl._split_train_val_indices(wins)
        self.assertFalse(set(tr).intersection(va))
        for fold in (tr, va):
            self.assertEqual({float(wins[i].target_act_seq[0, 0, 0]) for i in fold}, {-1, 1})

    def test_actor_dropout_preserves_predictor_and_control_mask(self):
        w = self._window(n=10)
        w.control_mask[:, :3] = 0
        actions = w.act_seq.clone()
        cfg = replace(self.base.cfg, prev_action_dropout=1.0, early_control_boost=3.0)
        actor, mask = actor_training_inputs(actions, w.control_mask, cfg, True)
        self.assertEqual(actor.count_nonzero(), 0)
        self.assertTrue(torch.equal(actions, w.act_seq))
        self.assertEqual(mask[0].tolist(), [0., 0., 0., 4., 4., 4., 1., 1., 1., 1.])
        self.assertTrue(torch.equal(actor_training_inputs(actions, w.control_mask, cfg, False)[0], actions))
        self.base.train()
        def loss():
            return self.base.compute_online_window_loss(
                w.obs_seq, w.act_seq, w.goal_obs, control_mask=w.control_mask, w_sadl=0.0)[1]
        normal = loss()
        self.base.cfg.prev_action_dropout = 1.0
        ablated = loss()
        self.assertEqual(normal["loss_pred"], ablated["loss_pred"])
        self.assertNotEqual(normal["loss_beh"], ablated["loss_beh"])

    def test_feature_balance_excludes_prefix_and_padding(self):
        h = torch.randn(2, 5, 4, requires_grad=True)
        z = torch.randn(2, 5, 3, requires_grad=True)
        valid = torch.tensor([[0, 1, 1, 1, 0], [0, 0, 1, 1, 0]], dtype=torch.bool)
        loss = control_feature_balance(h, z, valid)
        loss.backward()
        for x in (h, z):
            self.assertGreater(x.grad[valid].abs().sum().item(), 0)
            self.assertEqual(x.grad[~valid].count_nonzero(), 0)
        self.assertGreater(control_feature_balance(h * 0, z * 0, valid), loss)
        self.assertEqual(control_feature_balance(h, z, valid & False), 0)

    def test_open_loop_never_resets_to_future_state(self):
        class Predictor:
            def predict_next(self, z, m, a, *, h_dyn, dynamics_slot):
                return z + m + h_dyn + a
        mask = torch.tensor([[0, 1, 1, 1, 1, 1, 0], [1, 1, 0, 1, 1, 1, 0]])
        z = torch.zeros(2, 8, 1)
        memory = torch.ones_like(z, requires_grad=True)
        dynamics = torch.ones_like(z) * 2
        actions = torch.ones(2, 7, 1)
        z[0, 2:6] = 200.0
        dynamics[0, 2:] = 500.0
        actions[0, 4] = 2.0
        errors = open_loop_errors(Predictor(), z, memory, dynamics, actions, mask, 0)
        self.assertEqual(errors[1][1].tolist(), [5, 5])
        self.assertEqual(errors[3][1].tolist(), [3, 1])
        self.assertEqual(errors[5][1].tolist(), [1, 0])
        self.assertEqual(errors[5][0][0].item(), 21**2)
        errors[5][0][0].backward()
        self.assertEqual(memory.grad.count_nonzero(), 1)
        self.assertEqual(memory.grad[0, 1].item(), 210)

    def test_history_audit_requires_prefix_and_disallows_labels(self):
        idx = self.base.grow_ring(seed=9401)
        wins = [self._window(n=n) for n in (8, 10)]
        def audit(ws):
            return audit_prediction_ring(self.base, ws, parent_ids=(0,), candidate=idx,
                                         dynamics_slot=0, min_reduction=0.18)
        self.assertIn("no_prefix", audit(wins)["failures"])
        for w in wins:
            w.control_mask[:, :2] = 0
        diag = audit(wins)
        self.assertFalse(diag["passed"])
        self.assertIn("swapped", diag["failures"])
        self.assertEqual(diag["horizons"]["5"]["starts"], [2, 4])
        for row in diag["horizons"].values():
            self.assertEqual(row["off"], row["on"])
            self.assertEqual(row["reset"], row["on"])
        with self.assertRaises(ValueError):
            audit([self._window(sign=1), wins[0]])

    def test_prospective_rejection_preserves_topology_and_weights(self):
        ctrl = self.ctrl
        ctrl.cfg.strict_prediction = True
        wins = [self._window(n=8) for _ in range(6)]
        self.assertFalse(ctrl._try_prediction_ring(wins[:4], ctrl.slots[0]))
        self.assertEqual(ctrl.model.n_rings, 1)
        self.assertEqual(ctrl.decision_log[-1]["future_status"], "pending")
        self.assertFalse(ctrl.decision_log[-1]["eligible"])  # No prefix.
        self.assertFalse(ctrl._confirm_prediction(wins[4:]))
        self.assertEqual(ctrl.decision_log[-1]["future_status"], "evaluated")
        self.assertEqual(ctrl.model.n_rings, 1)
        self.assertIsNone(ctrl._pending_prediction)
        for name, tensor in self.base.state_dict().items():
            self.assertTrue(torch.equal(ctrl.model.state_dict()[name], tensor), name)

    def test_prospective_duplicate_and_budget_veto(self):
        ctrl = self.ctrl
        ctrl.cfg.strict_prediction = True
        wins = [self._window() for _ in range(6)]
        self.assertFalse(ctrl._try_prediction_ring([*wins[:3], wins[0].clone()], ctrl.slots[0]))
        self.assertIsNone(ctrl._pending_prediction)
        ctrl._try_prediction_ring(wins[:4], ctrl.slots[0])
        self.assertFalse(ctrl._confirm_prediction([wins[0].clone(), wins[5]]))
        self.assertEqual(ctrl.decision_log[-1]["future_status"], "duplicate_episode")
        ctrl._try_prediction_ring(wins[:4], ctrl.slots[0])
        ctrl.cfg.max_rings = 1
        self.assertFalse(ctrl._confirm_prediction(wins[4:]))
        self.assertIsNone(ctrl._pending_prediction)
        self.assertEqual(len(ctrl.slots), 1)

    def test_analytic_candidate_stays_inactive_until_future_confirmation(self):
        seed = 9407
        rng = np.random.default_rng(seed)
        base = revisit._base(seed)
        ctrl = AutonomousMQRJEPAController(base, AutonomousAdmissionConfig(
            seed=seed, enable_self_supervised_growth=True, allow_behavior_feedback=False,
            strict_prediction=True, persistent_routing=True, max_dynamics_slots=1,
        ))
        calibration = [revisit._episode(ctrl, rng, 0., (-1)**i, calibrate=True) for i in range(6)]
        ctrl.calibrate_nominal(calibration)
        for i in range(5):
            revisit._episode(ctrl, rng, 0.35, (-1)**i)
            self.assertEqual(ctrl.model.n_rings, 1)
            self.assertEqual(ctrl.active_slot_idx, 0)
        pending = ctrl._pending_prediction
        self.assertTrue(pending.record["eligible"])
        revisit._episode(ctrl, rng, 0.35, -1)
        self.assertTrue(pending.record["future"]["passed"])
        self.assertTrue(pending.record["committed"])
        self.assertEqual(ctrl.model.n_rings, 2)
        for actual, expected in zip(ctrl._ring_modules(1), pending.weights):
            for name, value in actual.state_dict().items():
                self.assertTrue(torch.equal(value, expected[name]))
        for name, tensor in base.state_dict().items():
            self.assertTrue(torch.equal(ctrl.model.state_dict()[name], tensor), name)

    def test_route_requires_two_fresh_wins_and_matching_time_scales(self):
        ctrl = self.ctrl
        ctrl.cfg.persistent_routing = True
        win = torch.tensor([0.5, 0.1])
        lose = win.flip(0)
        ctrl._cum_fast, ctrl._cum_long = win, lose
        self.assertEqual(ctrl._confirmed_route(1, win), 0)
        ctrl._cum_long = win
        self.assertEqual(ctrl._confirmed_route(1, win), 0)
        self.assertEqual(ctrl._confirmed_route(1, lose), 0)
        self.assertEqual(ctrl._confirmed_route(1, win), 0)
        self.assertEqual(ctrl._confirmed_route(1, win), 1)

    def test_early_votes_keep_single_spike_out_of_executed_actions(self):
        ctrl = self.ctrl
        ctrl.cfg.persistent_routing = True
        ctrl.cfg.min_switch_step = 0
        ctrl.model.grow_ring(seed=9401)
        ctrl._get_or_register_composed_slot(
            ring_ids=(0, 1), readout_idx=0, dynamics_slot=0, kind="ring", extra_diag={})
        obs, act = np.zeros(12, dtype=np.float32), np.zeros(2, dtype=np.float32)
        win = torch.tensor([0.8, 0.1], dtype=torch.float64)
        for errors, expected in (([win, win.flip(0)], [0, 0, 0]), ([win, win], [0, 0, 1])):
            ctrl.reset_episode(obs)
            trace = []
            with patch.object(ctrl, "_score_all_slots_step", side_effect=errors):
                for step in range(3):
                    trace.append(ctrl.active_slot_idx)
                    act = ctrl.act(obs, step, act)
                    if step < 2:
                        ctrl.observe_transition(obs, act, obs, {"step": step})
            self.assertEqual(trace, expected)

    def test_source_success_does_not_request_feedback_for_an_older_failure(self):
        calls = []
        self.ctrl.cfg.allow_behavior_feedback = True
        self.ctrl.cfg.protect_nominal_routing = True
        self.ctrl.calibrated = True
        for success in (False, True):
            w = self._window(n=4)
            self.ctrl.observe_episode_end(
                w.obs_seq[0, :-1].numpy(), w.act_seq[0].numpy(), w.obs_seq[0, 1:].numpy(),
                goal_obs=w.goal_obs[0].numpy(), success=success, final_dist=0.1,
                feedback_oracle=lambda: calls.append(True),
            )
        self.assertFalse(calls)
        self.assertEqual(self.ctrl.active_slot_idx, 0)

    def test_prediction_only_empty_control_mask_cannot_fit_prefix(self):
        wins = [self._window(n=n) for n in (4, 7, 5, 6)]
        for w in wins[:2]:
            w.control_mask.zero_()
        self.assertFalse(self.ctrl._try_prediction_ring(wins, self.ctrl.slots[0]))
        self.assertEqual(self.ctrl.model.n_rings, 1)

    def test_cached_and_replayed_prediction_ignore_prefix_and_padding(self):
        ctrl = self.ctrl
        w = OnlineWindowBatch.stack([self._window(n=n, sign=1) for n in (5, 8)])
        w.control_mask[:, :3] = 0
        cache = ctrl._precompute_frozen_rollout(w, ring_ids=(0,), dynamics_slot=0)
        replay = ctrl._evaluate_slot_on_windows([w], ring_ids=(0,), readout_idx=0, dynamics_slot=0)
        cached = ctrl._evaluate_slot_from_cache(cache, [0, 1], readout_idx=0, dynamics_slot=0)
        z = cache["z_seq"]
        with torch.no_grad():
            pred = ctrl.model.predict_next(
                z[:, :-1], cache["m_seq"][:, :-1], w.act_seq, h_dyn=cache["h_dyn_seq"][:, :-1]
            )
        mse = (pred - z[:, 1:]).square().mean(-1)
        expected = torch.cat([mse[0, 3:5], mse[1, 3:8]]).mean()
        self.assertAlmostEqual(replay["pred_mse"], float(expected), places=7)
        self.assertAlmostEqual(cached["pred_mse"], float(expected), places=7)

    def test_predictor_uses_live_pre_action_state_and_episode_weights(self):
        ctrl = self.ctrl
        episodes = []
        for length in (6, 11):
            w = self._window(length)
            pre = self._window(4)
            episodes.append(dict(nav_obs=w.obs_seq[0].numpy(), nav_actions=w.act_seq[0].numpy(),
                                 obs_seq=pre.obs_seq[0].numpy(), hist_actions=pre.act_seq[0].numpy(),
                                 goal_obs=w.goal_obs[0].numpy()))
        with torch.no_grad():
            # A nonzero dynamics residual makes a lost h_dyn immediately observable.
            ctrl.model.dyn_pred_residual[-1].weight.fill_(0.15)
        ctrl.calibrate_nominal(episodes, max_anchor_episodes=0)
        errors, contexts = [], []
        for ep in episodes:
            ctrl.reset_episode(ep["goal_obs"], pre_obs_seq=ep["obs_seq"], pre_act_seq=ep["hist_actions"])
            prev = ep["hist_actions"][-1]
            row = []
            for t, act in enumerate(ep["nav_actions"]):
                obs = ep["nav_obs"][t]
                ctrl.act(obs, t, prev)
                info = ctrl.observe_transition(obs, act, ep["nav_obs"][t + 1], {"step": t})
                row.append(info["inst_surprise_nominal"])
                prev = act
            errors.append(row)
            contexts.append((torch.cat([x[1] for x in ctrl._ep_live_transitions]),
                             torch.cat(ctrl._ep_nominal_dyn)))
        self.assertAlmostEqual(ctrl.nominal_mean_e0, np.mean(sum(errors, [])), places=6)
        slot = ctrl.model.add_dynamics_slot()
        # Observations include an extra terminal frame. The probe must use
        # exactly the same truncated transitions as the latent prediction.
        args = ([ep["nav_obs"] for ep in episodes], [ep["nav_actions"] for ep in episodes],
                [ep["nav_obs"][1:] for ep in episodes])
        info = fit_dynamics_slot_self_supervised(
            ctrl.model, slot, *args, contexts=contexts, steps=8,
            nominal_delta_probe=np.zeros((15, 12)), max_transitions=17
        )
        self.assertEqual(info["valid_cv_folds"], 2)
        self.assertAlmostEqual(info["nominal_cv_mse"] * 8, np.mean([np.mean(e) for e in errors]), places=6)
        single = fit_dynamics_slot_self_supervised(
            ctrl.model, slot, *(x[:1] for x in args), contexts=contexts[:1], steps=8
        )
        self.assertEqual(single["valid_cv_folds"], 0)
        self.assertEqual(single["rel_cv_mse_reduction"], 0)

    def test_sleep_blocks_direct_readout_as_well_as_shared_memory(self):
        model = self.ctrl.model
        idx = model.grow_ring(seed=9401)
        model.add_readout(target_ring_ids=(0, idx))
        with torch.no_grad():
            model.ring_projections[idx].weight.fill_(0.3)
        w = self._window()
        on = model.forward_sequence(w.obs_seq, w.act_seq)
        model.sleep_ring(idx)
        off = model.forward_sequence(w.obs_seq, w.act_seq)
        self.assertEqual(off["ring_readouts_seq"][idx].count_nonzero(), 0)
        self.assertTrue(on["ring_readouts_seq"][idx].count_nonzero())
        self.assertTrue(torch.equal(off["m_seq"], self.base.forward_sequence(w.obs_seq, w.act_seq)["m_seq"]))
        model.wake_ring(idx)
        self.assertTrue(torch.equal(on["m_seq"], model.forward_sequence(w.obs_seq, w.act_seq)["m_seq"]))

    def test_prediction_only_reduces_validation_error_with_frozen_base(self):
        wins = [self._window() for _ in range(4)]
        ctrl = self.ctrl
        self.assertTrue(ctrl._try_prediction_ring(wins, ctrl.slots[0]))
        self.assertEqual(ctrl.model.n_rings, 2)
        self.assertEqual(ctrl.model.n_readout_slots, self.base.n_readout_slots)
        self.assertLess(ctrl.decision_log[-1]["on_pred_mse"], ctrl.decision_log[-1]["off_pred_mse"])
        self.assertEqual(ctrl.active_slot_idx, 1)
        for name, tensor in self.base.state_dict().items():
            self.assertTrue(torch.equal(ctrl.model.state_dict()[name], tensor), name)
        with self.assertRaises(ValueError):
            ctrl._try_prediction_ring([*wins[:3], self._window(sign=1)], ctrl.slots[1])

    def test_prediction_rejection_restores_topology_weights_and_route(self):
        wins = [self._window() for _ in range(4)]
        ctrl = self.ctrl
        ctrl.cfg.utility = replace(ctrl.cfg.utility, pen_grow_ring=2.0)
        self.assertFalse(ctrl._try_prediction_ring(wins, ctrl.slots[0]))
        self.assertEqual(ctrl.model.n_rings, 1)
        self.assertEqual((len(ctrl.slots), ctrl.active_slot_idx, ctrl.preferred_slot_idx), (1, 0, 0))
        self.assertFalse(any(m.training for m in ctrl.model.modules()))
        for name, tensor in self.base.state_dict().items():
            self.assertTrue(torch.equal(ctrl.model.state_dict()[name], tensor), name)

    def test_exp1_rejection_keeps_the_full_ogd_reference(self):
        device = torch.device("cpu")
        recipe = replace(exp1.get_suite_recipe("pushcube_partial_contact", smoke=True), p2_steps_per_window=1)
        anchor, train, valid = [OnlineWindowBatch.stack([self._window(sign=s) for s in (1, -1)])
                                for _ in range(3)]
        ref = self.base.clone_model()
        info, _ = exp1._adapt_phase2_online_ogd(ref, [anchor], [train], recipe, device)
        trial = self.base.clone_model()
        result = exp1._adapt_phase2_dynamic_grow_ring(
            trial, [anchor], [train], recipe, device, seed=9401, validation=valid,
            reference=ref.snapshot_state(), ref_e_new_score=1.0, ref_e_adapt_ms=info["adapt_wall_ms"]
        )
        self.assertEqual(result["requested_steps"], info["requested_steps"])
        self.assertEqual(result["reverted_to_e"], 1)
        self.assertEqual(result["added_params"], 0)
        self.assertEqual(result["proxy_new_after"], result["proxy_new_restored"])
        for name, tensor in ref.state_dict().items():
            self.assertTrue(torch.equal(trial.state_dict()[name], tensor), name)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

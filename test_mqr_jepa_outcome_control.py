"""Causal and numerical contracts for the optional PushCube outcome-transfer study."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_outcome_memory as source_study
from analysis import mqr_jepa_outcome_pairs as mirror_study
from analysis import mqr_jepa_outcome_validation as validation
from analysis.mqr_jepa_outcome_audit import fixed_push
from experiments import mqr_jepa_outcome_actuation as actuation
from experiments import mqr_jepa_outcome_control as experiment
from experiments.mqr_jepa_outcome_prediction import ProbeControl
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel
from mqr.jepa.push_actuation import ActuatorProbe, LatentActionFit, aligned_action
from mqr.jepa.push_controller import OutcomePushController
from mqr.jepa.push_dynamics import ContactServo, FreeMotion, PushGeometry
from mqr.jepa.push_history import event_readout, summed_readout
from mqr.jepa.push_value import PolarityValue, PushValueAgent, RulePosterior, ValueConfig


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.ref = FreeMotion(.85, .6, np.array([.02, -.12]), 0, True)
        self.geo = PushGeometry(.15, .16, .09, self.ref)

    def test_fit_rejects_impact_and_unobservable_motion(self):
        obs = np.zeros((17, 27), dtype=np.float32)
        a = np.random.default_rng(3).normal(0., .25, (16, 2))
        for t in range(len(a)):
            obs[t+1, 2:4] = self.ref.predict(2 * obs[t, 2:4], a[t]) / 2
            if t in (6, 7):
                obs[t+1, 2:4] += .25
                obs[t+1, 7:9] = .2
        fit = FreeMotion.identify(obs, a)
        self.assertTrue(fit.reliable)
        np.testing.assert_allclose(fit.signature, self.ref.signature, atol=1e-5)
        y = fit.predict(2 * obs[3, 2:4], a[3])
        np.testing.assert_allclose(fit.inverse(2 * obs[3, 2:4], y), a[3], atol=1e-6)
        self.assertFalse(FreeMotion.identify(obs * 0, a * 0, self.ref).reliable)
        with self.assertRaises(ValueError):
            FreeMotion.identify(obs * 0, a * 0)
        with self.assertRaises(ValueError):
            FreeMotion.identify(obs, a[:-1])

    def test_early_blocked_push_uses_verified_free_segment(self):
        obs = np.zeros((17, 27), dtype=np.float32)
        rng = np.random.default_rng(9)
        a = rng.normal(0., .2, (16, 2))
        for t in range(16):
            obs[t+1, 2:4] = (self.ref.predict(2 * obs[t, 2:4], a[t]) / 2 if t < 4
                               else rng.normal(0., .2, 2))
        fit = FreeMotion.identify(obs, a, self.geo.nominal)
        self.assertTrue(fit.reliable)
        np.testing.assert_allclose(fit.signature, self.ref.signature, atol=1e-5)

    def test_forecast_precedes_observation_and_has_no_side_effect(self):
        obs = np.zeros(27, dtype=np.float32)
        obs[0] = -.14
        ctrl = ContactServo(self.geo, self.ref, np.array([.18, 0.]))
        action = ctrl.action(obs)
        forecast = ctrl.predict(obs, action)
        np.testing.assert_array_equal(ctrl.action(obs), action)
        np.testing.assert_array_equal(ctrl.response, [1., 0.])
        self.assertFalse(ctrl.delivered)
        ctrl.observe(obs, action, obs.copy(), contact=True, wall=False)
        np.testing.assert_array_equal(forecast.cube, ctrl.last_forecast.cube)
        self.assertGreater(np.linalg.norm(ctrl.response - [1., 0.]), .01)
        self.assertFalse(np.array_equal(action, ctrl.action(obs)))
        ctrl.observe(obs, action, obs.copy(), contact=False, wall=True)
        self.assertFalse(ctrl.delivered)
        np.testing.assert_array_equal(ctrl.reaction, np.zeros(2))

    def test_failed_transport_does_not_reverse_the_policy(self):
        value = PolarityValue()
        value.update(1., 1, success=False, delivered=False, close=True)
        self.assertEqual(value.log_odds, 1.25)
        value.update(.05, 1, success=False, delivered=True, close=True)
        self.assertGreater(value.score(1.), 0)
        value.update(1., 1, success=False, delivered=True, close=True)
        self.assertLess(value.score(1.), 0)

    def test_alignment_changes_approach_then_returns_to_contact_transport(self):
        servo = ContactServo(self.geo, self.ref, np.array([.2, .09]))
        x = np.zeros(27, dtype=np.float32)
        x[0] = -.17
        self.assertFalse(np.allclose(servo.action(x), aligned_action(servo, x)))
        servo.impacts = 1
        x[7] = .2
        np.testing.assert_array_equal(servo.action(x), aligned_action(servo, x))

    def test_posterior_can_return_to_source_and_reactivate(self):
        posterior = RulePosterior()
        self.assertTrue(posterior.uses_event)
        for sign in (1, -1, 1):
            posterior.update(sign, -sign, sign)
        self.assertFalse(posterior.uses_event)
        for sign in (1, -1, 1):
            posterior.update(sign, -sign, -sign)
        self.assertTrue(posterior.uses_event)
        self.assertAlmostEqual(posterior.weights.sum(), 1.)
        self.assertGreater(posterior.score(1.), 0.)


class TestOnlineControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(413)
            cls.base = MQRJEPAGrowWorldModel(
                MQRJEPAGrowConfig(obs_dim=27, action_dim=2, latent_dim=24)).eval()
        cls.episodes = stream.build_continual_stream_v4(
            seed=413, cfg=stream.ContinualStreamConfig(episodes_per_phase=8),
            phases=[stream.StreamPhaseSpec("A", 32)]).episodes
        cls.demos = experiment.source_view(cls.episodes)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.agent = PushValueAgent(self.base, self.demos, ValueConfig(seed=413))

    def history(self, index):
        ep = self.episodes[index]
        return self.agent.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)

    def feedback(self, decision, preferred):
        servo = self.agent.servo(decision)
        servo.impacts = 1
        servo.closest = 0.
        self.agent.finish(decision, servo, success=decision.side == preferred)

    def propose(self):
        # Control only source errors and supported outcomes. The event gate
        # and all forward checks run through the actual fitting code.
        ctx = self.agent.contexts[0]
        event = int(self.agent.coverage.argmin())
        labels = self.agent.events.signs(len(self.demos))
        for i in range(6):
            history = self.history(i)
            preferred = int(labels[i, event] * history.query)
            decision = self.agent.decide(replace(history, source_score=(-1)**i * preferred))
            self.feedback(decision, preferred)
            if self.agent.pending is not None:
                break
        self.assertIsNotNone(self.agent.pending)
        self.assertEqual(self.agent.model.n_rings, 1)
        self.assertFalse(ctx.rule)
        return self.agent.pending

    def admit(self):
        candidate = self.propose()
        for i in (10, 11):
            h = self.history(i)
            bits = event_readout(candidate.ring, h.trace)[0]
            new = int(np.sign(candidate.rule.feature(bits, h.query)))
            polarity = np.sign(self.agent.contexts[0].parent.log_odds)
            decision = self.agent.decide(replace(h, source_score=-new * polarity))
            self.assertEqual(decision.side, -new)
            self.assertEqual(decision.side, decision.parent_side)
            self.assertEqual(decision.ring_id, 0)
            self.assertEqual(self.agent.model.n_rings, 1)
            self.feedback(decision, new)
        self.assertEqual(candidate.log["status"], "accepted")
        self.assertEqual(self.agent.model.n_rings, 2)
        return candidate

    def test_pre_feedback_action_and_duplicate_rejection(self):
        h = self.history(0)
        decision = self.agent.decide(h)
        with self.assertRaises(RuntimeError):
            self.agent.decide(h)
        prior = self.agent.contexts[0].parent.log_odds
        with self.assertRaises(RuntimeError):
            self.feedback(replace(decision), -decision.side)
        self.assertEqual(self.agent.contexts[0].parent.log_odds, prior)
        self.feedback(decision, -decision.side)
        updated = self.agent.contexts[0].parent.log_odds
        self.assertNotEqual(prior, updated)
        duplicate = self.agent.decide(h)
        self.feedback(duplicate, duplicate.side)
        self.assertEqual(self.agent.contexts[0].parent.log_odds, updated)
        with self.assertRaises(RuntimeError):
            self.feedback(duplicate, duplicate.side)

    def test_source_controls_match_initialization_and_only_lock_rotation(self):
        models = [source_study.training.initialize(self.base.cfg, key, 409)
                  for key in ("joint", "identity", "free")]
        reference = models[0].state_dict()
        for model in models[1:]:
            for name, v in model.state_dict().items():
                if name in reference and not name.startswith(("rings.0.base_rot", "rings.0.rot_head")):
                    self.assertTrue(torch.equal(v, reference[name]), name)
        locked = models[1].rings[0]
        self.assertFalse(locked.rot_head.weight.requires_grad)
        self.assertTrue(locked.wr_gate_head.weight.requires_grad)
        x = torch.ones(2, self.base.cfg.latent_dim)
        h = locked.init_state(2)
        _, state = locked.step(h, x, -x)
        torch.testing.assert_close(state["h_rot"], h, rtol=0., atol=0.)
        self.assertTrue(models[2].rings[0].non_orthogonal)

    @torch.no_grad()
    def test_address_control_ignores_all_neural_parameters(self):
        empty = self.base.clone_model()
        for param in empty.parameters():
            param.zero_()
        policies = [source_study.AddressControl(net, self.demos, 413) for net in (empty, self.base)]
        for ep in self.episodes[:12]:
            comparisons = []
            for policy in policies:
                h = policy.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
                d = policy.decide(h)
                servo = policy.servo(d)
                servo.impacts, servo.closest = 1, 0.
                comparisons.append((h.source_score, d.score, d.side, d.used, d.shadow))
                policy.finish(d, servo, success=d.side == ep.regime)
            self.assertEqual(*comparisons)

    def test_padding_preserves_cues_last_command_and_query(self):
        obs = np.stack([ep.obs_seq for ep in self.episodes])
        act = np.stack([ep.hist_actions for ep in self.episodes])
        x, a = source_study.pad_query(obs, act, 64)
        np.testing.assert_array_equal(x[:, :16], obs[:, :-1])
        np.testing.assert_array_equal(x[:, -1], obs[:, -1])
        np.testing.assert_array_equal(x[:, 16:-1, -1], 0.)
        np.testing.assert_array_equal(a[:, :15], act[:, :-1])
        np.testing.assert_array_equal(a[:, 15:-1], 0.)
        np.testing.assert_array_equal(a[:, -1], act[:, -1])
        with self.assertRaises(ValueError):
            source_study.pad_query(obs, act, 4)

    @torch.no_grad()
    def test_matched_action_probe_cancels_additive_dynamics_residual(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(812)
            model = self.base.clone_model()
            for param in model.dyn_pred_residual.parameters():
                param.uniform_(-.2, .2)
            hist = self.history(0).trace
            z, m = hist.z[:, -1], hist.mem
            a = torch.ones_like(hist.actor)
            h = torch.randn_like(hist.dyn)
            probe = model.predict_next(z, m, a) - model.predict_next(z, 0*m, a)
            plus = model.predict_next(z, m, a, h_dyn=h)
            self.assertFalse(torch.allclose(plus, model.predict_next(z, m, a)))
            diff = plus - model.predict_next(z, 0*m, a, h_dyn=h)
            torch.testing.assert_close(diff, probe, rtol=1e-5, atol=1e-6)

    @torch.no_grad()
    def test_event_ring_reduces_to_plane_angle_sums(self):
        ring = self.propose().ring
        trace = self.history(14).trace
        # For the fitted event ring the second set of rotations and writes are
        # identically zero. Test continuous gates, including repeated events.
        z = trace.z.repeat(1, 2, 1)
        innovations = trace.innovation.repeat(1, 2, 1)
        feat = ring._encode_content(z.flatten(0, 1), innovations.flatten(0, 1))
        fh = torch.cat([feat, torch.zeros(len(feat), ring.state_dim)], -1)
        gates = ring._hard_zero_gate(ring.rot_gate_head(fh))[0]
        k = ring.state_dim // 2
        self.assertEqual(gates[:, k:].count_nonzero(), 0)
        self.assertEqual(ring._hard_zero_gate(ring.wr_gate_head(fh))[0].count_nonzero(), 0)
        projection = torch.sin(gates[:, :k].sum(0) * (np.pi / 2))
        expected = (projection[::2] - projection[1::2]).clamp(-1., 1.)
        for order in (slice(None), torch.arange(z.shape[1]-1, -1, -1)):
            modified = replace(trace, z=z[:, order], innovation=innovations[:, order])
            np.testing.assert_allclose(event_readout(ring, modified)[0], expected.numpy(), atol=2e-5)

    def test_candidate_duplicate_cannot_count_as_future_evidence(self):
        candidate = self.propose()
        replay = self.agent.decide(self.history(0))
        self.feedback(replay, replay.side)
        self.assertEqual(candidate.log["status"], "duplicate")
        self.assertFalse(candidate.log["future"])
        self.assertEqual(self.agent.model.n_rings, 1)

    def test_uninformative_feedback_vetoes_shadow(self):
        candidate = self.propose()
        decision = self.agent.decide(self.history(9))
        self.agent.finish(decision, self.agent.servo(decision), success=False)
        self.assertEqual(candidate.log["status"], "unreliable")
        self.assertIsNone(self.agent.pending)
        self.assertEqual(self.agent.model.n_rings, 1)

    def test_commit_does_not_change_source_and_interventions_act(self):
        candidate = self.admit()
        learner = self.agent
        self.assertEqual(learner.model.active_ring_mask(), [True, False])
        self.assertEqual(learner._version(learner.model.rings[1]), candidate.log["candidate_version"])
        self.assertEqual(learner.model.ring_projections[1].weight.abs().max().item(), 0.)
        for key, tensor in self.base.state_dict().items():
            torch.testing.assert_close(tensor, learner.model.state_dict()[key], atol=0., rtol=0.)
        h = self.history(12)
        bit = candidate.rule.feature(event_readout(learner.model.rings[1], h.trace)[0], h.query)
        polarity = np.sign(learner.contexts[0].parent.log_odds)
        d = learner.decide(replace(h, source_score=-np.sign(bit) * polarity))
        self.assertEqual(d.side, -d.parent_side)
        self.assertEqual(learner.model.active_ring_mask(), [True, True])
        self.assertEqual(learner.replay_score(d, enabled=True), d.score)
        self.assertEqual(learner.replay_score(d, enabled=False), d.parent_score)
        ep = self.episodes[12]
        env = stream.ContinualRobotEnvWrapper()
        servo = learner.servo(d)
        run = experiment.execute(env, ep, servo, score_motion=True)
        replay = experiment.paired_control(env, ep, learner, d, run)
        self.assertTrue(replay["exact"])
        self.assertTrue(replay["changed"])
        self.assertIs(learner.current, d)
        learner.finish(d, servo, success=run.success)
        with patch.object(learner.model.rings[1], "step", side_effect=AssertionError("Sleeping computation")):
            pause = learner.decide(replace(self.history(13), flow=replace(h.flow, reliable=False)))
        self.assertEqual((pause.ring_id, pause.checked), (0, False))
        self.assertEqual(learner.model.active_ring_mask(), [True, False])
        self.feedback(pause, pause.side)
        wake = learner.decide(self.history(14))
        self.assertEqual(wake.ring_version, d.ring_version)

    def test_retirement_preserves_but_disables_the_committed_ring(self):
        self.agent = PushValueAgent(self.base, self.demos, ValueConfig(seed=413, reward_routing=False))
        candidate = self.admit()
        ctx = self.agent.contexts[0]
        for index in (15, 16, 17, 18):
            if ctx.rule is None:
                break
            history = self.history(index)
            f = event_readout(self.agent.model.rings[1], history.trace)[0]
            intent = ctx.value.score(candidate.rule.feature(f, history.query))
            ctx.parent = PolarityValue()
            d = self.agent.decide(replace(history, source_score=-np.sign(intent)))
            self.feedback(d, d.parent_side)
        self.assertIsNone(ctx.rule)
        self.assertGreater(candidate.log["excess_error"], 1.5)
        self.assertFalse(self.agent.model.active_ring_mask()[1])
        self.assertEqual(self.agent._version(self.agent.model.rings[1]), candidate.log["candidate_version"])

    def test_candidate_rotation_and_matched_sum_recover_visible_signs(self):
        data = self.agent.events
        module = data.fit_ring(self.agent.model, 17)
        self.assertLess(module.orthogonality_error(), 1e-12)
        labels = data.signs(len(self.demos))
        for i in (3, 4, 5):
            trace = self.history(i).trace
            for function in (event_readout, summed_readout):
                np.testing.assert_allclose(function(module, trace)[0], labels[i], atol=.05)
        no_innovation = data.fit_ring(self.agent.model, 17, use_innovation=False)
        width = self.base.cfg.latent_dim
        self.assertEqual(no_innovation.in_val.weight[:, width:].abs().sum().item(), 0.)

    def test_probes_ignore_actor_and_motor_features(self):
        reference = self.history(0)
        ep = self.episodes[0]
        changed = ep.obs_seq.copy()
        changed[:, :23] = self.episodes[1].obs_seq[:, :23]
        with patch.object(self.agent.model, "act_direct", return_value=torch.ones(1, 2)):
            test = self.agent.encode(changed, ep.hist_actions, ep.goal_obs)
        np.testing.assert_array_equal(reference.trace.probes, test.trace.probes)
        self.assertEqual(reference.source_score, test.source_score)
        self.assertNotEqual(reference.key, test.key)

    def test_no_target_expert_access_even_when_scoring_mirrored_goals(self):
        ep = self.episodes[3]
        env = stream.ContinualRobotEnvWrapper()
        with patch.object(env, "expert_action", side_effect=AssertionError("target oracle")):
            d = self.agent.decide(self.history(3))
            servo = self.agent.servo(d)
            run = experiment.execute(env, ep, servo)
            flip = experiment.mirrored_reward(env, ep, run)
            self.assertEqual(flip["max_delta"], 0.)
            self.assertTrue(flip["reward_changed"])
            self.assertIs(self.agent.current, d)
            self.agent.finish(d, servo, success=run.success)

    def test_padded_transition_intervention_excludes_prefix_and_future(self):
        self.admit()
        ep = self.episodes[7]
        runs = [SimpleNamespace(obs=ep.nav_obs[:n+1], actions=ep.nav_actions[:n]) for n in (2, 7)]
        short, long = experiment.transition_errors(self.agent.model, [(ep, r) for r in runs])
        self.assertEqual(list(short), ["1"])
        self.assertEqual(short["1"]["starts"], 2)
        self.assertEqual([r["starts"] for r in long.values()], [7, 5, 3])
        for row in [*long.values(), *short.values()]:
            self.assertEqual(row["on"], row["off"])

    def test_revisit_must_have_prior_control_and_a_silent_gap(self):
        def row(name, i, active=True, checked=False):
            return dict(index=i, phase=name, ring_id=int(active), checked=checked, version="A",
                        replay={"changed": True, "success_delta": 1}, success=True)
        rows = [row("D", 0), row("N", 1, False), row("A_revisit", 2, False), row("D_revisit", 3)]
        self.assertEqual(experiment.revisit(rows)["net"], 1)
        rows[1]["checked"] = True
        self.assertEqual(experiment.revisit(rows)["clean"], 0)
        rows[1]["checked"] = False
        rows[3]["version"] = "B"
        self.assertEqual(experiment.revisit(rows)["net"], 0)
        self.assertEqual(experiment.revisit(rows[1:])["clean"], 0)

    def test_reserve_protected_pools_and_defaults(self):
        experiment.check_seeds(experiment.REPLICATION)
        for s in (experiment.SPLIT_SEEDS["holdout"][0], experiment.SPLIT_SEEDS["fresh"][0]):
            with self.assertRaises(ValueError):
                experiment.check_seeds([s])
        with self.assertRaises(ValueError):
            experiment.check_seeds([9401] * 2)
        with self.assertRaises(ValueError):
            ValueConfig(min_support=9)

    def test_fixed_horizon_does_not_stop_at_hidden_goal(self):
        ep = self.episodes[7]
        d = self.agent.decide(self.history(7))
        env = stream.ContinualRobotEnvWrapper()
        with patch.object(env, "step_physics", wraps=env.step_physics) as step:
            a, b = [fixed_push(env, ep, self.agent.servo(d), mirror=invert) for invert in (False, True)]
            self.assertEqual(step.call_count, 2 * env.max_steps)
        self.assertEqual(a["trajectory"], b["trajectory"])
        self.assertNotEqual(a["success"], b["success"])

    def test_unrewarded_learner_cannot_observe_which_event_rule_is_active(self):
        episodes = [replace(self.episodes[i], episode_idx=i, phase_name=name)
                    for i, name in enumerate(mirror_study.EVENTS)]
        # Even if the scoring rule is inverted after staging the learner
        # must see the exact same trajectories, with no termination cue.
        left, right = [mirror_study._roll(413, self.base, self.demos, episodes, "no_reward", rev)
                       for rev in (False, True)]
        for a, b in zip(left, right, strict=True):
            self.assertEqual(a["trajectory"], b["trajectory"])
            self.assertEqual(a["side"], b["side"])
            self.assertEqual((a["steps"], b["steps"]), (65, 65))
            self.assertNotEqual(a["success"], b["success"])

    def test_probe_intervention_leaves_history_and_source_unchanged(self):
        h = self.history(0)
        rebuilt = ProbeControl.substitute(h.trace, self.base)
        torch.testing.assert_close(rebuilt.probes, h.trace.probes)
        neutral = ProbeControl.substitute(h.trace, None)
        for block in neutral.probes.chunk(5, dim=-1):
            torch.testing.assert_close(block, h.trace.probes.chunk(5, dim=-1)[0])
        self.assertIs(h.trace.mem, neutral.mem)
        self.assertFalse(torch.equal(h.trace.probes, neutral.probes))

    def test_causal_motor_probe_hides_cues_and_uses_pre_step_predictions(self):
        ep = self.episodes[2]
        flow = self.agent.geometry.nominal
        a, b = (ActuatorProbe("jepa", 1) for _ in range(2))
        state = ep.obs_seq[-1].copy()
        perturbed = state.copy()
        perturbed[23:] = 100.
        with self.assertRaises(RuntimeError):
            a.resolve(self.base, state)
        action = a.start(self.base, flow, state)
        np.testing.assert_array_equal(action, b.start(self.base, flow, perturbed))
        torch.testing.assert_close(a.forecast, b.forecast)
        self.assertEqual(a.sign, 0)
        with self.assertRaises(RuntimeError):
            a.start(self.base, flow, state)
        with patch.object(self.base, "predict_next", side_effect=AssertionError("lookahead")):
            self.assertEqual(a.resolve(self.base, state), b.resolve(self.base, perturbed))
            self.assertEqual(a.errors, b.errors)
        with self.assertRaises(RuntimeError):
            a.resolve(self.base, state)

    def test_actuation_pays_one_step_and_does_not_reveal_hidden_sign(self):
        policy = OutcomePushController(self.base, self.demos, align=True, actuator="jepa", check_velocity=False)
        env = stream.ContinualRobotEnvWrapper()
        ep = self.episodes[3]
        policy.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
        with patch.object(env, "expert_action", side_effect=AssertionError("target oracle")):
            factual = actuation._live(env, actuation._intervene(ep, -1), policy)
            pair = {name: {k: actuation._branch(env, actuation._intervene(ep, sign), k, policy.agent, self.base)
                           for k in actuation.ARMS}
                    for name, sign in (("normal", 1), ("reversed", -1))}
        actuation._validate_pair(pair, factual["score"], "reversed")
        self.assertEqual(pair["normal"]["velocity"]["chosen"], 1)
        self.assertEqual(pair["reversed"]["velocity"]["chosen"], -1)
        self.assertNotEqual(pair["normal"]["velocity"]["successor"], pair["reversed"]["velocity"]["successor"])
        self.assertEqual(len(factual["commands"]), factual["score"]["steps"])
        self.assertLessEqual(factual["score"]["steps"], 65)
        self.assertEqual(policy.agent.interactions, 0)
        x = factual["states"]
        policy.observe_episode_end(x[:-1], factual["commands"], x[1:], success=factual["score"]["success"])
        self.assertEqual(policy.agent.interactions, 1)

    def test_effect_fit_depends_on_body_and_source_commands_only(self):
        a = LatentActionFit.fit(self.base, self.demos, "effect")
        altered = []
        for demo in self.demos:
            x = demo.observations.copy()
            x[:, 23:] *= -1
            altered.append(replace(demo, observations=x, prefix=-demo.prefix, goal_obs=-demo.goal_obs))
        b = LatentActionFit.fit(self.base, altered, "effect")
        torch.testing.assert_close(a.weights, b.weights)
        d = self.base.cfg.latent_dim
        self.assertEqual(tuple(a.weights.shape), (2 * d + 1, d))
        with self.assertRaises(ValueError):
            ActuatorProbe("inverse", 1, a)
        with patch.object(self.base, "predict_next", side_effect=AssertionError("forward model")):
            inv = LatentActionFit.fit(self.base, self.demos, "inverse")
            probe = ActuatorProbe("inverse", 1, inv)
            probe.start(self.base, self.agent.geometry.nominal, self.demos[0].observations[0])
            self.assertIn(probe.resolve(self.base, self.demos[0].observations[1]), (-1, 1))

    def test_velocity_veto_corrects_an_inconsistent_latent_decision(self):
        flow = self.agent.geometry.nominal
        state = self.episodes[1].obs_seq[-1]
        p = ActuatorProbe("jepa", 1, check_velocity=True)
        action = p.start(self.base, flow, state)
        nxt = state.copy()
        nxt[2:4] = .5 * flow.predict(2 * state[2:4], -action)
        # Force a spurious low latent error on the non-reversed hypothesis.
        p.forecast = torch.stack((torch.zeros(self.base.cfg.latent_dim), torch.ones(self.base.cfg.latent_dim)))
        with patch.object(self.base, "encode", return_value=(None, p.forecast[0:1])):
            self.assertEqual(p.resolve(self.base, nxt), -1)
        self.assertEqual(p.proposed, 1)
        self.assertLess(p.velocity_errors[1], p.velocity_errors[0])

    def test_verified_probe_does_not_enter_a_noisy_episode(self):
        control = OutcomePushController(self.base, self.demos, align=True, actuator="effect")
        ep = self.episodes[2]
        x = ep.obs_seq.copy()
        x[:, 7:9] = 1.
        control.reset_episode(ep.goal_obs, pre_obs_seq=x, pre_act_seq=ep.hist_actions)
        self.assertEqual(control.get_state_summary()["probe_mode"], "none")
        self.assertEqual(control.get_state_summary()["last_operation"], "filtered")
        np.testing.assert_array_equal(control.act(x[-1], 0, ep.prev_action),
                                      control._servo.action(control._observer.estimate))

    def test_live_adapter_uses_no_distance_or_expert_and_enforces_order(self):
        control = OutcomePushController(self.base, self.demos)
        self.assertIsInstance(control, stream.ContinualStreamAgent)
        ep = self.episodes[3]
        env = stream.ContinualRobotEnvWrapper()
        obs, mem = experiment.reset(env, ep)
        control.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
        a = control.act(obs, 0, ep.prev_action)
        with self.assertRaises(RuntimeError):
            control.act(obs, 0, ep.prev_action)
        nxt, info = env.step_physics(a, mem_4d=mem)
        with self.assertRaises(ValueError):
            control.observe_transition(obs, a, nxt, {"reached": True})
        control.observe_transition(obs, a, nxt, info)
        with self.assertRaises(RuntimeError):
            control.observe_transition(obs, a, nxt, info)
        oracle = unittest.mock.Mock(side_effect=AssertionError("forbidden"))
        state = control.observe_episode_end(obs[None], a[None], nxt[None], success=False,
                                            final_dist=float("nan"), feedback_oracle=oracle)
        self.assertEqual(state["last_operation"], "source")
        oracle.assert_not_called()
        self.assertEqual(control.agent.interactions, 1)

    def test_filtered_controller_is_causal_and_cannot_write_rule(self):
        control = OutcomePushController(self.base, self.demos)
        ep = self.episodes[5]
        x = ep.obs_seq.copy()
        x[:, 7:9] = 1.  # No identifiable quiet-object segment.
        control.reset_episode(ep.goal_obs, pre_obs_seq=x, pre_act_seq=ep.hist_actions)
        self.assertEqual(control.get_state_summary()["last_operation"], "filtered")
        start = np.median(np.stack([d.observations[0] for d in self.demos]), axis=0)
        before = control._observer.estimate
        np.testing.assert_array_equal(start, before)
        obs = x[-1]
        a = control.act(obs, 0, ep.prev_action)
        np.testing.assert_array_equal(a, control._servo.action(start))
        control.observe_transition(obs, a, obs, {"contact_violation": False, "pusher_cube_contact": True})
        np.testing.assert_array_equal(before, start)
        after = control._observer.estimate
        self.assertFalse(np.array_equal(after, before))
        self.assertAlmostEqual(float(np.linalg.norm(after[:2] - after[4:6])),
                               control.agent.geometry.stand_off, places=5)
        self.assertEqual(control._servo.impacts, 1)
        state = control.observe_episode_end(obs[None], a[None], obs[None], success=True)
        self.assertIsNone(control._observer)
        self.assertTrue(state["noise_rejected_this_episode"])
        self.assertEqual(control.agent.contexts[0].parent.log_odds, 1.25)
        self.assertFalse(control.agent.contexts[0].recent)
        control.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
        self.assertEqual(control.get_state_summary()["last_operation"], "source")
        self.assertIsNone(control._observer)

    def test_unfiltered_control_preserves_the_primary_action_on_bad_flow(self):
        control = OutcomePushController(self.base, self.demos, filter_unreliable=False)
        ep = self.episodes[6]
        x = ep.obs_seq.copy()
        x[:, 7:9] = 1.
        control.reset_episode(ep.goal_obs, pre_obs_seq=x, pre_act_seq=ep.hist_actions)
        self.assertIsNone(control._observer)
        self.assertTrue(control.get_state_summary()["noise_rejected_this_episode"])
        before = self.agent.decide(self.agent.encode(x, ep.hist_actions, ep.goal_obs))
        expected = self.agent.servo(before).action(x[-1])
        np.testing.assert_array_equal(control.act(x[-1], 0, ep.prev_action), expected)


class TestStudyStatistics(unittest.TestCase):
    def test_two_sided_sign_flips_include_ties(self):
        paired = validation.paired
        self.assertAlmostEqual(paired([1.] * 4, [0.] * 4)["p_two"], .125)
        self.assertAlmostEqual(paired([1., 1., 0.], [0.] * 3)["p_two"], .5)
        self.assertEqual(paired([1., 1.], [1., 1.])["p_two"], 1.)
        np.testing.assert_allclose(validation.holm([.023, .02, .001, .5]), [.06, .06, .004, .5])
        with self.assertRaises(ValueError):
            paired([1., 1.], [1.])

    def test_macro_scores_include_inactive_episodes(self):
        rows = [dict(phase="D", success=True, ring_id=1, replay={"off_success": False}),
                dict(phase="D", success=True, ring_id=0), dict(phase="E", success=False, ring_id=0)]
        data = {"records": [{"arms": {"full": {"rows": rows}}}]}
        self.assertEqual(validation.seed_scores(data, "D E", "full"), [.5])
        self.assertEqual(validation.seed_scores(data, "D E", "disabled"), [.25])

    def test_rejects_early_active_branches(self):
        result = {"backbone_unchanged": True, "trials": [
            dict(proposed_after=1, future=[dict(episode=1)], status="accepted")]}
        with self.assertRaisesRegex(ValueError, "future split"):
            validation._validate_branch([{}], result, detailed=False)


if __name__ == "__main__":
    unittest.main()


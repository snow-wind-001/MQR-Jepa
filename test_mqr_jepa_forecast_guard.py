"""Network-free checks for goal-confounded corrections and the paired renderer audit."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from analysis.mqr_jepa_forecast_guard import count
from analysis.mqr_jepa_goal_residual import auc, fit, geometry
from analysis.mqr_jepa_guard_live import decisions
from analysis.mqr_jepa_reacher_conditioning import errors
from analysis.mqr_jepa_reacher_sensitivity import interaction
from experiments.mqr_jepa_guard_live import held_out
from mqr.jepa.forecast_controls import ControlConfig, ForecastControlMixin
from mqr.jepa.forecast_guard import MODES, ForecastGuardMixin, GuardConfig, supported
from mqr.jepa.intact_progress import ProgressMixin
import test_mqr_jepa_intact_ring as fixture


class GuardGeometryTests(unittest.TestCase):
    def test_gate_requires_strict_inequality_and_not_merely_displacement(self):
        p = torch.tensor([[0., 0.], [1., 0.], [1.001, 0.], [2., 0.], [2., 0.]], dtype=torch.float64)
        q = torch.tensor([[2., 0.]]*4+[[0., 0.]], dtype=torch.float64)
        g = torch.zeros_like(p)
        self.assertEqual(supported(p, q, g).ravel().tolist(), [False, False, True, True, False])
        self.assertTrue(torch.equal(supported(p, q, g), supported(2.*p+3., 2.*q+3., 2.*g+3.)))
        for x in (p[:2], p.float(), p*torch.nan, p*torch.inf, p.to(torch.int64)):
            with self.assertRaises(ValueError):
                supported(x, q, g)
        with self.assertRaises(ValueError):
            GuardConfig("progress_ring")

    def test_goal_prediction_equals_negative_goal_displacement(self):
        rng = np.random.default_rng(8644)
        first = rng.normal(size=(7, 8))
        first[-1] = first[1]
        info, target = geometry(first, first[0]+3., first[1])
        self.assertAlmostEqual(info["cosine"], 1.)
        self.assertAlmostEqual(info["goal_error"]["delta"], 0.)
        self.assertEqual(info["forecast_to_goal"], 0.)
        self.assertTrue(np.isfinite(target).all())
        with self.assertRaises(ValueError):
            geometry(first, first[0], first[1]+1.)

    def test_unobserved_early_slots_keep_full_denominator(self):
        rows = [dict(gate=True, direct=a, ring=b, innovation=e, forecast_to_goal=2.)
                for a, b, e in ((1, 0, 3.), (0, 1, 1.), (0, 1, 2.))]
        counts = count(rows, 7)
        self.assertEqual([counts[k] for k in ("n", "early", "direct", "ring", "guarded")], [7, 4, 5, 6, 6])
        self.assertEqual([counts[k] for k in ("admitted", "rescued", "avoided", "missed")], [1]*4)
        rows[0]["gate"] = False
        with self.assertRaises(ValueError):
            count(rows, 7)

    def test_rank_and_logistic_calibration_are_held_out(self):
        y = np.array([0, 1, 0, 1])
        self.assertIsNone(auc(y, np.ones_like(y)))
        self.assertEqual(auc(y, y), 1.)
        self.assertEqual(auc(1.-y, y), 0.)
        self.assertEqual(auc(np.ones_like(y), y), .5)
        self.assertEqual(auc(np.array([1, 1, 0, 2]), y), .875)
        x = y[:, None].astype(float)
        p, a = fit(x, y, x)
        _, b = fit(x, y, x*1.e7)
        self.assertEqual(a, b)
        self.assertTrue((p[y == 1] > .5).all())
        self.assertAlmostEqual(float(np.mean(p)), .5, places=11)

    def test_paired_renderer_effect_does_not_confuse_the_two_gains(self):
        y = np.array([1, 0]*3)
        seeds = np.repeat([0, 42, 3072], 2)
        starts = np.tile([[9, 21], [9, 41]], (3, 1))
        values = interaction(starts, seeds, 1-y, y, np.ones_like(y), np.zeros_like(y))
        self.assertEqual(values["count"], 6)
        self.assertEqual(values["sources"], 1)
        self.assertEqual(values["conditional_percentiles"], [1., 1.])
        self.assertEqual(values["training_sign_flip_p_two"], .25)
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            interaction(starts, np.zeros(6), y, y, y, y)

    def test_reacher_diagnostic_uses_one_real_target(self):
        x = np.array([[1., 2.], [2., 1.], [3., 3.]])
        hypotheses = dict(executed=x+1., persistence=x-1., swapped=x+2.)
        result = errors(hypotheses, x, x+5.)
        self.assertEqual(result["hypotheses"]["swapped"]["executed_better"], 3)
        self.assertEqual(result["hypotheses"]["persistence"]["equal"], 3)
        self.assertEqual(result["native_mse"], [25.]*3)
        with self.assertRaises(ValueError):
            errors(hypotheses, x[1:], x[1:])

    def test_fresh_groups_do_not_reuse_trajectories_or_scale_on_test(self):
        lengths = np.full(1100, 56)
        lengths[::5] = 25
        banned = set(range(90))
        for task, n in (("pusht", 600), ("reacher", 300)):
            design = held_out(task, lengths, list(range(1000)), banned)
            self.assertEqual(design, held_out(task, lengths, list(range(1000)), banned))
            test = {k for cell in design.values() for k in cell["test"]}
            self.assertEqual(len(test), n)
            self.assertTrue(all(i not in banned and lengths[i] > 25 for i in test))
            train = next(iter(design.values()))["train"]
            filtered = held_out(task, lengths, list(range(1000)), banned, frozenset(train[:8]))
            for draw, split in filtered.items():
                self.assertEqual(split["test"], design[draw]["test"])
                self.assertEqual(split["train"], train[8:])
            with self.assertRaisesRegex(ValueError, "CLEAR diagnostic"):
                held_out(task, lengths, list(range(1000)), banned, frozenset(test))
            for split in design.values():
                self.assertEqual(split["train"], train)
                self.assertFalse(set(split["train"]) & (test | banned))
                self.assertEqual(sorted(sum(split.values(), [])), list(range(1100)))


class GuardControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.DirectContractTests.setUpClass()
        cls.original = fixture.DirectContractTests.direct
        cls.protected = type("Protected", (ForecastGuardMixin, cls.original), {})
        cls.progress = type("Progress", (ProgressMixin, cls.original), {})
        cls.control = type("Control", (ForecastControlMixin, cls.original), {})

    def test_controls_replace_only_the_registered_term(self):
        from unittest.mock import patch

        class Slow(fixture._Predictor):
            def forward(self, x, a):
                return .99*x + .04*a

        torch.manual_seed(9253)
        arguments = dict(encoder=fixture._Encoder(), action_encoder=nn.Identity(),
                         predictor=Slow(), intent_actor=fixture._Actor())
        start = {k: torch.randn(4, 1, 8) for k in ("pixels", "goal", "action")}
        start["_ring_slot"] = torch.arange(4)
        direct = self.original(**arguments).eval()
        actions = direct.get_action(start, 5)
        second = {k: v.clone() for k, v in start.items()}
        second["pixels"][0, :, 3] += .5
        second["pixels"][1, :, 2] -= .7
        second["pixels"][2] += 10.
        second["pixels"][3] = start["goal"][3]
        second["action"] = actions[:, -1:]
        reports = {}
        for mode in (*MODES, "guard_static", "guard_goal_error"):
            controller = (self.control if mode not in MODES else self.protected)(**arguments).eval()
            controller.reset_ring((ControlConfig if mode not in MODES else GuardConfig)(mode))
            steps = []
            step = controller.rollout_one_step

            def record(*args, **kwargs):
                result = step(*args, **kwargs)
                steps.append(result[0][:, -1].numpy())
                return result

            with patch.object(controller, "rollout_one_step", side_effect=record):
                self.assertTrue(torch.equal(controller.get_action(start, 5), actions))
            controller.get_action(second, 5)
            info = controller.ring_log[-1]
            reports[mode] = info
            paths = np.stack([start["pixels"][:, 0].numpy(), start["goal"][:, 0].numpy(), *steps], 1)
            for i in range(4):
                trace = np.array(info["rotation_trace"])[:, :, i].copy()
                current = np.vstack([second["pixels"][i, 0].numpy(), paths[i, 1], trace[:, 3]])
                estimate = decisions(paths[i].astype(float), current, trace, mode)
                self.assertEqual(estimate["admitted"], info["admitted"][i])
                self.assertAlmostEqual(estimate["angle"], info["rotation_angle"][i], places=5)
                if not estimate["admitted"]:
                    corrupt = current.copy()
                    corrupt[-1, 0] += .1
                    with self.assertRaisesRegex(ValueError, "Closed branch"):
                        decisions(paths[i].astype(float), corrupt, trace, mode)
                trace[1, 3, 0] -= .5
                with self.assertRaisesRegex(ValueError, "Different intent"):
                    decisions(paths[i].astype(float), current, trace, mode)
        self.assertTrue(any(reports["guard_ring"]["admitted"]))
        self.assertEqual(reports["guard_ring"]["admitted"], reports["guard_goal_error"]["admitted"])
        # Both angles can reach the same cap. The oriented planes still differ.
        self.assertFalse(np.allclose(reports["guard_ring"]["rotation_trace"][0][1],
                                     reports["guard_goal_error"]["rotation_trace"][0][1]))

    def test_guarded_controller_issues_exact_selected_branch_for_each_survivor(self):
        class Slow(fixture._Predictor):
            def forward(self, x, a):
                return x + .02*a

        torch.manual_seed(49281)
        parts = dict(encoder=fixture._Encoder(), action_encoder=nn.Identity(),
                     predictor=Slow(), intent_actor=fixture._Actor())
        direct, policy, other = [model(**parts).eval() for model in (self.original, self.protected, self.progress)]
        start = {k: torch.randn(6, 1, 8) for k in ("pixels", "goal", "action")}
        start["_ring_slot"] = torch.arange(6)
        first = direct.get_action(start, 5)
        slots = [5, 2, 0]
        actual = {k: v[slots].clone() for k, v in start.items()}
        actual["action"] = first[slots, -1:]
        actual["pixels"][0, :, 1] += .15
        actual["pixels"][1] += 20.
        actual["pixels"][2] = actual["goal"][2]
        actual["state"] = torch.full_like(actual["pixels"], torch.nan)
        actual["reward"] = torch.tensor([1., 0., 0.])
        baseline = direct.get_action(actual, 5)
        for mode in MODES:
            cfg = GuardConfig(mode)
            policy.reset_ring(cfg)
            other.reset_ring(cfg.progress())
            for agent in (policy, other):
                self.assertTrue(torch.equal(agent.get_action(start, 5), first))
            protected, candidate = policy.get_action(actual, 5), other.get_action(actual, 5)
            log = policy.ring_log[1]
            self.assertEqual(log["slots"], slots)
            self.assertEqual(log["eligible"], [True, True, False])
            self.assertEqual(log["admitted"], [True, False, False])
            self.assertEqual(log["forecast_bytes"], other.ring_log[1]["forecast_bytes"])
            self.assertEqual(log["forward_calls"], 5)
            self.assertTrue(torch.equal(protected[:1], candidate[:1]))
            self.assertTrue(torch.equal(protected[1:], baseline[1:]))
            self.assertFalse(torch.equal(protected[:1], baseline[:1]))
            self.assertFalse(torch.equal(candidate[1], baseline[1]))
            with self.assertRaises(ValueError):
                policy.get_action(actual, 5)


if __name__ == "__main__":
    unittest.main()

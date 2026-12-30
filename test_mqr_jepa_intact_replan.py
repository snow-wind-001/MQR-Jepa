"""Offline tests for one-shot, slot-local INTACT intent correction."""
from __future__ import annotations

from dataclasses import asdict
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis.mqr_jepa_intact_replan import axis, reconstruct
from experiments import mqr_jepa_intact_replan as runner
from mqr.jepa import intact_ring as base
from mqr.jepa.intact_replan import IntentGain, MODES, ReplanConfig, ReplanMixin
import test_mqr_jepa_intact_ring as fixtures


class IntentGainTests(unittest.TestCase):
    def test_feedback_and_independent_five_step_reconstruction(self):
        torch.manual_seed(933)
        first = torch.randn(11, 7, 15, dtype=torch.float64)
        second = torch.randn_like(first)
        second[:, 1] = first[:, 1]
        v = torch.randn(11, 5, 15, dtype=first.dtype)
        for mode in MODES:
            with self.subTest(mode=mode):
                cfg = ReplanConfig(mode)
                trace = base.PlanTrace.start(first[:, 0], first[:, 0, :2])
                memory = base.PathMemory.start(first[:, 0], first[:, 1], 5)
                for j, step in enumerate(first[:, 2:].unbind(1)):
                    memory.write_block(step - trace.endpoint, cfg.write_mode, j, 5)
                    trace.write(step, step[:, :2], 5, cfg.write_mode)
                gain = IntentGain.from_feedback(cfg, trace, memory, second[:, 0], second[:, 1])
                self.assertTrue((gain.agreement >= 0).all() and (gain.agreement <= 1).all())
                self.assertEqual(gain.nbytes(), 11 * 16 * 8)
                result = torch.stack([gain.apply(step, cfg) for step in v.unbind(1)], dim=1)
                self.assertTrue(((result - v).norm(dim=2) <= cfg.gain * v.norm(dim=2) + 1e-12).all())
                for k, (a, b, intent) in enumerate(zip(first.numpy(), second.numpy(), v.numpy())):
                    c, corrected = reconstruct(a, b, intent, asdict(cfg))
                    self.assertAlmostEqual(float(gain.agreement[k, 0]), c, places=12)
                    np.testing.assert_allclose(gain.axis[k].numpy(), axis(a, mode), atol=1e-12)
                    np.testing.assert_allclose(result[k].numpy(), corrected, atol=1e-12)

    def test_zero_error_no_direction_goal_reached_and_fixed_gain(self):
        x, y = torch.eye(2).split(1)
        trace = base.PlanTrace.start(x, x)
        memory = base.PathMemory.start(x, y, 5)
        ring, fixed = ReplanConfig("replan_ring"), ReplanConfig("replan_fixed")
        zero = IntentGain.from_feedback(ring, trace, memory, y, x)
        self.assertEqual(zero.agreement.item(), 1.)
        torch.testing.assert_close(zero.apply(x, ring), x, atol=0., rtol=0.)
        memory.write(x, ring.write_mode)
        no_error = IntentGain.from_feedback(ring, trace, memory, x, y)
        full = IntentGain.from_feedback(fixed, trace, memory, x, y)
        torch.testing.assert_close(no_error.axis, full.axis)
        self.assertEqual(no_error.agreement.item(), 0.)
        self.assertEqual(full.agreement.item(), 1.)
        torch.testing.assert_close(full.apply(x, fixed), 1.5*x)
        for cfg in (ring, fixed):
            self.assertEqual(IntentGain.from_feedback(cfg, trace, memory, y, y).agreement.item(), 0.)
            self.assertEqual(IntentGain.from_feedback(cfg, trace, memory, x, x).agreement.item(), 0.)
        self.assertEqual(IntentGain.from_feedback(ring, trace, memory, y, 2*y-x).agreement.item(), 0.)
        with self.assertRaises(ValueError):
            full.apply(torch.cat([x, y]), fixed)
        with self.assertRaises(ValueError):
            IntentGain.from_feedback(ring, trace, memory, y, x*float("nan"))

    def test_temporary_registration_restores_both_classes_on_exception(self):
        old_modes = runner.e1.MODES
        original = base.RingConfig, base.DirectRingMixin

        def failing(*args):
            self.assertIs(base.RingConfig, runner.config)
            self.assertIs(base.DirectRingMixin, ReplanMixin)
            raise RuntimeError("simulated interruption")

        with patch.object(runner.e1, "run_cell", failing):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                with runner.registered():
                    self.assertEqual(runner.e1.MODES, old_modes + MODES)
                    runner.e1.run_cell(None, None, "cube", 42, 32171, "replan_ring")
            self.assertIs(runner.e1.run_cell, failing)
        self.assertEqual((base.RingConfig, base.DirectRingMixin), original)
        self.assertEqual(runner.e1.MODES, old_modes)


class ReplanDirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DirectContractTests.setUpClass()
        cls.direct = fixtures.DirectContractTests.direct

        class Adapter(ReplanMixin, cls.direct):
            pass

        cls.adapter = Adapter

    def setUp(self):
        torch.manual_seed(408)
        deps = dict(encoder=fixtures._Encoder(), predictor=fixtures._Predictor(),
                    action_encoder=nn.Identity(), intent_actor=fixtures._Actor())
        self.original = self.direct(**deps).eval()
        self.ring = self.adapter(**deps).eval()
        self.data = {k: torch.randn(4, 1, 8) for k in ("pixels", "goal", "action")}
        self.data["_ring_slot"] = torch.arange(4)
        self.first = self.original.get_action(self.data, horizon=5)
        self.after = {**self.data, "pixels": self.data["pixels"] + 1.25, "action": self.first[:, -1:]}
        self.second = self.original.get_action(self.after, horizon=5)

    def test_first_plan_exact_second_feedback_with_reordered_slots_and_reset(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                cfg = ReplanConfig(mode)
                self.ring.reset_ring(cfg)
                first = self.ring.get_action({**self.data, "state": float("nan")}, horizon=5)
                torch.testing.assert_close(first, self.first, atol=0., rtol=0.)
                self.assertNotIn("agreement", self.ring.ring_log[0])
                second = self.ring.get_action(self.after, horizon=5)
                self.assertFalse(torch.equal(self.second, second))
                self.assertEqual([x["forward_calls"] for x in self.ring.ring_log], [5, 5])
                self.assertEqual([x["online_updates"] for x in self.ring.ring_log], [0, 4])
                self.assertEqual(self.ring.ring_log[1]["incremental_gain_bytes"], 4*9*4)
                self.assertIsNone(self.ring._gain)
                with self.assertRaisesRegex(ValueError, "budget"):
                    self.ring.get_action(self.after, horizon=5)
                self.ring.reset_ring(cfg)
                self.ring.get_action(self.data, horizon=5)
                ids = [3, 0]
                subset = self.ring.get_action({k: t[ids] for k, t in self.after.items()}, horizon=5)
                torch.testing.assert_close(subset, second[ids], atol=2e-5, rtol=2e-5)
                self.ring.reset_ring(ReplanConfig(mode, gain=0.))
                self.ring.get_action(self.data, horizon=5)
                torch.testing.assert_close(self.ring.get_action(self.after, horizon=5),
                                           self.second, atol=0., rtol=0.)

    def test_incomplete_horizon_and_mismatched_execution_rejected(self):
        self.ring.reset_ring(ReplanConfig("replan_ring"))
        with self.assertRaisesRegex(ValueError, "budget"):
            self.ring.get_action(self.data, horizon=4)
        self.ring.get_action(self.data, horizon=5)
        with self.assertRaisesRegex(RuntimeError, "executed"):
            self.ring.get_action({**self.after, "action": self.after["action"] + .02}, horizon=5)
        self.assertEqual(len(self.ring.ring_log), 1)


if __name__ == "__main__":
    unittest.main()

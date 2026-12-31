"""Synthetic prequential execution and checkpoint tests, without simulation or recorded data."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from mqr.jepa.frame_controller import DirectPlan, FrameController, alternatives, _checksum
from mqr.jepa.return_memory import ReturnMemory


class FrameControllerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)
        self.rng = np.random.default_rng(9821)
        self.scale = np.array([[.1345, -.75], [3.12671, .44]])
        self.models = [ReturnMemory("ring", 2).double().eval() for _ in range(3)]

    def build(self, **kwargs):
        return FrameController(self.models, self.scale, "v1", device="cpu", **kwargs)

    def sample(self, n=6, d=2):
        def x(*shape):
            return self.rng.normal(size=(n, *shape)).astype("float32")
        return DirectPlan(x(192), x(192), x(5, 192), x(5, d*5), x(5, d))

    def pair(self, ctrl, order=None):
        n = ctrl.batch
        first = ctrl.issue(n, self.sample())
        slots = np.array([1, 2, 5]) if order is None else order
        second = replace(self.sample(len(slots)), history=first.commands[slots, -5:].copy())
        return first, slots, second

    def self_same(self, a, b):
        for key in ("identity", "rule", "checksum"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(set(a["matrices"]), set(b["matrices"]))
        for key in a["matrices"]:
            self.assertTrue(torch.equal(a["matrices"][key], b["matrices"][key]))

    def test_nominal_and_changes(self):
        for d in (2, 5):
            blocks = self.sample(12, d).blocks
            options = alternatives(blocks)
            np.testing.assert_array_equal(options[:, 0], blocks)
            change = (options.astype(float)-blocks[:, None]).reshape(12, 5, 25, d)
            self.assertLessEqual(np.linalg.norm(change, axis=-1).max(), .120001)
            for i in (1, 3):
                np.testing.assert_allclose(change[:, i], -change[:, i+1], rtol=0., atol=3.e-7)
            np.testing.assert_allclose(change[:, 3].sum(1), 0., atol=1.e-6)

    def test_wrong_step_and_missing_slot(self):
        ctrl = self.build()
        with self.assertRaises(ValueError):
            ctrl.issue(1, self.sample())
        first, slots, second = self.pair(ctrl)
        for bad in (np.array([0, 0, 1]), np.array([1, 0, 2]), np.array([1, 2, 6]),
                    np.array([1, 2, -1]), np.array([1, 2, 5], dtype=float)):
            with self.assertRaises(ValueError):
                ctrl.replan(0, bad, second, receipt=first.receipt)
        for bad in (None, replace(second, history=first.commands[slots, :5]),
                    replace(second, path=second.path[:, :-1]), replace(second, goal=second.goal*np.nan)):
            with self.assertRaises(ValueError):
                ctrl.replan(0, slots, bad, receipt=first.receipt)
        with self.assertRaises(ValueError):
            ctrl.issue(0, self.sample())
        ctrl.replan(0, slots, second, receipt=first.receipt)
        with self.assertRaises(ValueError):
            ctrl.replan(0, slots, second, receipt=first.receipt)

    def test_selected_only_and_atomic_order(self):
        ctrl = self.build()
        first, live, x = self.pair(ctrl)
        second = ctrl.replan(0, live, x, receipt=first.receipt)
        good = np.array([True, False, True])
        for bad in (good[:2], good.astype(int), np.zeros((3, 5), bool)):
            with self.assertRaises(ValueError):
                ctrl.feedback(0, live, bad, receipt=second.receipt)
        with self.assertRaises(ValueError):
            ctrl.feedback(0, live[::-1], good, receipt=second.receipt)
        self.assertEqual(ctrl.batch, 0)
        event = ctrl.feedback(0, live, good, receipt=second.receipt)
        self.assertEqual(event["used"], 3)
        self.assertEqual(ctrl.batch, 1)
        self.assertEqual(ctrl.storage["pending"], 0)
        with self.assertRaises(ValueError):
            ctrl.feedback(0, live, good, receipt=second.receipt)

    def test_early_stop_has_no_observations(self):
        ctrl = self.build()
        empty = np.empty(0, dtype=np.int64)
        state = ctrl.state_dict()["matrices"]
        for i in range(4):
            first = ctrl.issue(i, self.sample())
            with self.assertRaises(ValueError):
                ctrl.replan(i, empty, self.sample(), receipt=first.receipt)
            out = ctrl.replan(i, empty, None, receipt=first.receipt)
            self.assertEqual(out.commands.shape, (0, 25, 2))
            self.assertEqual(ctrl.feedback(i, empty, np.empty(0, bool), receipt=out.receipt)["used"], 0)
        self.assertEqual(ctrl.capacity, (1, 1))
        for k, v in ctrl.state_dict()["matrices"].items():
            self.assertTrue(torch.equal(state[k], v))

    def test_five_axes_fallback(self):
        networks = [ReturnMemory("ring", 5).eval() for _ in range(3)]
        scale = np.stack((np.zeros(5), np.ones(5)))
        ctrl = FrameController(networks, scale, "cube", device="cpu", fallback=True)
        first = self.sample(3, 5)
        start = ctrl.issue(0, first)
        commands = start.commands
        np.testing.assert_array_equal(commands, first.blocks.reshape(3, 25, 5))
        slots = np.arange(3)
        p = replace(self.sample(3, 5), history=commands[:, -5:])
        decision = ctrl.replan(0, slots, p, receipt=start.receipt)
        np.testing.assert_array_equal(decision.commands, p.blocks.reshape(3, 25, 5))
        self.assertTrue((decision.plans.action == 0).all())

    def test_abort_does_not_teach(self):
        ctrl = self.build(mode="reserve")
        prior = ctrl.state_dict()
        for completed in (False, True):
            issued, slots, x = self.pair(ctrl)
            if completed:
                issued = ctrl.replan(0, slots, x, receipt=issued.receipt)
            self.assertGreater(ctrl.storage["pending"], 0)
            with self.assertRaises(ValueError):
                ctrl.state_dict()
            with self.assertRaises(ValueError):
                ctrl.load_state_dict(prior)
            ctrl.abort(receipt=issued.receipt)
            self.assertEqual(ctrl.storage["pending"], 0)
            self.self_same(prior, ctrl.state_dict())
            with self.assertRaises(ValueError):
                ctrl.abort(receipt=issued.receipt)

    def test_other_slots_do_not_change_retained_row(self):
        a, b = self.build(), self.build()
        x, y = self.sample(), self.sample()
        for i, t in enumerate((y.start, y.goal, y.path, y.blocks, y.history)):
            t[0] = (x.start, x.goal, x.path, x.blocks, x.history)[i][0]
        p, q = a.issue(0, x), b.issue(0, y)
        slots = np.arange(6)
        next_a = replace(self.sample(), history=p.commands[:, -5:])
        next_b = replace(next_a, history=q.commands[:, -5:])
        ca = a.replan(0, slots, next_a, receipt=p.receipt)
        cb = b.replan(0, slots, next_b, receipt=q.receipt)
        np.testing.assert_array_equal(ca.commands[0], cb.commands[0])
        self.assertTrue(torch.equal(ca.plans.scores[:, :, 0], cb.plans.scores[:, :, 0]))

    def test_untrusted_caller_and_checkpoint_resume(self):
        a, b = self.build(), self.build()
        for i in range(16):
            x = self.sample()
            old = a.issue(i, x)
            reference = b.issue(i, x)
            slots = np.arange(5)
            y = replace(self.sample(5), history=old.commands[slots, -5:])
            old.commands[:] = np.nan
            old.prediction.innovation.fill_(float("nan"))
            old.prediction.support.fill_(float("nan"))
            x.path[:] = np.nan
            r = a.replan(i, slots, y, receipt=old.receipt)
            t = b.replan(i, slots, y, receipt=reference.receipt)
            np.testing.assert_array_equal(r.commands, t.commands)
            for u, v in zip(r.plans, t.plans):
                self.assertTrue(torch.equal(u, v))
            r.commands[:] = np.nan
            r.plans.action.fill_(1)
            r.plans.scores.fill_(0.)
            success = self.rng.uniform(size=5) < .55
            self.assertEqual(a.feedback(i, slots, success, receipt=r.receipt),
                             b.feedback(i, slots, success, receipt=t.receipt))
            prior = a.state_dict()
            self.self_same(prior, b.state_dict())
            a = self.build()
            a.load_state_dict(prior)
            prior["matrices"]["vision.0.gram"].fill_(0.)
            self.self_same(a.state_dict(), b.state_dict())
            if i == 1:
                self.assertEqual(a.capacity, (1, 2))
        self.assertGreaterEqual(a.capacity[1], 2)

    def test_delayed_feedback_after_abort_retry_or_restore(self):
        a, b = self.build(), self.build()
        prior = a.state_dict()
        source = self.sample()
        x = a.issue(0, source)
        slots = np.arange(4)
        proposal = replace(self.sample(4), history=x.commands[slots, -5:])
        stale = a.replan(0, slots, proposal, receipt=x.receipt)
        a.abort(receipt=stale.receipt)
        for ctrl, plan in ((a, source), (b, source), (a, self.sample())):
            ctrl.load_state_dict(prior)
            y = ctrl.issue(0, plan)
            with self.assertRaises(ValueError):
                ctrl.replan(0, slots, proposal, receipt=x.receipt)
            p = replace(proposal, history=y.commands[slots, -5:])
            fresh = ctrl.replan(0, slots, p, receipt=y.receipt)
            if plan is source:
                np.testing.assert_array_equal(stale.commands, fresh.commands)
            self.assertNotEqual(fresh.receipt, stale.receipt)
            for invalid in (x.receipt, y.receipt, stale.receipt):
                with self.assertRaises(ValueError):
                    ctrl.feedback(0, slots, np.ones(4, bool), receipt=invalid)
                with self.assertRaises(ValueError):
                    ctrl.abort(receipt=invalid)
            ctrl.abort(receipt=fresh.receipt)
            self.self_same(prior, ctrl.state_dict())

    def test_capacity_requires_actual_evidence(self):
        for mode in ("reserve", "grow"):
            ctrl = self.build(mode=mode)
            bad = ctrl.state_dict()
            bad["rule"].update(allocated=3, depth=3)
            bad["matrices"] = self.build(mode="three").state_dict()["matrices"]
            bad["checksum"] = _checksum(bad["identity"], bad["rule"], bad["matrices"])
            with self.assertRaises(ValueError):
                ctrl.load_state_dict(bad)
        ctrl = self.build(mode="reserve")
        bad = ctrl.state_dict()
        bad["rule"].update(batches=15, total=50, trained=True, windows=4, rows=8)
        bad["checksum"] = _checksum(bad["identity"], bad["rule"], bad["matrices"])
        with self.assertRaises(ValueError):
            ctrl.load_state_dict(bad)

    def test_reject_different_model_scale_and_malformed_state(self):
        a = self.build()
        prior = a.state_dict()
        for key in ("vision.0.rhs", "value.0.gram"):
            state = a.state_dict()
            state["matrices"][key][0, 0] += .125
            with self.assertRaises(ValueError):
                a.load_state_dict(state)
        for target in (self.build(mode="one"), self.build(fallback=True),
                       FrameController(self.models, self.scale, "v2", device="cpu"),
                       FrameController(self.models, self.scale+1., "v1", device="cpu")):
            with self.assertRaises(ValueError):
                target.load_state_dict(prior)
        for k, v in (("batches", -1), ("depth", 2), ("total", 1.), ("visual", np.nan)):
            state = a.state_dict()
            state["rule"][k] = v
            with self.assertRaises(ValueError):
                a.load_state_dict(state)
        for value in (float("nan"), -1.):
            state = a.state_dict()
            state["matrices"]["vision.0.gram"][0, 0] = value
            with self.assertRaises(ValueError):
                a.load_state_dict(state)
        self.self_same(prior, a.state_dict())
        self.models[0].mean[0] += 1.
        with self.assertRaises(ValueError):
            self.build().load_state_dict(prior)


if __name__ == "__main__":
    unittest.main()

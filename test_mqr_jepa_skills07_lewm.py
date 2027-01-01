"""Offline CPU checks for cross-batch LeWM controller isolation."""
import unittest

import numpy as np

from mqr.jepa.skills07_lewm import CameraTransfer, BendReadout, ProxyAdmission


class TransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(387)
        self.args = tuple(rng.normal(size=shape).astype("f") for shape in
                          ((3, 6, 192), (3, 192), (3, 25, 2), (3, 25, 2)))
        self.image = np.zeros((3, 224, 224, 3), dtype="uint8")
        self.image[:, 102:116, 102:116, 0] = 200

    def test_delayed_feedback_and_synchrony(self):
        s = CameraTransfer()
        with self.assertRaises(RuntimeError):
            s.settle(self.image)
        plans = s.plan(*self.args)
        np.testing.assert_array_equal(plans["ring"], plans["frozen"])
        with self.assertRaises(RuntimeError):
            s.plan(*self.args)
        s.observe(self.image)
        self.assertEqual(s.learners["ring"].count, 0)
        s.settle(self.image)
        self.assertEqual(s.learners["ring"].count, 3)
        with self.assertRaises(RuntimeError):
            s.settle(self.image)
        new = s.plan(*self.args)
        self.assertGreater(np.abs(plans["ring"]-new["ring"]).max(), 0.)
        np.testing.assert_array_equal(new["frozen"], plans["frozen"])
        for plan in new.values():
            np.testing.assert_array_equal(plan[:, 5:], self.args[-1][:, 5:])
            self.assertLess(np.linalg.norm(plan-self.args[-1], axis=2).max(), .120001)

    def test_invisible_feedback_never_updates(self):
        s = CameraTransfer()
        s.plan(*self.args)
        s.settle(np.zeros_like(self.image))
        for entry in s.learners.values():
            self.assertEqual(entry.count, 0)
            self.assertFalse(entry.rhs.any())

    def test_noncommuting_history_and_no_between_slot_features(self):
        s = CameraTransfer()
        path, measured, issued, queue = self.args
        before = s.features(path, measured, issued)
        swap = issued.reshape(3, 5, 5, 2)[:, ::-1].reshape(3, 25, 2)
        after = s.features(path, measured, swap)
        np.testing.assert_array_equal(after["endpoint"], before["endpoint"])
        self.assertGreater(np.abs(after["ring"]-before["ring"]).max(), 1.e-5)
        np.testing.assert_allclose(np.linalg.norm(after["ring"][:, -16:], axis=1), 1., atol=2.e-6)
        measured[2] = 0
        issued[2] = 1
        np.testing.assert_array_equal(s.features(path, measured, issued)["ring"][:2],
                                      before["ring"][:2])

    def test_invalid_feedback_rejected_before_mutation(self):
        r = BendReadout(3)
        with self.assertRaises(ValueError):
            r.update(np.ones((4, 3)), np.full(4, np.nan))
        self.assertEqual(r.count, 0)
        np.testing.assert_array_equal(r.gram, np.eye(3))

    def test_invalid_state_fails_before_command(self):
        self.args[0][0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            CameraTransfer().plan(*self.args)


class ProxyAdmissionTests(unittest.TestCase):
    @staticmethod
    def batch(n=12):
        x = np.zeros((n, 209))
        x[:, 192:194] = 1.
        return x, np.zeros((n, 5, 202), dtype=np.float32), np.zeros(n)

    def test_large_parallel_batch_cannot_fit_and_validate_itself(self):
        local = ProxyAdmission()
        batch = self.batch()
        target, ok = np.full(12, .5), np.ones(12, bool)
        for expected in ("trial", "grow"):
            plans, stats = local.plan(*batch)
            for name, values in plans.items():
                np.testing.assert_array_equal(values, batch[-1])
                self.assertEqual(stats[name]["applied"], 0)
            with self.assertRaises(RuntimeError):
                local.plan(*batch)
            local.settle(target, ok)
            self.assertEqual(local.gate.regions[0].status, expected)
        self.assertEqual(local.events[-1]["limited"], "readout")
        self.assertEqual([e["batch"] for e in local.events], [0, 1])
        self.assertIsNone(local.limited[0][0])
        self.assertIsNotNone(local.dynamic[0][0])
        plans, stats = local.plan(*batch)
        self.assertTrue(np.all(plans["dynamic"] > plans["readout_only"]))
        self.assertEqual(stats["dynamic"]["grown"], 12)
        self.assertEqual(stats["readout_only"]["grown"], 0)

    def test_invalid_proxies_do_not_enter_support_or_validation(self):
        local = ProxyAdmission()
        local.plan(*self.batch())
        local.settle(np.full(12, np.nan), np.zeros(12, bool))
        self.assertFalse(local.gate.regions)
        target = np.full(12, np.nan)
        target[::2] = .3
        local.plan(*self.batch())
        with self.assertRaises(ValueError):
            local.settle(target, np.ones(12, bool))
        self.assertFalse(local.gate.regions)
        local.settle(target, np.isfinite(target))
        region = local.gate.regions[0]
        self.assertEqual(region.seen, 6)
        self.assertEqual(region.status, "trial")
        local.plan(*self.batch())
        local.settle(target, np.arange(12) == 0)
        self.assertEqual(len(region.validation), 1)
        self.assertEqual(region.status, "trial")

    def test_keep_on_exact_base_and_unseen_route(self):
        local = ProxyAdmission()
        for _ in range(2):
            local.plan(*self.batch())
            local.settle(np.zeros(12), np.ones(12, bool))
        self.assertEqual(local.gate.regions[0].status, "keep")
        x, tokens, base = self.batch()
        x[0, -16] = -1
        plans, stats = local.plan(x, tokens, base)
        self.assertEqual(stats["unmatched"], 1)
        self.assertFalse(local.dynamic)
        self.assertFalse(local.limited)
        np.testing.assert_array_equal(plans["dynamic"], base)


if __name__ == "__main__":
    unittest.main()

"""No renderer needed for the extra Reacher source, motor and inference tests."""
import unittest

import numpy as np

from analysis import mqr_jepa_reacher_repeat as review

native = review.native


class ReacherRepeatTests(unittest.TestCase):
    def test_unique_allocation(self):
        allowed = np.arange(190, 747)
        groups = review.run.allocation(allowed, 0)
        pilot = review.run.allocation(allowed, 1)
        episodes = np.array([v for g in groups + pilot for v in g["selection"]])
        self.assertEqual(len(np.unique(episodes[:, 1])), 503)
        self.assertEqual(len(set(g["seed"] for g in groups + pilot)), 11)
        self.assertTrue(np.all(episodes[:, 2] <= 175))
        np.testing.assert_array_equal(episodes[:, 0], episodes[:, 1]*201+episodes[:, 2])
        with self.assertRaises(ValueError):
            review.run.allocation(allowed[::-1], 0)

    def sample(self):
        shape = (len(native.NAMES), 3)
        first = np.tile([0, 50, 9], (shape[0], 1))
        i = native.NAMES.index("ring")
        first[i] = [50, 0, 9]
        ticks = 2*np.where(first, first, 50)
        ticks[i, 0] = 99
        sent = np.zeros((*shape, 50, 2))
        sent[i, :2, 25, :] = .01
        force = sent.repeat(2, axis=2)
        return first, ticks, force, sent

    def test_success_at_last_tick_and_distinct_execution(self):
        data = review.paired(*self.sample())
        stat = review.summarize([data], 1)
        self.assertEqual(stat["arms"]["ring"]["success"], 2)
        self.assertEqual(stat["arms"]["ring"]["early"], 1)
        self.assertEqual(stat["pairs"]["ring-original"]["force"], 2)
        self.assertEqual(stat["pairs"]["ring-original"]["net"], 0)
        self.assertEqual(stat["pairs"]["ring-original"]["saved"], 1)
        self.assertFalse(stat["replicated"])

    def test_effect_after_stopping_cannot_justify_outcome(self):
        first, ticks, force, sent = self.sample()
        i = native.NAMES.index("ring")
        force[i, 0, :99] = 0.
        force[i, 0, 99] = .01
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            review.paired(first, ticks, force, sent)

    def test_recent_is_within_end_pose_comparison(self):
        first, ticks, force, sent = self.sample()
        j = native.NAMES.index("end")
        first[j, 0] = 50
        sent[j, 0, 25] = .02
        force[j, 0, 50:52] = .02
        s = review.summarize([review.paired(first, ticks, force, sent)], 1)
        self.assertEqual(s["pairs"]["end-recent"]["net"], 1)
        self.assertEqual(len(s["pairs"]), 15)
        self.assertIsNone(s["pairs"]["ring-original"]["mechanism_holm"])


if __name__ == "__main__":
    unittest.main()

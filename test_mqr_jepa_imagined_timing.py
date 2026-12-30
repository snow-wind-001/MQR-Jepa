"""Timing accounting must distinguish later successes and censored failures."""
import unittest
import numpy as np

from analysis import mqr_jepa_imagined_timing as timing


class TestTiming(unittest.TestCase):
    def test_last_step_success_and_failed_rows(self):
        steps = np.array([25, 26, 50, 50])
        won = np.array([1, 1, 1, 0])
        np.testing.assert_array_equal(timing.status(steps, won), [0, 1, 1, 2])
        with self.assertRaises(ValueError):
            timing.status(np.array([26]), np.array([0]))

    def test_faster_is_not_a_rescue(self):
        a, b = (np.tile(row, (3, 1)) for row in ([20, 25, 50], [40, 50, 50]))
        p, q = (np.tile(row, (3, 1)) for row in ([1, 1, 0], [1, 0, 1]))
        out = timing.breakdown(a, p, b, q)
        self.assertEqual(out["accelerated"], 3)
        self.assertEqual(out["early_rescue"], 3)
        self.assertEqual(out["late_rescue"], -3)
        self.assertEqual(out["net"]["mean"], 0.)
        self.assertEqual(out["steps"]["mean"], -15.)


if __name__ == "__main__":
    unittest.main()

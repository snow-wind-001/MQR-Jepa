"""Counterfactual physics protocol checks, independent of any local dataset."""
import unittest

import numpy as np

from analysis import mqr_jepa_twins_physics as audit
from experiments import mqr_jepa_twins_physics as run


class TwinsPhysics(unittest.TestCase):
    def setUp(self):
        self.a = np.arange(100, dtype=np.float32).reshape(2, 25, 2)
        self.rows = dict(actions=run.intervention(self.a), state=np.zeros((2, 4, 26, 7)),
                         velocity=np.zeros((2, 4, 26, 3)), hits=np.zeros((2, 4, 25), bool),
                         first=np.zeros((2, 4), int), pixels=np.zeros((2, 4, 6, 224, 224, 3), np.uint8))
        run.validate(self.rows)

    def test_only_second_third_blocks(self):
        a = self.rows["actions"]
        for j in (0, 2):
            np.testing.assert_array_equal(a[:, j], self.a)
            ref = self.a.copy()
            ref[:, 5:10], ref[:, 10:15] = self.a[:, 10:15], self.a[:, 5:10]
            np.testing.assert_array_equal(a[:, j+1], ref)
        self.rows["actions"][1, 3, 20] = 0
        with self.assertRaises(ValueError):
            run.validate(self.rows)

    def test_incomplete_pair(self):
        for bad in (self.a[:1], self.a[:, :24], self.a.astype(np.float64), self.a*np.nan):
            with self.assertRaises(ValueError):
                run.intervention(bad)

    def test_reciprocal_state_and_physical_prefix(self):
        self.rows["state"][0, 2:, 0] = 2.
        with self.assertRaises(ValueError):
            run.validate(self.rows)
        self.rows["state"][1, :2, 0] = 2.
        run.validate(self.rows)
        self.rows["velocity"][0, 1, 5, -1] = 1.
        with self.assertRaises(ValueError):
            run.validate(self.rows)

    def test_hit_not_last_hit(self):
        self.rows["hits"][0, 1, [6, 14]] = True
        self.rows["first"][0, 1] = 7
        run.validate(self.rows)
        self.rows["first"][0, 1] = 15
        with self.assertRaises(ValueError):
            run.validate(self.rows)

    def test_physical_success(self):
        z = np.zeros(7)
        x = z.copy()
        x[4] = 2*np.pi-.01
        x[5:] = 50.
        self.assertTrue(audit.native_hit(x, z))
        x[:2] = 12., 16.
        self.assertFalse(audit.native_hit(x, z))
        x[0], x[4] = 0., np.pi/9
        self.assertFalse(audit.native_hit(x, z))


if __name__ == "__main__":
    unittest.main()

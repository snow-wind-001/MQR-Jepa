"""Synthetic tests for the quantized-history control. No video data needed."""
import unittest

import numpy as np

from analysis import mqr_jepa_real_plan_precision as precision
from analysis import mqr_jepa_real_plan_fit as audit


class TestPlanPrecision(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(95731)
        self.i = np.arange(1, 120)
        self.u = g.normal(scale=.02, size=(120, 25, 2))
        self.ext = g.normal(size=(119, 20))
        self.past = ((self.u[:-1]-.001)/.018).reshape(-1, 5, 10).astype("f4")
        self.ext[:, 16:18] = self.past[:, -1].astype(float).reshape(-1, 5, 2).mean(1)
        self.ext[:, 18] = 1.

    def test_keep_visual_and_discard_only_two_means(self):
        v = precision.without_duplicates(self.ext)
        np.testing.assert_array_equal(v, np.column_stack([self.ext[:, :16], self.ext[:, 18:]]))
        v[:, -1] = 0.
        self.assertTrue(np.any(self.ext[:, -1]))

    def test_replay_does_not_accept_wrong_units(self):
        y = precision.matched_means(self.past, self.ext, device="cpu")
        np.testing.assert_allclose(self.ext, y, rtol=1.e-14, atol=1.e-14)
        with self.assertRaises(ValueError):
            precision.matched_means(self.past*2., self.ext, device="cpu")

    def test_float32_rounding_is_not_new_information(self):
        y = self.u[1:]
        p = self.u[:-1, -5:]
        w, _ = audit.robust.weights(np.concatenate([p,y], 1))
        x = np.column_stack([np.ones(len(y)), y.mean(1), p.reshape(len(y), 10)])
        a = x*np.sqrt(w[:, None])
        b = self.ext*np.sqrt(w[:, None])
        remove = np.linalg.lstsq(a,b,rcond=1.e-12)[0]
        r = b-a@remove
        proj = precision.measured_projection(self.u, self.i, {"measured": self.ext},
                                             remove, r, device="cpu")
        self.assertGreater(min(proj.ratios), 1.e-10)
        self.assertLess(max(proj.ratios), 1.e-6)
        self.assertLess(proj.gap, 1.e-10)
        broken = self.ext.copy()
        broken[:, 17] = broken[::-1, 17]
        with self.assertRaises(ValueError):
            precision.measured_projection(self.u, self.i, {"measured": broken},
                                          remove, r, device="cpu")


if __name__ == "__main__":
    unittest.main()

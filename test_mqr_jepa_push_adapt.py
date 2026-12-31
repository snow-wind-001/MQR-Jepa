"""Identification, orthogonality, control causality and candidate isolation checks."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_push_adapt as audit

online = audit.online


class OnlineAdaptationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(33)
        self.a = torch.randn(4, 5, 10, dtype=torch.float64)
        self.p = torch.randn(4, 6, 192, dtype=torch.float64)
        self.x = torch.randn(4, 5, 192, dtype=torch.float64)

    def test_reference_memory_and_order(self):
        for mode in online.MODES:
            f, end = online.features(self.a, mode)
            raw, expected = audit.features(self.a.numpy(), mode)
            np.testing.assert_allclose(raw, end.numpy(), atol=1.e-13)
            np.testing.assert_allclose(f.numpy(), expected, atol=1.e-13)
            if mode != "sum":
                self.assertLess(float((end.square().sum(1)-10.).abs().max()), 1.e-12)
        a, b = (online.features(self.a, m)[0] for m in ("ring", "swap"))
        self.assertTrue(torch.equal(a[:, :2], b[:, :2]))
        self.assertGreater(float((a[:, 2:]-b[:, 2:]).norm()), 1.e-3)

    def test_last_observation_withheld(self):
        other = self.x.clone()
        other[:, -1] *= -5.
        a, b = (online.calibrate(self.a, self.p, x, "ring") for x in (self.x, other))
        self.assertTrue(torch.equal(a.held_gain, b.held_gain))
        self.assertFalse(torch.equal(a.weights, b.weights))
        self.assertTrue(torch.equal(a.weights, online.calibrate(self.a, self.p, self.x, "removed").weights))

    def test_real_calibration_of_simple_system(self):
        y = self.p[:, :1] + 1.5*(self.p[:, 1:]-self.p[:, :1])
        c = online.calibrate(self.a, self.p, y, "scalar")
        torch.testing.assert_close(c.held_gain, torch.full_like(c.held_gain, 1.4))
        self.assertTrue((c.errors[:, 1] < c.errors[:, 0]).all())
        no_motion = torch.zeros_like(self.p)
        c = online.calibrate(self.a, no_motion, self.x, "ring")
        self.assertEqual(int(c.weights.count_nonzero()), 0)

    def test_private_candidates_and_unchanged_reproduction(self):
        c = online.calibrate(self.a, self.p, self.x, "ring").subset(slice(1))
        self.assertTrue(torch.equal(online.endpoint(c, self.a, self.p, "unchanged"), self.p[:, -1]))
        for name in online.METHODS:
            first = online.endpoint(c, self.a, self.p, name)
            order = torch.tensor([2, 1, 3, 0])
            second = online.endpoint(c, self.a[order], self.p[order], name)
            torch.testing.assert_close(first[order], second)
        with self.assertRaises(ValueError):
            online.endpoint(online.calibrate(self.a, self.p, self.x, "ring"), self.a, self.p, "ring")


if __name__ == "__main__":
    unittest.main()

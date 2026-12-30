"""Independent unit-circle and projection tests, including ties in frame retrieval."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.mqr_jepa_arrival_content import cross_scene, temporal
from mqr.jepa.motion_retention import METHODS, retain


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.x, self.last, self.z, self.y = torch.randn(4, 11, 5, 17, dtype=torch.float64,
                                                       generator=torch.Generator().manual_seed(15405))

    def test_cayley_agrees_with_explicit_rotation(self):
        d, v = self.z-self.x, self.y-self.z
        r = d.norm(dim=-1, keepdim=True)
        unit = d/r
        a = v-unit*(unit*v).sum(-1, keepdim=True)
        b = a.norm(dim=-1, keepdim=True)
        angle = 2.*torch.atan(.5*b/r)
        expected = self.x+torch.cos(angle)*d+r*torch.sin(angle)*a/b
        result = retain(self.x, self.last, self.z, self.y, "rotate")
        torch.testing.assert_close(result, expected, atol=3.e-14, rtol=0.)

    def test_silent_and_zero_estimate(self):
        for name in METHODS:
            self.assertTrue(torch.equal(retain(self.x, self.last, self.z, self.z, name), self.z))
            out = retain(self.z, self.z, self.z, self.y, name)
            self.assertTrue(torch.equal(out, self.y if name == "unchanged" else self.z))
        self.assertTrue(torch.equal(retain(self.x, self.last, self.z, self.x, "normalize"), self.z))

    def test_norm_and_projected_progress(self):
        for name in ("rotate", "normalize"):
            out = retain(self.x, self.last, self.z, self.y, name)
            torch.testing.assert_close((out-self.x).norm(dim=-1), (self.z-self.x).norm(dim=-1))
        for name, vector in (("last", self.z-self.last), ("total", self.z-self.x)):
            out = retain(self.x, self.last, self.z, self.y, name)
            before = ((self.y-self.z)*vector).sum(-1)
            after = ((out-self.z)*vector).sum(-1)
            torch.testing.assert_close(after, before.clamp_min(0.), atol=3.e-14, rtol=0.)

    def test_temporal_ties_and_cross_scene(self):
        true = np.arange(6.)[None, :, None]
        true[:, 1:3] = 1.5
        result = temporal(true[:, 1:, None], true)
        np.testing.assert_array_equal(result[0, :, 0], [.5, .5, 1., 1., 1.])
        pred = self.y.numpy()
        targets = self.x[:, 0].numpy()
        independent = np.vstack([np.square(pred[i, :, None]-np.delete(targets, i, axis=0)).mean((1, 2))
                                 for i in range(len(pred))])
        np.testing.assert_allclose(cross_scene(pred, targets), independent, atol=1.e-13)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            retain(self.x, self.last[:4], self.z, self.y, "last")
        with self.assertRaises(ValueError):
            retain(self.x, self.last, self.z, self.y, "error")


if __name__ == "__main__":
    unittest.main()

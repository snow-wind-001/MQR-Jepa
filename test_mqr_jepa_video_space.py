"""Token ordering, boundaries and independent support-only readout reconstruction."""
import unittest

import numpy as np

from analysis import mqr_jepa_video_space as audit

pc = audit.run.pc


class SpatialContentTests(unittest.TestCase):
    def test_quadrants_and_pixel_overlap(self):
        rng = np.random.default_rng(4878)
        values = rng.normal(size=(2, 32, 32))
        np.testing.assert_array_equal(pc.join(pc.split(values)), values)
        np.testing.assert_array_equal(pc.split(values), audit.patch_view(values))
        for width in (16, 32):
            x = values[:, :width, :width]
            maps = pc.transfer(x)
            np.testing.assert_allclose(maps, audit.grid(x), atol=1.e-15)
            np.testing.assert_allclose(maps.mean(1), x.mean((1, 2)), atol=1.e-16)

    def test_top_right_quadrant(self):
        red = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        red[0, :7, 7:14, 0] = 170
        a, color = audit.run.targets(red)
        self.assertEqual(a[0, 0].tolist(), [0., 1., 0., 0.])
        self.assertEqual(float(a.sum()), 1.)
        b, rgb = audit.panels(red)
        np.testing.assert_array_equal(pc.join(a), b)
        np.testing.assert_array_equal(color, rgb)

    def test_direct_ridge_streamed(self):
        rng = np.random.default_rng(10241)
        x, y = rng.normal(size=(12291, 17)), rng.normal(size=(12291, 4))
        x[:, 0] = 0.
        head = pc.fit(x, y, device="cpu")
        w, b = audit.fit(x, y)
        np.testing.assert_allclose(w, head.weight, atol=1.e-13)
        np.testing.assert_allclose(b, head.bias, atol=1.e-13)
        np.testing.assert_allclose(pc.apply(head, x), x @ w + b, atol=1.e-13)

    def test_reject_wrong_grids_and_nonfinite_probes(self):
        with self.assertRaises(ValueError):
            pc.transfer(np.zeros((1, 14, 14)))
        with self.assertRaises(ValueError):
            pc.join(np.zeros((1, 196, 4)))
        with self.assertRaises(ValueError):
            pc.fit(np.zeros((4, 1)), np.full((4, 1), np.nan), device="cpu")


if __name__ == "__main__":
    unittest.main()

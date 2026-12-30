"""Geometry, missingness and independent decoding of small colored components."""
import unittest

import numpy as np

from mqr.jepa import motion_regions as regions
from analysis import mqr_jepa_region as audit


class RegionTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((51, 51), dtype=bool)
        self.mask[6:13, 9:42] = True
        self.mask[13:43, 22:29] = True
        self.colors = np.array([[235.5, 59.5, 43.5], [35.5, 203.5, 75.5], [91.5, 115.5, 227.5]])

    def test_orientation_covariance_without_object_template(self):
        original = regions.moments(self.mask)
        turned = regions.moments(np.rot90(self.mask, -1))
        self.assertEqual(original[-1], 1.)
        np.testing.assert_allclose(turned[4:6], [-original[5], original[4]], atol=1.e-12)
        np.testing.assert_allclose(original, audit.connected(self.mask), atol=1.e-12)
        np.testing.assert_allclose(turned, audit.connected(np.rot90(self.mask,-1)), atol=1.e-12)

    def test_no_hidden_zero_position_or_symmetric_orientation(self):
        tiny = np.zeros_like(self.mask)
        tiny[1:3, 2:6] = True
        self.assertFalse(regions.moments(tiny).any())
        tiny[1:5, 2:6] = True
        seen = regions.moments(tiny)
        self.assertEqual(tuple(seen[7:]), (1., 0.))
        self.assertEqual(tuple(seen[4:6]), (0., 0.))

    def test_equal_area_prefers_first_pixel_in_raster_order(self):
        x = np.zeros_like(self.mask)
        x[2:5, 31:35] = x[3:6, 0:4] = True
        self.assertEqual(regions.moments(x)[0], 32.5)
        np.testing.assert_allclose(regions.moments(x), audit.connected(x), atol=1.e-12)

    def test_channel_permutation_and_independent_integer_threshold(self):
        engine = regions.Segmenter(self.colors)
        frame = np.zeros((*self.mask.shape, 3), dtype=np.uint8)
        frame[self.mask] = self.colors[0].astype(np.uint8)
        frame[3:7, 2:7] = self.colors[1].astype(np.uint8)
        frame[43:48, 1:6] = self.colors[2].astype(np.uint8)
        result = engine.extract(frame)
        np.testing.assert_allclose(result, audit.reference(frame, self.colors), atol=1.e-12)
        changed = regions.Segmenter(self.colors[:, ::-1]).extract(frame[..., ::-1])
        np.testing.assert_array_equal(result, changed)
        self.assertFalse(np.array_equal(engine.extract(frame[..., ::-1]), result))
        self.assertEqual(regions.centers(frame)[0].tolist(), self.colors[0].tolist())

    def test_unrelated_markers_cannot_supply_actuator_label(self):
        stats = np.zeros((5, 3, 3, 9))
        stats[..., 7] = 1.
        rng = np.random.default_rng(333)
        movement = rng.normal(size=(5, 2, 2))
        stats[:, 1:, 1, :2] = movement.cumsum(1)
        stats[:, 1:, 0, :2] = -movement.cumsum(1)*2.
        result = regions.assign(self.colors, stats, movement)
        self.assertEqual(result.order, (1,0))
        with self.assertRaises(ValueError):
            regions.assign(self.colors, np.zeros_like(stats), movement)
        with self.assertRaises(ValueError):
            regions.centers(np.zeros((4, 5, 3), np.uint8))

    def test_missing_image_counts_as_failed_joint_decode(self):
        target = np.zeros((3, 11, 6))
        target[:, :, 4] = 1.
        mask = np.ones((3, 11, 3), dtype=bool)
        mask[0,5,0] = False
        values = audit.errors(target.copy(), target, mask)
        summary = audit.summarize(values, mask, [5])
        self.assertAlmostEqual(summary["joint"], 2./3.)
        self.assertEqual(summary["pusher"]["n"], 2)
        self.assertEqual(summary["object"]["n"], 3)
        with self.assertRaises(ValueError):
            audit.split("fit", {}, {})


if __name__ == "__main__":
    unittest.main()

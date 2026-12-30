"""The roll observation changes only visual input, with no future prefix actions."""
import unittest

import numpy as np

from experiments.mqr_jepa_camera_data import borders, inputs, sensor


class CameraInputTest(unittest.TestCase):
    def test_nominal_has_no_rounding_or_aliasing(self):
        src = np.random.default_rng(7449).integers(256, size=(3, 224, 224, 3), dtype=np.uint8)
        copy = sensor(src, 0)
        self.assertTrue(np.array_equal(copy, src))
        copy.fill(0)
        self.assertTrue(np.any(src))

    def test_signed_rotation(self):
        src = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        src[:, 110:114, 162:166, 0] = 255
        for angle in (20, -20):
            out = sensor(src, angle)
            self.assertEqual(int(out[..., 1:].sum()), 0)
            self.assertTrue(np.array_equal(out[0], out[1]))
            x, y = np.meshgrid(np.arange(224)-111.5, np.arange(224)-111.5)
            p = out[0, :, :, 0].astype(float)
            direction = np.arctan2(-(p*y).sum(), (p*x).sum())
            self.assertAlmostEqual(float(np.degrees(direction)), angle, delta=.1)

    def test_visible_commands_only(self):
        src = {"ep_offset": np.array([0, 50]), "action": np.arange(200, dtype=np.float32).reshape(100, 2),
               "pixels": np.arange(100), "state": np.arange(100)*2}
        frames, targets, reset, previous = inputs(src, [(0, 0), (1, 2), (1, 6)])
        self.assertEqual(frames.tolist(), [0, 52, 56])
        self.assertEqual(targets.tolist(), [25, 77, 81])
        self.assertEqual(reset, [(0, 50), (104, 154), (112, 162)])
        self.assertFalse(previous[0].any() or previous[1, :3].any())
        self.assertTrue(np.array_equal(previous[1, -2:], src["action"][50:52]))
        self.assertTrue(np.array_equal(previous[2], src["action"][51:56]))
        src["action"][56:] = np.nan
        self.assertTrue(np.array_equal(previous[2], inputs(src, [(1, 6)])[-1][0]))

    def test_border_probe_cannot_see_center_or_peers(self):
        x = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        x[0, 12:212, 12:212] = 255
        x[1, :12] = 3
        feat = borders(x)
        self.assertEqual(feat.shape, (2, 36))
        self.assertFalse(feat[0].any())
        self.assertTrue(np.array_equal(feat[1:], borders(x[1:])))
        self.assertTrue(np.array_equal(feat[1, :3], np.full(3, 3.)))

    def test_malformed_rejected(self):
        with self.assertRaises(ValueError):
            sensor(np.empty((1, 224, 224, 2), dtype=np.uint8), 20)


if __name__ == "__main__":
    unittest.main()

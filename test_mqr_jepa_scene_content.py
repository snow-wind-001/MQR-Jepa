"""Tests for the pixel-to-pose readout and its scene-weighted verification."""
import unittest

import numpy as np

from analysis import mqr_jepa_scene_content as audit
from mqr.jepa import patch_content as patch
from mqr.jepa import scene_content as sc


class SceneContent(unittest.TestCase):
    def test_one_frame_at_a_time(self) -> None:
        rng = np.random.default_rng(3)
        bits = rng.integers(0, 256, size=(3, 2, 224, 28), dtype=np.uint8)
        raw = np.unpackbits(bits, axis=-1)
        x = sc.local_targets(bits)
        np.testing.assert_array_equal(x, audit.tiles(bits))
        np.testing.assert_array_equal(sc.dense(x), raw.reshape(3, 2, 112, 2, 112, 2).mean((3, 5)))
        bits[1] = 0
        np.testing.assert_array_equal(sc.local_targets(bits)[[0, 2]], x[[0, 2]])
        with self.assertRaises(ValueError):
            sc.local_targets(bits[:, 0])

    def test_joint_requires_valid_direction(self) -> None:
        raw = np.zeros((2, 2, 224, 224), np.uint8)
        raw[0, 0, 120:130, 50:60] = 1
        raw[0, 1, 12:24, 8:70] = 1
        raw[0, 1, 26:60, 31:47] = 1
        blocks = sc.local_targets(np.packbits(raw, axis=-1))
        pose = sc.region_pose(blocks)
        np.testing.assert_array_equal(pose.valid, [True, False])
        p, ok = audit.decode(blocks)
        np.testing.assert_allclose(pose.values, p, atol=1.e-12)
        self.assertEqual(audit.accuracy(p, ok, p, ok)[0]["joint"], .5)
        q = p.copy()
        q[:, 0] += 8.75
        self.assertFalse(audit.accuracy(p, ok, q, ok)[1].any())
        q = p.copy()
        q[:, 4:] *= -1
        self.assertFalse(audit.accuracy(p, ok, q, ok)[1].any())

    def test_probe_and_covariance_rank(self) -> None:
        rng = np.random.default_rng(97)
        x = rng.standard_normal((250, 192)).astype(np.float16)
        y = rng.standard_normal((250, 6)).astype(np.float32)
        fit = patch.fit(x, y, device="cpu")
        ref = audit.reference(x, y)
        for a, b in zip(fit, ref, strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-10)
        p = sc.projected(x, fit)
        np.testing.assert_allclose(np.linalg.norm(p.values[:, 4:], axis=-1), 1., atol=1.e-12)
        self.assertEqual(audit.rank(np.ones((6, 4))), 0.)
        self.assertAlmostEqual(audit.rank(np.eye(5)), 4.)

    def test_same_scene_is_one_sampling_unit(self) -> None:
        values = np.array([1., 1., 1., 0.])
        f = np.array([5, 5, 5, 7])
        self.assertEqual(audit.group_average(values, f).mean(), .5)
        with self.assertRaises(ValueError):
            audit.group_average(values[:-1], f)


if __name__ == "__main__":
    unittest.main()

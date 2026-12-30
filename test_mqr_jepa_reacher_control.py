"""Causality, isolation and reference calculations on synthetic [N,H,W,3] views."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.mqr_jepa_reacher_control import expected_image
from mqr.jepa.reacher_control import correct, intervention, local_frame, MODES, RIGID


class ReacherCameraTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4541)
        self.start = rng.integers(32, 192, (4, 28, 35, 3), dtype=np.uint8)
        noise = rng.integers(-6, 6, self.start.shape)
        self.current = (self.start+noise).astype(np.uint8)
        self.current[:, 13:17, 8:13] = 250
        self.field = rng.normal(0, 1, size=self.start.shape[1:]).astype(np.float32)

    def test_local_rule_is_per_trajectory_and_preserves_novel_content(self):
        before = self.current.copy()
        corrected, fraction = local_frame(self.start, self.current)
        self.assertTrue(np.array_equal(self.current, before))
        np.testing.assert_array_equal(corrected[:, 13:17, 8:13], self.current[:, 13:17, 8:13])
        np.testing.assert_array_equal(corrected[:, :3], self.start[:, :3])
        for i in range(4):
            a, b = local_frame(self.start[i:i+1], self.current[i:i+1])
            np.testing.assert_array_equal(a[0], corrected[i])
            self.assertEqual(fraction[i], b[0])

    def test_variants_match_independent_reconstruction(self):
        for mode in ("direct", "identity", *MODES):
            view, path = intervention(mode)
            self.assertEqual(bool(path), mode.endswith(("_ring", "_swap", "_sum")))
            result = correct(view, self.current, field=self.field if view == "spatial" else None,
                             initial=self.start if view in ("stale", "local") else None)
            ref, _ = expected_image(view, self.current, self.start, self.field)
            np.testing.assert_array_equal(result, ref)

    def test_disabled_paths_cannot_accept_privileged_inputs(self):
        for mode in ("raw", *RIGID):
            with self.assertRaises(ValueError):
                correct(mode, self.current, initial=self.start)
            with self.assertRaises(ValueError):
                correct(mode, self.current, field=self.field)
        with self.assertRaises(ValueError):
            correct("spatial", self.current, initial=self.start, field=self.field)
        with self.assertRaises(ValueError):
            correct("local", self.current)
        with self.assertRaises(ValueError):
            intervention("oracle_foreground")

    def test_degenerate_change_is_reported_as_stale(self):
        result, area = local_frame(self.start, self.start+4)
        np.testing.assert_array_equal(area, 0.)
        np.testing.assert_array_equal(result, self.start)
        with self.assertRaises(ValueError):
            local_frame(self.start[1:], self.start)


if __name__ == "__main__":
    unittest.main()

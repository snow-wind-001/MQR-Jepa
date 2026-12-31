"""Deterministic offline target, linear probe, grouping and counterfactual tests."""
import unittest

import numpy as np

from analysis import mqr_jepa_video_content as audit

vc = audit.run.vc


class VisibleTests(unittest.TestCase):
    def test_disconnected_red_regions_and_empty_frame(self):
        rgb = np.zeros((3, 224, 224, 3), np.uint8)
        rgb[0, 0, 0, 0] = rgb[0, 20, 130, 0] = 130
        rgb[1, 27, 5] = [96, 96, 48]
        rgb[2, 23, 6] = [145, 97, 80]
        actual = vc.labels(rgb, 48)
        self.assertEqual(actual["count"].tolist(), [2, 0, 0])
        self.assertEqual(actual["border"].tolist(), [True, False, False])
        self.assertEqual(actual["target"][0, -2:].tolist(), [65., 10.])
        self.assertEqual(actual["target"][0, 22], 1/256)
        for k, value in audit.labels(rgb, 48).items():
            np.testing.assert_array_equal(actual[k], value)

    def test_deduplication_and_no_crossing(self):
        x = np.arange(11)[None] * 5 + np.array([0, 25, 100])[:, None]
        ids = np.array([0, 0, 1])
        frames, pos, inv, fit = vc.register(x, ids, 1)
        self.assertEqual(len(fit), 16)
        np.testing.assert_array_equal(frames[inv], x)
        np.testing.assert_array_equal(frames, x.ravel()[pos])
        x[2] -= 25
        with self.assertRaises(ValueError):
            vc.register(x, ids, 1)

    def test_ridge_constant_feature_and_unseen_values(self):
        g = np.random.default_rng(382)
        for d in (5, 50):
            x, y = g.normal(size=(20, d)), g.normal(size=(20, 12))
            x[:, 0] = 0.
            probe = vc.fit(x, y, device="cpu")
            w, b = audit.svd(x, y)
            np.testing.assert_allclose(probe(x), x @ w + b, atol=1.e-10)
            np.testing.assert_allclose(probe(x).mean(0), y.mean(0), atol=1.e-10)

    def test_different_episode_within_release_batch(self):
        x = np.array([(e, t*25) for e in range(80, 88) for t in range(e % 3 + 1)])
        alt = x[vc.mismatched(x)]
        self.assertTrue((x[:, 0] != alt[:, 0]).all())
        self.assertTrue((x[:, 0] // 4 == alt[:, 0] // 4).all())

    def test_average_within_episode_and_equal_seeds(self):
        ids = np.array([80, 80, 81])
        x = np.array([[4., 6., 1.], [6., 8., 3.]])
        np.testing.assert_equal(audit.by_episode(x, ids), [6., 2.])

    def test_zero_and_oracle_change_ratios(self):
        a = np.zeros((4, 198))
        b = np.arange(4)[:, None] * np.ones_like(a)
        for scale in (0., 1.):
            metrics, _, _ = audit.summarize(b[None]*scale, a, a, b, np.ones(4, bool), np.arange(4), {})
            self.assertEqual(metrics["ratio"], 1. - scale)
            self.assertEqual(metrics["energy"], scale)


if __name__ == "__main__":
    unittest.main()

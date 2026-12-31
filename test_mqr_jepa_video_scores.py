"""Synthetic checks for paired, prequential video diagnostics."""
import unittest

import numpy as np

from analysis import mqr_jepa_video_scores as scores


class VideoScoreTests(unittest.TestCase):
    def test_ambiguity_and_episode_weights(self):
        loss = np.array([[0, 0, 0, 0], [0, 0, 2, 3], [0, 0, 1, 2], [1, 1, 2, 0]])
        correct = scores.correct(loss, np.arange(4))
        np.testing.assert_array_equal(correct, [.25, .5, 0., 1.])
        ids = np.array([1, 1, 1, 2])
        np.testing.assert_allclose(scores.mean_by_episode(correct, ids), [.25, 1.])

    def test_cross_episode_shift(self):
        ids = np.repeat(np.arange(80, 88), np.arange(1, 9))
        j = scores.next_episode(ids)
        np.testing.assert_array_equal(ids[j] % 4, (ids+1) % 4)
        np.testing.assert_array_equal(ids[j] // 4, ids // 4)

    def test_paired_bootstrap(self):
        x = np.ones((6, 56))
        panel = {k: dict(true=x*q, error=x[:, :, None]*(1.-q), shift=x*.25)
                 for k, q in (("ring", .73), ("hold", .25), ("last", .56))}
        ci = scores.intervals(panel, {"even": x[0]*.25}, 351)
        np.testing.assert_allclose(ci["last"]["true"], [.17, .17])
        np.testing.assert_allclose(ci["last"]["relative"], [-.17/.75]*2)
        self.assertEqual(ci["last"]["batches_better"]["mse"], 14)
        np.testing.assert_allclose(ci["wrong_displacement"], [.48, .48])

    def test_static_prediction_has_zero_rank(self):
        self.assertEqual(scores.spectrum(np.zeros((30, 192))), dict(variance=0., rank=0.))


if __name__ == "__main__":
    unittest.main()

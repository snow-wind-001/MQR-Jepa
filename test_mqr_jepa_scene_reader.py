"""Regression checks for isolated spatial decoding and threshold calibration."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_scene_reader as audit
from experiments import mqr_jepa_scene_reader as run
from mqr.jepa import scene_reader as sr


class SceneReader(unittest.TestCase):
    def test_balancing_uses_only_positives(self) -> None:
        y = np.zeros((21, 98))
        y[[2, 5], 0], y[[1, 4, 6], -1] = .5, 1.
        a = sr.sample(y, 9, True)
        b = sr.sample(y, 9, False)
        np.testing.assert_array_equal(a, audit.schedule(y, 9, True))
        np.testing.assert_array_equal(a[:, :512], b[:, :512])
        self.assertTrue(np.isin(a[:, 512:768], [2, 5]).all())
        self.assertTrue(np.isin(a[:, 768:], [1, 4, 6]).all())
        with self.assertRaises(ValueError):
            sr.sample(y*0., 1, True)

    def test_folds_and_repeated_scenes(self) -> None:
        folds = run.folds(np.array([6, 4, 5, 4]), False).reshape(4, 2, 256)
        np.testing.assert_array_equal(folds[1], folds[3])
        self.assertEqual(np.unique(folds).size, 3)
        self.assertTrue((folds[:, 0] == folds[:, 1]).all())
        with self.assertRaises(ValueError):
            run.folds(np.array([6, 6]), False)

    def test_threshold_boundary_and_ties(self) -> None:
        vals = np.repeat(np.array([[.11, .44], [.12, .46]]), 49, axis=1)
        labels = np.zeros_like(vals)
        labels[1] = .5
        cuts, rates = sr.calibration(sr.bins(vals, labels))
        np.testing.assert_array_equal(cuts, [.12, .45])
        self.assertEqual(rates[0, 7, 2], 1.)
        self.assertEqual(rates[1, 40, 2], 1.)
        linear = sr.sc.Map(np.zeros((192, 98)), vals[0])
        moved = sr.shift(linear, cuts)
        self.assertTrue((moved.bias < .45).all())
        np.testing.assert_array_equal(linear.bias, vals[0])
        with self.assertRaises(ValueError):
            sr.calibration(sr.bins(vals, labels*0))

    def test_independent_frame_forward(self) -> None:
        torch.manual_seed(83)
        rng = np.random.default_rng(724)
        net = sr.PatchReader(torch.randn(192), torch.rand(192)+.1)
        state = run.archive.state(net)
        x = rng.standard_normal((3, 256, 192))
        head = sr.VisibleHead.load(state)
        observed = head(x)
        np.testing.assert_allclose(observed, audit.neural(x, state), atol=1.e-13, rtol=0.)
        x[1:] *= -1.e5
        np.testing.assert_array_equal(observed[:1], head(x)[:1])
        with self.assertRaises(ValueError):
            head(x[:, 1:])
        with self.assertRaises(ValueError):
            sr.VisibleHead.load(dict(state, scale=np.zeros(192)))


if __name__ == "__main__":
    unittest.main()

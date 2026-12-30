"""Replay all memory interventions with independent arithmetic on synthetic episodes."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_observer_predictions as scores

ao, manual, exp = scores.study.ao, scores.manual, scores.experiment


class TestObserverReference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55239)
        self.x = dict(original=torch.randn(15, 11, 8), cls=torch.randn(15, 11, 8),
                      command=torch.randn(15, 10, 10), prefix=torch.randn(15, 5, 8))
        self.stats = dict(mean=[-.03, .07], std=[.89, 1.45])
        self.c = ao.Coordinates.fit(self.x["original"], self.x["cls"], self.x["command"],
                                    *(torch.tensor(a, dtype=torch.double) for a in self.stats.values())).float()
        self.arrays = {k:v.numpy() for k, v in self.x.items()}
        self.basis = scores.fit.state(self.c)

    def test_two_orderings_of_inverse_and_projection_fit(self):
        delta = scores.refit_calibration(self.arrays, self.basis, self.stats)
        self.assertLess(max(delta.values()), 2.e-6)
        self.basis["joint"] *= -1
        with self.assertRaises(ValueError):
            scores.refit_calibration(self.arrays, self.basis, self.stats)

    def test_every_mode_rebuilt_in_double_with_complex_rotations(self):
        nets = {}
        for mode in ao.MODES:
            torch.manual_seed(4291)
            net = ao.ArrivalObserver(mode, width=8, dim=6)
            for p in net.parameters():
                nn.init.normal_(p, std=.13)
            nets[mode] = net.requires_grad_(False)
        values = exp.observed(self.c, self.x["original"][:, ::5], self.x["cls"][:, ::5],
                              self.x["prefix"], self.x["command"][:, :5])
        submitted, _ = exp.submit(self.c, nets, values)
        weights = {k:scores.fit.state(v) for k, v in nets.items()}
        delta, paths, metrics = scores.replay(self.basis, weights, self.arrays, submitted)
        self.assertIn("z_only", paths)
        self.assertLess(max(delta.values()), 1.e-4)
        self.assertEqual(metrics["command"].shape, (15, len(exp.ARMS)))
        submitted["total"][:, -1] += .01
        with self.assertRaises(ValueError):
            scores.replay(self.basis, weights, self.arrays, submitted)

    def test_physical_saturation_matches_vector_version(self):
        x, total = torch.randn(3, 25, 2), 30.*torch.randn(3, 2)
        expected = ao.revise(x, total, self.c.std, .37)
        actual = manual.physical(x.numpy(), total.numpy(), self.basis, .37)
        np.testing.assert_allclose(expected.numpy(), actual, atol=2.e-7)

    def test_equal_frames_are_not_a_temporal_hit(self):
        x = np.ones((3, 5, 16))
        scoreset = scores.forecasts(x, x)
        self.assertFalse(scoreset["retrieval"].any())
        self.assertFalse(scoreset["retrieval_z"].any())
        self.assertEqual(float(scoreset["r"].sum()), 0.)


if __name__ == "__main__":
    unittest.main()

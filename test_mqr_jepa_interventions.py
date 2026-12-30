"""Tests on the diagnostic controls. No dataset, simulator execution or network is needed."""
from __future__ import annotations

import unittest

import torch

from analysis.mqr_jepa_feedback_audit import classify
from experiments.mqr_jepa_feedback_replay import first_change
from experiments.mqr_jepa_long_feedback_ablation import first_divergence, one_residual
from experiments.mqr_jepa_response_direction import random_basis
from mqr.jepa.online_transport import FeedbackConfig, compensate


class InterventionTests(unittest.TestCase):
    def test_orthogonal_reference_preserves_scale_but_not_direction(self):
        g = torch.Generator().manual_seed(326)
        x = torch.randn(2, 24, generator=g, dtype=torch.float64)
        rotated = random_basis(x, 18101)
        torch.testing.assert_close(x @ x.T, rotated @ rotated.T, rtol=1e-13, atol=1e-13)
        self.assertFalse(torch.allclose(x, rotated))

    def test_ablation_retains_covariance_from_longer_jacobians(self):
        g = torch.Generator().manual_seed(860)
        slope = torch.randn((6, 30, 2), generator=g)
        y = torch.randn((6, 30), generator=g)
        cfg = FeedbackConfig()
        expected = y.clone()
        expected[:, 10:] = 0
        torch.testing.assert_close(one_residual(slope, y, cfg), compensate(slope, expected, cfg))
        self.assertFalse(torch.allclose(one_residual(slope, y, cfg),
                                        compensate(slope[:, :10], y[:, :10], cfg)))

    def test_no_first_divergence_without_completed_long_windows(self):
        u = [0., 0., 0., 0., 1, .2, .3, 0.]
        v = [.04, .01, *u[2:]]
        self.assertEqual(first_divergence([u]*7, [u]*6+[v]), 6)
        self.assertEqual(first_change([u]*7, [u]*6+[v]), 6)
        self.assertEqual(first_change([u], [u]), -1)
        with self.assertRaises(ValueError):
            first_divergence([u]*6, [u]*5+[v])
        with self.assertRaises(ValueError):
            first_change([u]*2, [u])

    def test_contact_and_stop_are_separate(self):
        row = {"measurements": [[.08, .4, .005, 1, 0]]*50}
        self.assertEqual(classify(row, .09)["label"], "fast_entry")
        row["measurements"][-1] = [.08, .39, .005, 0, 0]
        self.assertEqual(classify(row, .09)["label"], "success")
        row["measurements"][-1][-1] = 1
        self.assertEqual(classify(row, .09)["label"], "wall")


if __name__ == "__main__":
    unittest.main()

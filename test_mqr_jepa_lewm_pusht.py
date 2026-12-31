"""Offline public PushT sampling, candidate decoding and counterfactual controls."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_lewm_pusht as audit

run, motor = audit.run, audit.motor


class SpectrumTests(unittest.TestCase):
    def test_no_future_metadata(self):
        info = dict(pixels=np.ones((3, 1, 8)), goal=np.full((3, 1, 8), 2.),
                    state=np.arange(6), action=np.ones((3, 1, 2)), goal_action=np.ones((3, 1, 2)),
                    terminated=np.zeros(3, dtype=bool))
        observed = run.images_only(info)
        self.assertEqual(set(observed), {"pixels", "goal", "terminated", "action"})
        self.assertFalse(observed["action"].any())

    def test_empirical_spectrum_and_marginal_energy(self):
        x = torch.ones((51, 2), dtype=torch.float64)
        power = motor.logged_power(x, torch.arange(26))
        self.assertAlmostEqual(float(power[0]), 25., places=10)
        self.assertLess(float(power[1:].max()), 1.e-20)
        basis = motor.cosine_basis()
        torch.testing.assert_close(basis @ basis.T, torch.eye(25, dtype=torch.float64), atol=1.e-13, rtol=0.)
        for k in motor.BASIS:
            m = motor.mapping(k, power)
            self.assertAlmostEqual(float(m.double().square().sum()), 25., places=5)
            self.assertGreater(float(torch.linalg.svdvals(m).min()), .31)

    def test_samples_and_motors_do_not_mix(self):
        torch.manual_seed(75)
        x = torch.zeros(1, 300, 5, 10)
        x[0, 8, 2, 3] = 1.
        m = motor.mapping("spectrum", torch.rand(25))
        y = motor.decode(x, m)
        self.assertEqual(float(y[0, :, :, ::2].norm()), 0.)
        self.assertEqual(int(y[0, :8].count_nonzero() + y[0, 9:].count_nonzero()), 0)
        torch.testing.assert_close(y[0, 8].view(25, 2)[:, 1], m[:, 11])

    def test_sources_cannot_cross_episodes(self):
        length = np.array([26, 51, 28])
        ep = np.repeat(np.arange(3), length)
        ids = motor.temporal_rows(ep, np.array([0, 26, 77]), length, np.array([1]))
        np.testing.assert_array_equal(ids, [0, 77, 78, 79])

    def test_public_selection_and_held_sources(self):
        length = np.full(600, 26)
        ep = np.repeat(np.arange(len(length)), 26)
        step = np.tile(np.arange(26), 600)
        sample = np.sort(np.random.default_rng(42).choice(599, 50, replace=False))
        held = np.setdiff1d(np.arange(600), sample)[:40]
        parts = run.selection(ep, step, length, held)
        np.testing.assert_array_equal(parts["public"][:, 1], sample)
        ids = np.concatenate([x[:, 1] for x in parts.values()])
        self.assertEqual(len(np.unique(ids)), len(ids))
        self.assertFalse(np.intersect1d(ids, held).size)


if __name__ == "__main__":
    unittest.main()

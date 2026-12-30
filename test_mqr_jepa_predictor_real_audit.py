"""Tests for episode-level retrospective comparisons and split-safe negative controls."""
import unittest

import numpy as np

from analysis import mqr_jepa_predictor_real as score


class TestRetrospective(unittest.TestCase):
    def test_mismatched_command_stays_in_real_group(self):
        ids = np.repeat(np.arange(136), 3)
        starts = np.column_stack([ids, np.tile([0, 25, 50], 136)])
        partner = score.run.negative_indices(starts)
        self.assertEqual(len(np.unique(partner)), len(ids))
        self.assertTrue((ids != ids[partner]).all())
        for lo, hi in ((0, 80), (80, 104), (104, 122), (122, 136)):
            mask = (ids >= lo) & (ids < hi)
            self.assertTrue(np.array_equal(mask, mask[partner]))

    def test_horizon_and_current_coordinates(self):
        rng = np.random.default_rng(2009)
        data = dict(z=rng.normal(size=(5, 11, 4)), raw=rng.normal(size=(5, 50, 2)))
        forecast = {"frozen": rng.normal(size=(5, 5, 4))}
        a = score.inputs("frozen", data, forecast)
        data["z"][:, 6:] = 0.
        data["raw"][:, 40:] += 1.
        b = score.inputs("frozen", data, forecast)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        np.testing.assert_allclose(b[:, 2, -2:]-a[:, 2, -2:], 10.)
        np.testing.assert_allclose(b[:, :, :4]+b[:, :, 4:8], forecast["frozen"][:, [0, 2, 4]])

    def test_refit_has_no_dependence_on_future_rows(self):
        rng = np.random.default_rng(3477)
        x = rng.normal(size=(17, 3, 5))
        y = rng.normal(size=(17, 3, 4))
        plan = score.refit(x[:13], y[:13], x[13:])
        y[13:] = 1.e6
        again = score.refit(x[:13], y[:13], x[13:])
        np.testing.assert_array_equal(plan, again)

    def test_equal_episode_weighting(self):
        episodes = np.r_[np.zeros(80), np.ones(2)]
        values = 2.*episodes
        estimate = score.prior.by_episode(values, episodes)
        self.assertEqual(estimate.mean(), 1.)
        self.assertNotAlmostEqual(estimate.mean(), values.mean())

    def test_exact_sign_flip_has_known_resolution(self):
        all_won = score.paired(np.ones(14))
        self.assertEqual(all_won["p"], 2./2**14)
        self.assertEqual(all_won["interval"], [1., 1.])
        self.assertEqual(score.paired(np.zeros(14))["p"], 1.)
        with self.assertRaises(ValueError):
            score.paired(np.zeros(95))


if __name__ == "__main__":
    unittest.main()

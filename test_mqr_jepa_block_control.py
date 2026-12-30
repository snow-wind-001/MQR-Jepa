"""Boundary checks for full-budget Direct execution of amplitude updates."""
from __future__ import annotations

import unittest

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from mqr.jepa.block_control import adjust, equal_energy, MEDIAN, MODES


class PlanAdapterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7319)
        self.scaler = StandardScaler().fit(rng.normal(.03, .12, (300, 2)))
        self.plan = rng.normal(size=(7, 5, 10)).astype(np.float32)
        a, b = torch.from_numpy(rng.normal(size=(2, 7, 7, 20)).astype(np.float32))
        b[:, 1] = a[:, 1]
        self.paths = a, b

    def test_relative_energy_is_per_example(self):
        raw = self.plan.reshape(7, 5, 5, 2)
        raw[0] = 0.
        gains = np.linspace(-.5, .5, 35).reshape(7, 5)
        common = equal_energy(raw, gains)
        self.assertTrue((common[0] == 0).all())
        self.assertTrue((common[:, 1:] == common[:, :1]).all())
        self.assertTrue((np.abs(common) <= .5).all())
        work = np.square(raw.astype(float)).sum((2, 3))
        np.testing.assert_allclose((work*common**2).sum(1), (work*gains**2).sum(1), atol=1e-14)
        with self.assertRaises(ValueError):
            equal_energy(raw, gains[:, 1:])

    def test_identical_perturbation_energy_after_normalization(self):
        original = self.plan.copy()
        a = adjust("block_ring", *self.paths, self.plan, self.scaler)
        b = adjust("block_equal", *self.paths, self.plan, self.scaler)
        np.testing.assert_allclose(a.delta_energy, b.delta_energy, atol=1.e-8, rtol=2.e-6)
        self.assertTrue(np.array_equal(original, self.plan))
        self.assertTrue(np.array_equal(a.angle, b.angle))
        self.assertLessEqual(a.peak_rounding, 1.e-7)
        self.assertEqual(a.plan.dtype, np.float32)

    def test_controls_cannot_read_previous_trajectory(self):
        _, y = self.paths
        with self.assertRaises(ValueError):
            adjust("block_identity", *self.paths, self.plan, self.scaler)
        with self.assertRaises(ValueError):
            adjust("block_median", None, y, self.plan, self.scaler)
        frozen = adjust("block_median", None, None, self.plan, self.scaler)
        np.testing.assert_array_equal(frozen.alpha, np.tile(MEDIAN, (7, 1)))
        no_prior = adjust("block_identity", None, y, self.plan, self.scaler)
        self.assertFalse(np.any(no_prior.angle))
        self.assertTrue(np.any(no_prior.alpha))

    def test_scale_zero_keeps_initial_bytes(self):
        x, y = self.paths
        y[:, 2:] = y[:, :1]
        for name in set(MODES)-{"block_median"}:
            plan = adjust(name, None if name == "block_identity" else x, y, self.plan, self.scaler)
            self.assertEqual(self.plan.tobytes(), plan.plan.tobytes())


if __name__ == "__main__":
    unittest.main()

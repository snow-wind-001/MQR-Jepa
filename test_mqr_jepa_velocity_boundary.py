import unittest

import numpy as np

from analysis import mqr_jepa_velocity_boundary as study


class VelocityBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.actions = np.random.default_rng(777).normal(size=(2, 8, 5, 2))

    def test_predicted_increment_is_local(self):
        x = self.actions
        first = study.predict(x)
        original = x.copy()
        x[:, 4:] = -1.
        second = study.predict(x)
        for key in first:
            np.testing.assert_array_equal(first[key][:, :4], second[key][:, :4])
        np.testing.assert_allclose(first["all"], study.integrate(original), rtol=0., atol=1.e-10)

    def test_state_decay(self):
        a, _ = study.dynamics()
        v = np.ones((2, 8, 2))
        x = np.zeros_like(self.actions)
        np.testing.assert_allclose(study.integrate(x, v), v*a**5, rtol=0., atol=1.e-14)
        self.assertLess(abs(a), .01)

    def test_exchange_preserves_instantaneous_action(self):
        x = self.actions
        table = study.predict(x)
        x[:, :, [1, 2]] = x[:, :, [2, 1]]
        other = study.predict(x)
        for key in ("last", "recent"):
            np.testing.assert_array_equal(table[key], other[key])
        np.testing.assert_array_equal(table["all"], other["swap"])
        self.assertGreater(np.max(abs(table["all"] - other["all"])), 0.)

    def test_bad_data_rejected(self):
        with self.assertRaises(ValueError):
            study.predict(self.actions[:, :, 1:])
        with self.assertRaises(ValueError):
            study.requests(self.actions.reshape(2, 8, 10), dict(mean=[0., 0.], std=[0., 1.]))
        self.actions[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            study.predict(self.actions)


if __name__ == "__main__":
    unittest.main()

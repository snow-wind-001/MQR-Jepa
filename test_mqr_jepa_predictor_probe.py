"""Synthetic probes exercise numerical and time-boundary contracts without data downloads."""
import unittest

import numpy as np
import torch

from mqr.jepa import content_probe as module


class TestContentProbe(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(98132)
        self.x = torch.randn(15, 8, 6, dtype=torch.float64)
        self.y = torch.randn(15, 7, 8, dtype=torch.float64)

    def test_past_direction_and_future_isolation(self):
        history = module.design(self.x, "history")
        self.assertTrue(torch.equal(history[:, :, :6], self.x[:, 1:]))
        torch.testing.assert_close(history[:, :, 6:], self.x.diff(dim=1))
        x = self.x.clone()
        x[:, 4:].neg_()
        self.assertTrue(torch.equal(module.design(x, "history")[:, :3], history[:, :3]))
        self.assertTrue(torch.equal(module.design(x, "difference", "wrong"),
                                    x[:, 1:]-x.roll(1, 0)[:, :-1]))
        self.assertFalse(module.design(x, "difference", "same").count_nonzero().item())

    def test_dual_matches_primal(self):
        x = self.x[:, 1:]
        p = module.Probe.fit(x, self.y, "linear")
        r = p.features.numpy()
        labels = self.y.numpy()
        for j, y in enumerate((labels, np.roll(labels, 1, axis=0))):
            y = y.reshape(-1, 8)
            u = np.linalg.solve(r.T@r+.01*len(r)*np.eye(r.shape[1]), r.T@(y-y.mean(0)))
            target = r@u+y.mean(0)
            np.testing.assert_allclose(p.predict(x).numpy()[:, :, j].reshape(-1, 8), target, atol=2.e-12)

    def test_quadratic_has_explicit_feature_map(self):
        x = self.x[0]
        v = x/np.sqrt(6.)
        phi = torch.cat([v, (v[:, :, None]*v[:, None]).flatten(1)], 1)
        torch.testing.assert_close(module.gram(x, x, "quadratic"), phi@phi.T)

    def test_rbf_matches_distance(self):
        a, b = self.x[:2]
        torch.testing.assert_close(module.gram(a, b, "rbf"), torch.exp(-torch.cdist(a, b).square()/12.))

    def test_test_set_never_recenters(self):
        x = module.design(self.x, "history")
        for k in module.KERNELS:
            p = module.Probe.fit(x[:10], self.y[:10], k)
            a = p.predict(x[10:])
            larger = torch.cat([x[10:], 3.*x[:3]])
            torch.testing.assert_close(p.predict(larger, 3)[:5], a, atol=1.e-11, rtol=0.)

    def test_constant_feature_is_not_a_source_of_information(self):
        x = torch.ones_like(self.x[:, 1:])
        for k in module.KERNELS:
            p = module.Probe.fit(x, self.y, k)
            torch.testing.assert_close(p.predict(x), self.y.mean((0, 1)).expand(15, 7, 2, 8))

    def test_input_restrictions(self):
        with self.assertRaises(ValueError):
            module.design(self.x, "frame", "wrong")
        with self.assertRaises(ValueError):
            module.Probe.fit(self.x, self.y, "linear")
        with self.assertRaises(ValueError):
            module.Probe.fit(self.x[:, 1:].float(), self.y, "rbf")

    def test_independent_unpenalized_intercept(self):
        from analysis.mqr_jepa_predictor_probe import independent

        x = module.design(self.x, "history")
        for k in module.KERNELS:
            p = module.Probe.fit(x[:11], self.y[:11], k)
            compare = independent(x[:11].numpy(), self.y[:11].numpy(), k)
            np.testing.assert_allclose(p.predict(x[11:]).numpy(), compare(x[11:].numpy()), atol=1.e-10)

    def test_angle_wrap_and_degenerate_direction(self):
        from analysis.mqr_jepa_predictor_probe import errors

        y = np.zeros((1, 2, 8))
        y[0, :, 4:6] = [np.sin(np.deg2rad(359)), np.cos(np.deg2rad(359))]
        guess = np.zeros_like(y)
        guess[0, 0, 4:6] = [np.sin(np.deg2rad(1)), np.cos(np.deg2rad(1))]
        q = errors(guess, y, np.ones(8))
        np.testing.assert_allclose(q["yaw_deg"], [[2.,180.]])
        np.testing.assert_array_equal(q["accurate"], [[True,False]])
        np.testing.assert_array_equal(q["undefined"], [[False,True]])


if __name__ == "__main__":
    unittest.main()

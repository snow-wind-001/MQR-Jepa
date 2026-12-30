"""Independent checks of actor-aware least squares and causal horizon masks."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa.actor_metric import ActorMetric, sensitivity


class MetricTest(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(51411)
        self.x, self.y = self.rand(17, 4, 9), self.rand(17, 9)
        self.j, self.e = self.rand(17, 3, 9), self.rand(17, 3)
        self.live = torch.arange(17) % 3 != 0

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.g, dtype=torch.float64)

    def test_gradient_includes_intent_through_current_embedding(self):
        z, goal = self.rand(4, 9), self.rand(4, 9)
        w = self.rand(9, 3).requires_grad_(True)

        def actor(v):
            return torch.tanh((v*(goal-v)) @ w)

        with torch.no_grad():
            a, jac = sensitivity(actor, z)
        exact = (1-a.square())[:, :, None]*w.T[None]*(goal-2*z)[:, None]
        torch.testing.assert_close(exact, jac, rtol=1.e-13, atol=1.e-13)
        self.assertFalse(a.requires_grad or jac.requires_grad or z.requires_grad)
        self.assertIsNone(w.grad)

    def test_dense_reference_and_history_updates(self):
        fit = ActorMetric()
        self.assertIsNone(fit.coefficients())
        for sl in (slice(0, 5), slice(5, 10), slice(10, None)):
            live = self.live[sl]
            fit.observe(self.x[sl], self.y[sl], live, self.j[sl][live], self.e[sl][live])
        x, y, j, e, live = (a.numpy() for a in (self.x, self.y, self.j, self.e, self.live))
        z = np.einsum("nad,npd->nap", j[live], x[live])
        matrices = (x.transpose(0, 2, 1).reshape(-1, 4)/np.linalg.norm(y),
                    z.reshape(-1, 4)/np.linalg.norm(e[live]))
        targets = (y.ravel()/np.linalg.norm(y), e[live].ravel()/np.linalg.norm(e[live]))
        for metric, subset in (("visual", [0]), ("motor", [1]), ("joint", [0, 1])):
            a, b = np.concatenate([matrices[i] for i in subset]), np.concatenate([targets[i] for i in subset])
            a = np.concatenate((a, np.sqrt(.05)*np.diag(np.linalg.norm(a, axis=0))))
            expected = np.linalg.lstsq(a, np.r_[b, np.zeros(4)], rcond=None)[0]
            np.testing.assert_allclose(expected, fit.coefficients(metric).numpy(), atol=2.e-14)
        self.assertEqual((fit.visual.count, fit.motor.count), (17, 11))

    def test_rescaling_actions_leaves_fit_invariant(self):
        fits = []
        for gain in (1., .0001, 137.):
            f = ActorMetric()
            f.observe(self.x, self.y, self.live, gain*self.j[self.live], gain*self.e[self.live])
            fits.append(f.coefficients())
        torch.testing.assert_close(fits[0], fits[1])
        torch.testing.assert_close(fits[0], fits[2])

    def test_no_motor_target_after_stop(self):
        f = ActorMetric()
        quiet = torch.zeros_like(self.live)
        f.observe(self.x, self.y, quiet)
        torch.testing.assert_close(f.coefficients("visual"), f.coefficients())
        self.assertIsNone(f.coefficients("motor"))
        torch.testing.assert_close(f.visual.coefficients(), f.coefficients())
        with self.assertRaises(ValueError):
            f.observe(self.x, self.y, quiet, self.j, self.e)
        self.assertEqual(f.visual.count, len(self.x))

    def test_exact_forecast_and_degenerate_columns(self):
        f = ActorMetric()
        f.observe(self.x, 0.*self.y, self.live, self.j[self.live], 0.*self.e[self.live])
        self.assertIsNone(f.coefficients())
        f = ActorMetric()
        f.observe(self.x*0., self.y, self.live, self.j[self.live], self.e[self.live])
        self.assertTrue(torch.equal(f.coefficients(), torch.zeros(4, dtype=self.x.dtype)))

    def test_inconsistent_observation_is_not_recorded(self):
        f = ActorMetric()
        with self.assertRaises(ValueError):
            f.observe(self.x, self.y, self.live, self.j, self.e)
        with self.assertRaises(ValueError):
            f.observe(self.x, self.y, self.live, self.j[self.live]*torch.nan, self.e[self.live])
        self.assertEqual(f.visual.count, 0)
        with self.assertRaises(ValueError):
            f.coefficients("illegal")


if __name__ == "__main__":
    unittest.main()

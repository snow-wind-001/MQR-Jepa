"""Offline invariants for the batch-causal linear response layer."""
import unittest

import torch

from mqr.jepa.intact_response import ARMS, OnlineResponse, ResponseConfig, response_axes


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(35122)

    def batch(self, h=5):
        path = torch.randn(5, h+1, 15, dtype=torch.float64, generator=self.generator)
        actions = torch.randn(5, h, 5, 2, dtype=torch.float64, generator=self.generator)
        return path, actions

    def test_norm_and_skew_contract(self):
        z, a = self.batch()
        x = z[:, -1]-z[:, 0]
        f = response_axes(z, a)
        for y in f.values():
            self.assertLess(float((x*y).sum(-1).abs().max()), 1e-11)
            self.assertTrue((y.norm(dim=-1) <= x.norm(dim=-1)+1e-11).all())
        self.assertGreater(float((f["swap"]-f["ring"]).norm()), .01)
        self.assertEqual(float(f["last"].norm()), 0.)
        self.assertTrue(all(torch.count_nonzero(t) == 0 for t in response_axes(*self.batch(h=1)).values()))

    def test_slot_isolation_and_empty_batch(self):
        z, a = self.batch()
        f = response_axes(z, a)
        z[1:] *= -100.
        a[1:] *= -3.
        changed = response_axes(z, a)
        for k in f:
            self.assertTrue(torch.equal(f[k][0], changed[k][0]))
        learner = OnlineResponse()
        frozen = learner.predict(z, a)
        learner.complete(torch.empty(0, dtype=torch.long), z[:0, 0])
        self.assertTrue(all(torch.equal(p, z[:, -1]) for p in frozen.values()))
        self.assertEqual(sum(learner.coefficients().values()), 0.)

    def test_no_same_batch_learning_or_duplicate_rows(self):
        z, a = self.batch()
        learner = OnlineResponse()
        with self.assertRaises(RuntimeError):
            learner.complete(torch.tensor([0]), z[:1, -1])
        predictions = learner.predict(z, a)
        with self.assertRaises(RuntimeError):
            learner.predict(z, a)
        for bad in ([3, 3], [-1, 3], [1, 5]):
            with self.assertRaises(ValueError):
                learner.complete(torch.tensor(bad), z[:2, -1])
        predictions["frozen"].zero_()
        learner.complete(torch.tensor([3, 1]), z[[3, 1], -1])
        self.assertTrue(all(v == 0. for v in learner.coefficients().values()))

    def test_independent_discounted_fit_and_bounded_forecast(self):
        learner = OnlineResponse()
        rows = torch.tensor([0, 2, 4])
        num, den = 0., 0.
        for t in range(6):
            z, a = self.batch()
            result = learner.predict(z, a)
            self.assertEqual(set(result), set(ARMS))
            d = z[:, -1]-z[:, 0]
            for y in result.values():
                self.assertTrue(((y-z[:, 0]).norm(dim=1) >= .5*d.norm(dim=1)-1e-12).all())
            target = z[:, -1]+(.3*(-1)**t)*d
            learner.complete(rows, target[rows])
            energy = float(d[rows].square().sum())
            num = num*.5+energy*.3*(-1)**t
            den = den*.5+energy
            self.assertAlmostEqual(num/(1.05*den), learner.coefficients()["longitudinal"], places=13)
            self.assertAlmostEqual(learner.coefficients()["ring"], 0., places=13)
        for factor in (-100., 100.):
            learner.predict(z, a)
            learner.complete(rows, (z[:, -1]+factor*d)[rows])
            self.assertEqual(learner.coefficients()["longitudinal"], .5 if factor > 0 else -.5)

    def test_skill_requires_completion_and_directional_information(self):
        z, a = self.batch()
        learner = OnlineResponse()
        target = z[:, -1] + .2*response_axes(z, a)["ring"]
        before = learner.predict(z, a)
        self.assertTrue(torch.equal(before["frozen"], before["ring"]))
        learner.complete(torch.arange(len(z)), target)
        after = learner.predict(z, a)
        self.assertLess((after["ring"]-target).norm(), (after["frozen"]-target).norm())
        torch.testing.assert_close(after["longitudinal"], after["frozen"], atol=1e-12, rtol=0.)
        with self.assertRaises(ValueError):
            ResponseConfig(ridge=0.)
        with self.assertRaises(ValueError):
            ResponseConfig(retention=-1.)


if __name__ == "__main__":
    unittest.main()

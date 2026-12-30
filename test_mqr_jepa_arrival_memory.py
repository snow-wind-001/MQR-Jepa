"""Causality, geometry and scoring checks for frozen-actor arrival calibration."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.mqr_jepa_arrival_memory import METHODS, Regression, masks, top1
from mqr.jepa.arrival_memory import (CommandFit, OnlineFit, Path, Prior, apply_readout,
                                     directions, rotate)


class ArrivalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(5213)
        self.x, self.p, self.a = self.rand(11, 7), self.rand(11, 5, 7), self.rand(11, 5, 4)

    def rand(self, *size):
        return torch.randn(*size, dtype=torch.float64, generator=self.rng)

    def prefix(self, k=5, block=slice(None)):
        return Path(self.x[block], self.p[block, :k], self.a[block, :k])

    def test_dense_rotation_and_orientation(self):
        path = self.prefix()
        h, s = path.state("ring")
        for i in range(len(h)):
            dense = torch.eye(12, dtype=torch.float64)
            for u, dz in zip(self.a[i], path.steps[i], strict=True):
                x = torch.cat([dz/np.sqrt(7.), u/2])
                v = x/x.norm()
                theta = x.norm().atan()
                top = torch.eye(11, dtype=x.dtype) + (theta.cos()-1.)*torch.outer(v, v)
                q = torch.cat((torch.cat((top, (v*theta.sin())[:, None]), 1),
                               torch.cat((-v*theta.sin(), theta.cos()[None]))[None]))
                self.assertAlmostEqual(torch.linalg.det(q).item(), 1., places=13)
                dense = q @ dense
            torch.testing.assert_close(torch.cat([h[i], s[i]]), dense[:, -1], atol=1.e-14, rtol=0.)
        torch.testing.assert_close(h.square().sum(1)+s[:, 0].square(), torch.ones_like(s[:, 0]),
                                   atol=2.e-15, rtol=0.)

    def test_quiet_is_exact_identity_and_order_is_not_commutative(self):
        h, s = self.rand(7, 15), self.rand(7, 1)
        a, b = rotate(h, s, torch.zeros_like(h))
        self.assertTrue(torch.equal(a, h) and torch.equal(b, s))
        for k in range(1, 6):
            p = self.prefix(k)
            self.assertEqual(torch.equal(p.memory("ring"), p.memory("swap")), k < 3)
            torch.testing.assert_close(p.memory("ring").norm(dim=1), p.displacement.norm(dim=1))
        steps = self.prefix().steps
        self.assertFalse(torch.equal(steps[:, 1], steps[:, 2]))

    def test_readout_uses_only_running_prefix(self):
        q = self.prefix(3)
        saved = q.memory("ring").clone()
        self.a[:, 3:] = 170.
        self.p[:, 3:] = 160.
        self.assertTrue(torch.equal(saved, self.prefix(3).memory("ring")))
        single = self.prefix(3, slice(0, 1))
        torch.testing.assert_close(saved[:1], single.memory("ring"))
        alt = Path(q.start, q.predicted, q.issued*0.)
        self.assertFalse(torch.allclose(alt.memory("ring"), saved))
        torch.testing.assert_close(alt.memory("ring"), q.memory("no_action"))

    def test_feedback_keeps_corresponding_survivors(self):
        first = self.prefix(5, slice(0, 8))
        later = self.prefix(3, slice(8, 11))
        ids = torch.tensor([1, 5, 6])
        prior = Prior.store(first, "ring").select(ids)
        e, product = prior.features(later, later.memory("ring"))
        self.assertTrue(torch.equal(e, later.start-first.endpoint[ids]))
        self.assertTrue(torch.all(product.abs() <= e.abs()+1.e-13))
        first.predicted[ids, -1] = 59.
        self.assertFalse(torch.equal(prior.endpoint, first.endpoint[ids]))
        self.assertEqual(directions(later, "ring", prior).shape, (3, 6, 7))
        self.assertEqual(directions(later, "no_feedback").shape, (3, 4, 7))
        quiet = Path(prior.endpoint, later.predicted, later.issued)
        self.assertEqual(torch.count_nonzero(directions(quiet, "ring", prior)[:, -2:]).item(), 0)
        with self.assertRaises(ValueError):
            directions(later, "sum", prior)

    def test_update_matches_augmented_least_squares(self):
        path, y = self.prefix(), self.rand(11, 7)
        x = directions(path, "ring")
        fit = OnlineFit()
        cold = fit.predict(path, "ring")
        self.assertTrue(torch.equal(cold, path.endpoint))
        for part in (slice(0, 2), slice(2, 9), slice(9, None)):
            fit.observe(x[part], y[part])
        self.assertEqual(fit.count, 11)
        a = x.transpose(1, 2).reshape(-1, x.shape[1]).numpy()
        reg = np.diag(np.sqrt(.05)*np.linalg.norm(a, axis=0))
        w = np.linalg.lstsq(np.r_[a, reg], np.r_[y.numpy().ravel(), np.zeros(len(reg))], rcond=None)[0]
        np.testing.assert_allclose(fit.coefficients().numpy(), w, atol=1.e-13)
        p = fit.predict(path, "ring")
        np.testing.assert_allclose((p-cold).numpy().ravel(), a @ w, atol=1.e-13)
        self.assertTrue(torch.equal(cold, path.endpoint))

    def test_zero_features_are_finite_and_neutral(self):
        path = Path(self.x, self.x[:, None].expand(-1, 5, -1), self.a*0.)
        for mode in ("ring", "fifo", "last", "sum", "ema", "swap"):
            self.assertTrue(torch.equal(path.memory(mode), torch.zeros_like(self.x)))
        fit = OnlineFit()
        x = self.rand(11, 3, 7)*0.
        fit.observe(x, self.x)
        self.assertTrue(torch.equal(apply_readout(self.x, x, fit.coefficients()), self.x))
        self.assertTrue(torch.equal(directions(self.prefix(1), "ring"), directions(self.prefix(1), "endpoint")))

    def test_command_control_matches_full_fit(self):
        x = CommandFit.inputs(self.x, self.a[:, :2], (self.x*2., self.a))
        y = self.rand(11, 7)
        a, b = CommandFit(), CommandFit()
        self.assertTrue(torch.equal(a.predict(self.x, x), self.x))
        a.observe(x[:4], y[:4])
        a.observe(x[4:], y[4:])
        b.observe(x, y)
        torch.testing.assert_close(a.coefficients(), b.coefficients(), atol=1.e-12, rtol=0.)

    def test_prediction_batch_precedes_any_update(self):
        a, b = Regression(), Regression()
        slots = torch.tensor([2, 3, 6])
        valid = torch.ones((11, 5), dtype=torch.bool)
        valid[8:, 2:] = False
        y = self.rand(11, 5, 7)
        corrupted = y.clone()
        corrupted[~valid] = 1.e5
        p, pa = a.forecast(self.x, self.p, self.a, slots)
        q, pb = b.forecast(self.x, self.p, self.a, slots)
        self.assertTrue(all(f.count == 0 for f in a.fits.values()))
        a.complete(pa, y, valid, 8)
        b.complete(pb, corrupted, valid, 8)
        self.assertEqual(a.state(), b.state())
        self.assertTrue(all(torch.equal(p[key], q[key]) for key in p))
        after, _ = a.forecast(self.x, self.p, self.a, slots)
        ix = METHODS.index("ring")
        self.assertFalse(torch.equal(after[1, 1][ix], p[1, 1][ix]))
        self.assertTrue(torch.equal(after[1, 5][ix], p[1, 5][ix]))
        self.assertEqual(a.fits[1, 2, "ring"].count, 3)

    def test_terminal_measurements_not_next_actions(self):
        stops = np.array([3, 5, 24, 25, 26, 30, 49, 50])
        slots = np.r_[np.arange(8), np.arange(4, 8)]
        plan = np.r_[np.zeros(8), np.ones(4)]
        reached, can_act = masks(stops, plan, slots)
        self.assertEqual(int(reached.sum()), int((stops//5).sum()))
        self.assertEqual(int(can_act.sum()), int(((stops-1)//5).sum()))
        self.assertTrue(reached[9, 0] and not can_act[9, 0])
        self.assertTrue(reached[-1, 4] and not can_act[-1, 4])
        slots[-1] = 0
        with self.assertRaises(ValueError):
            masks(stops, plan, slots)

    def test_ties_are_not_perfect_retrieval(self):
        actual = np.array([[1., 2.], [1., 2.], [2., 1.]])
        np.testing.assert_array_equal(top1(actual[None], actual), [[.5, .5, 1.]])

    def test_malformed_input(self):
        for bad in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                OnlineFit(bad)
        with self.assertRaises(ValueError):
            Prior.store(self.prefix(4), "ring")
        with self.assertRaises(ValueError):
            Path(self.x, self.p, self.a[:, :2])
        with self.assertRaises(ValueError):
            self.prefix(5).state("secret")
        with self.assertRaises(ValueError):
            Path(self.x, self.p*torch.nan, self.a)


if __name__ == "__main__":
    unittest.main()

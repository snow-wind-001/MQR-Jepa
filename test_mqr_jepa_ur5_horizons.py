"""Check shared horizon fitting, conditioning and deployment boundaries without recordings."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_ur5_horizons as audit
from mqr.jepa import response_horizons as h


class Horizons(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(6722)
        u = torch.randn(4, 64, 2, dtype=torch.float64, generator=rng)
        self.n = torch.tensor([64, 25, 38, 45])
        self.y = .5*u + .01*torch.randn(u.shape, dtype=u.dtype, generator=rng)
        for i, count in enumerate(self.n):
            u[i, count:] = 0
            self.y[i, count:] = 0
        self.x = h.Commands(u, self.n)
        self.model = h.MultiHorizon(self.x, self.y)

    def test_all_windows_and_forecasts(self):
        tau = float(self.model.limit)
        windows = []
        for a, y, n in zip(self.x.u, self.y, self.n, strict=True):
            pos = np.cumsum(np.vstack((np.zeros((1, 2)), y.numpy()[:n])), 0)
            windows.append(audit.windows(a.numpy()[:n], pos, tau))
        heads = audit.solve(windows)
        output = self.model.predict(self.x)
        self.assertEqual(set(heads), set(self.model.fixed))
        for k, w in self.model.fixed.items():
            audit.verify(w.numpy(), heads[k], 1.e-11)
        for t in h.LAGS:
            values = [audit.forecast(self.x.u[i, :n].numpy(), windows[i][t], heads, heads, t, 0)
                      for i, n in enumerate(self.n)]
            for key in h.METHODS:
                audit.verify(output[key][t].numpy(), np.vstack([v[key] for v in values]), 1.e-11)

    def test_equivalent_first_order_exponential(self):
        states = h.trajectory(self.x.u, "ring1")
        ema = torch.zeros_like(states[:, 0])
        for j in range(64):
            ema = (ema + self.x.u[:, j]) * np.sqrt(.5)
            self.assertTrue(torch.equal(states[:, j+1], ema))

    def test_anchor_reuses_all_cross_terms(self):
        self.model.predict(self.x)
        self.model.reveal(self.y * -2.)
        # A sample in two equal batches is seen once at each of two target scales.
        current = self.model.weights()
        for key, first in self.model.fixed.items():
            torch.testing.assert_close(current[key], -.5*first, rtol=1.e-11, atol=1.e-12)
            if key.endswith("_anchor"):
                self.assertTrue(torch.equal(current[key][:2], current[key.split("_")[0]+"_static"]))

    def test_window_influence_starts_and_ends_at_exact_bounds(self):
        u = torch.ones(2, 80, 2, dtype=torch.float64)
        u[0, 30] = 50.
        x = h.Commands(u, torch.tensor([80, 80]))
        for t in h.LAGS:
            weights = h.window_weight(x, h.previous.cutoff(x), t)
            self.assertEqual(torch.where(weights[0] < 1)[0].tolist(), list(range(31-t, 56)))
            self.assertTrue((weights[1] == 1.).all())

    def test_only_past_and_known_window_affect_output(self):
        u = self.x.u.clone()
        u[0, 37:] *= -10.
        q = h.Commands(u, self.n)
        y = self.model.predict(self.x)
        z = h.MultiHorizon(self.x, self.y).predict(q)
        for name in h.METHODS:
            for t in h.LAGS:
                self.assertTrue(torch.equal(y[name][t][:38-t], z[name][t][:38-t]), (name, t))

    def test_intervention_on_prior_only(self):
        out = self.model.predict(self.x)
        weights = self.model.fixed["multi_ring1"]
        for t in h.LAGS:
            for j in (0, 1, 11):
                for tag in ("reset", "swap"):
                    u = self.x.u[0].clone()
                    if tag == "reset":
                        u[:j] = 0.
                    elif j >= 2:
                        u[j-2:j] = u[j-2:j].flip(0)
                    states = h.trajectory(u[None], "ring1")[0]
                    x = torch.cat((u[j:j+t].sum(0), states[j+t]-states[j]))
                    torch.testing.assert_close(out[tag][t][j], x @ weights, rtol=1.e-13, atol=1.e-13)

    def test_selector_no_skip_and_prioritizes_smaller_order(self):
        order = h.Order()
        for n in range(4):
            order.reveal([5., 3., 1.])
            self.assertEqual(order.index, (0, 0, 1, 2)[n])
        for _ in range(3):
            order.reveal([1., 2., 4.])
        self.assertEqual(order.index, 1)
        for _ in range(3):
            order.reveal([.9, 1., .5])
        self.assertEqual(order.index, 0)
        for _ in range(3):
            order.reveal([1., .991, .1])
        self.assertEqual(order.index, 0)
        with self.assertRaises(ValueError):
            order.reveal([.2, float("nan"), .5])

    def test_immutable_forecast_and_prequential_order(self):
        other = h.MultiHorizon(self.x, self.y)
        with self.assertRaises(RuntimeError):
            self.model.reveal(self.y)
        other.predict(self.x)
        predictions = self.model.predict(self.x)
        for k in h.TIERS:
            predictions[k][25].add_(10.)
        with self.assertRaises(RuntimeError):
            self.model.predict(self.x)
        self.assertEqual(self.model.reveal(self.y), other.reveal(self.y))

    def test_invalid_batch_cannot_advance_time(self):
        self.model.predict(self.x)
        before = self.model.record()
        data = self.y.clone()
        data[1, -1] = 1.
        with self.assertRaises(ValueError):
            self.model.reveal(data)
        self.assertEqual(self.model.record(), before)
        self.model.reveal(self.y)
        self.assertNotEqual(self.model.record(), before)


if __name__ == "__main__":
    unittest.main()

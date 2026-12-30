"""Causal checks without external data or accelerators."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_ur5_response as audit
from mqr.jepa import actuator_response as live


class ActuatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99037)
        self.u = torch.randn(6, 55, 2, dtype=torch.float64)
        self.y = self.u * .7 + .1 * torch.randn_like(self.u)
        self.count = torch.full((6,), 55)
        self.x = live.Commands(self.u, self.count)

    def test_known_past_filters(self):
        for kind in live.KINDS:
            x = live.rows(self.u, kind).numpy()
            y = np.stack([audit.contexts(a, kind) for a in self.u.numpy()])
            np.testing.assert_allclose(x, y, atol=2.e-14, rtol=0.)
            self.assertFalse(x[:, 0, 2:].any())

    def test_prequential_protocol(self):
        student = live.Response(self.x, self.y)
        with self.assertRaises(RuntimeError):
            student.reveal(self.y)
        one = student.predict(self.x)
        with self.assertRaises(RuntimeError):
            student.predict(self.x)
        student.reveal(-self.y)
        two = student.predict(self.x)
        self.assertTrue(torch.equal(one["ring3_online"][25], two["ring3_fixed"][25]))
        self.assertFalse(torch.equal(one["ring3_online"][25], two["ring3_online"][25]))

    def test_no_future_command(self):
        student = live.Response(self.x, self.y)
        other = live.Response(self.x, self.y)
        x = self.u.clone()
        x[:, 28:] += 1.
        future = live.Commands(x, self.count)
        self.assertTrue(torch.equal(live.influence(self.x, student.limit)[:, :28],
                                    live.influence(future, student.limit)[:, :28]))
        a, b = student.predict(self.x), other.predict(future)
        for name in live.METHODS:
            for h in live.LAGS:
                n = 55 - h + 1
                old = a[name][h].view(6, n, 2)
                new = b[name][h].view(6, n, 2)
                self.assertTrue(torch.equal(old[:, :29-h], new[:, :29-h]), (name, h))

    def test_frozen_counterfactuals_use_only_earlier_commands(self):
        student = live.Response(self.x, self.y)
        forecasts = student.predict(self.x)
        u = self.u.numpy()[0]
        head = student.fixed["ring3"].numpy()
        for t in (0, 1, 2, 29):
            rev = u.copy()
            if t >= 2:
                rev[[t-1, t-2]] = rev[[t-2, t-1]]
            for h in live.LAGS:
                reset = audit.contexts(u[t:t+h], "ring3") @ head
                swap = audit.contexts(rev, "ring3")[t:t+h] @ head
                np.testing.assert_allclose(reset.sum(0), forecasts["reset"][h][t], atol=1.e-14)
                np.testing.assert_allclose(swap.sum(0), forecasts["swap"][h][t], atol=1.e-14)

    def test_independent_ridge_and_all_horizons(self):
        student = live.Response(self.x, self.y)
        curves = student.predict(self.x)
        weights = live.influence(self.x, student.limit).flatten().numpy()
        data = {k: np.stack([audit.contexts(u, k) for u in self.u.numpy()]) for k in live.KINDS}
        heads = {name: audit.solve(data[k].reshape(330, -1), self.y.numpy().reshape(330, -1),
                                   weights if robust else np.ones(330), name == "scalar")
                 for name, k, robust in live.RULES}
        for h in live.LAGS:
            first = {k: v[0] for k, v in data.items()}
            pred = audit.predictions(self.u[0].numpy(), first, heads, heads, h)
            for name in live.METHODS:
                audit.verify(pred[name], curves[name][h][:56-h].numpy())

    def test_pad_sequences_do_not_contaminate(self):
        u = self.u.clone()
        lengths = self.count.clone()
        lengths[0] = 22
        with self.assertRaises(ValueError):
            live.Commands(u, lengths)
        u[0, 22:] = 0.
        x = live.Commands(u, lengths)
        pred = live.Response(self.x, self.y).predict(x)
        self.assertEqual(pred["command"][25].shape, (5*31, 2))
        self.assertTrue(torch.equal(pred["command"][25][0], live.cumulative(self.u)[25][1, 0]))
        torch.testing.assert_close(pred["command"][25][0], self.u[1, :25].sum(0), rtol=0., atol=1.e-14)

    def test_robust_weight_decays_for_26_uses_and_resets(self):
        x = self.u.new_ones(self.u.shape)
        x[1, 5] = 12.
        batch = live.Commands(x, self.count)
        w = live.influence(batch, live.cutoff(batch))
        self.assertTrue(torch.all(w[1, 5:31] < .01))
        self.assertEqual(int((w < 1).sum()), 26)

    def test_no_empty_support(self):
        with self.assertRaises(ValueError):
            live.Response(live.Commands(self.u * 0, self.count), self.y)


if __name__ == "__main__":
    unittest.main()

"""Check observable history, queue warmup and isolation before simulation."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.mqr_jepa_delay_start import delayed_action
from mqr.jepa.delay_observer import CONTROLS, DelayObserver
from mqr.jepa.delay_start import ARMS, Executor, Reference, horizon
from mqr.jepa.neural_push import NeuralPush, mirror, motor


class TestDelayStart(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(923719)
        self.net = NeuralPush(torch.zeros(23), torch.ones(23)).requires_grad_(False).eval()
        self.ref = Reference.fit(self.net, {"current": torch.randn(128, 23), "actions": torch.randn(128, 2),
                                            "future": torch.randn(128, 23)})
        self.signs = torch.tensor([1., -1., -1., 1.])

    def new(self, mode: str, **kw):
        return Executor(self.net, self.ref, self.signs, mode, **kw)

    def test_warm_start_has_no_initial_artificial_actions(self):
        for lag in range(6):
            for t in range(10):
                x = torch.randn(3, 6)
                self.assertEqual(horizon("warm", t, x, lag).tolist(), [min(t, lag)]*3)
                self.assertEqual(horizon("full", t, x, lag).tolist(), [lag]*3)
                self.assertTrue(torch.equal(horizon("blind", t, x, None), x.argmin(1)))
                self.assertFalse(horizon("direct", t, x, None).any())

    def test_reject_delay_leak_and_repeated_updates(self):
        for name in ARMS:
            if name.startswith(("full_", "warm_")):
                with self.assertRaises(ValueError):
                    self.new(name)
            else:
                with self.assertRaises(ValueError):
                    self.new(name, known=3)
        op = self.new("blind_jepa")
        x = torch.randn(4, 23)
        op.issue(x)
        with self.assertRaises(ValueError):
            op.issue(x)
        op.observe(x+.1)
        with self.assertRaises(ValueError):
            op.observe(x)

    def test_first_three_methods_match_previous_implementation(self):
        for old, new, extra in (("direct", "direct", {}), ("known", "full_jepa", {"known": 5}),
                                ("ridge_velocity", "blind_jepa", {})):
            a = DelayObserver(self.net, self.ref, self.signs, CONTROLS[old], **extra)
            b = self.new(new, **extra)
            for _ in range(12):
                x, y = torch.randn(2, 4, 23)
                for l, r in zip(a.issue(x), b.issue(x), strict=True):
                    self.assertTrue(torch.equal(l, r))
                self.assertTrue(torch.equal(a.observe(y), b.observe(y)))
                self.assertTrue(torch.equal(a.score, b.score))
            self.assertEqual((a.calls, a.rows), (b.calls, b.rows))

    def test_independent_transport_with_truncated_end(self):
        commands = np.arange(80).reshape(4, 10, 2)
        ix = np.array([0, 2, 3])
        for lag in range(6):
            played = np.stack([delayed_action(commands, ix, i, lag) for i in range(10)], 1)
            expected = np.zeros_like(played)
            expected[:, lag:] = commands[ix, :10-lag]
            np.testing.assert_array_equal(expected, played)
        with self.assertRaises(ValueError):
            delayed_action(commands, ix, 0, 6)

    def test_warm_sham_and_fifo(self):
        full, sham, fifo = [self.new("warm_"+name, known=5) for name in ("jepa", "sham", "fifo")]
        for i in range(10):
            x, y = torch.randn(2, 4, 23)
            a, lag = full.issue(x)
            b, _ = sham.issue(x)
            c, _ = fifo.issue(x)
            self.assertEqual(lag.tolist(), [min(i, 5)]*4)
            self.assertTrue(torch.equal(a, c))
            if i == 0:
                self.assertTrue(torch.equal(a, b))
            else:
                z = self.net.encode(mirror(x, self.signs))
                expected = motor(self.net.policy(z, None, "jepa").action, self.signs)
                self.assertTrue(torch.equal(expected, b))
            for op in (full, sham, fifo):
                op.observe(y)
            self.assertEqual((full.calls, full.rows), (sham.calls, sham.rows))

    def test_arms_do_not_depend_on_neighbor_slot(self):
        for mode in ARMS:
            kw = {"known": 2} if mode.startswith(("warm_", "full_")) else {}
            one, two = self.new(mode, **kw), self.new(mode, **kw)
            for _ in range(6):
                x, y = torch.randn(2, 4, 23)
                x2, y2 = x.clone(), y.clone()
                x2[1:] += 2.
                y2[1:] -= 4.
                for a, b in zip(one.issue(x), two.issue(x2), strict=True):
                    self.assertTrue(torch.equal(a[:1], b[:1]))
                one.observe(y)
                two.observe(y2)


if __name__ == "__main__":
    unittest.main()

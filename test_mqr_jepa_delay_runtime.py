"""Compare streaming inference with the full audit policy, including regime changes."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.delay_runtime import DelayAwarePolicy
from mqr.jepa.delay_start import Executor, Reference
from mqr.jepa.neural_push import NeuralPush


class TestDelayInference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(712113)
        self.model = NeuralPush(torch.zeros(23), torch.ones(23)).requires_grad_(False).eval()
        self.ref = Reference.fit(self.model, dict(current=torch.randn(200, 23), actions=torch.randn(200, 2),
                                                   future=torch.randn(200, 23)))

    def test_exact_online_outputs_and_no_mutation(self):
        before = self.model.fingerprint()
        for mode in ("body", "jepa"):
            for width in (1, 2, 7, 64):
                signals = torch.randn(27, width, 23)
                original = signals.clone()
                side = torch.randn(width).sign()
                full = Executor(self.model, self.ref, side, "blind_"+mode)
                opt = DelayAwarePolicy(self.model, self.ref, side, rollout=mode)
                streamed = DelayAwarePolicy(self.model, self.ref, side, rollout=mode)
                for x, y in zip(signals[:-1], signals[1:]):
                    a, k = full.issue(x)
                    b, n = opt.issue(x)
                    self.assertTrue(torch.equal(k, n))
                    self.assertTrue(torch.equal(a, b), (mode, width, int(n.max()), float((a-b).abs().max())))
                    self.assertTrue(torch.equal(a, streamed.step(x)))
                    full.observe(y)
                    opt.observe(y)
                self.assertTrue(torch.equal(signals, original))
        self.assertEqual(self.model.fingerprint(), before)

    def test_lag_zero_after_positive_lag_reuses_correct_batch_predictions(self):
        side = torch.ones(3)
        for mode in ("body", "jepa"):
            full = Executor(self.model, self.ref, side, "blind_"+mode)
            opt = DelayAwarePolicy(self.model, self.ref, side, rollout=mode)
            for j in range(7):
                x, y = torch.randn(2, 3, 23)
                if j == 5:
                    # Force mixed requested lags, then force a switch to zero.
                    full.score[:] = 10.
                    full.score[torch.arange(3), [1, 0, 4]] = 0.
                    opt._score.copy_(full.score)
                    opt._delay = full.score.argmin(1)
                a, k = full.issue(x)
                b, n = opt.issue(x)
                self.assertTrue(torch.equal(a, b) and torch.equal(k, n))
                if j == 5:
                    full.score[:, 0] -= 50.
                    opt._score.copy_(full.score)
                full.observe(y)
                opt.observe(y)
                if j == 5:
                    self.assertTrue(torch.equal(opt._previous, full.previous))

    def test_reset_errors_and_external_buffer_reuse(self):
        side = torch.tensor([1., -1.])
        op = DelayAwarePolicy(self.model, self.ref, side)
        first, second = torch.randn(2, 2, 23)
        ref, _ = op.issue(first)
        peak = op.state_bytes()
        with self.assertRaises(RuntimeError):
            op.issue(first)
        op.observe(second)
        with self.assertRaises(RuntimeError):
            op.observe(second)
        op.reset()
        self.assertLess(op.state_bytes(), peak)
        x = first.clone()
        self.assertTrue(torch.equal(ref, op.step(x)))
        x.zero_()
        with self.assertRaises(ValueError):
            op.step(second*float("nan"))
        new = op.step(second)
        op.reset()
        op.step(first)
        self.assertTrue(torch.equal(op.step(second), new))
        op.reset(torch.ones(1))
        self.assertEqual(op.step(first[:1]).shape, (1, 2))

    def test_no_hidden_latency_or_model_training(self):
        for flags in ({"rollout": "oracle"}, {"rollout": "direct"}):
            with self.assertRaises(ValueError):
                DelayAwarePolicy(self.model, self.ref, torch.ones(1), **flags)
        with self.assertRaises(TypeError):
            DelayAwarePolicy(self.model, self.ref, torch.ones(1), known=2)
        with self.assertRaises(ValueError):
            DelayAwarePolicy(self.model, self.ref, torch.zeros(1))
        with self.assertRaises(ValueError):
            DelayAwarePolicy(self.model.train(), self.ref, torch.ones(1))


if __name__ == "__main__":
    unittest.main()

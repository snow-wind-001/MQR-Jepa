"""Causal and geometric invariants of source-conditioned tangent filtering."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.response_memory import HarmonicTrace, ResponseBasis
from mqr.jepa.route_a_p1_bidirectional import BidirectionalMQRJEPAWorldModel


class ResponseMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.model = BidirectionalMQRJEPAWorldModel().eval()
        self.obs = torch.randn(7, 11, 16)
        self.act = torch.tensor([[.5, 0.], [.6, 0.], [.6, 0.], [0., .7], [0., .7], [0., .7],
                                 [-.4, -.3], [-.4, -.3], [-.4, -.3], [0., 0.]]).expand(7, 10, 2)
        self.basis = ResponseBasis.fit(self.model, self.obs, self.act)

    def test_only_frozen_input_jacobian(self):
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertFalse(self.basis.weights.requires_grad)
        other = ResponseBasis.fit(self.model, self.obs, self.act, direction="empirical")
        self.assertGreater(float((self.basis.weights - other.weights).norm()), .01)

    def test_source_moments_and_explicit_cosine(self):
        for memory in ("ring", "sum", "cosine", "first", "reverse", "ema"):
            f = self.basis.compile(memory)
            s = HarmonicTrace.empty(self.act[:, 0])
            for t in range(10):
                s = f.update(s, t, self.obs[:, t], self.act[:, t], self.obs[:, t+1])
            torch.testing.assert_close(s.read(memory).mean(0), f.center, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(s.read(memory).std(0), f.spread, atol=1e-5, rtol=1e-5)
        a = self.basis.compile("ring")
        b = self.basis.compile("cosine")
        torch.testing.assert_close(a.center, b.center)
        torch.testing.assert_close(a.spread, b.spread)
        shifted = self.obs * 7
        torch.testing.assert_close(a.estimate(shifted, self.act).gain, b.estimate(shifted, self.act).gain)

    def test_harmonic_order_and_silence(self):
        f = self.basis.compile("ring")
        s = HarmonicTrace.empty(self.act[:, 0])
        for t in range(6):
            s = f.update(s, t, self.obs[:, t], self.act[:, t], self.obs[:, t+1])
        for t in range(6, 10):
            other = f.update(s, t, self.obs[:, t], self.act[:, t], self.obs[:, t+1])
            for name, v in vars(s).items():
                torch.testing.assert_close(v, getattr(other, name), atol=0, rtol=0)
        torch.testing.assert_close(s.dc, self.basis.source_impulses.sum(1))
        self.assertGreater((s.read("ring") - s.dc).abs().sum().item(), .01)
        other = s.step(torch.zeros_like(s.dc), f.cosine[0], f.sine[0])
        torch.testing.assert_close(other.real.square() + other.imag.square(), s.real.square() + s.imag.square())

    def test_no_cross_episode_information(self):
        f = self.basis.compile("sum")
        x = 5 * self.obs
        expected = f.estimate(x[:1], self.act[:1])
        x[1:] *= -500
        actual = f.estimate(x, self.act)
        torch.testing.assert_close(expected.gain, actual.gain[:1])
        torch.testing.assert_close(expected.ratio, actual.ratio[:1])

    def test_velocity_known_solution_and_bad_schedule(self):
        velocities = torch.zeros_like(self.obs)
        velocities[:, 1:, 2:4] = self.act.cumsum(1)
        f = ResponseBasis.fit(self.model, velocities, self.act, direction="velocity").compile("ring")
        trial = velocities.clone()
        trial[..., 2] *= 2
        trial[..., 3] *= -1
        actual = f.estimate(trial, self.act)
        torch.testing.assert_close(actual.gain, torch.tensor([.25, -1.]).expand(7, 2))
        with self.assertRaisesRegex(ValueError, "command"):
            f.estimate(trial, self.act.roll(1, 1))
        with self.assertRaisesRegex(ValueError, "completed"):
            f.estimate(trial[:, :-1], self.act)
        trial[0, 2, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            f.estimate(trial, self.act)


if __name__ == "__main__":
    unittest.main()

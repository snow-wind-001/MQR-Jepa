"""Causality, aliasing and numerical invariants of the action-history readout."""
import math
import unittest

import torch

from mqr.jepa.boundary_memory import (
    Admission, Evidence, Head, HistoryFit, OnlineHistory, encode, evidence, harmonics,
)
from mqr.jepa.signed_stream import FirstSolve


class HistoryChecks(unittest.TestCase):
    def setUp(self):
        self.rand = torch.Generator().manual_seed(67211)
        self.x = self.noise(19, 5, 2)
        self.z = self.noise(19, 9)
        self.a = self.noise(19, 25, 2)
        self.b = FirstSolve(self.z, self.noise(19, 5, 9), self.a, torch.arange(3),
                            self.noise(3, 9), 1.)

    def noise(self, *shape):
        return torch.randn(*shape, generator=self.rand, dtype=torch.float64)

    def test_rotation_and_fourier(self):
        t = torch.arange(4, -1, -1, dtype=torch.float64)
        a = 2*math.pi*t/5
        q = torch.stack([torch.ones_like(t)/math.sqrt(2), a.cos(), a.sin(),
                         (2*a).cos(), (2*a).sin()])*math.sqrt(.4)
        y = harmonics(self.x, 2)
        torch.testing.assert_close(y, q@self.x, atol=1.e-13, rtol=0.)
        torch.testing.assert_close(q.T@y, self.x, atol=1.e-13, rtol=0.)
        self.assertGreater((harmonics(self.x)-encode(self.x, "swap")).abs().sum(), 1.)

    def test_omitted_second_frequency(self):
        t = torch.arange(5, dtype=torch.float64)
        miss = (4*math.pi*t/5).cos()[None, :, None].expand(19, 5, 2)
        self.assertLess(harmonics(miss).abs().max(), 1.e-14)
        self.assertGreater(harmonics(miss, 2).abs().max(), 1.)

    def test_boundary_telescope(self):
        a, b = evidence(self.b, self.x)
        for name in ("change", "command"):
            expected = getattr(b, name)
            part = getattr(a, name)
            total = part.unflatten(0, (19, 5)).sum(1)
            torch.testing.assert_close(expected, total[:3], atol=1.e-13, rtol=0.)
        torch.testing.assert_close(a.visual.unflatten(0, (19, 5)).sum(1), self.b.imagined[:, -1]-self.z)
        torch.testing.assert_close(b.visual, self.b.measured-self.z[:3])
        self.assertFalse(torch.equal(b.visual, self.b.imagined[:3, -1]-self.z[:3]))
        self.assertEqual(len(a.command), 95)
        self.assertEqual(len(b.command), 3)

    def test_exact_closed_loop_request(self):
        h = Head("harmonic", self.noise(9, 2), self.noise(6, 2))
        z = self.noise(19, 9)
        result, req, _, _ = h.plan(self.z, z, self.x, self.a, 1.e4)
        torch.testing.assert_close(h.read(z-self.z, result[:, -5:]-self.x), result.sum(1), atol=1.e-12, rtol=0.)
        torch.testing.assert_close(result.sum(1)-self.a.sum(1), req)
        clipped = h.plan(self.z, z, self.x, self.a, .025)[0]
        self.assertTrue(torch.equal(clipped[:, :10], self.a[:, :10]))
        self.assertLessEqual((clipped-self.a).norm(dim=-1).max(), .0250000001)

    def test_second_ring_equals_fifo(self):
        obs = Evidence(self.noise(110, 9), self.noise(110, 5, 2), self.noise(110, 2))
        results = []
        for mode in ("both", "fifo"):
            fit = HistoryFit(mode)
            fit.update(obs)
            results.append(fit.head().revision(self.z, self.x, self.a.sum(1)))
        for a, b in zip(*results):
            torch.testing.assert_close(a, b, rtol=0., atol=1.e-12)

    def test_guard(self):
        singular = Head("mean", self.noise(9, 2), torch.eye(2, dtype=torch.float64)*15/math.sqrt(5.))
        y = singular.plan(self.z, self.z, self.x, self.a, 1.)
        self.assertTrue(torch.equal(y[0], self.a))
        self.assertFalse(y[1].any())

    def test_admission_requires_cumulative_and_fresh_evidence(self):
        gate = Admission()
        for old, new in [(10., 5.), (10., 21.), (10., 9.), (10., 9.)]:
            gate.observe(old, new)
            self.assertFalse(gate.accepted)
        gate.observe(10., 1.)
        self.assertTrue(gate.accepted)
        with self.assertRaises(ValueError):
            gate.observe(float("nan"), 0.)

    def test_only_next_read_changes(self):
        online = OnlineHistory()
        with self.assertRaises(ValueError):
            online.commit(0, self.b, self.x)
        self.assertFalse(any(online.begin(0).values()))
        with self.assertRaises(ValueError):
            online.begin(1)
        online.commit(0, self.b, self.x)
        old = online.begin(1)
        self.assertEqual(98, online.fits["both"].n)
        self.assertEqual(95, online.fits["imagined"].n)
        self.assertIs(old["dynamic"], old["harmonic"])
        expected = old["harmonic"].w.clone()
        online.commit(1, self.b, -self.x)
        after = online.begin(2)
        self.assertTrue(torch.equal(expected, after["first"].w))
        self.assertTrue(torch.equal(expected, old["harmonic"].w))
        self.assertFalse(torch.equal(expected, after["harmonic"].w))


if __name__ == "__main__":
    unittest.main()

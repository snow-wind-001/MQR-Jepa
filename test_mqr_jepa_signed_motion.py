"""Signed commands, stopped prefixes and cross-solve credit assignment."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.arrival_memory import Path
from mqr.jepa.signed_motion import balanced_signs, displacements, secant


class TestSignedMotion(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(6125)
        self.z = self.rand(4, 8)
        self.u = self.rand(4, 5, 5, 2)
        self.y = self.rand(4, 5, 8)
        self.mask = torch.arange(5)[None] < torch.tensor([0, 1, 3, 5])[:, None]

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.g, dtype=torch.float64)

    def test_only_physically_issued_pairs(self):
        x, a = self.y.clone(), self.u.clone()
        x[~self.mask], a[~self.mask] = torch.nan, torch.nan
        row, i, j, delta, target = displacements(self.z, x, a, self.mask)
        self.assertEqual(row.bincount(minlength=4).tolist(), [0, 1, 6, 15])
        full = torch.cat((self.z[:, None], self.y), 1)
        for n, (k, start, stop) in enumerate(zip(row.tolist(), i.tolist(), j.tolist())):
            self.assertTrue(self.mask[k, stop-1])
            torch.testing.assert_close(delta[n], full[k, stop]-full[k, start])
            torch.testing.assert_close(target[n], self.u[k, start:stop].sum((0, 1)))
        bad = self.mask.clone()
        bad[1, 3] = True
        with self.assertRaises(ValueError):
            displacements(self.z, x, a, bad)

    def test_fixed_forecast_action_reflection_is_hidden_to_visual_readout(self):
        u = self.u.flatten(2)
        q = torch.linalg.qr(self.rand(10, 10)).Q
        path, changed = Path(self.z, self.y, u), Path(self.z, self.y, u@q)
        torch.testing.assert_close(path.memory("ring"), changed.memory("ring"), atol=2.e-13, rtol=1.e-13)
        h, s = path.state("ring")
        v, t = changed.state("ring")
        torch.testing.assert_close(s, t)
        torch.testing.assert_close(h[:, :8], v[:, :8])
        torch.testing.assert_close(h[:, 8:]@q, v[:, 8:])

    def test_balanced_diagnostic_breaks_absolute_direction_only(self):
        sign = balanced_signs(100, 321, "cpu")
        self.assertTrue(torch.equal(sign, balanced_signs(100, 321, "cpu")))
        self.assertEqual(float(sign.sum()), 0.)
        x = self.rand(100, 5, 10)
        y = x*sign[:, None, None]
        torch.testing.assert_close(x@x.transpose(1, 2), y@y.transpose(1, 2), atol=0., rtol=0.)
        with self.assertRaises(ValueError):
            balanced_signs(101, 321, "cpu")

    def test_secant_is_half_minimum_norm_update(self):
        w, u, q = self.rand(8, 2), self.rand(4, 2), self.rand(4, 8)
        res = u-self.z@w
        correction = self.z[:, :, None]*res[:, None]/(2*self.z.square().sum(1)[:, None, None])
        expected = torch.einsum("nd,nda->na", q, w+correction)
        torch.testing.assert_close(secant(w, self.z, u, q), expected)
        torch.testing.assert_close(secant(w, self.z, u, self.z), (self.z@w+u)/2.)
        torch.testing.assert_close(secant(w, self.z*0., u, q), q@w)
        torch.testing.assert_close(secant(w, self.z, u, q, "frozen"), q@w)
        with self.assertRaises(ValueError):
            secant(w, self.z, u, q, "unknown")

    def test_no_observation_no_updates(self):
        values = displacements(self.z, self.y*torch.nan, self.u*torch.nan, self.mask & False)
        self.assertTrue(all(len(v) == 0 for v in values))
        with self.assertRaises(ValueError):
            displacements(self.z, self.y, self.u*torch.nan, self.mask)


if __name__ == "__main__":
    unittest.main()

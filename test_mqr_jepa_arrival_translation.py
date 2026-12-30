"""Causality and identifiability checks for shared JEPA readout offsets."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.arrival_memory import Path
from mqr.jepa.arrival_translation import MODES, SharedShift, basis, offset


class TestSharedShift(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(6121)
        self.first = Path(self.rand(8, 9), self.rand(8, 5, 9), self.rand(8, 5, 3))
        self.one = Path(self.rand(8, 9), self.rand(8, 1, 9), self.rand(8, 1, 3))
        self.p = self.rand(8, 5, 9)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.g, dtype=torch.float64)

    def test_adjacent_differences_and_first_step(self):
        for mode in MODES:
            for transverse in (False, True):
                x = basis(self.one, self.first, mode, transverse=transverse)
                self.assertEqual(offset(x, None).count_nonzero(), 0)
                b = offset(x, self.rand(x.shape[1]))
                torch.testing.assert_close((self.p+b[:, None]).diff(dim=1), self.p.diff(dim=1),
                                           atol=1.e-14, rtol=1.e-14)
                if transverse:
                    self.assertLess((b*self.one.displacement).sum(1).abs().max().item(), 2.e-13)

    def test_history_and_order_controls(self):
        x = basis(self.one, self.first, "ring")
        swap = basis(self.one, self.first, "swap")
        self.assertTrue(torch.equal(x[:, :3], swap[:, :3]))
        self.assertFalse(torch.equal(x[:, -1], swap[:, -1]))
        a = Path(self.first.start, self.first.predicted, -self.first.issued)
        for mode in ("no_history", "no_action", "plain", "endpoint_key"):
            b, c = basis(self.one, self.first, mode), basis(self.one, a, mode)
            self.assertTrue(torch.equal(b, c))
        # A common reflection on all command axes preserves their Gram
        # matrix. Only the hidden command coordinates change sign.
        self.assertTrue(torch.equal(x, basis(self.one, a, "ring")))
        changed = self.first.issued.clone()
        changed[:, 1].neg_()
        b = Path(self.first.start, self.first.predicted, changed)
        self.assertFalse(torch.equal(x, basis(self.one, b, "ring")))
        self.assertTrue(torch.equal(basis(self.one, self.first, "no_action"),
                                    basis(self.one, b, "no_action")))
        self.assertTrue(torch.equal(basis(self.one, self.first, "fifo")[:, -5:], self.first.steps))

    def test_future_rejection_and_cold_start(self):
        with self.assertRaises(ValueError):
            basis(self.first, self.first, "ring")
        with self.assertRaises(ValueError):
            basis(self.one, None, "fifo")
        with self.assertRaises(ValueError):
            basis(self.one, self.one, "plain")
        no_move = Path(self.one.start, self.one.start[:, None], self.one.issued)
        self.assertTrue(torch.isfinite(basis(no_move, self.first, "ring", transverse=True)).all())
        self.assertIsNone(SharedShift().coefficients())

    def test_shared_stream_matches_dense_reference(self):
        fit = SharedShift()
        x = self.rand(8, 5, 9)
        design, labels = [], []
        for k in range(1, 5):
            y = self.rand(8, 9)*k
            mask = torch.arange(8) < 8-k
            jac, err = self.rand(8-k, 3, 9), self.rand(8-k, 3)
            fit.observe(k, x, y, mask, jac, err)
            for a, b in ((x.transpose(1, 2), y), (jac@x[mask].transpose(1, 2), err)):
                design.append(a.reshape(-1, 5)/b.norm())
                labels.append(b.flatten()/b.norm())
        a = torch.cat(design)
        a = torch.cat((a, torch.diag(a.norm(dim=0))*(.05**.5)))
        b = torch.cat([*labels, x.new_zeros(5)])
        torch.testing.assert_close(fit.coefficients(), torch.linalg.lstsq(a, b).solution,
                                   rtol=1.e-13, atol=1.e-13)
        prior = fit.coefficients()
        with self.assertRaises(ValueError):
            fit.observe(5, x, y, mask, jac, err)
        with self.assertRaises(ValueError):
            fit.observe(1, x[:, :-1], y, mask, jac, err)
        torch.testing.assert_close(fit.coefficients(), prior, atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()

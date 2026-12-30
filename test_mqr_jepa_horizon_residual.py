"""Regression tests for delayed residual prediction on completed windows."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.horizon_residual import EndpointResidual, matched_horizons


class Frozen:
    def predict_next(self, z, m, a):
        return z + a


class HorizonTests(unittest.TestCase):
    def test_no_peek_and_one_step_equivalence(self):
        torch.manual_seed(803)
        z = torch.randn(3, 9, 2, dtype=torch.float64)
        a = torch.randn(3, 8, 2, dtype=torch.float64)
        m = torch.randn(3, 8, 3, dtype=torch.float64)
        valid = torch.arange(8)[None, :] < torch.tensor([5, 3, 8])[:, None]
        rows = matched_horizons(Frozen(), z, m, a, valid)
        for h, vals in rows.items():
            torch.testing.assert_close(vals[:, 0].long(), (valid.sum(1) - int(h) + 1).clamp_min(0))
            if h == "1":
                torch.testing.assert_close(vals[:, 3], vals[:, 4])
            else:
                # A delayed model cannot see its first target until h observations.
                i = 0 if h == "5" else 1
                torch.testing.assert_close(vals[i, 2], vals[i, 4])
                self.assertEqual(float(vals[i, 6]), 0.)
        self.assertEqual(rows["5"][:, 6].sum(), 0.)
        with self.assertRaisesRegex(ValueError, "prefix"):
            matched_horizons(Frozen(), z, m, a, valid.flip(1))

    def test_delayed_fit_improves_predictable_bias(self):
        z = torch.arange(35, dtype=torch.float64)[None, :, None] * .4
        a = torch.zeros_like(z[:, :-1])
        valid = torch.ones(1, a.shape[1], dtype=torch.bool)
        rows = matched_horizons(Frozen(), z, a, a, valid, feature="bias")
        for x in rows.values():
            self.assertLess(x[0, 4].item(), x[0, 2].item())
            self.assertLess(x[0, 5].item(), x[0, 2].item())

    def test_endpoints_remain_fixed_after_learning(self):
        x = torch.ones(4, 3)
        state = EndpointResidual(x, 2)
        pending = state.forecast(x)
        for _ in range(7):
            state.settle(state.forecast(x), torch.ones(4, 2), torch.tensor([True, False, True, False]))
        self.assertEqual(pending.weight.count_nonzero().item(), 0)
        self.assertEqual(pending.correction.count_nonzero().item(), 0)
        self.assertGreater(state.weight()[0], .5)
        self.assertEqual(state.weight()[1], 0.)


if __name__ == "__main__":
    unittest.main()

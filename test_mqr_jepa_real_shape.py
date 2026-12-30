"""Causality and endpoint invariants of the offline shape readout."""
import unittest

import torch

from mqr.jepa import real_shape as shape


class TestRealShape(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(68434)
        def normal(*dims):
            return torch.randn(*dims, generator=g, dtype=torch.float64)
        self.ids = torch.tensor([(i, j*25) for i in range(5) for j in range(7)])
        self.u, self.x = normal(35, 25, 2), normal(35, 7)
        self.endpoint = normal(7, 2)
        self.context = shape.Context(self.x, self.u[:, -5:], self.u.mean(1), .8)
        self.weights = shape.fit(self.ids, self.x, self.u, .8)

    def test_conservation_and_pythagorean_identity(self):
        out = shape.infer(self.x, self.context.history, self.endpoint, self.u, .8, self.weights)
        for name in shape.PROJECTED:
            total = self.x@self.endpoint
            torch.testing.assert_close(out[name].sum(1), total, atol=1.e-13, rtol=1.e-13)
            avg = ((self.u.sum(1)-total)/25.).square().mean()
            residual = (shape.centered(self.u)-shape.centered(out[name])).square().mean()
            torch.testing.assert_close((self.u-out[name]).square().mean(), residual+avg)
        self.assertFalse(torch.equal(out["ring"], out["swap_test"]))

    def test_no_cross_episode_history(self):
        ix = shape.pairs(self.ids)
        self.assertTrue(torch.equal(ix, torch.tensor([i for i in range(35) if i % 7])))
        u = self.u.clone()
        u[::7, :20] += 10.
        changed = shape.fit(self.ids, self.x, u, .8)
        for m in changed:
            self.assertTrue(torch.equal(changed[m], self.weights[m]))
        for j in (0, 1, 7):
            bad = self.ids.clone()
            bad[j, 1] += 25
            with self.assertRaises(ValueError):
                shape.pairs(bad)

    def test_orthogonal_motion_and_permutation(self):
        base = self.context.features("ring")
        rev = shape.Context(self.x, self.context.history[:, [0, 2, 1, 3, 4]], self.u.mean(1), .8)
        torch.testing.assert_close(base[:, -3:].norm(dim=1), torch.ones_like(self.x[:, 0]))
        torch.testing.assert_close(self.context.features("sum"), rev.features("sum"))
        self.assertFalse(torch.equal(base, rev.features("ring")))
        torch.testing.assert_close(base, rev.features("swap"))

    def test_causal_inputs(self):
        with self.assertRaises(ValueError):
            shape.fit(self.ids, self.x, self.u.repeat(1, 2, 1), .8)
        with self.assertRaises(ValueError):
            shape.infer(self.x, self.u[:, :6], self.endpoint, self.u, .8, self.weights)
        with self.assertRaises(ValueError):
            shape.Context(self.x, self.u[:, :5], self.u.mean(1), float("nan"))
        h = self.context.history
        a = shape.infer(self.x, h, self.endpoint, self.u, .8, self.weights)
        b = shape.infer(self.x, h, self.endpoint, -self.u, .8, self.weights)
        for name in shape.MODES:
            torch.testing.assert_close(a[name], b[name])
        c = shape.infer(self.x, h, -self.endpoint, self.u, .8, self.weights)
        for name in ("sequence", "history_only"):
            torch.testing.assert_close(shape.centered(a[name]), shape.centered(c[name]))


if __name__ == "__main__":
    unittest.main()

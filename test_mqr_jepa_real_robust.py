"""Regression checks for robust support-only readouts."""
import unittest

import torch

from mqr.jepa import real_robust as robust
from mqr.jepa.arrival_memory import CommandFit


class TestRobust(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3218)
        self.x = torch.randn(60, 7, dtype=torch.float64, generator=g)
        self.y = torch.randn(60, 25, 2, dtype=torch.float64, generator=g)
        self.ids = torch.tensor([(j, k*25) for j in range(12) for k in range(5)])

    def train(self, y):
        ref = CommandFit(.01)
        ref.observe(self.x, y.sum(1))
        return robust.fit(self.ids, self.x, y, ref.coefficients(), 1.)

    def test_weights_do_not_depend_on_coordinates(self):
        self.y[8] *= 100.
        a, b = robust.influence(self.y)
        self.assertLess(float(a[8]), 1.e-5)
        x, bound = robust.influence(-13.*self.y.flip(2))
        torch.testing.assert_close(x, a)
        torch.testing.assert_close(bound, b*13)
        with self.assertRaises(ValueError):
            robust.influence(self.y*0.)

    def test_independent_cross_prediction(self):
        heads = self.train(self.y)
        y = self.y.clone()
        y[self.ids[:,0]%4 == 1] *= 25.
        new = self.train(y)
        mask = self.ids[self.ids[:,1] > 0,0]%4==1
        torch.testing.assert_close(new["cross"][mask], heads["cross"][mask])
        self.assertFalse(torch.equal(new["cross"][~mask], heads["cross"][~mask]))
        for name in robust.METHODS:
            torch.testing.assert_close(new[name][0], new[name][4])
            torch.testing.assert_close(new[name][1], new[name][5])

    def test_all_control_endpoints_and_episode_removal(self):
        heads = self.train(self.y)
        issued = robust.infer(heads, self.x, self.y[:,:5], 1.)
        n = len(robust.TREATMENTS)
        self.assertEqual(len(heads["groups"]), 12)
        self.assertTrue((heads["weights"][n:].sum(1) == 44.).all())
        for name, plans in issued.items():
            for i, commands in enumerate(plans):
                key = "robust_endpoint" if i in (4,5) else "endpoint"
                torch.testing.assert_close(commands.sum(1), self.x@heads[key])
        self.assertEqual(heads["ring"].shape, heads["pool"].shape)

    def test_weighted_zero_column(self):
        self.x[:, 0] = 0.
        w = torch.linspace(0., 1., len(self.x), dtype=torch.float64)
        old = CommandFit(.01)
        old.observe(self.x*w[:,None].sqrt(), self.y[:,0]*w[:,None].sqrt())
        actual = robust.weighted(self.x,self.y[:,0],w[None])[0]
        torch.testing.assert_close(old.coefficients(), actual)
        with self.assertRaises(ValueError):
            robust.weighted(self.x,self.y[:,0],-w[None])


if __name__ == "__main__":
    unittest.main()

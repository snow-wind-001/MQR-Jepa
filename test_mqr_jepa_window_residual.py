"""Offline tests for a two-anchor JEPA correction and fast rank-one regression."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from analysis import mqr_jepa_window_residual as review

wm = review.wm


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(111)
        self.data = wm.Trajectory(torch.randn(5, 2, 192), torch.randn(5, 11, 10), torch.randn(5, 11, 192))

    def active(self, name="ring"):
        net = wm.Corrector(name).eval()
        for m in (net.query, net.residual):
            torch.nn.init.normal_(m.weight, std=.04)
        return net

    def test_no_unintended_perturbation(self):
        counts = []
        for s in wm.ARMS:
            model = wm.Corrector(s)
            counts.append(sum(x.numel() for x in model.parameters()))
            self.assertTrue(torch.equal(model(self.data), self.data.priors[:, 1:]))
        self.assertLess(max(counts)-min(counts), 500)

    def test_independent_rebuild(self):
        for name in wm.ARMS:
            model = self.active(name)
            for mode in (("full",)+wm.INTERVENTIONS if name == "ring" else ("full",)):
                y = model(self.data, mode)
                target = review.rebuild(model, self.data, mode)
                torch.testing.assert_close(y, target, atol=3.e-6, rtol=1.e-5)

    def test_exact_online_ridge(self):
        torch.manual_seed(20)
        k = F.normalize(torch.randn(7, 32, dtype=torch.float64), dim=-1)
        q = torch.randn(7, 5, 32, dtype=torch.float64)
        e = torch.randn(7, 192, dtype=torch.float64)
        y = wm.ridge_read(e, k, q)
        ridge = torch.linalg.solve(torch.eye(32)+k[:, :, None]*k[:, None], k[:, :, None]*e[:, None])
        torch.testing.assert_close(y, q @ ridge, atol=3.e-14, rtol=2.e-14)

    def test_rotation_isometry_and_noncommutation(self):
        a = torch.randn(6, 11, 96, dtype=torch.float64)
        state = wm.accumulate(a, "ring", "full")
        init = wm.initial(a)[:, None]
        self.assertLess(((state+init).square().sum(-1)-96.).abs().max().item(), 2.e-13)
        swap = wm.accumulate(a, "ring", "swap")
        self.assertTrue(torch.equal(swap[:, :2], state[:, :2]))
        self.assertGreater((swap[:, -1]-state[:, -1]).abs().mean().item(), .1)
        parallel = wm.accumulate(a, "parallel", "full")
        torch.testing.assert_close(parallel[:, -1], wm.accumulate(a.flip(1), "parallel", "full")[:, -1],
                                   atol=3.e-14, rtol=1.e-13)

    def test_neutral_innovation_and_inactive_controls(self):
        net = self.active()
        a, u, p = self.data
        anchors = a.clone()
        anchors[:, 1] = p[:, 0]
        x = wm.Trajectory(anchors, u, p)
        self.assertTrue(torch.equal(net(x), net(x, "no_update")))
        self.assertTrue(torch.equal(net(self.data, "base"), p[:, 1:]))
        self.assertFalse(torch.equal(net(self.data), net(self.data, "no_update")))
        self.assertFalse(torch.equal(net(self.data), net(self.data, "reset")))

    def test_future_and_other_rows_invisible(self):
        net = self.active()
        a, u, p = [y.clone() for y in self.data]
        for x in (a, u, p):
            x[2:] += 999.
        u[:2, 9:] = -243.
        p[:2, 9:] = 109.
        fake = wm.Trajectory(a, u, p)
        for method in ("full", "swap", "reset", "only_update"):
            self.assertTrue(torch.equal(net(self.data, method)[:2, :8], net(fake, method)[:2, :8]))

    def test_full_pair_loss(self):
        a = torch.randn(8, 10, 192, dtype=torch.float64, requires_grad=True)
        b = torch.randn_like(a, requires_grad=True)
        loss, _ = wm.objective(a, b)
        direct = -((a[:, None]-b[None])**2).mean(-1)/.1
        ce = torch.stack([F.cross_entropy(direct[:, :, j], torch.arange(8)) for j in range(10)]).mean()
        self.assertAlmostEqual(loss.item(), ((a-b).square().mean()+.03*ce).item(), places=13)
        loss.backward()
        self.assertIsNone(b.grad)
        self.assertTrue(a.grad.isfinite().all())

    def test_fixed_schedule(self):
        x, lr = review.run.schedule(1, 181, 0)
        self.assertEqual(x.shape, (4096, 128))
        self.assertLess(x.max(), 181)
        self.assertTrue(np.array_equal(x, review.run.schedule(1, 181, 0)[0]))
        self.assertAlmostEqual(lr[-1], .00001)


if __name__ == "__main__":
    unittest.main()

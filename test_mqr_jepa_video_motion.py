"""No network, checkpoint, GPU or robot needed for these causal motion tests."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa import spatial_motion as sm


class Motion(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2107)
        a = torch.randn
        self.h = sm.History(a(6, 6, 192), torch.rand(6, 6, 196), a(6, 5, 10), a(6, 5, 192))
        self.c = sm.Candidate(a(6, 5, 10), a(6, 5, 192))
        self.scale = sm.calibrate(self.h, self.c)
        self.x = sm.prepare(self.h, self.c, self.scale)
        self.mean = torch.rand(5, 196)
        self.net = sm.Predictor("ring", self.mean)

    def test_spatial_basis(self) -> None:
        x = torch.zeros(1, 196)
        x[0, 0] = 1.
        views = sm.shifts(x)
        self.assertEqual(views.shape, (1, 49, 196))
        torch.testing.assert_close(views[:, 24], x)
        self.assertEqual(views[0, 0, 45].item(), 1.)
        self.assertEqual(views[0, 48].sum().item(), 0.)
        p = torch.zeros(1, 5, 50)
        p[..., 24] = 1.
        torch.testing.assert_close(sm.aggregate(p, x, self.mean), torch.zeros_like(self.mean)[None])
        p[..., 24], p[..., -1] = 0., 1.
        torch.testing.assert_close(sm.aggregate(p, x, self.mean), self.mean[None]-x[:, None])

    def test_permutation_equivariance_and_isolation(self) -> None:
        idx = torch.tensor([3, 1, 2, 5, 0, 4])
        ref = self.net(self.x)
        torch.testing.assert_close(self.net(self.x.subset(idx)), ref[idx])
        for entry in self.h + self.c:
            entry[1:].fill_(float("nan"))
        other = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(self.net(other)[0], ref[0], atol=0., rtol=0.)

    def test_horizon_causality(self) -> None:
        ref = self.net(self.x)
        for end in (1, 3, 4):
            future = sm.Candidate(*(v.clone() for v in self.c))
            for q in future:
                q[:, end:] = float("nan")
            y = sm.prepare(self.h, future, self.scale)
            torch.testing.assert_close(self.net(y)[:, :end], ref[:, :end], atol=0., rtol=0.)

    def test_three_observations_and_single_command(self) -> None:
        short = sm.Predictor("three", self.mean)
        for v in self.h:
            v[:, :3] += 100.
        other = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(short(other), short(self.x), rtol=0., atol=0.)
        self.assertGreater(float((self.net(other)-self.net(self.x)).abs().max().detach()), 1.e-6)
        prev = sm.Predictor("one", self.mean)
        self.h.actions[:, -1, :8] = 1.e4
        self.c.future.zero_()
        y = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(prev(y), prev(self.x), rtol=0., atol=0.)
        self.h.actions[:, -1, 8:] = -10.
        z = sm.prepare(self.h, self.c, self.scale)
        self.assertFalse(torch.equal(prev(y), prev(z)))

    def test_no_world_and_blind(self) -> None:
        no = sm.Predictor("no_world", self.mean)
        blind = sm.Predictor("blind", self.mean)
        self.c.future.normal_()
        self.h.expected.normal_()
        y = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(no(y), no(self.x), rtol=0., atol=0.)
        self.c.plan.normal_()
        z = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(blind(z), blind(y), rtol=0., atol=0.)
        short = sm.Predictor("current", self.mean)
        self.h.actions.normal_()
        self.h.grid[:, :-1].uniform_()
        self.h.z[:, :-1].normal_()
        w = sm.prepare(self.h, self.c, self.scale)
        torch.testing.assert_close(short(w), short(z), rtol=0., atol=0.)
        with self.assertRaises(ValueError):
            short(w, "reset")

    def test_memory_order_and_norm(self) -> None:
        tokens = torch.randn(4, 5, sm.WIDTH)
        initial = sm.vm.initial(tokens)
        state = self.net.state(tokens, "keep")
        torch.testing.assert_close((state+initial).norm(dim=-1), initial.norm(dim=-1))
        changed = self.net.state(tokens, "swap")
        self.assertGreater(float((changed-state).abs().max().detach()), 1.e-5)
        for k in ("sum", "parallel"):
            net = sm.Predictor(k, self.mean)
            a, b = net.state(tokens, "keep"), net.state(tokens.flip(1), "keep")
            torch.testing.assert_close(a, b, rtol=1.e-5, atol=1.e-6)

    def test_ranges_and_gradient(self) -> None:
        sizes = {}
        for k in sm.ARMS:
            net = sm.Predictor(k, self.mean)
            sizes[k] = sum(t.numel() for t in net.parameters())
            pred = net(self.x)
            end = pred+self.x.current[:, None]
            self.assertTrue(end.min() >= -1.e-6 and end.max() < 1.+1.e-6)
            pred.square().mean().backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()))
        self.assertEqual(sizes["gru"]-sizes["ring"], 2*sm.WIDTH)
        self.assertEqual(len(set(sizes.values())), 2)

    def test_malformed(self) -> None:
        with self.assertRaises(ValueError):
            sm.prepare(self.h._replace(z=self.h.z[:, :5]), self.c, self.scale)
        with self.assertRaises(ValueError):
            sm.shifts(torch.zeros(5, 197))
        with self.assertRaises(ValueError):
            sm.Predictor("ring", self.mean+1.)


if __name__ == "__main__":
    unittest.main()

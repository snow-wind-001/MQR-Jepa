"""Energy, causal projection, and degenerate-input checks for temporal compression."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.arrival_memory import rotate
from mqr.jepa.temporal_planes import MODES, directions, weights


class TestTemporalPlanes(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42719)
        self.x = torch.randn(20, 5, 17, generator=rng, dtype=torch.float64)
        self.a = torch.randn(20, 5, 2, generator=rng, dtype=torch.float64)

    def test_rotary_coefficients_recreate_actual_write(self):
        for mode in ("ring", "swap"):
            h = torch.zeros_like(self.x[:, 0])
            s = torch.ones_like(h[:, :1])
            for i in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
                h, s = rotate(h, s, self.x[:, i])
            torch.testing.assert_close((self.x*weights(self.x, mode)[..., None]).sum(1), h,
                                       rtol=1.e-13, atol=1.e-13)
            torch.testing.assert_close(h.square().sum(1)+s[:, 0]**2, torch.ones_like(s[:, 0]))

    def test_equal_rank_and_orthogonality(self):
        planes = directions(self.x, self.a, .15)
        self.assertEqual(tuple(planes), MODES)
        self.assertTrue(torch.equal(planes["adaptive"].rank, planes["action_matched"].rank))
        self.assertEqual(planes["rolled"].rank.sum(), planes["adaptive"].rank.sum())
        for plane in planes.values():
            q = plane.q
            eye = torch.eye(q.shape[1], dtype=q.dtype).expand(len(q), -1, -1)
            torch.testing.assert_close(q@q.transpose(1, 2), eye, atol=1.e-12, rtol=1.e-12)
            a, b = plane.rows(self.x, self.a)
            self.assertEqual(len(a), plane.rank.sum())
            self.assertEqual(len(b), len(a))
            self.assertLessEqual(a.norm(), self.x.norm()+1.e-12)
            self.assertLessEqual(b.norm(), self.a.norm()+1.e-12)

    def test_sufficient_action_rows_preserve_rhs_only(self):
        planes = directions(self.x, self.a, .15)
        x, a = self.x.flatten(0, 1), self.a.flatten(0, 1)
        for name in ("three", "action_two", "full"):
            u, v = planes[name].rows(self.x, self.a)
            torch.testing.assert_close(u.T@v, x.T@a, atol=2.e-12, rtol=2.e-12)
            self.assertEqual(torch.allclose(u.T@u, x.T@x), name == "full")
        p = planes["adaptive"]
        r = (p.q@self.a).square().sum(2).cumsum(1)
        captured = r.gather(1, (p.rank-1)[:, None])[:, 0]
        self.assertTrue((captured >= .95*self.a.square().sum((1, 2))-1.e-12).all())

    def test_zero_collinear_and_silent(self):
        aligned = self.a[:, :, :1].expand(-1, -1, 2)
        for x, a in ((self.x*0, self.a*0), (self.x, self.a*0), (self.x, aligned),
                     (self.x, aligned+1.e-13*self.a)):
            all_plans = directions(x, a, .15)
            for p in all_plans.values():
                identity = torch.eye(p.q.shape[1], dtype=x.dtype).expand(len(x), -1, -1)
                torch.testing.assert_close(p.q@p.q.transpose(1, 2), identity, rtol=1.e-12, atol=1.e-12)
            self.assertLessEqual(int(all_plans["adaptive"].rank.max()), 1 if not a.any() else 2)

    def test_other_slots_do_not_supply_direction(self):
        old, short = directions(self.x, self.a, .15), directions(self.x[:3], self.a[:3], .15)
        for name in MODES:
            if name == "rolled":
                continue
            torch.testing.assert_close(old[name].q[:3], short[name].q)
            self.assertTrue(torch.equal(old[name].rank[:3], short[name].rank))

    def test_basis_rotation_does_not_create_new_evidence(self):
        q = directions(self.x, self.a, .15)["three"].q
        r = torch.tensor([[.6, .8, 0.], [-.8, .6, 0.], [0., 0., 1.]], dtype=q.dtype)
        for y in (self.x, self.a):
            torch.testing.assert_close((q@self.x).transpose(1, 2)@(q@y),
                                       ((r@q)@self.x).transpose(1, 2)@((r@q)@y))


if __name__ == "__main__":
    unittest.main()

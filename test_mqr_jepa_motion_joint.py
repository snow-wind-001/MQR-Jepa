"""Independent dense checks for coupled forecasts, exact masks and terminal isolation."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa.actor_metric import ActorMetric
from mqr.jepa.motion_joint import MotionLink, action_and_endpoint, solve


class TestMotionJoint(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(56011)

        def sample(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        self.p = (2, 4, 5)
        self.x = [sample(13, p, 6) for p in self.p]
        self.y = [sample(13, 6) for _ in self.p]
        self.j = [sample(13, 3, 6) for _ in self.p]
        self.e = [sample(13, 3) for _ in self.p]
        stops = torch.tensor([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
        self.valid = [stops >= s for s in (2, 4, 6)]
        self.live = [stops > s for s in (2, 4, 6)]
        self.fits = [ActorMetric() for _ in self.p]
        self.links = [MotionLink(), MotionLink()]
        for sl in (slice(0, 6), slice(6, 9), slice(9, None)):
            for i, fit in enumerate(self.fits):
                v, a = self.valid[i][sl], self.live[i][sl]
                if v.any():
                    args = (self.j[i][sl][a], self.e[i][sl][a]) if a.any() else ()
                    fit.observe(self.x[i][sl][v], self.y[i][sl][v], a[v], *args)
                if i:
                    self.links[i-1].observe(self.x[i-1][sl], self.x[i][sl],
                                             self.y[i-1][sl], self.y[i][sl], v)

    def dense(self, k: int, alpha: float) -> np.ndarray:
        matrices, targets = [], []
        width = sum(self.p[:k])

        def append(x, y, offset, weight=1.):
            a = np.zeros((y.numel(), width))
            a[:, offset:offset+x.shape[1]] = x.transpose(1, 2).reshape(-1, x.shape[1]).numpy()
            scale = np.sqrt(weight)/np.linalg.norm(y.numpy())
            matrices.append(a*scale)
            targets.append(y.numpy().ravel()*scale)

        for i in range(k):
            v, a = self.valid[i], self.live[i]
            offset = sum(self.p[:i])
            append(self.x[i][v], self.y[i][v], offset)
            if a.any():
                append(torch.einsum("bad,bpd->bpa", self.j[i][a], self.x[i][a]), self.e[i][a], offset)
            if i:
                append(torch.cat([-self.x[i-1][v], self.x[i][v]], 1), self.y[i][v]-self.y[i-1][v],
                       offset-self.p[i-1], alpha)
        x = np.concatenate(matrices)
        reg = np.sqrt(.05)*np.diag(np.linalg.norm(x, axis=0))
        return np.linalg.lstsq(np.vstack((x, reg)), np.hstack((*targets, np.zeros(width))), rcond=None)[0]

    def test_streamed_statistics_match_dense_lstsq(self):
        self.assertEqual([link.stats.count for link in self.links], [6, 2])
        for alpha in (0., 1., 4.):
            all_heads = torch.cat(solve(self.fits, self.links, alpha)).numpy()
            prod = torch.cat(action_and_endpoint(self.fits, self.links, alpha)).numpy()
            reference = self.dense(3, alpha)
            np.testing.assert_allclose(all_heads, reference, atol=2.e-14, rtol=2.e-14)
            np.testing.assert_allclose(prod, np.r_[self.dense(2, alpha), reference[-5:]],
                                       atol=2.e-14, rtol=2.e-14)

    def test_remove_only_cross_terms_with_identical_denominator(self):
        a, b = self.x[:2]
        r, s = self.y[:2]
        mask = self.valid[1]
        c = MotionLink(coupled=False)
        c.observe(a, b, r, s, mask)
        paired = self.links[0]
        torch.testing.assert_close(c.energy, paired.energy)
        torch.testing.assert_close(c.stats.gram.diagonal(), paired.stats.gram.diagonal())
        self.assertEqual(c.stats.gram[:2, 2:].count_nonzero().item(), 0)
        self.assertEqual(paired.stats.gram[:2, 2:].count_nonzero().item(), 8)
        ref = torch.cat([torch.einsum("bpd,bd->p", x[mask], y[mask]) for x, y in ((a, r), (b, s))])
        torch.testing.assert_close(c.stats.rhs, ref)

    def test_no_extra_loss_is_independent_fit(self):
        for head, fit in zip(action_and_endpoint(self.fits, self.links, 0.), self.fits):
            torch.testing.assert_close(head, fit.coefficients(), atol=2.e-14, rtol=2.e-14)

    def test_terminal_changes_cannot_reach_actions(self):
        heads = action_and_endpoint(self.fits, self.links)
        self.fits[-1].visual.rhs.neg_()
        self.links[-1].stats.rhs.neg_()
        new = action_and_endpoint(self.fits, self.links)
        self.assertTrue(torch.equal(heads[0], new[0]) and torch.equal(heads[1], new[1]))
        self.assertFalse(torch.allclose(heads[2], new[2]))

    def test_missing_future_and_zero_correction(self):
        self.assertEqual(solve([ActorMetric()], []), (None,))
        one, two = solve([self.fits[0], ActorMetric()], [MotionLink()])
        self.assertIsNone(two)
        torch.testing.assert_close(one, self.fits[0].coefficients())
        empty = ActorMetric()
        empty.observe(self.x[0], self.y[0]*0., self.live[-1])
        self.assertEqual(torch.count_nonzero(solve([empty], [])[0]).item(), 0)

    def test_invalid_or_unmeasured_rows(self):
        x, y = self.x[0], self.y[0]
        link = MotionLink()
        link.observe(x, x, y, y*torch.nan, self.live[-1])
        self.assertIsNone(link.widths)
        observed = y.clone()
        observed[~self.valid[0]] = torch.nan
        link.observe(x, x, y, observed, self.valid[0])
        self.assertEqual(link.energy.item(), 0.)
        with self.assertRaises(ValueError):
            link.observe(x, self.x[1], y, y, self.valid[0])
        with self.assertRaises(ValueError):
            solve(self.fits, [link, self.links[1]])
        with self.assertRaises(ValueError):
            action_and_endpoint(self.fits[:2], self.links[:1])
        for invalid in (-1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                solve(self.fits, self.links, invalid)


if __name__ == "__main__":
    unittest.main()

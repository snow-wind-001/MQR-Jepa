"""Offline causal-layout and algebra tests for matching real video controls."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_video_pairs as audit

pair = audit.pair


class VideoPairsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6104)
        self.y = self.rng.normal(size=(7, 4, 13))
        self.batch = np.array([0, 1, 1, 2, 2, 2, 2])

    def test_within_update_only_and_no_window_reuse(self):
        lengths = [1] * 4 + [4, 2, 3, 5, 1, 3, 2, 1]
        starts = np.array([(i, 25*j) for i, n in enumerate(lengths) for j in range(n)])
        rows, order, batches = pair.quartets(starts, 4)
        np.testing.assert_array_equal(batches, [0, 0, 1])
        np.testing.assert_array_equal(starts[rows, 0], [[4, 5, 6, 7]]*2 + [[8, 9, 10, 11]])
        np.testing.assert_array_equal(starts[rows, 1], [[0]*4, [25]*4, [0]*4])
        self.assertEqual(len(np.unique(rows)), 12)
        self.assertTrue(np.array_equal(pair.quartets(starts, 4)[1], order))
        for flawed in (starts[:-1], starts[::-1], np.delete(starts, rows[0, 1], axis=0)):
            with self.assertRaises(ValueError):
                pair.quartets(flawed, 4)

    def test_all_orders_restore_histories_and_commands(self):
        from itertools import permutations
        perms = np.array(list(permutations(range(4))))
        rows = self.rng.permutation(96).reshape(-1, 4)
        left, right = pair.schedule(rows, perms)
        x = np.stack((left, right), 1).reshape(-1, 4, 4, 2)
        restored = pair.restore_order(x, perms)
        np.testing.assert_array_equal(restored[..., 0], np.repeat(rows[:, :, None], 4, 2))
        np.testing.assert_array_equal(restored[..., 1], np.repeat(rows[:, None, :], 4, 1))
        perms[0, 1] = perms[0, 0]
        with self.assertRaises(ValueError):
            pair.schedule(rows, perms)
        with self.assertRaises(ValueError):
            pair.restore_order(x, perms)

    def test_four_term_cost_identity(self):
        p = self.rng.normal(size=(7, 4, 4, 13))
        np.testing.assert_allclose(pair.contrasts(p, self.y), audit.independent(p, self.y),
                                   atol=3.e-14, rtol=2.e-14)

    def test_additive_prediction_can_match_perfectly_without_interaction(self):
        p = self.rng.normal(size=(7, 4, 1, 13)) + self.y[:, None]
        scores = pair.score(p, self.y, self.batch)
        np.testing.assert_allclose(scores["match"], 1.)
        np.testing.assert_allclose(scores["interaction"], 0., atol=2.e-15)
        np.testing.assert_allclose(scores["positive"], .5)
        np.testing.assert_allclose(scores["margin"], 1.)

    def test_matching_history_increases_target_margin(self):
        p = np.eye(4)[None, :, :, None] * self.y[:, None]
        scores = pair.score(p, self.y, self.batch)
        np.testing.assert_allclose(scores["interaction"], .5)
        np.testing.assert_allclose(scores["positive"], 1.)
        np.testing.assert_allclose(scores["relative_mse"], 0.)
        with self.assertRaises(ValueError):
            pair.score(p, np.ones_like(self.y), self.batch)
        with self.assertRaises(ValueError):
            pair.contrasts(p[:, :, :-1], self.y)

    def test_temporal_visibility(self):
        g = torch.Generator().manual_seed(391)
        ctx = pair.Context(*(torch.randn(4, *s, generator=g)
                             for s in [(192,), (5, 394), (5, 192), (5, 12)]))
        isolated = pair.latest(ctx)
        self.assertTrue(torch.equal(isolated.current, ctx.current))
        self.assertTrue(torch.equal(isolated.controls, ctx.controls))
        self.assertFalse(isolated.events.any() or isolated.world.any())
        self.assertTrue(ctx.events.any() and ctx.world.any())
        u = torch.randn(4, 5, 10, generator=g)
        for t in (1, 3, 5):
            v = u.clone()
            v[:, t:] = torch.nan
            for name in ("total", "blocks", "full"):
                self.assertTrue(torch.equal(pair.features(v, t, name), pair.features(u, t, name)))
        with self.assertRaises(ValueError):
            pair.features(u, 0, "total")

    def test_only_one_previous_command_visible(self):
        g = torch.Generator().manual_seed(769)
        ctx = pair.Context(*(torch.randn(3, *s, generator=g)
                             for s in [(192,), (5, 394), (5, 192), (5, 12)]))
        prev = pair.latest(ctx, previous=True)
        self.assertFalse(prev.world.any())
        self.assertEqual(int(prev.events.count_nonzero()), 6)
        self.assertTrue(torch.equal(prev.events[:, -1, 8:10], ctx.events[:, -1, 8:10]))
        past = ctx.events[:, :, :10].clone()
        proposal = ctx.controls[:, :, :10].clone()
        past[:, :-1] = torch.nan
        proposal[:, 1:] = torch.nan
        past[:, -1, :8] = torch.nan
        proposal[:, 0, 2:] = torch.nan
        past[:, -1, 8:10] = proposal[:, 0, :2]
        self.assertTrue((pair.smoothness(past, proposal) == 2.).all())
        past[:, -1, 8:10] = 0.
        proposal[:, 0, :2] = torch.tensor([3., 4.])
        self.assertTrue((pair.smoothness(past, proposal) == 1. + 1./26.).all())

    def test_support_span_projection_and_solver(self):
        x = torch.from_numpy(self.rng.normal(size=(90, 2)))
        w = torch.from_numpy(self.rng.normal(size=(2, 17)))
        y = x @ w
        pred, coef = pair.fit_motion(x[:80], y[:80], x[80:])
        q = torch.linalg.qr(coef.T, mode="reduced").Q
        for a in (pred, y[80:]):
            self.assertLess(float((a - a @ q @ q.T).abs().max()), 5.e-14)
        with self.assertRaises(ValueError):
            pair.fit_motion(x[:1], y[:1], x)
        with self.assertRaises(ValueError):
            pair.fit_motion(x, y[:-1], x)


if __name__ == "__main__":
    unittest.main()

"""Decision metrics for equal candidate populations and their elite means."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_scene_ranking as audit
from experiments import mqr_jepa_scene_ranking as run


class Ranking(unittest.TestCase):
    def test_pairwise_ties_and_no_contrast(self) -> None:
        s = np.array([[0., 1., 2., 3.], [1., 0., 1., 0.], [0., 0., 0., 0.]])
        w = np.array([True, False, True, False])
        np.testing.assert_array_equal(audit.concordance(s, w), [.75, 0., .5])
        self.assertTrue(np.isnan(audit.concordance(s, ~np.ones(4, bool))).all())
        self.assertTrue(np.isnan(audit.concordance(s, np.ones(4, bool))).all())
        with self.assertRaises(ValueError):
            audit.concordance(s, w[:2])

    def test_no_outcomes_used_in_ranking(self) -> None:
        torch.manual_seed(350)
        u = torch.randn(300, 5, 10)
        costs = torch.rand(2, 300)
        c = torch.tensor([[.03, .07], [.25, .4]], dtype=torch.double)
        a = run.ranks(costs, u, c)
        self.assertTrue(torch.equal(a["elite"][0], costs[0].argsort()[:30]))
        self.assertTrue(torch.equal(a["means"][0], u[a["elite"][0]].mean(0)))
        costs[1] = -costs[1]
        b = run.ranks(costs, u, c)
        self.assertTrue(torch.equal(a["queues"][0], b["queues"][0]))
        self.assertFalse(torch.equal(a["queues"][1], b["queues"][1]))
        with self.assertRaises(ValueError):
            run.ranks(costs[:, :299], u, c)

    def test_one_scene_one_flip(self) -> None:
        x = np.array([[1., 0.], [-1., 0.], [1., 1.]])
        out = audit.comparison(x, np.array([0, 0, 1]), True)
        np.testing.assert_array_equal(out["p"], [1., 1.])
        self.assertEqual(out["clusters"], 2)
        self.assertIsNone(audit.comparison(x[:0], np.array([]), True))

    def test_no_success_pair_does_not_drop_mean(self) -> None:
        a = dict(scores=np.ones((2, 300)), elite=np.tile(np.arange(30), (2, 1)),
                 forecasts=np.zeros((2, 300, 192)), queues=np.zeros((2, 25, 2)))
        a["queues"][1, 0, 0] = .5
        t = np.zeros(302, int)
        t[-1] = 19
        names = ["original", "ring"]
        row = audit.result(a, np.zeros((300, 192)), t, True, names)
        stats = audit.aggregate([row], names, np.array([3]), True)
        self.assertEqual(stats["informative"], 0)
        self.assertIsNone(stats["comparisons"]["auc-original"])
        self.assertEqual(stats["methods"]["ring"]["success"], 1)
        self.assertEqual(stats["methods"]["original"]["saved"], 1)


if __name__ == "__main__":
    unittest.main()

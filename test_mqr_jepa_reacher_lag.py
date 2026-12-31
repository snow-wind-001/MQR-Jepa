"""Offline algebra, information boundaries and paired inference for the lag study."""
from itertools import permutations, product
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_reacher_lag as audit
from mqr.jepa import reacher_lag as lag


class ReacherLagTest(unittest.TestCase):
    def test_ports_equal_unit_gain_convolution(self) -> None:
        u = torch.randn((7, 25, 2), generator=torch.Generator().manual_seed(53))
        q = lag.branches(u)
        for j, p in enumerate(lag.GRID):
            np.testing.assert_allclose(q[:, j].numpy(), audit.reference(u.numpy(), p), rtol=0., atol=1.e-15)
        self.assertTrue(torch.equal(q[:, 0], u.double().clamp(-1., 1.)))
        with self.assertRaises(ValueError):
            lag.branches(u, (1.,))

    def test_history_controls(self) -> None:
        u = torch.randn((4, 25, 2), generator=torch.Generator().manual_seed(103))
        full, integral, swap, recent = lag.histories(u).unbind(1)
        for alternate in (integral, swap):
            torch.testing.assert_close(alternate.sum(2), full.sum(2), atol=1.e-14, rtol=0.)
        self.assertTrue(torch.equal(swap[:, :, 10:15], full[:, :, 5:10]))
        self.assertTrue(torch.equal(recent[:, :, 20:], lag.branches(u[:, -5:])))
        self.assertTrue(torch.equal(recent[:, 0], full[:, 0]))
        self.assertTrue(torch.equal(lag.branches(u[:, :12]), full[:, :, :12]))
        self.assertTrue(torch.equal(lag.histories(u.flip(0)).flip(0), lag.histories(u)))

    def test_rows_are_scored_separately(self) -> None:
        generator = torch.Generator().manual_seed(79)
        z, p, y, prototypes = [torch.randn(shape, generator=generator) for shape in
                               ((4, 192), (4, 4, 3, 192), (4, 3, 192), (3, 192))]
        costs = torch.stack([lag.scores(z, p, item, prototypes) for item in y.unbind(1)], 1)
        self.assertLess(audit.reference_scores(dict(start=z.numpy(), expected=p.numpy(),
                        measured=y.numpy(), scores=costs.numpy()), prototypes.numpy().astype(float)), 1.e-12)
        for j in range(len(y)):
            self.assertTrue(torch.equal(costs[j:j+1, 1], lag.scores(
                z[j:j+1], p[j:j+1], y[j:j+1, 1], prototypes)))
        y[2, 1, 0] = torch.nan
        with self.assertRaises(ValueError):
            lag.scores(z, p, y[:, 1], prototypes)

    def test_exact_label_permutation_and_constant_ties(self) -> None:
        costs = np.array([[[0., 1., 1.], [1., 1., 3.], [1., 1., 0.]],
                          [[0., 1., 1.], [1., 0., 1.], [2., 3., 1.]]])
        q = audit.weights(costs)
        truth = abs(q.trace(axis1=1, axis2=2).sum()-2.)
        all_values = [abs(sum(q[j, k, rows[j][k]] for j in range(2) for k in range(3))-2.)
                      for rows in product(permutations(range(3)), repeat=2)]
        self.assertAlmostEqual(audit.chance_p(q), np.mean(np.asarray(all_values) >= truth))
        self.assertEqual(audit.chance_p(audit.weights(costs*0.)), 1.)

    def test_no_evidence_cannot_win_and_early_stops_remain(self) -> None:
        scores = np.zeros((3, 3, 6, 3))
        scores[:, :, :, 0] = -1.
        ticks = np.array([[1, 3, 4], [0, 0, 7], [10, 12, 0]])
        summary = audit.report(scores, ticks, 1)
        self.assertFalse(summary["identified"])
        self.assertFalse(summary["ordered"])
        self.assertEqual(summary["patterns"], {"none": 1, "AB": 1, "C": 1})
        self.assertAlmostEqual(summary["endpoints"]["ABC"]["methods"]["full"]["mean"], 1./3.)
        self.assertIsNone(summary["endpoints"]["BC"]["methods"]["full"]["all_survivors"])
        self.assertEqual(len(summary["tests"]), 10)


if __name__ == "__main__":
    unittest.main()

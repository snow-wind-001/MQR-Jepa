"""Check chronological and batch isolation for common-trace contact predictions."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.mqr_jepa_contact_memory import due
from analysis.mqr_jepa_contact_replay import causal_fit
from mqr.jepa.contact_memory import PendingFits, Prior


class ContactReplayTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261229)
        self.z = torch.randn(8, 15, 3, dtype=torch.float64)
        self.f = torch.randn(8, 14, 3, 5, dtype=torch.float64)
        self.k = torch.randint(0, 6, self.f.shape[:2])
        self.moved = torch.rand_like(self.z[:, :-1, 0]) > .4
        self.k[2, 9:] = -1
        self.k[3, 4:] = -1

    def prior(self, name: str) -> Prior:
        return Prior(name, torch.tensor(1.), torch.eye(5, dtype=torch.float64).repeat(10, 1, 1),
                     torch.zeros(10, 5, dtype=torch.float64), torch.zeros(10, dtype=torch.long))

    def test_same_updates_as_forward_chronological_queue(self):
        for name in ("ring", "shared", "frozen"):
            prior = self.prior(name)
            new = causal_fit(self.f, self.z, self.k, self.moved, prior)
            history = PendingFits(len(self.z), prior)
            for t in range(self.k.size(1)):
                pred = history.commit(self.z[:, t], self.f[:, t], self.k[:, t].clamp_min(0),
                                      self.moved[:, t])
                self.assertTrue(torch.allclose(pred, new[:, t], atol=1.e-12, rtol=1.e-12))
                history.advance(self.z[:, t+1])

    def test_future_observations_do_not_enter_fit_and_rows_are_isolated(self):
        prior = self.prior("ring")
        before = causal_fit(self.f, self.z, self.k, self.moved, prior)
        self.z[0, 7:] += 99.
        self.f[0, 7:] -= 50.
        after = causal_fit(self.f, self.z, self.k, self.moved, prior)
        self.assertTrue(torch.equal(before[1:], after[1:]))
        self.assertTrue(torch.equal(before[0, :7], after[0, :7]))
        self.assertFalse(torch.equal(before[0, 7:], after[0, 7:]))

    def test_prefix_boundary_and_matured_observation_used_immediately(self):
        self.k.fill_(2)
        self.moved.zero_()
        self.z.zero_()
        self.z[:, 2] = 1.
        self.f.fill_(1.)
        y = causal_fit(self.f, self.z, self.k, self.moved, self.prior("ring"))
        self.assertFalse(y[:, :2].any())
        self.assertTrue(torch.allclose(y[:, 2], self.z[:, 2]+15./16.))
        frozen = causal_fit(self.f, self.z, self.k, self.moved, self.prior("frozen"))
        self.assertTrue(torch.equal(frozen, self.z[:, :-1]))

    def test_simultaneous_maturities_and_truncated_end(self):
        h = np.array([[3, 2, 1, 1, 0], [5, 1, 0, -1, -1]], dtype=np.int8)
        n = np.array([5, 3])
        expected = np.array([[0, 0, 3, 1, 0], [0, 1, 0, 0, 0]])
        np.testing.assert_array_equal(due(h, n), expected)
        h[0, 1] = -1
        with self.assertRaisesRegex(ValueError, "Unregistered forecast"):
            due(h, n)


if __name__ == "__main__":
    unittest.main()

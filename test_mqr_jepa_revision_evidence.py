"""Synthetic tests of projected-work gating and exact suffix selection."""
from itertools import combinations
from collections import Counter
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_revision_evidence as audit
from mqr.jepa.revision_evidence import Commitment


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = torch.zeros((4, 2), dtype=torch.double)
        self.p = self.x.clone()
        self.p[:, 0] = 2.
        self.g = self.p.clone()
        self.g[:, 1] = 1.
        self.u = torch.zeros(4, 5, 10)
        self.r = self.u.clone()
        self.r[:, 0, 0] = 1.
        self.h = -self.r
        self.inputs = self.x, self.p, self.g, self.u, self.r, self.h

    def test_strict_scores_and_executed_action_mapping(self) -> None:
        state = Commitment.store(*self.inputs)
        y = torch.tensor([[2., .7], [1., 1.], [1.5, .5], [2., -.1]])
        scores = state.observe(y, list(range(4)))
        self.assertEqual(scores.accept.tolist(), [True, False, False, False])
        self.assertEqual(scores.apply(self.u, self.r)[:, 0, 0].tolist(), [1., 0., 0., 0.])
        self.assertEqual(state.nbytes, 4*8*(3*2+1))

    def test_storage_isolated_from_mutation_and_live_slots(self) -> None:
        self.h[3] = 0.
        state = Commitment.store(*self.inputs)
        self.p.zero_()
        self.h.zero_()
        y = torch.tensor([[2., 1.], [2., 1.]])
        a = state.observe(y, [1, 3])
        self.assertEqual(a.accept.tolist(), [True, False])
        y[1] = 100.
        b = state.observe(y, [1, 3])
        self.assertEqual(a.progress[0], b.progress[0])

    def test_opposition_or_no_room_for_progress(self) -> None:
        self.g[1] = self.p[1]
        self.h[2].neg_()
        state = Commitment.store(*self.inputs)
        self.assertEqual(state.observe(torch.tensor([[2., 4.], [2., 4.]]), [1, 2]).accept.tolist(),
                         [False, False])

    def test_scores_agree_with_scalar_squared_error(self) -> None:
        rng = np.random.default_rng(88012)
        for dtype in (np.float64, np.float32):
            x = [rng.normal(size=a.shape).astype(dtype) for a in self.inputs]
            y = rng.normal(size=(3, 2)).astype(dtype)
            ids = [0, 2, 3]
            result = Commitment.store(*map(torch.from_numpy, x)).observe(torch.from_numpy(y), ids)
            for old, new in zip(audit.scores(x, y, ids), (result.work, result.motion, result.progress)):
                np.testing.assert_allclose(old, new.numpy(), rtol=1.e-12, atol=1.e-12)

    def test_progress_is_a_projection_not_actual_loss(self) -> None:
        state = Commitment.store(*self.inputs)
        y = torch.tensor([[20., 1.]])
        self.assertTrue(state.observe(y, [0]).accept[0])
        self.assertGreater((y-self.g[0]).norm(), (self.p[0]-self.g[0]).norm())

    def test_reject_unmatched_or_nonfinite_input(self) -> None:
        state = Commitment.store(*self.inputs)
        for ids in ([0, 0], [3, 1], [-1], [4], [], [True]):
            with self.assertRaises(ValueError):
                state.observe(self.x[:len(ids)], ids)
        self.x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            Commitment.store(*self.inputs)
        with self.assertRaises(ValueError):
            state.observe(self.x, [0, 1, 2, 3])

    def test_exact_random_distribution_within_and_between_cells(self) -> None:
        values = np.array([-1, -1, 0, 0, 1, 1, 1])
        rows = []
        for limit in range(8):
            expected = Counter(int(sum(x)) for x in combinations(values, limit))
            self.assertEqual(audit.random_choice(values, limit), expected)
            rows.append(dict(effects=values, allowed=limit))
        self.assertAlmostEqual(audit.distribution(rows, 0)["mean"], 4.)
        self.assertEqual(audit.random_choice(np.array([]), 0), {0: 1})

    def test_refuse_post_terminal_or_changed_prefix(self) -> None:
        a = dict(hits=np.array([1, 0]), stops=np.array([25, 50]), sent=np.zeros((2, 50, 2)))
        b = {key: x.copy() for key, x in a.items()}
        b["sent"][1, 25, 1] = 1.
        b["hits"][1], b["stops"][1] = 1, 26
        self.assertEqual(audit.select(a, b, np.array([False, True]))["hits"].tolist(), [1, 1])
        with self.assertRaises(ValueError):
            audit.select(a, b, np.array([True, False]))
        b["sent"][1, 24, 1] = 1.
        with self.assertRaises(ValueError):
            audit.select(a, b, np.array([False, True]))


if __name__ == "__main__":
    unittest.main()

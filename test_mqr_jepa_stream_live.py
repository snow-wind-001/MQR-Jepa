"""Online readout access, reset, and exact rank-matched order controls."""
from __future__ import annotations

import unittest
import torch

from mqr.jepa.signed_stream import FirstSolve
from mqr.jepa.stream_live import MODES, OnlineReadouts, samples


class TestLiveReadouts(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(56185)

    def make(self, empty=False):
        def rand(*sizes):
            return torch.randn(*sizes, dtype=torch.float32, generator=self.g)
        slots = torch.tensor([] if empty else [1, 5, 7], dtype=torch.long)
        return FirstSolve(rand(10, 6), rand(10, 5, 6), rand(10, 25, 2), slots, rand(len(slots), 6), .21)

    def test_matched_slots_and_signed_pairing(self):
        table, _, _ = samples(self.make(), 2)
        for mode in ("action_matched", "swap_matched", "endpoint_matched", "random_sign"):
            self.assertTrue(torch.equal(table[mode][-1], table["adaptive"][-1]))
        u, v, rank = table["adaptive"]
        self.assertTrue(torch.equal(u, table["random_sign"][0]))
        s = v*table["random_sign"][1]
        self.assertTrue(torch.equal(s.abs(), v.square()))
        parts = list(zip(torch.split(v, rank.tolist()), torch.split(table["random_sign"][1], rank.tolist())))
        self.assertTrue(all(torch.equal(b, a) or torch.equal(b, -a) for a, b in parts))
        self.assertEqual(sum(torch.equal(b, -a) for a, b in parts), 5)

    def test_no_measured_row_until_real_replan(self):
        learner = OnlineReadouts()
        self.assertTrue(all(w is None for w in learner.begin(0).values()))
        learner.complete(0, self.make(empty=True))
        heads = learner.begin(1)
        self.assertIsNone(heads["measured"])
        self.assertTrue(torch.equal(heads["imagined"], heads["adaptive"]))
        learner.complete(1, self.make())
        next_heads = learner.begin(2)
        self.assertIsNotNone(next_heads["measured"])
        self.assertFalse(torch.equal(next_heads["imagined"], next_heads["adaptive"]))

    def test_previous_batch_only_and_permanent_freeze(self):
        first, other = self.make(), self.make()
        one, two = OnlineReadouts(), OnlineReadouts()
        with self.assertRaises(ValueError):
            one.complete(0, first)
        one.begin(0)
        with self.assertRaises(ValueError):
            one.begin(1)
        one.complete(0, first)
        original = one.begin(1)
        with self.assertRaises(ValueError):
            one.complete(2, other)
        one.complete(1, other)
        two.begin(0)
        two.complete(0, other)
        now = one.begin(2)
        self.assertTrue(torch.equal(original["adaptive"], now["first"]))
        self.assertTrue(torch.equal(now["recent"], two.begin(1)["adaptive"]))
        self.assertFalse(torch.equal(now["recent"], now["adaptive"]))
        self.assertEqual(set(now), set(MODES))
        self.assertTrue(torch.equal(one.models["adaptive"].gram, one.models["random_sign"].gram))

    def test_change_of_physical_evidence_cannot_relabel_imagined_rows(self):
        base = self.make()
        alt = FirstSolve(base.start, base.imagined, base.physical, base.slots,
                         base.measured.roll(1, 0), base.scale)
        heads = []
        for data in (base, alt):
            state = OnlineReadouts()
            state.begin(0)
            state.complete(0, data)
            heads.append(state.begin(1))
        self.assertTrue(torch.equal(heads[0]["imagined"], heads[1]["imagined"]))
        self.assertFalse(torch.equal(heads[0]["adaptive"], heads[1]["adaptive"]))


if __name__ == "__main__":
    unittest.main()

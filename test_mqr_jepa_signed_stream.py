"""Tests for causal batch boundaries, compression and signed physical observations."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.signed_stream import BatchReader, FirstSolve, MODES, RULES, Stream, calibrate, compress


class TestSignedStream(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(60441)
        self.a, self.b = self.sample(), self.sample()
        self.u, self.goal = self.rand(4, 25, 2), self.rand(4, 7)

    def rand(self, *shape):
        return torch.randn(*shape, dtype=torch.float64, generator=self.rng)

    def sample(self, live=True):
        slots = torch.tensor([0, 1, 4, 6] if live else [], dtype=torch.long)
        return FirstSolve(self.rand(8, 7), self.rand(8, 5, 7), self.rand(8, 25, 2),
                          slots, self.rand(len(slots), 7), .7)

    def test_joint_rotation_preserves_linear_law(self):
        x, w = self.rand(11, 5, 7), self.rand(7, 2)
        for mode in MODES:
            a, b = compress(x, x@w, .7, mode)
            if mode == "unpaired":
                self.assertGreater(float((a@w-b).norm()), 1.)
            else:
                torch.testing.assert_close(a@w, b, atol=2.e-13, rtol=2.e-13)
        self.assertFalse(torch.allclose(compress(x, x@w, .7, "ring")[0],
                                        compress(x, x@w, .7, "swap")[0]))

    def test_zero_visual_rows_and_empty_measurements(self):
        seq = self.sample(False)
        self.assertEqual(seq.real()[0].shape, (0, 7))
        measured = Stream(RULES["measured"])
        measured.observe(seq)
        self.assertIsNone(measured.head())
        for mode in MODES:
            x, a = compress(torch.zeros_like(seq.imagined), self.rand(8, 5, 2), .7, mode)
            self.assertTrue(torch.equal(x, x*0) and torch.equal(a, a*0))
        self.assertTrue(torch.equal(calibrate(None, self.a.measured, self.goal, self.u, .7), self.u))

    def test_disallowed_slots_and_scales(self):
        for slots in (torch.tensor([0, 3, 3, 5]), torch.tensor([-1, 2, 4, 7]),
                      torch.tensor([0, 5, 4, 7]), torch.tensor([1, 4, 6, 8])):
            with self.assertRaises(ValueError):
                FirstSolve(self.a.start, self.a.imagined, self.a.physical, slots, self.a.measured, .7)
        with self.assertRaises(ValueError):
            calibrate(None, self.a.measured, self.goal, self.u, float("inf"))

    def test_post_compression_sign_control_keeps_gram(self):
        book = BatchReader()
        self.assertTrue(all(w is None for w in book.begin(0).values()))
        book.commit(0, self.a)
        a, b = (book.streams[k] for k in ("ring", "random_sign"))
        self.assertTrue(torch.equal(a.fit.gram, b.fit.gram))
        self.assertFalse(torch.equal(a.fit.rhs, b.fit.rhs))
        self.assertEqual(a.statistic_bytes, 8*(7*7+7*2))
        self.assertEqual(a.statistic_bytes, book.streams["fifo"].statistic_bytes)
        self.assertEqual((a.real_rows, a.imagined_rows), (4, 8))
        self.assertEqual(book.streams["fifo"].imagined_rows, 40)

    def test_schedule_and_cold_reset(self):
        book = BatchReader()
        with self.assertRaises(ValueError):
            book.commit(0, self.a)
        with self.assertRaises(ValueError):
            book.begin(1)
        book.begin(0)
        with self.assertRaises(ValueError):
            book.begin(0)
        book.commit(0, self.a)
        h = book.begin(1)
        previous = h["ring"].clone()
        book.commit(1, self.b)
        now = book.begin(2)
        self.assertTrue(torch.equal(h["ring"], previous))
        self.assertTrue(torch.equal(now["first"], h["ring"]))
        self.assertFalse(torch.equal(now["ring"], h["ring"]))
        isolated = BatchReader()
        self.assertTrue(all(head is None for head in isolated.begin(0).values()))
        isolated.commit(0, self.b)
        self.assertTrue(torch.equal(now["recent"], isolated.begin(1)["ring"]))

    def test_current_evidence_never_updates_current_plan(self):
        books = [BatchReader(), BatchReader()]
        heads, issued = [], []
        for book, evidence in zip(books, [self.a, self.b]):
            book.begin(0)
            book.commit(0, self.a)
            heads.append(book.begin(1)["ring"])
            issued.append(calibrate(heads[-1], self.a.measured, self.goal, self.u, .7))
            book.commit(1, evidence)
        self.assertTrue(torch.equal(issued[0], issued[1]))
        self.assertTrue(torch.equal(issued[0][:, :10], self.u[:, :10]))
        self.assertLessEqual(float((issued[0]-self.u).norm(dim=2).max()), .7+1.e-14)
        self.assertFalse(torch.equal(books[0].begin(2)["ring"], books[1].begin(2)["ring"]))

    def test_measured_targets_exclude_unissued_suffixes(self):
        u = self.a.physical.clone()
        u[[2, 3, 5, 7]] += 20
        alt = FirstSolve(self.a.start, self.a.imagined, u, self.a.slots, self.a.measured, .7)
        self.assertTrue(torch.equal(self.a.real()[1], alt.real()[1]))
        self.assertFalse(torch.equal(self.a.nominal("ring")[1], alt.nominal("ring")[1]))
        torch.testing.assert_close(self.a.real()[1], u[self.a.slots].sum(1))


if __name__ == "__main__":
    unittest.main()

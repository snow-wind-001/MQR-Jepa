"""Causal admission and control attribution for the orthogonal prediction stream."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa import growth_stream as gs
from mqr.jepa.signed_stream import FirstSolve


def random_plan() -> gs.Plan:
    u = torch.randn(20, 25, 2)*.2
    z = torch.randn(20, 12)
    change = torch.randn(20, 5, 12)*.2
    change[:, :, :2] = u.reshape(20, 5, 5, 2).sum(2)
    return gs.Plan(z, z[:, None]+change.cumsum(1), u, .2)


def supervised(snapshot: gs.Snapshot, plan: gs.Plan, terms: list[float]) -> FirstSolve:
    """Exact test signal with controllable aligned residuals. Not environment labels."""
    w = snapshot.w
    if w is None:
        fit = gs.CommandFit(.01)
        fit.observe(*(v.flatten(0, 1) for v in plan.rows()))
        w = fit.coefficients()
    p, directions = gs.basis(plan, gs.Metric(w, plan.scale), "ring", 5)
    y = gs.apply(p, directions, tuple(terms)).float()
    return FirstSolve(plan.start, plan.path, plan.physical, torch.arange(len(y)), y, plan.scale)


class StreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7123)
        self.book = gs.GrowthStream()
        self.x = random_plan()

    def test_new_columns_are_jointly_orthogonal(self):
        metric = gs.Metric(torch.randn(12, 2, dtype=torch.float64), self.x.scale)
        p, basis = gs.basis(self.x, metric, "ring", 5)
        _, previous = gs.basis(self.x, metric, "ring", 4)
        self.assertTrue(torch.equal(previous, basis[:, :4]))
        gram = metric.dot(basis[:, :, None], basis[:, None, :])
        torch.testing.assert_close(gram, torch.eye(5, dtype=gram.dtype).expand_as(gram), rtol=1.e-11, atol=1.e-11)
        torch.testing.assert_close((p-self.x.start)@metric.w, self.x.physical.double().sum(1),
                                   rtol=1.e-11, atol=1.e-11)
        self.assertTrue(torch.equal(gs.apply(p, basis, (.1, .3, .2)),
                                    gs.apply(p, basis, (.1, .3, .2, 0., 0.))))

    def test_confirmation_cannot_be_used_on_its_own_batch(self):
        seconds = []
        times = []
        for i in range(5):
            p, second = random_plan(), random_plan()
            s = self.book.begin(i)
            predictions = s.predict(p)
            result, _ = s.control(second, second.start)
            if not i:
                self.assertTrue(all(torch.equal(r, second.physical) for r in result.values()))
            self.assertTrue(all(torch.equal(r[:, :10], second.physical[:, :10]) for r in result.values()))
            batch = supervised(s, p, [0., 0., 0., .25])
            report = self.book.commit(i, batch, predictions)
            self.assertTrue(all(torch.equal(v, s.predict(p)[k]) for k, v in predictions.items()))
            seconds.append(torch.equal(result["masked"], result["dynamic"]))
            times.append(report["before"])
            if i == 1:
                self.assertEqual(report["gate"]["rows"], 20)
                self.assertEqual(report["after"], 4)
                self.assertEqual(self.book.terms["ring"][4].count, 20)
                self.assertEqual(self.book.terms["fixed"][4].count, 40)
        self.assertEqual(times[:3], [3, 3, 4])
        self.assertEqual(seconds[:3], [True, True, False])

    def test_bad_candidate_never_auto_activates(self):
        for i in range(4):
            plan = random_plan()
            old = self.book.begin(i)
            batch = supervised(old, plan, [0., 0., 0., .5*(-1)**i])
            report = self.book.commit(i, batch, old.predict(plan))
            self.assertEqual(report["after"], 3)
            self.assertEqual(report["allocated"], 2)
        self.assertEqual(self.book.gate.rows, 60)

    def test_changing_todays_feedback_only_changes_the_future(self):
        books = [self.book, gs.GrowthStream()]
        frozen, next = [], []
        for book, sign in zip(books, (-1., 1.), strict=True):
            old = book.begin(0)
            frozen.append(old.control(self.x, self.x.start))
            book.commit(0, supervised(old, self.x, [0., 0., .1*sign]), old.predict(self.x))
            next.append(book.begin(1).predict(self.x))
        self.assertTrue(torch.equal(frozen[0][0]["dynamic"], frozen[1][0]["dynamic"]))
        self.assertFalse(torch.equal(next[0]["dynamic"], next[1]["dynamic"]))

    def test_prior_integrity_and_ordered_commits(self):
        old = self.book.begin(0)
        batch = supervised(old, self.x, [.6])
        with self.assertRaises(ValueError):
            self.book.begin(1)
        with self.assertRaises(ValueError):
            self.book.commit(1, batch, old.predict(self.x))
        fake = old.predict(self.x)
        fake["trial"][0] = 0.
        with self.assertRaises(ValueError):
            self.book.commit(0, batch, fake)
        self.assertEqual(self.book.inverse.count, 0)
        self.book.commit(0, batch, old.predict(self.x))
        with self.assertRaises(ValueError):
            self.book.commit(0, batch, old.predict(self.x))

    def test_no_measurements_never_confirm(self):
        for i in range(3):
            s = self.book.begin(i)
            batch = FirstSolve(self.x.start, self.x.path, self.x.physical, torch.zeros(0, dtype=torch.long),
                               self.x.start[:0], self.x.scale)
            report = self.book.commit(i, batch, s.predict(self.x))
            self.assertEqual(report["after"], 3)
            self.assertEqual(report["gate"]["rows"], 0)
        self.assertEqual(self.book.inverse.count, 300)

    def test_both_components_and_material_gain_required(self):
        gate = gs.Confirmation(10, 2., 2., 1.9, 2.01)
        self.assertFalse(gate.passed())
        gate.after_motor = 1.999
        self.assertTrue(gate.passed())
        gate.after_visual = 1.999
        self.assertFalse(gate.passed())

    def test_six_column_control_spans_all_five_raw_changes(self):
        metric = gs.Metric(torch.randn(12, 2, dtype=torch.float64), self.x.scale)
        _, q = gs.basis(self.x, metric, "fifo", 6)
        x, _ = self.x.rows()
        w = metric.dot(x[:, :, None], q[:, None])
        torch.testing.assert_close(w@q, x, rtol=1.e-10, atol=1.e-10)
        self.assertGreater(float((w[:, :, :5]@q[:, :5]-x).abs().max()), .01)

    def test_degenerate_histories_are_neutral(self):
        z = torch.zeros_like(self.x.start)
        plan = gs.Plan(z, torch.zeros_like(self.x.path), torch.zeros_like(self.x.physical), .2)
        metric = gs.Metric(torch.zeros(12, 2, dtype=torch.float64), plan.scale)
        for name in gs.MODES:
            p, x = gs.basis(plan, metric, name, 5)
            self.assertFalse(x.any())
            self.assertFalse(p.any())


if __name__ == "__main__":
    unittest.main()

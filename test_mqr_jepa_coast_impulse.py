"""Bounded two-axis action corrections and unfiltered physical accounting."""
import unittest

import numpy as np

from analysis import mqr_jepa_coast_impulse as review
from mqr.jepa.coast import cancel_impulse

run = review.run


class CoastImpulseTest(unittest.TestCase):
    def setUp(self):
        self.plan = np.zeros((3, 25, 2), np.float32)
        self.s = np.array([[.2, -.1], [3., -4.], [0., 0.]])

    def test_cancel_and_bound_vector(self):
        result = cancel_impulse(self.plan, self.s)
        np.testing.assert_allclose(result[0].sum(0), [-.2, .1])
        np.testing.assert_allclose(result[1, 0], [-.072, .096])
        np.testing.assert_allclose(np.linalg.norm(result[1, :5], axis=1), .12)
        self.assertFalse(result[2].any() or result[:, 5:].any() or self.plan.any())
        np.testing.assert_array_equal(result, -cancel_impulse(self.plan, -self.s))
        np.testing.assert_array_equal(result, -cancel_impulse(self.plan, self.s, gain=-1.))

    def test_no_advance_and_no_preclipping(self):
        self.plan[0] += 1.1
        delayed = cancel_impulse(self.plan, self.s, start=20)
        np.testing.assert_array_equal(delayed[:, :20], self.plan[:, :20])
        np.testing.assert_allclose(delayed[0, -1], [1.06, 1.12])
        self.assertEqual(review.impact(delayed[0], self.plan[0], 45, 50)["requests"], 0)
        x = review.impact(delayed[0], self.plan[0], 47, 50)
        self.assertEqual((x["requests"], x["motors"], x["clipped"], x["first"]), (2, 0, 2, 0))
        y = review.impact(delayed[1], self.plan[1], 50, 49)
        self.assertEqual((y["first"], y["motors"]), (46, 4))

    def test_plan_variants_and_slot_pairing(self):
        rng = np.random.default_rng(90)
        s, q, slots = rng.standard_normal((3, 2)), rng.standard_normal((3, 2)), np.array([88, 10, 0])
        plan = rng.uniform(-1.4, 1.4, (3, 25, 2)).astype(np.float32)
        result = run.prepare(plan, s, q, slots)
        for i in range(3):
            items = review.alternative(plan[i], s[i], q[i], int(slots[i]))
            self.assertEqual(tuple(items), run.ARMS)
            np.testing.assert_array_equal(result[i], list(items.values()))
        np.testing.assert_array_equal(run.prepare(plan[::-1], s[::-1], q[::-1], slots[::-1]), result[::-1])
        same = run.prepare(plan, s, s, slots)
        np.testing.assert_array_equal(same[:, -1], plan)
        np.testing.assert_array_equal(same[:, 1], plan)

    def test_empty_or_invalid(self):
        self.assertEqual(run.prepare(self.plan[:0], self.s[:0], self.s[:0],
                                     np.empty(0, np.int64)).shape, (0, 11, 25, 2))
        for params in (dict(start=-1), dict(duration=0), dict(duration=26), dict(start=21),
                       dict(start=1.), dict(gain=np.inf), dict(limit=np.nan), dict(limit=0)):
            with self.assertRaises(ValueError):
                cancel_impulse(self.plan, self.s, **params)
        for plan, s in [(self.plan.astype("d"), self.s), (self.plan[:, :-1], self.s),
                        (self.plan, self.s[:2]), (self.plan, self.s*np.nan)]:
            with self.assertRaises(ValueError):
                cancel_impulse(plan, s)

    def test_first_and_last_hit_and_loss(self):
        rows = [dict(stop=25, ticks=49, hit=True, responses={}), dict(stop=50, ticks=100, hit=False, responses={
            "residual":dict(hit=True, stop=50, ticks=99, motors=1, requests=2)}),
            dict(stop=48, ticks=96, hit=True, responses={
                "residual":dict(hit=False, stop=50, ticks=100, motors=1, requests=1)})]
        summary = review.totals(rows, ("residual",))
        self.assertEqual((summary["n"], summary["direct"], summary["late_live"]), (3, 2, 2))
        arm = summary["arms"]["residual"]
        self.assertEqual((arm["changed_stop"], arm["changed_ticks"]), (1, 2))
        self.assertEqual([arm[k] for k in ("gained", "lost", "net", "motors", "success", "final")],
                         [1, 1, 0, 2, 2, 1])
        rows[0]["stop"] = 26
        with self.assertRaises(ValueError):
            review.totals(rows, ("residual",))


if __name__ == "__main__":
    unittest.main()

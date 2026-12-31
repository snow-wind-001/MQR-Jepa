"""Independent native branch and paired decision accounting without external data."""
import unittest

import numpy as np

from analysis import mqr_jepa_coast_control as check

run = check.run


class CoastControlTest(unittest.TestCase):
    def test_share_complete_plans_only_in_same_slot(self):
        plan = np.zeros((2, 25, 2), np.float32)
        revised = np.zeros((2, 1, 3, 25, 2), np.float32)
        revised[0, 0, 1:, 4, 0] = .1
        queue = run.assemble(plan, revised)
        mapping, jobs = run.map_duplicates(queue)
        np.testing.assert_array_equal(mapping, [[0, 0, 1, 1], [2, 2, 2, 2]])
        self.assertEqual(jobs, [(0, 0), (0, 2), (1, 0)])
        revised[0, 0, 1:, 5, 0] = .1
        with self.assertRaises(ValueError):
            run.assemble(plan, revised)
        zero = run.assemble(plan[:0], revised[:0])
        self.assertEqual(zero.shape, (0, 4, 25, 2))

    def test_actual_motor_changes_only_while_alive(self):
        x = np.ones((3, 25, 2))
        x[1, 0] += .1
        x[2, 2] -= .1
        stops = np.array([27, 27, 27])
        hits = np.ones(3, bool)
        clocks = 2*stops
        changes = check.changed(x, stops, hits, clocks, 0)
        self.assertEqual(changes["issued"], [64])
        self.assertEqual(changes["motors"], [0])
        clocks[1] -= 1
        with self.assertRaises(ValueError):
            check.changed(x, stops, hits, clocks, 0)

    def test_count_boundary_and_last_command(self):
        arms = ["direct", "full-ring"]
        rows = [dict(early=25, ticks=50), dict(hits=[0, 1], stops=[50, 50], ticks=[100, 99])]
        hit, _, _, live = check.matrices(rows, arms)
        np.testing.assert_array_equal(hit.sum(0), [1, 2])
        np.testing.assert_array_equal(live, [1])
        rows[1]["ticks"][0] = 99
        with self.assertRaises(ValueError):
            check.matrices(rows, arms)

    def test_primary_law_is_fixed_across_versions(self):
        def panel(a, b, value):
            def entry(w):
                return dict(by_weight=w, net=sum(w))
            return dict(counts={"residual-ring":entry(a), "full-ring":entry(b)},
                        errors={law:dict(all=dict(n=10, zero=.2, methods=dict(ring=dict(mse=value))))
                                for law in ["full", "residual"]})
        one = panel([1, 0, 0], [1, 1, 4], .15)
        two = panel([0, 1, 0], [1, 2, 1], .14)
        laws = ["full", "residual"]
        self.assertEqual(check.passage({"e1":one, "e5":two}, laws)["decision"], "residual")
        self.assertEqual(check.passage({"e1":one, "e5":one}, laws)["decision"], "full")
        two["errors"]["full"]["all"]["zero"] = .12
        two["counts"]["residual-ring"]["net"] = 0
        self.assertIsNone(check.passage({"e1":one, "e5":two}, laws)["decision"])

    def test_synchronized_stratified_intervals(self):
        w = np.repeat([0, 42, 3072], 4)
        d = np.tile([-1, 1, 1, 1], 3)
        out = check.intervals(dict(a=d, b=-d, c=(w == 42)), w, 827, 1999)
        np.testing.assert_allclose(out["a"], -np.array(out["b"])[::-1])
        np.testing.assert_allclose(out["c"], [1/3, 1/3])
        with self.assertRaises(ValueError):
            check.intervals(dict(a=d), w+1, 827, 99)

    def test_returning_pose_and_target(self):
        q = np.zeros((25, 2))
        q[4, 1] = 1.
        label = dict(inertia=np.eye(2)[None]*.002, velocity=np.array([[2., 3.]]))
        pred = dict(knots=np.ones((1, 1, 6)), full=np.array([[[2., 3.]]]),
                    recent=np.array([[[.2, .4]]]), valid=[True])
        y = check.diagnostic((q[0],), q, label, 0, np.array([.2, .4]), pred)
        self.assertTrue(y["returned"])
        out = check.precision([y], ["ring"], "residual")
        self.assertAlmostEqual(out["methods"]["ring"]["mse"], 0.)
        self.assertGreater(out["methods"]["ring"]["posture"], 0.)
        y["valid"] = False
        self.assertEqual(check.precision([y], ["ring"], "full")["methods"]["ring"]["ratio"], 1.)


if __name__ == "__main__":
    unittest.main()

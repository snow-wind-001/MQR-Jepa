"""No datasets or network needed for the paired Direct input invariants."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_secant_inputs as audit
from experiments import mqr_jepa_secant_inputs as run


class SecantInputs(unittest.TestCase):
    def test_no_overlap_or_bad_timestamp(self):
        e = np.arange(2077, dtype=np.int64)
        lengths = 26+e % 131
        for task in run.TASKS:
            source = np.column_stack((e, e*0 if task == "pusht" else e*0-1))
            main = run.allocate(source, lengths, task, False)
            pilot = run.allocate(source, lengths, task, True)
            self.assertEqual(len(set(main[:, 0]) | set(pilot[:, 0])), 1936)
            self.assertTrue(np.all(main[:, 1]+25 < lengths[main[:, 0]]))
            self.assertEqual(len(set(main[:, 0])), 1920)
            self.assertTrue(np.array_equal(main, run.allocate(source, lengths, task, False)))
            if task == "pusht":
                self.assertFalse(main[:, 1].any())
            source[0] = source[1]
            with self.assertRaises(ValueError):
                run.allocate(source, lengths, task, False)

    def test_weight_and_mode_coverage(self):
        xyz, patterns = run.series("cube", False)
        for part, count in run.PARTS:
            for seed in audit.TRAIN:
                sl = [s for k,w,s in run.batches(False) if k.startswith(part) and w == seed]
                p = np.concatenate([patterns[s] for s in sl])
                self.assertEqual(len(p), count//3)
                self.assertLessEqual(np.ptp(np.unique(p, axis=0, return_counts=True)[1]), 1)
                self.assertEqual(np.linalg.matrix_rank(p), 3)
                self.assertEqual(np.linalg.matrix_rank(np.concatenate([xyz[s] for s in sl])), 5)

    def test_visible_uses_only_past_and_two_pictures(self):
        archive = dict(ep_len=np.array([40, 40]), ep_offset=np.array([0, 40]), pixels=np.arange(80),
                       action=np.arange(160, dtype=float).reshape(80,2))
        archive["action"][43] = np.nan
        x, goal, previous = run.visible(archive, [(1,0),(1,3),(1,8)], 2)
        self.assertEqual(x.tolist(), [40,43,48])
        self.assertEqual(goal.tolist(), [65,68,73])
        self.assertFalse(previous[0].any())
        self.assertFalse(previous[1, :2].any())
        self.assertTrue(np.array_equal(previous[1, -3:], archive["action"][40:43]))
        self.assertFalse(previous[2, 0].any())
        with self.assertRaises(ValueError):
            run.visible(archive, [(1,15)], 2)

    def test_two_roundings_and_shape(self):
        rng = np.random.default_rng(171)
        for task in run.TASKS:
            axes, p = run.series(task, True)
            d = axes.shape[1]
            u = rng.normal(size=(16,5,5*d)).astype(np.float32)
            values = run.requests(u, axes, p)
            stats = np.stack([rng.normal(size=d), rng.uniform(.1, 2., d)])
            commands = run.inverse_transform(values, stats)
            audit.validate_pair(u, axes, p, values, commands, stats)
            self.assertTrue(np.array_equal(values[:, 1, 0], values[:, 3, 0]))
            self.assertTrue(np.array_equal(values[:, 0, 4], values[:, 4, 4]))
            self.assertLess(np.max(abs((values[:, 4].astype(float)-u).sum(1))), 1.e-6)
            self.assertGreater(np.linalg.norm((values[:, 4]-u)[:, :3].sum(1)), .01)
            commands[0, 3, 0, 0] += .0001
            with self.assertRaises(ValueError):
                audit.validate_pair(u, axes, p, values, commands, stats)

    def test_rejects_axis_drift_and_nonfinite_plans(self):
        x, p = run.series("tworoom", True)
        u = np.zeros((16, 5, 10), np.float32)
        for a, b in ((2*x, p), (x, -p), (x, np.zeros_like(p))):
            with self.assertRaises(ValueError):
                run.requests(u, a, b)
        u[-1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            run.requests(u, x, p)


if __name__ == "__main__":
    unittest.main()

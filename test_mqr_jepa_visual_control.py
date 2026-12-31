"""Replanning and paired-analysis tests with no world, weights or labels."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_visual_control as audit
from experiments import mqr_jepa_visual_control as study


def fake() -> dict:
    g = np.random.default_rng(776)
    alive = np.ones((50, 4), bool)
    alive[9:, 2] = False
    return {"alive": alive, "sent": g.standard_normal((50, 4, 2)).astype("f"),
            "0_path": g.standard_normal((4, 7, 192)).astype("f"),
            "1_path": g.standard_normal((3, 7, 192)).astype("f")}


class VisualControl(unittest.TestCase):
    def test_ignores_early_dead_goal_future_and_unused_plans(self) -> None:
        a = fake()
        live, expected = study.extract(a, "cpu")
        np.testing.assert_array_equal(live, [0, 1, 3])
        a["0_path"][:, 0] = np.nan
        a["0_path"][2] = np.nan
        a["1_path"][:, 0] = np.nan
        a["1_path"][:, 2:] = np.nan
        a["sent"][25:] = np.nan
        a["sent"][:, 2] = np.nan
        a["alive"][26:] = False
        a["1_command"] = object()
        _, visible = study.extract(a, "cpu")
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(visible, expected, strict=True)))
        a["sent"][24, 1] = np.nan
        with self.assertRaises(ValueError):
            study.extract(a, "cpu")

    def test_bad_cohort(self) -> None:
        a = fake()
        a["alive"][17, 0] = False
        with self.assertRaises(ValueError):
            study.extract(a, "cpu")
        a = fake()
        a["1_path"] = a["1_path"][:2]
        with self.assertRaises(ValueError):
            study.extract(a, "cpu")

    def test_observer_has_no_second_plan_and_no_cross_slot_dependency(self) -> None:
        torch.manual_seed(12)
        bank = {k: study.vp.Observer(k) for k in study.vp.VARIANTS}
        bank["random"] = study.vp.Observer()
        _, h = study.extract(fake(), "cpu")
        a = study.prepare(bank, h)
        for v in h:
            v[0] += 5.
        b = study.prepare(bank, h)
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
        np.testing.assert_array_equal(a[study.NAMES.index("ring")], -a[study.NAMES.index("opposite")])
        for k in ("original", "none", "clear"):
            self.assertFalse(a[study.NAMES.index(k)].any())
        self.assertFalse(np.array_equal(a[:, 0], b[:, 0]))

    def test_pairing_keeps_early_hits_and_groups_only_live(self) -> None:
        n = len(audit.NAMES)
        first = np.tile([1, 25, 0, 48, 0, 0], (n, 1))
        first[audit.MAIN] = [1, 25, 50, 0, 32, 45]
        common = np.zeros_like(first)
        cell = dict(first=first, ticks=common, impulse=np.zeros((n, 6, 2)), truth=np.ones((6, 2)),
                    changed=common, force=common, outside=common, clipped=np.array([1,0,1,0,1,0], bool))
        res = audit.panel([cell, cell])
        self.assertEqual(res["n"], 12)
        self.assertEqual(res["replan"], 8)
        self.assertEqual(res["comparisons"]["original"]["saved"], 6)
        self.assertEqual(res["comparisons"]["original"]["lost"], 2)
        self.assertEqual(res["models"]["ring"]["groups"]["over"]["n"], 4)
        self.assertEqual(res["models"]["ring"]["cumulative"], [4, 4, 6, 6, 8, 10])


if __name__ == "__main__":
    unittest.main()

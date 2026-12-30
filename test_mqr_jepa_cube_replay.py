"""The Cube replay supplement must preserve every recorded action and success check."""
from copy import deepcopy
import unittest

from analysis import mqr_jepa_cube_replay as replay


class TestCubeReplay(unittest.TestCase):
    def setUp(self):
        self.left = dict(source="same", cells={"one": dict(summary=dict(hits=[0, 1]),
                         checks=dict(direct=dict(physics=3.e-11), ring=dict(physics=1.e-10, step=3.)))})
        self.right = deepcopy(self.left)

    def test_report_retains_both_errors(self):
        self.right["cells"]["one"]["checks"]["ring"]["physics"] = 1.e-8
        result = replay.compare(self.left, self.right)
        self.assertEqual(result["changed"], 1)
        self.assertEqual(result["original"]["one/ring"], 1.e-10)
        self.assertEqual(result["paired"]["one/ring"], 1.e-8)

    def test_forbid_relaxation_or_different_controls(self):
        for value in (-1.e-10, 1.0001e-8, float("nan"), float("inf"), True):
            self.right["cells"]["one"]["checks"]["direct"]["physics"] = value
            with self.assertRaises(ValueError):
                replay.compare(self.left, self.right)
        for key in ("source", "summary", "step", "missing"):
            other = deepcopy(self.left)
            one = other["cells"]["one"]
            if key == "source":
                other[key] = "different"
            if key == "summary":
                one[key]["hits"][0] = 1
            if key == "step":
                one["checks"]["ring"][key] += 1.e-13
            if key == "missing":
                del one["checks"]["ring"]
            with self.assertRaises(ValueError):
                replay.compare(self.left, other)

    def test_do_not_change_the_official_producer_or_any_other_task(self):
        for study in ("e5_study", "temporal_world", "temporal_prefix"):
            with self.assertRaises(ValueError):
                replay.main([f"experiments/mqr_jepa_{study}.py", "--task", "cube"])
            with self.assertRaises(ValueError):
                replay.main([f"analysis/mqr_jepa_{study}.py", "--task", "reacher"])


if __name__ == "__main__":
    unittest.main()

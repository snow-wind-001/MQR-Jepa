"""Separate cluster-level families and tie handling in the PushT branch analysis."""
import unittest

import numpy as np

from analysis import mqr_jepa_scene_rank_summary as summary


class JointRankingTest(unittest.TestCase):
    def test_low_cost_wins_and_ties(self) -> None:
        truth = np.array([True, False, False, True])
        scores = np.array([[0, 1, 1, 0], [2, 1, 0, 1], [2, 2, 2, 2]])
        np.testing.assert_equal(summary.auc(scores, truth), [1., .125, .5])
        self.assertTrue(np.isnan(summary.auc(scores, np.zeros(4, dtype=bool))).all())
        with self.assertRaises(ValueError):
            summary.auc(scores, truth.astype(int))

    def test_missing_comparison_preserves_family(self) -> None:
        x = {"dev/auc-original": None, "dev/won-original": {"p": .02},
             "public/auc-original": {"p": .01}, "public/won-original": {"p": .08}}
        y = summary.joint(x, ("original",))
        self.assertIsNone(y["dev/auc-original"])
        self.assertAlmostEqual(y["public/auc-original"]["joint_holm"], .04)
        self.assertAlmostEqual(y["dev/won-original"]["joint_holm"], .06)
        self.assertAlmostEqual(y["public/won-original"]["joint_holm"], .16)
        self.assertNotIn("joint_holm", x["public/auc-original"])
        del x["dev/auc-original"]
        with self.assertRaises(ValueError):
            summary.joint(x, ("original",))


if __name__ == "__main__":
    unittest.main()

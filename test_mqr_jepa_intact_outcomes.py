"""Closed-form checks on E1 pairing, multiplicity, and ablation attribution."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze, conditional_clusters, counts


class RepeatedEpisodesTests(unittest.TestCase):
    def test_opposite_effects_within_one_episode_cancel_together(self) -> None:
        start = np.array([[17, 1], [17, 9], [18, 9], [18, 9], [19, 1]])
        delta = np.array([[1, 0], [-1, 0], [1, 1], [-1, 1], [0, 0]])
        summary, draws = conditional_clusters(start, delta, np.random.default_rng(4), 509)
        self.assertEqual((summary["unique_episodes"], summary["unique_starts"]), (3, 4))
        np.testing.assert_array_equal(draws[:, 0], np.zeros(509))
        self.assertAlmostEqual(summary["equal_episode_delta"][1], 1/3)
        self.assertAlmostEqual(summary["equal_start_delta"][1], 1/4)
        self.assertGreater(draws[:, 1].std(), 0.)

    def test_three_weights_do_not_make_many_independent_seeds(self) -> None:
        # Two tasks with identical source-episode numbers must be kept apart.
        tasks = np.repeat(["pusht", "cube"], 6)
        weights = np.tile(np.repeat([0, 42, 3072], 2), 2)
        start = np.tile([[1, 2], [1, 3]], (6, 1))
        success = {"direct": np.array([1, 0]*3+[1, 1]*3), "main": np.ones(12, dtype=bool),
                   "swap": np.array([1, 1]*2+[1, 0]+[1, 1]*3)}
        data = Outcomes(tasks, weights, start, np.tile([False, True], 6), success)
        result = analyze(data, "main", ["swap"], 239)
        main = result["comparisons"]["direct"]
        self.assertEqual(main["training_sign_flip_p_two"], .25)
        self.assertEqual(main["overall"]["delta"], .25)
        self.assertEqual(main["overall"]["delta_replanned"], .5)
        self.assertEqual(main["by_task"]["pusht"]["rescued"], 3)
        self.assertEqual(main["conditional_percentiles"], [.25, .25])
        self.assertEqual(result["overlap_vs_direct"]["swap"]["also_rescued"], 2)
        self.assertEqual(result["comparisons"]["swap"]["overall"]["rescued"], 1)
        self.assertEqual(result, analyze(data, "main", ["swap"], 239))
        with self.assertRaisesRegex(ValueError, "arms"):
            analyze(data, "main", ["main"], 1)
        data.success["main"][2] = False
        with self.assertRaisesRegex(ValueError, "early success"):
            data.validate()

    def test_no_second_solve(self) -> None:
        y = np.ones(4, dtype=int)
        actual = counts(y, y, np.zeros(4, dtype=bool))
        self.assertIsNone(actual["delta_replanned"])
        self.assertEqual(actual["delta"], 0.)
        with self.assertRaisesRegex(ValueError, "horizon"):
            counts(y, y-1, np.zeros(4, dtype=bool))


if __name__ == "__main__":
    unittest.main()

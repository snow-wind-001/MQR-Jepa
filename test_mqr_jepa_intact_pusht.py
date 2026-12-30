"""Offline tests of the development-only PushT postmortem."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.mqr_jepa_intact_pusht import episode, ensure_development, margins, summarize


class PushTPostmortemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.goal = np.zeros(7)

    def test_joint_tolerance_not_independent_radii(self) -> None:
        x = np.zeros((50, 7))
        x[:, 0] = x[:, 2] = 15.
        row = episode(x, self.goal, False)
        self.assertEqual(row["group"], "object_pose_only")
        self.assertTrue(row["pusher_position_after_25"])
        self.assertFalse(row["joint_position_after_25"])
        self.assertGreater(row["best_ratios_after_25"][2], 1.)
        with self.assertRaisesRegex(ValueError, "outcome"):
            episode(x, self.goal, True)

    def test_strict_boundaries_and_stopping(self) -> None:
        x = np.zeros((50, 7))
        x[:, 2] = 20.
        self.assertEqual(episode(x, self.goal, False)["group"], "outside_object_position")
        x[25:, 2] = 19.
        x[25:, 4] = np.pi/9
        row = episode(x, self.goal, False)
        self.assertEqual(row["group"], "object_position_without_matching_angle")
        self.assertTrue(row["joint_position_after_25"])
        x[-1, 4] = 2*np.pi - .01
        self.assertEqual(episode(x, self.goal, True)["group"], "late_success")
        with self.assertRaisesRegex(ValueError, "stopping"):
            episode(x, self.goal, False)
        x[24] = x[-1]
        with self.assertRaisesRegex(ValueError, "stopping"):
            episode(x, self.goal, True)
        self.assertEqual(episode(x[:25], self.goal, True)["group"], "early_success")

    def test_separate_t25_from_subsequent_movement(self) -> None:
        x = np.zeros((50, 7))
        x[:, 0] = 21.
        x[25:, 2] = 22.
        row = episode(x, self.goal, False)
        self.assertTrue(row["object_pose_at_25"])
        self.assertFalse(row["object_pose_after_25"])
        self.assertEqual(row["max_object_translation_after_25"], 22.)
        first = episode(np.zeros((1, 7)), self.goal, True)
        result = summarize([row, first])
        self.assertEqual((result["starts"], result["replanned"], result["failed"]), (2, 1, 1))
        self.assertEqual(result["failed_object_pose_at_25_or_later"], 1)

    def test_out_of_range_reset_target_flagged_without_rewriting_score(self) -> None:
        # The random-reset goal can be negative. SWM's one-wrap expression
        # can then accept angles with a circular distance above the limit.
        x = np.zeros((1, 7))
        x[0, 4] = 6.
        self.goal[4] = -2.
        row = episode(x, self.goal, True)
        self.assertEqual(row["negative_angle_steps"], 1)
        self.assertEqual(row["different_angle_acceptance"], 1)

    def test_input_validation_and_development_partition(self) -> None:
        for x in (np.zeros((1, 6)), np.zeros((0, 7)), np.full((2, 7), np.nan)):
            with self.assertRaises(ValueError):
                margins(x, self.goal)
        row = dict(task="pusht", split="dev", actuator="nominal", eval_seed=32171)
        ensure_development(row)
        for change in (dict(task="cube"), dict(split="official"), dict(actuator="cw20"),
                       dict(eval_seed=0), dict(eval_seed=42)):
            with self.assertRaises(ValueError):
                ensure_development({**row, **change})


if __name__ == "__main__":
    unittest.main()

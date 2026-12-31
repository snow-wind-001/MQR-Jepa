"""First-batch reuse requires inactive time and a real change on the executed prefix."""
import unittest

import numpy as np

from analysis import mqr_jepa_review_reuse as review


class ReuseVerificationTest(unittest.TestCase):
    def test_idle_batch_must_be_later_and_in_another_condition(self) -> None:
        prior = {("B", 4): 1}
        idle = dict(channel="A", active=0, stable=[4], selected=[0, 0, 1])
        self.assertTrue(review.trace("B", [idle]*3, prior, 3, 4))
        self.assertFalse(review.trace("B", [idle]*3, prior, 2, 4))
        self.assertFalse(review.trace("C", [idle]*3, prior, 3, 4))
        self.assertFalse(review.trace("B", [idle]*3, prior, 3, 3))
        for change in (dict(active=4), dict(stable=[]), dict(channel="B"), dict(selected=[4, 0, 1])):
            self.assertFalse(review.trace("B", [idle, idle, dict(idle, **change)], prior, 3, 4))

    def test_only_material_commands_before_both_stops_count(self) -> None:
        x = np.zeros((4, 8, 2))
        y = x.copy()
        y[:, 4] = 1.
        np.testing.assert_equal(review.changed(x, y, np.array([3, 5, 8, 7]), np.array([8, 5, 4, 0])),
                                [False, True, False, False])


if __name__ == "__main__":
    unittest.main()

"""No hardware, downloaded model or trajectory is needed for the stopping checks."""
import unittest

import numpy as np

from analysis import mqr_jepa_frame_controller as replay


class ActionBoundaryTests(unittest.TestCase):
    def test_terminal_at_boundary_is_never_continued(self):
        hit = np.array([True, False, True])
        end = np.array([25, 25, 17])
        np.testing.assert_array_equal(replay.eligible(hit, end), [1])
        with self.assertRaises(ValueError):
            replay.eligible(hit, np.array([25, 24, 17]))

    def test_match_exactly_to_first_hit(self):
        proposed = np.ones((2, 25, 2), np.float32)
        end = np.array([25, 12])
        sent = proposed.copy()
        sent[1, 12:] = 0.
        self.assertEqual(replay.check_requests(proposed, sent, end), 37)
        with self.assertRaises(ValueError):
            replay.check_requests(proposed, proposed, end)
        sent[1, 11] = 0.
        with self.assertRaises(ValueError):
            replay.check_requests(proposed, sent, end)

    def test_selected_result_independent_of_nonchosen_slots(self):
        commands = np.ones((1, 25, 2), np.float32)
        x = dict(active=np.zeros((2, 10), bool), sent=np.zeros((2, 10, 25, 2), np.float32),
                 stop=np.full((2, 10), 50), success=np.ones((2, 10), bool))
        x["active"][1, 5:] = True
        x["sent"][1, 7] = commands[0]
        for ignored in (False, True):
            x["success"].fill(ignored)
            x["success"][1, 7] = False
            got, n = replay.active_outcomes(x, np.array([1]), np.array([2]), commands)
            self.assertEqual(n, 25)
            np.testing.assert_array_equal(got, [False])
        x["sent"][0, 7, 1, 1] = .1
        with self.assertRaises(ValueError):
            replay.active_outcomes(x, np.array([1]), np.array([2]), commands)


if __name__ == "__main__":
    unittest.main()

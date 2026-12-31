"""Offline checks for terminal classification and conditional PushT ranking."""
import unittest

import numpy as np

from analysis import mqr_jepa_scene_passage as passage


class PassageTests(unittest.TestCase):
    def test_strict_combined_distance_angle_and_wrap(self) -> None:
        states = np.zeros((6, 7))
        states[1, 0] = 20.
        states[2, (0, 3)] = 15.
        states[3, 4] = np.pi/9
        states[4, 4] = 2*np.pi-.01
        states[5, -1] = 1000.
        first = np.array([25, 0, 1, 0, 3, 6])
        for verify in (False, True):
            y = passage.terminal(states, np.zeros(7), first, verify)
            np.testing.assert_array_equal(y < 1., [1, 0, 0, 0, 1, 1])
            for row, number in ((0, 0), (1, 25), (3, -1)):
                wrong = first.copy()
                wrong[row] = number
                with self.assertRaises(ValueError):
                    passage.terminal(states, np.zeros(7), wrong, verify)

    def test_fixed_negatives_and_tie_handling(self) -> None:
        first = np.array([True, True, True, False])
        end = np.array([True, False, False, False])
        cost = np.array([[0., 1., 2., 1.], [1., 0., 0., 1.]])
        a = passage.split(cost, first, end, False)
        b = passage.split(cost, first, end, True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[0], [.5, 5./6.])
        np.testing.assert_allclose(a[2], [1., .5])
        np.testing.assert_allclose(a[3], [.25, 1.])
        self.assertNotEqual(a[1, 1], a[2, 1])

    def test_missing_strata_do_not_acquire_a_score(self) -> None:
        first = np.array([True, False, False])
        cost = np.zeros((5, 3))
        a = passage.split(cost, first, first.copy(), True)
        b = passage.split(cost, first, np.zeros_like(first), False)
        rows = [{"auc": a}, {"auc": b}]
        result = passage.summarize(rows, [2, 2])
        self.assertIsNone(result["three_way"]["end_never"])
        self.assertEqual(result["first"]["clusters"], 1)
        self.assertEqual(result["first"]["n"], 2)
        self.assertEqual(result["common"]["n"], 1)
        self.assertEqual(result["intervals"]["five"]["ci"], [0., 0.])
        with self.assertRaises(ValueError):
            passage.split(cost, first, ~first, True)


if __name__ == "__main__":
    unittest.main()

"""Synthetic scene-layout splits and clustered control accounting."""
from itertools import product
import unittest

import numpy as np

from experiments import mqr_jepa_push_families as sample
from analysis import mqr_jepa_push_families as audit


class Families(unittest.TestCase):
    def test_equal_initial_state_is_never_split(self) -> None:
        a = np.arange(70, dtype=float).reshape(10, 7)
        both = np.vstack((a, a[::-1]))
        key, div = sample.assignment(both, np.array([2, 19]), (4, 2, 2))
        self.assertEqual(div["excluded"], [0, 2])
        self.assertEqual(key[2], key[17])
        self.assertEqual(sorted(j for group in div.values() for j in group), list(range(10)))
        _, other = sample.assignment(both[::-1], np.array([17, 0]), (4, 2, 2))
        self.assertEqual(div, other)
        with self.assertRaises(ValueError):
            sample.assignment(both, np.array([2]), (4, 2, 2))

    def test_endpoint_matches_must_be_joint(self) -> None:
        z = np.zeros((3, 2, 7))
        z[0, 0, 0] = 5.
        z[1, 1, 2] = 5.
        z[2, 0, 4] = 2*np.pi - .04
        z[2, 1, 6] = 20.
        self.assertEqual(sample.near(np.zeros((2, 7)), z, .25).tolist(), [False, False, True])
        self.assertTrue(sample.near(np.zeros((2, 7)), z, 1.).all())

    def test_presence_and_archive_clock(self) -> None:
        reference = np.zeros((50, 7))
        db = {k: reference.copy() for k in range(3)}
        db[1][7, 0] = 6.
        db[2][32, 0] = 8.
        rows, _ = sample.compare(db, np.array([[0, 7]]), dict.fromkeys(db, 0), np.array([1, 2]), None)
        self.assertEqual(rows[0, 5:].tolist(), [1, 1, 0, 0, 2])
        absent, _ = sample.compare(db, np.array([[0, 7]]), dict.fromkeys(db, 0),
                                   np.array([1, 2]), {1: 0, 2: 0})
        self.assertEqual(absent[0, 4:].sum(), 0)

    def test_exact_signs(self) -> None:
        for data in ([1, 2, -1, 0, 2], [-1, -1, -1], [2, -2], [0]):
            count = sum(abs(np.dot(c, data)) >= abs(sum(data)) for c in product([-1, 1], repeat=len(data)))
            self.assertEqual(audit.exact(data), count / 2**len(data))

    def test_group_repeats_are_not_independent(self) -> None:
        a = np.array([[1, 1, 1, 0], [1, 1, 1, 0]])
        b = 1-a
        d = audit.paired(a, b, np.array([0, 0, 0, 1]))
        self.assertEqual((d["mean"], d["macro"], d["groups"], d["p"]), (.5, 0., 2, 1.))
        with self.assertRaises(ValueError):
            audit.paired(a, b, np.arange(8))


if __name__ == "__main__":
    unittest.main()

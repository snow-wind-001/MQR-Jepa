import unittest

import numpy as np

from analysis import mqr_jepa_command_sources as audit


class CommandSourcesTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(120) // 60
        self.times = np.arange(120) % 60
        self.u = np.arange(240, dtype=np.float32).reshape(120, 2)
        self.mu = np.array([.25, .5], np.float32)
        self.std = np.array([.5, .25], np.float32)

    def get(self, starts):
        return audit.blocks(self.u, self.ids, self.times, self.mu, self.std, starts,
                            np.array([0, 60]), np.array([60, 60]))

    def test_chronology(self):
        p, u = self.get([(1, 0), (1, 2), (0, 5)])
        np.testing.assert_array_equal(p[:, 1:], u[:, :-1])
        np.testing.assert_array_equal(p[0, 0], np.tile(-self.mu/self.std, 5))
        np.testing.assert_array_equal(p[1, 0, :6], np.tile(-self.mu/self.std, 3))
        np.testing.assert_array_equal(p[1, 0, 6:], ((self.u[60:62]-self.mu)/self.std).ravel())
        np.testing.assert_array_equal(p[2, 0], ((self.u[:5]-self.mu)/self.std).ravel())

    def test_outgoing_actions_cannot_enter_first_history(self):
        before = self.get([(0, 9)])[0]
        self.u[9:] = -3.
        after = self.get([(0, 9)])[0]
        np.testing.assert_array_equal(before[:, 0], after[:, 0])
        self.assertFalse(np.array_equal(before[:, 1], after[:, 1]))

    def test_reject_invalid_or_cross_episode_data(self):
        with self.assertRaises(ValueError):
            self.get([(1, 21)])
        self.times[80] += 1
        with self.assertRaises(ValueError):
            self.get([(1, 1)])


if __name__ == "__main__":
    unittest.main()

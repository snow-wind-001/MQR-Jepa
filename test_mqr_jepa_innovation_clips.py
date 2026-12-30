"""Source clock and history separation for measured PushT arrivals."""
import unittest

import numpy as np

from experiments import mqr_jepa_innovation_clips as clips


class TestInnovationWindows(unittest.TestCase):
    def test_short_sources_drop_and_late_windows_move_exactly_once(self):
        length = np.array([51, 60, 120, 40, 50])
        old = np.array([[4, 0], [1, 20], [2, 69], [0, 0], [3, 0]])
        original = old.copy()
        picked, removed, moved = clips.extend(old, length)
        np.testing.assert_array_equal(old, original)
        np.testing.assert_array_equal(picked, [[1, 9], [2, 69], [0, 0]])
        np.testing.assert_array_equal(removed, [4, 3])
        self.assertEqual(moved, 1)

    def test_invalid_or_duplicate_old_windows_rejected(self):
        for bad in ([[1, 0], [1, 11]], [[1, 21]], [[0, -1]], [[1, 0.1]], [[2, 0]]):
            with self.assertRaises(ValueError):
                clips.extend(np.array(bad), np.array([51, 60]))

    def test_disjoint_train_probe_scoring_batches(self):
        ids = np.repeat(list(clips.PARTS), list(clips.PARTS.values()))
        seen = []
        for key, section in clips.batches():
            self.assertTrue((ids[section] == key.split("-")[0]).all())
            self.assertLessEqual(section.stop-section.start, 64)
            seen.extend(range(section.start, section.stop))
        self.assertEqual(seen, list(range(4827)))

    def test_decision_before_future_commands_and_terminal_padding(self):
        actions = np.arange(106, dtype=np.float32).reshape(53, 2)
        mean, std = np.array([0., .25]), np.array([.25, .5])

        def collect():
            return clips.extract(actions, np.array([2]), mean, std)[0]

        expected = ((actions[22:27]-mean)/std).ravel()
        actions[52] = np.nan
        first = collect()
        np.testing.assert_array_equal(first[4], expected)
        actions[27:52] *= -1
        changed = collect()
        np.testing.assert_array_equal(first[:5], changed[:5])
        self.assertFalse(np.array_equal(first[5:], changed[5:]))
        actions[51] = np.nan
        with self.assertRaises(ValueError):
            collect()
        with self.assertRaises(ValueError):
            clips.extract(actions, np.array([3]), mean, std)

    def test_reader_never_requests_an_unallocated_action(self):
        requested = []

        class OnlySelected:
            shape = (500, 2)

            def __len__(self):
                return self.shape[0]

            def __getitem__(self, key):
                if key not in (slice(357, 407), slice(19, 69)):
                    raise AssertionError("Read outside selected prefixes")
                requested.append(key.start)
                return np.full((50, 2), key.start, dtype=np.float32)

        y = clips.extract(OnlySelected(), np.array([357, 19]), np.zeros(2), np.ones(2))
        self.assertEqual(requested, [357, 19])
        np.testing.assert_array_equal(y[:, -1, -1], requested)


if __name__ == "__main__":
    unittest.main()

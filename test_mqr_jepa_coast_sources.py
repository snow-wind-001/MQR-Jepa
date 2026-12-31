"""Independent Reacher source split, history padding and target checks."""
import unittest

import numpy as np

from analysis import mqr_jepa_coast_sources as inspect_sources

run = inspect_sources.run


class CoastSourcesTest(unittest.TestCase):
    def test_no_overlap_or_borrowed_tails(self):
        n = 7000
        pool = np.column_stack([np.arange(n), -np.ones(n, dtype=int)])
        lengths = np.random.default_rng(7301).integers(26, 201, size=n)
        blocked = set(range(100))
        a = run.split(pool, lengths, blocked)
        b = run.split(pool[::-1], lengths, blocked)
        self.assertEqual(set(a), set(run.COUNT))
        for key, rows in a.items():
            np.testing.assert_array_equal(rows, b[key])
            self.assertTrue(len(rows) == run.COUNT[key] and blocked.isdisjoint(rows[:, 0]))
            self.assertTrue((rows[:, 1]+25 < lengths[rows[:, 0]]).all())
            blocked.update(rows[:, 0])
        self.assertEqual(len(blocked), sum(run.COUNT.values())+100)

    def test_split_and_checkpoints(self):
        v = run.blocks(0)
        self.assertEqual({p for _, p, _, _ in v}, {"fit", "dev"})
        self.assertEqual(len(set(k for k, *_ in v)), 96)
        for p in ("fit", "dev"):
            self.assertEqual([w for _, key, w, _ in v if key == p], [0, 42, 3072]*16)
        self.assertEqual(len(run.blocks(1)), 3)

    def test_uses_strict_past_only(self):
        data = dict(ep_len=np.array([40, 40]), ep_offset=np.array([0, 40]),
                    ep_idx=np.repeat([0, 1], 40), step_idx=np.arange(80) % 40,
                    pixels=np.broadcast_to(np.arange(80, dtype=np.uint8)[:, None, None, None], (80,224,224,3)),
                    action=np.arange(160, dtype=float).reshape(80, 2))
        rows = [[0, 0], [1, 2], [0, 12]]
        obs = run.inputs(data, rows)
        self.assertEqual(inspect_sources.reconstruct(data, rows, obs), 8)
        data["action"][42:] = 999
        self.assertEqual(inspect_sources.reconstruct(data, rows, obs), 8)
        data["action"][41] = -10
        with self.assertRaises(ValueError):
            inspect_sources.reconstruct(data, rows, obs)

    def test_rejects_too_few_disjoint_sources(self):
        with self.assertRaises(ValueError):
            run.split(np.array([[1, -1]]), np.array([27, 27]), set())


if __name__ == "__main__":
    unittest.main()

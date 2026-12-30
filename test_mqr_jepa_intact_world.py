"""Offline invariants for the optional Cube step scheduler."""
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.mqr_jepa_intact_world import close_world, split_mask


class WorldTests(unittest.TestCase):
    def test_partitions_step_each_live_environment_once(self):
        g = np.random.default_rng(74111)
        for count in (1, 8, 100):
            for workers in (2, 4, 16):
                masks = [None, np.zeros(count, dtype=bool), g.random(count) < .3, g.random(count) < .9]
                for mask in masks:
                    parts = split_mask(mask, count, workers)
                    expected = np.ones(count, dtype=bool) if mask is None else mask
                    self.assertLessEqual(len(parts), workers)
                    np.testing.assert_array_equal(np.stack(parts).sum(0), expected.astype(int))
                    self.assertTrue(all(p is not mask for p in parts))

    def test_bad_masks(self):
        for mask in (np.array([1, 1]), np.array([False]), np.array([[True, True]])):
            with self.assertRaises(ValueError):
                split_mask(mask, 2, 4)
        with self.assertRaises(ValueError):
            split_mask(None, 2, 0)

    def test_cleanup_after_world_release(self):
        operations = []
        class CubeEnv:
            def __init__(self):
                self._renderer = SimpleNamespace(close=lambda: operations.append("release"))
        obj = CubeEnv()
        other = SimpleNamespace(_renderer=obj._renderer)
        pool = SimpleNamespace(envs=[SimpleNamespace(unwrapped=x) for x in (obj, other)])
        world = SimpleNamespace(close=lambda: operations.append("close"), envs=pool)
        close_world(world)
        self.assertEqual(operations, ["close", "release"])
        self.assertIsNone(obj._renderer)
        self.assertIsNotNone(other._renderer)


if __name__ == "__main__":
    unittest.main()

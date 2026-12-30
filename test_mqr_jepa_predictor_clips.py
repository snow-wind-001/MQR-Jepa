"""Training data non-interference and released E1 inventory regressions."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_paired_receipts as receipts
from experiments import mqr_jepa_predictor_clips as clips


class TestWindowContract(unittest.TestCase):
    def setUp(self):
        self.offsets = np.array([0, 56, 105])
        self.lengths = np.array([56, 49, 40])
        self.commands = np.arange(290, dtype=np.float32).reshape(-1, 2)
        self.mu = np.array([.2, -.3], dtype=np.float32)
        self.sd = np.array([.1, 1.7], dtype=np.float32)

    def extract(self, starts):
        return clips.blocks(self.commands, self.offsets, self.lengths, np.array(starts), self.mu, self.sd)

    def test_boundary_padding_in_physical_units(self):
        a, p = self.extract([[1, 0], [1, 2], [1, 5]])
        for i, n in enumerate((0, 2, 5)):
            raw = np.zeros((5, 2), dtype=np.float32)
            raw[5-n:] = self.commands[56:56+n]
            np.testing.assert_array_equal(p[i, 0], ((raw-self.mu)/self.sd).flatten())
            np.testing.assert_array_equal(a[i, 0], ((self.commands[56+n:61+n]-self.mu)/self.sd).flatten())
        np.testing.assert_array_equal(p[:, 1:], a[:, :-1])

    def test_other_episodes_and_future_never_enter(self):
        a, p = self.extract([[1, 1]])
        self.commands[:56] = 1.e3
        self.commands[57+20:] = -4.e3
        b, q = self.extract([[1, 1]])
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        np.testing.assert_array_equal(p[:, :5], q[:, :5])
        self.assertFalse(np.array_equal(a[:, 4], b[:, 4]))

    def test_window_bounds_and_missing_target(self):
        self.assertEqual(self.extract([[1, 9]])[0].shape, (1, 8, 10))
        for bad in ([1, 10], [-1, 0], [1, -1], [3, 0], [1, .5]):
            with self.assertRaises(ValueError):
                self.extract([bad])
        self.commands[64] = np.nan
        with self.assertRaises(ValueError):
            self.extract([[1, 0]])

    def test_deterministic_allocation_without_replacement(self):
        x = clips.allocate(np.array([2, 0, 1]), self.lengths)
        np.testing.assert_array_equal(x, clips.allocate(np.arange(3), self.lengths))
        np.testing.assert_array_equal(np.sort(x[:, 0]), np.arange(3))
        self.assertEqual(x[x[:, 0] == 2, 1].item(), 0)
        with self.assertRaises(ValueError):
            clips.allocate(np.array([0, 0]), self.lengths)

    def test_no_shard_overlaps_partitions(self):
        expected = np.repeat(list(clips.PARTS), list(clips.PARTS.values()))
        observed = []
        for key, sl in clips.batches():
            self.assertTrue((expected[sl] == key.split("-")[0]).all())
            observed.extend(range(sl.start, sl.stop))
        self.assertEqual(observed, list(range(4852)))

    def test_preserve_first_bytes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"arrays.npy"
            sig = clips.array(p, self.commands, False)
            self.assertEqual(sig, clips.array(p, self.commands, True))
            with self.assertRaises(ValueError):
                clips.array(p, self.commands.astype(np.float64), False)
            np.testing.assert_array_equal(clips.load(p, sig), self.commands)


class TestPairedReceipts(unittest.TestCase):
    def test_distinguish_cells_arms_and_files(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            names = {}
            for i, spec in enumerate(product(("pusht", "cube", "reacher", "tworoom"),
                                             receipts.TRAIN, receipts.EVAL, range(8))):
                name = f"official-{i}.json"
                names[name] = spec
                (p/name).write_text("[]")
            s = dict(split="official", full_released_design=True, n_cells=36, n_eval=100,
                     file_sha256={k: receipts.sha256_file(p/k) for k in names})
            receipts.check_primary(s, names, p)
            with self.assertRaises(ValueError):
                receipts.check_primary(dict(s, n_cells=288), names, p)
            (p/name).write_text("[1]")
            with self.assertRaises(ValueError):
                receipts.check_primary(s, names, p)

    def test_direct_has_no_adapter_and_timing_may_differ(self):
        row = dict(mode="direct", adapter=None, trace=dict(live_steps=[5]), starts=[[7, 2]],
                   successes=1, eval_seconds=2.)
        other = deepcopy(row)
        other["eval_seconds"] = 17.
        with patch.object(receipts, "executed", return_value=np.zeros((5, 1, 2))):
            self.assertEqual(receipts.shared(row, other)["primitive_commands"], 5)
            other["trace"]["live_steps"] = [6]
            with self.assertRaises(ValueError):
                receipts.shared(row, other)


if __name__ == "__main__":
    unittest.main()

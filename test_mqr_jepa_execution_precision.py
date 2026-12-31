"""No recording, checkpoint or network required for the precision split."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_execution_precision as audit


class PrecisionSplitTests(unittest.TestCase):
    def test_comparator_sensitivity_by_view_and_weight(self):
        panels = {"cam-s0": 1., "cam-s42": 3., "wrist-s0": -2., "wrist-s42": -1.}
        with patch.object(audit.ref, "summarize", side_effect=sum):
            by = audit.by_source(panels, ("cam", "wrist"), (0, 42))
            self.assertEqual(by["overall"], 1.)
            self.assertEqual(by["cameras"], {"cam": 4., "wrist": -3.})
            self.assertEqual(by["weights"], {"0": -1., "42": 2.})
            with self.assertRaises(ValueError):
                audit.by_source({"cam-s0": 0.}, ("cam", "wrist"), (0,))

    def test_both_plans_cover_complete_stream(self):
        ids = np.repeat(np.arange(136), 7)
        for legacy in (False, True):
            parts = audit.layout(ids, legacy)
            np.testing.assert_array_equal(np.concatenate([np.arange(len(ids))[p] for p in parts]),
                                          np.arange(len(ids)))
            self.assertTrue(all(0 < p.stop-p.start <= 32 for p in parts))
            self.assertIn(80*7, [p.start for p in parts])
            self.assertIn(104*7, [p.start for p in parts])
            self.assertEqual(84*7 in [p.start for p in parts], not legacy)

    def test_reject_missing_or_reordered_episode(self):
        for bad in (np.arange(135), np.arange(136)[::-1], np.arange(136, dtype=float)):
            with self.assertRaises(ValueError):
                audit.layout(bad, False)

    def test_native_match_is_bit_exact(self):
        a = np.zeros((6, 2), dtype=np.float32)
        audit.require_same(a, a.copy())
        for b in (a.astype(float), -a, a+1.e-14, a[:1], a+np.nan):
            with self.assertRaises(ValueError):
                audit.require_same(a, b)

    def test_large_explained_shift_retained(self):
        old = np.ones((5, 3))
        live = old.copy()
        live[2, 0] += 3.e-7
        live[2, 1] -= 2.e-9
        report = audit.decompose(old, live, old, live)
        self.assertEqual(report["residual"], 0.)
        info = report["original"]
        self.assertEqual((info["rows"], info["changed"], info["above"]), (1, 2, 1))
        self.assertGreater(info["maximum"], audit.LIMIT)

    def test_matched_errors_must_individually_pass(self):
        old = np.ones((5, 3))
        live = old*2
        for a, b in ((2.e-8, 2.e-8), (2.e-8, 0.), (0., 2.e-8), (.75e-8, -.75e-8), (np.nan, 0.)):
            with self.assertRaises(ValueError):
                audit.decompose(old, live, old+a, live+b)

    def test_no_same_block_label_in_direct_readout(self):
        rng = np.random.default_rng(12001)
        ids = np.repeat(np.arange(136), 4)
        data = dict(z=rng.normal(size=(len(ids), 11, 192)), raw=rng.normal(size=(len(ids), 50, 2)),
                    starts=ids[:, None])
        context = rng.normal(size=(len(ids), 5, 192))
        pred = audit.direct(data, context)
        data["z"][(ids >= 84) & (ids < 88), 6:] += 10
        other = audit.direct(data, context)
        for key, a in pred.items():
            self.assertEqual(a.shape, (224, 192))
            np.testing.assert_array_equal(a[:32], other[key][:32])
            self.assertFalse(np.array_equal(a[32:], other[key][32:]))


if __name__ == "__main__":
    unittest.main()

"""Preserve all original derivative and motor checks during a graph replay."""
from __future__ import annotations

import unittest
import numpy as np
from analysis import mqr_jepa_response_precision as p
import test_mqr_jepa_response_audit as old


class GraphReplay(unittest.TestCase):
    def test_original_checks(self):
        with p.graph_backend():
            for name in ("test_all_interventions", "test_tampered_plan_rejected"):
                result = old.Audit(name).run()
                self.assertTrue(result.wasSuccessful(), (result.failures, result.errors))
        self.assertIs(p.ref.verify, p.VERIFY)

    def test_scope_and_exception(self):
        with self.assertRaisesRegex(ValueError, "Nested"):
            with p.graph_backend(), p.graph_backend():
                self.fail("Nested replay should stop")
        self.assertIs(p.ref.independent, p.ORIGINAL)
        self.assertIs(p.ref.verify, p.VERIFY)

    def test_legacy_bound(self):
        x = np.zeros((4, 3))
        y = x.copy()
        y[2, 2] = 2.e-7
        y[1, 1] = .9e-7
        self.assertEqual(p.discrepancy(y, x)["failed"], [2])
        with self.assertRaises(ValueError):
            p.ref.gap(y, x, "numerical diagnostic")
        y[3, 1] = np.nan
        with self.assertRaises(ValueError):
            p.discrepancy(y, x)


if __name__=="__main__":
    unittest.main()

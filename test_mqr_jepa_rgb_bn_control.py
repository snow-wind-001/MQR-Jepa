"""Normalization, intervention boundaries, paired physical changes and pilot coverage."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_rgb_bn_control as audit

run = audit.run


def example():
    x = {k: dict(first=np.zeros((2, 5, 10)), prefix=np.zeros((27, 2, 10)), slots=np.array([1]),
                 second=np.zeros((1, 5, 10))) for k in run.GRID}
    reports = {k: dict(receipt=dict(calls=[
        dict(inputs="c", preceding="u", rgb="t", goal="g", calls={}), dict(inputs="z")])) for k in run.GRID}
    return x, reports


class CalibratedControls(unittest.TestCase):
    def test_grid_all_controls_plus_two_factors(self):
        self.assertEqual(len(run.GRID), 21)
        self.assertEqual(set(run.subset(run.SPECS, "both")), set(run.old.SPECS))
        self.assertEqual(set(v.trained for v in run.SPECS.values()), set(run.fit.RECIPES))
        for k in ("base", "z", "p", "cross"):
            self.assertEqual(set(run.subset(run.SPECS, k)), {"intact", "content_ring"})

    def test_only_pred_proj_preserves_first_block(self):
        x, arms = example()
        for tag in ("p_intact", "cross_content_ring", "both_intact"):
            x[tag]["first"][:, 1] = .1
            audit.causal(x, arms)
            x[tag]["first"][1, 0] = .3
            with self.assertRaisesRegex(ValueError, "Predictor"):
                audit.causal(x, arms)
            x[tag]["first"].fill(0)

    def test_prefix_before_first_forecast_is_required(self):
        x, arms = example()
        x["p_intact"]["prefix"][6, 0] = 1.
        with self.assertRaises(ValueError):
            audit.causal(x, arms)
        x["p_intact"]["prefix"][6, 0] = 0.
        x["p_intact"]["prefix"][7, 0] = 1.
        audit.causal(x, arms)

    def test_same_live_replan_has_same_initial_commands(self):
        x, arms = example()
        x["p_content_ring"]["second"][:, 0] = 1.
        with self.assertRaisesRegex(ValueError, "replan"):
            audit.causal(x, arms)
        arms["p_content_ring"]["receipt"]["calls"][1]["inputs"] = "other"
        audit.causal(x, arms)

    def test_reference_conditions_are_complete(self):
        _, arms = example()
        arms["cross_intact"]["receipt"]["calls"][0]["calls"] = {"x": 1}
        with self.assertRaisesRegex(ValueError, "budget"):
            run.same_inputs(arms)
        arms.pop("cross_intact")
        with self.assertRaisesRegex(ValueError, "grid"):
            run.same_inputs(arms)

    def test_issued_only_on_common_prefix(self):
        x = {k: dict(sent=np.zeros((2, 50, 2), dtype=np.float32), stops=np.array([2, 50]),
                     success=np.array([True, False])) for k in ("new", "base")}
        x["new"]["sent"][:, 5, 0] = .7
        errors = {"new": np.zeros((2, 2))}
        a, b = audit.pair_rows(x, errors, "new", "base")
        self.assertEqual(a["first"], 0)
        self.assertEqual(b["first"], 6)
        x["new"]["success"][0] = False
        with self.assertRaisesRegex(ValueError, "termination"):
            audit.pair_rows(x, errors, "new", "base")


if __name__ == "__main__":
    unittest.main()

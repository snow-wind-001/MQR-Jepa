"""Numerical and decision-boundary checks for Direct block corrections."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.mqr_jepa_visual_blocks import candidates, counts
from mqr.jepa.intact_blocks import MODES, revise


class BlockRevisionTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3747)
        self.x, self.y = torch.randn(2, 4, 7, 16, dtype=torch.float64, generator=g)
        self.y[:, 1] = self.x[:, 1]
        self.u = torch.randn(4, 5, 5, 2, dtype=torch.float32, generator=g)

    def test_matches_independent_augmented_system(self):
        results = candidates(self.x.numpy(), self.y.numpy(), self.u.numpy().reshape(4, 5, 10),
                             np.array([[.4, -.8], [2., .25]]))
        self.assertEqual(len(results), 2*len(MODES))
        self.assertFalse(np.array_equal(results["k0_ring"][1], results["k0_swap"][1]))

    def test_exact_prefix_and_per_row_isolation(self):
        for m in MODES:
            r = revise(self.x, self.y, self.u, m, keep=2)
            self.assertTrue(torch.equal(self.u[:, :2], r.commands[:, :2]))
            self.assertLessEqual(float(r.corrections.abs().max()), .5)
            self.assertEqual(r.commands.dtype, self.u.dtype)
            single = revise(self.x[:1], self.y[:1], self.u[:1], m, keep=2)
            torch.testing.assert_close(single.corrections, r.corrections[:1], atol=1e-12, rtol=0)

    def test_silent_forecast_leaves_commands_unchanged(self):
        self.y[:, 2:] = self.y[:, :1]
        for m in MODES:
            r = revise(self.x, self.y, self.u, m)
            self.assertTrue(torch.equal(self.u, r.commands))
            self.assertTrue(torch.equal(r.before, r.after))

    def test_exactly_matched_feedback_has_no_rotation(self):
        self.y[:, 0] = self.x[:, -1]
        a = revise(self.x, self.y, self.u)
        b = revise(self.x, self.y, self.u, "identity")
        self.assertEqual(int(torch.count_nonzero(a.angle)), 0)
        self.assertTrue(torch.equal(a.commands, b.commands))

    def test_collinear_displacements_and_limited_gain(self):
        x = torch.zeros_like(self.x)
        x[:, 1] = 200.
        x[:, 2:] = torch.arange(1., 6.)[None, :, None]
        for m in ("ring", "common", "identity"):
            r = revise(x, x, self.u, m)
            self.assertTrue((r.corrections == .5).all())
            self.assertTrue((r.after < r.before).all())
            self.assertEqual(float(r.angle.max()), 0.)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            revise(self.x, self.y+1., self.u)
        with self.assertRaises(ValueError):
            revise(self.x, self.y, self.u, keep=5)
        with self.assertRaises(ValueError):
            revise(self.x, self.y, self.u, "secret")
        self.x[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            revise(self.x, self.y, self.u)

    def test_proxy_is_not_control_and_gate_keeps_denominator(self):
        rows = [dict(live=False, gate=False, weight=0, direct=1)]
        for label in (0, 1):
            row = dict(success=1-label, first_change=26, pred_before=1., pred_after=.8)
            rows.append(dict(live=True, gate=bool(label), weight=42, direct=label, outputs=dict(test=row)))
        a = counts(rows, "test", False)
        b = counts(rows, "test", True)
        self.assertEqual((a["n"], a["base"], a["successes"], a["surrogate_reduced"]), (3, 2, 2, 2))
        self.assertEqual((b["n"], b["attempted"], b["successes"], b["harmed_despite_proxy_gain"]),
                         (3, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()

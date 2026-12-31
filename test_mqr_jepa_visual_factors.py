"""Interventions share the same observations, nominal queue and independent source units."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_visual_factors as audit
from experiments import mqr_jepa_visual_factors as fit


class VisualFactors(unittest.TestCase):
    def test_refit_and_same_weight_queue_guards(self) -> None:
        rng = np.random.default_rng(70)
        data = dict(first=rng.standard_normal((25, 6, 2)).astype("f"),
                    paths=rng.standard_normal((6, 6, 192)).astype("f"),
                    measured=rng.standard_normal((4, 192)).astype("f"),
                    second=rng.standard_normal((4, 5, 10)).astype("f"), slots=np.array([0, 3, 4, 5]))
        scale = np.array([[-.02, .05], [.7, .4]])
        torch.manual_seed(993)
        bank = {k: fit.base.vp.Observer(k).eval() for k in fit.REFITS}
        bank["random"] = fit.base.vp.Observer()
        rows = fit.commands(data, bank, scale, "cpu")
        self.assertEqual(rows["queues"].shape, (12, 4, 25, 2))
        self.assertLess(audit.rebuild(data, bank, rows["states"], rows["queues"], scale), 1.e-5)
        data["second"][:] = -.8
        data["paths"][1] = np.nan
        other = fit.commands(data, bank, scale, "cpu")
        np.testing.assert_array_equal(rows["states"], other["states"])
        self.assertFalse(np.array_equal(rows["queues"], other["queues"]))
        self.assertFalse(other["states"][fit.NAMES.index("clear")].any())

    def test_signs_use_sources_only(self) -> None:
        first = np.tile([0, 0, 0, 0, 25], (3, 12, 1))
        first[:, 1, :-1] = 41
        outcomes = audit.aggregate([dict(first=first)]*3)
        self.assertEqual((outcomes["sources"], outcomes["streams"], outcomes["fits"]), (5, 3, 3))
        self.assertEqual(len(outcomes["comparisons"]), 11)
        for stats in outcomes["comparisons"].values():
            self.assertEqual(stats["p"], .125)
            self.assertEqual(stats["holm"], 1.)
            self.assertEqual(stats["source"], [9, 9, 9, 9, 0])

    def test_saturation_and_early_stop(self) -> None:
        first = np.full((1, 12, 3), 28, int)
        sent = np.full((1, 12, 3, 50, 2), .25, "f")
        sent[:, :, 0, 26] = 2.
        sent[:, 1, 0, 26] = 3.
        sent[:, 1, 1, 30] = .9
        sent[:, 1, 2, 27] = 1.8
        d = audit.compare(sent, first)
        np.testing.assert_array_equal(d["changed"][0, 0], [True, False, True])
        np.testing.assert_allclose(d["force"][0, 0], [0., 0., .75*np.sqrt(2.)])


if __name__ == "__main__":
    unittest.main()

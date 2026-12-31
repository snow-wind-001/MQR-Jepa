"""Observer input isolation and independent delayed-readout arithmetic."""
import unittest

import numpy as np

from analysis import mqr_jepa_coast_observer as review

run = review.run


class CoastSubmissionTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(2743)

        def normal(*s):
            return g.standard_normal(s).astype(np.float32)

        self.initial = np.zeros((4, 224, 224, 3), np.uint8)
        self.initial[:, 60:70, 115:125, 0] = 200
        self.obs = dict(slots=np.array([0, 2, 3]), initial=normal(4, 7, 192),
                        current=normal(3, 7, 192), history=normal(4, 5, 2),
                        command=normal(4, 25, 2), nominal=normal(4, 5, 10), queue=normal(3, 25, 2),
                        observed=np.zeros((3, 224, 224, 3), np.uint8))
        self.obs["observed"][:2, 74:96, 115:127, 0] = 210

    def test_unused_signals_cannot_reach_decision(self):
        visible = run.visible_inputs(self.obs, self.initial)
        self.obs["initial"][:, [1, 6]] = np.nan
        self.obs["initial"][1] = np.nan
        self.obs["current"][:, 1:] = np.nan
        self.obs["velocity"] = np.nan
        self.obs["history"][1] = np.nan
        second = run.visible_inputs(self.obs, self.initial)
        for k in visible:
            np.testing.assert_array_equal(visible[k], second[k])
        self.obs["slots"] = self.obs["slots"][[1, 0, 2]]
        with self.assertRaises(ValueError):
            run.visible_inputs(self.obs, self.initial)

    def test_all_predictors_against_numpy(self):
        x = run.visible_inputs(self.obs, self.initial)
        out = run.estimate(x, run.model.LAWS, "cpu")
        ref = review.recover(x, list(run.model.LAWS))
        for k in ("valid", "plans"):
            np.testing.assert_array_equal(out[k], ref[k])
        for k in ("recent", "full", "knots", "bend"):
            np.testing.assert_allclose(out[k], ref[k], atol=1.e-12, rtol=0.)
        recent = run.model.METHODS.index("recent")
        np.testing.assert_array_equal(out["plans"][:, 0, recent], x["queue"])
        self.assertTrue((out["plans"][2] == x["queue"][2]).all())
        self.assertTrue((out["plans"][:, :, :, 5:] == x["queue"][:, None, None, 5:]).all())

    def test_empty_submit(self):
        x = {k:v[:0] for k, v in run.visible_inputs(self.obs, self.initial).items()}
        out = run.estimate(x, ("residual",), "cpu")
        ref = review.recover(x, ["residual"])
        for k, item in ref.items():
            self.assertEqual(item.shape, out[k].shape)
            self.assertEqual(item.size, 0)

    def test_equal_pose_aliases_and_causal_swap(self):
        x = run.visible_inputs(self.obs, self.initial)
        fixed = np.full((3, 2), .3)
        for name in ("ring", "end", "sum", "lag", "time", "swap", "command"):
            np.testing.assert_allclose(review.interpolate(x, fixed, name), .3)
        q = np.random.default_rng(52).standard_normal((3, 5, 7))
        a, b = (review.post_states(q, name) for name in ("ring", "swap"))
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        self.assertGreater(np.linalg.norm(a[:, 2:]-b[:, 2:]), .1)


if __name__ == "__main__":
    unittest.main()

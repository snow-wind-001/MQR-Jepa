import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_shape_training as audit
from experiments import mqr_jepa_shape_training as run


class PairedTraining(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(70056)
        self.x = self.rng.standard_normal((7,8,192)).astype(np.float32)

    def test_basis_change_keeps_motion_and_has_no_added_shape(self):
        q = run.target("rotated", self.x, None)
        self.assertEqual(q.dtype, np.float32)
        for k in ("rms", "motion"):
            self.assertAlmostEqual(audit.scale(q)[k], audit.scale(self.x)[k], places=7)
        expected = self.x.reshape(7,8,3,64).astype(float).mean(2)*np.sqrt(3.)
        np.testing.assert_allclose(q[...,:64], expected, rtol=0., atol=2.e-7)

    def test_lifted_target_is_training_input(self):
        values = self.rng.normal(size=self.x.shape)
        y = run.target("raw_full", self.x, {"raw_full":values})
        np.testing.assert_array_equal(y, values.astype(np.float32))
        for key in ("complete_full", "low_full"):
            with self.assertRaises(ValueError):
                run.target(key, self.x, {"raw_full":values})
        with self.assertRaises(ValueError):
            run.target("raw_full", self.x, {"raw_full":y})

    def test_compare_common_inputs_and_parameters_but_allow_changed_losses(self):
        data = dict(command=self.x[..., :10], previous=self.x[..., -10:], target=self.x)
        entry = dict(initial=[{"encoder.view_id":1, "pred_proj.x":2}, {"ring":"r"}], trainable=[2,3],
                     history=[dict(ids=12, seed=4, stats={"loss":6.}, norm=4.)],
                     **run.paired_input_signature(data, "low_full"))
        signature = audit.signature(entry)
        entry["initial"][0]["encoder.view_id"] = 3
        entry["history"][0]["stats"]["loss"] = 2.
        entry["inputs"]["target"] = "new"
        self.assertEqual(signature, audit.signature(entry))
        self.assertEqual(audit.coverage(entry)["clipped"], 1)
        entry["history"][0]["seed"] = 5
        self.assertNotEqual(signature, audit.signature(entry))

    def test_no_impact_on_original_study_even_on_error(self):
        old = run.fit
        saved = (old.RECIPES, old.samples, old.OUT, old.build,
                 old.restore, old.design, old.fit_one, old.old.bind)
        with patch.object(run, "release", return_value=("raw_full", {}, {})):
            with self.assertRaises(RuntimeError):
                with run.scope("chosen", "gpu") as view:
                    self.assertEqual(view, "raw_full")
                    self.assertEqual(len(old.RECIPES), 4)
                    self.assertNotEqual(old.OUT, saved[2])
                    raise RuntimeError
        self.assertEqual(saved, (old.RECIPES, old.samples, old.OUT, old.build, old.restore,
                                 old.design, old.fit_one, old.old.bind))
        self.assertEqual(set(run.recipes("rotated")), {"bounded", "bounded_ring"})
        with self.assertRaises(ValueError):
            run.recipes("extra")


if __name__ == "__main__":
    unittest.main()

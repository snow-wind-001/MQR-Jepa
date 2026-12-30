"""Small deterministic checks for real-camera projections and episode weighting."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_protected_recording as audit

run = audit.run


class CrossCameraTests(unittest.TestCase):
    def test_frozen_mappings_match_dense_rotations(self):
        gen = np.random.default_rng(113)
        x = gen.normal(size=(9, 11, 192)).astype("f")
        ids = np.repeat(np.arange(9), 11)
        for name, recipe in run.fit.RECIPES.items():
            p = {k:gen.normal(size=shape).astype("f")
                 for k, shape in (("angle", (2, 192)), ("gain", (192,)), ("bias", (192,)))}
            if recipe.image == "fixed":
                p = {}
            elif recipe.image == "diagonal":
                p["angle"].fill(0.)
            z = run.project(x, name, p)
            model, info = audit.train.projection(x.astype(float), name, p)
            np.testing.assert_allclose(z, model, rtol=1.e-6, atol=5.e-6)
            bounds = audit.check_geometry(x.reshape(-1,192), model.reshape(-1,192), ids, info["radius"])
            self.assertGreaterEqual(bounds["within"]["rank"]+1.e-10, bounds["within"]["min_rank"])

    def test_constant_episode_erasure_cannot_pass(self):
        x = np.random.default_rng(114).normal(size=(36, 16))
        with self.assertRaises(ValueError):
            audit.check_geometry(x, x*.25, np.arange(36)//6, .25)
        self.assertNotIn("min_rank", audit.check_geometry(x, x*.25, np.arange(36)//6, 1.)["within"])

    def test_only_changed_nearest_sets_count(self):
        a = np.tile(np.arange(5), (11, 3, 1))
        b = a[..., ::-1].copy()
        b[2, 1, :2] += 5
        self.assertEqual(audit.changed(a, b), dict(sets=[0, 1, 0], entries=[0, 2, 0]))

    def test_original_test_group_and_target_consistency(self):
        x = np.full((56, 3), 3.)
        y = x.copy()
        y[::4, 0] = 1.
        test = np.arange(0, 56, 4)
        result = audit.compare({"metric":y}, {"metric":x}, test)["metric"]
        self.assertAlmostEqual(result["original_test"]["relative"], 1./3)
        self.assertEqual(result["all"]["equal"], 42)
        self.assertAlmostEqual(result["all"]["delta"], -1./6)
        with self.assertRaises(ValueError):
            audit.compare({"metric":y}, {"metric":x}, test*0)
        y[0, 1] -= 1.
        with self.assertRaises(ValueError):
            audit.compare({"metric":y}, {"metric":x}, test)

    def test_reject_untrained_paths(self):
        x = np.zeros((2, 11, 192), np.float32)
        with self.assertRaises(ValueError):
            run.project(x, "fixed", {"gain":x[0, 0]})
        with self.assertRaises(ValueError):
            run.project(x, "bounded_ring", {})
        with self.assertRaises(ValueError):
            run.project(x.astype(float), "fixed", {})


if __name__ == "__main__":
    unittest.main()

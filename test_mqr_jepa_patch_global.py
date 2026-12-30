import unittest

import numpy as np

from analysis import mqr_jepa_patch_global as audit
from experiments import mqr_jepa_patch_global as run


class TestGlobalMeasurement(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3921)
        self.x = self.rng.normal(size=(13,11,7)).astype(np.float32)
        self.y = self.rng.normal(size=(13,11,7))
        self.query = dict(own=self.x[:3].copy(),original25=self.x[:3,5:6].copy(),shift25=self.x[4:7,5:6].copy())

    def test_direction_convention(self):
        expected = run.labels(self.y)
        np.testing.assert_array_equal(expected,audit.labels(self.y))
        np.testing.assert_allclose(expected[...,:4],self.y[...,:4])
        np.testing.assert_allclose(expected[...,4],np.cos(self.y[...,4]))
        np.testing.assert_allclose(expected[...,5],np.sin(self.y[...,4]))
        with self.assertRaises(ValueError):
            run.labels(self.y[...,:5])

    def test_independent_global_solve_with_shifted_episode_labels(self):
        for kernel in run.KERNELS:
            y = run.labels(self.y)
            out = run.train(self.x,y,self.query,kernel,"cpu")
            self.assertLess(audit.rebuild(self.x,y,self.query,out,kernel),1.e-9)
            np.testing.assert_allclose(out["own"][:,5:6],out["original25"],atol=1.e-11)
            self.assertGreater(abs(out["own"][:,:,0]-out["own"][:,:,1]).max(),1.e-4)
            out["shift25"][0,0,1,0] += 1.e-4
            with self.assertRaises(ValueError):
                audit.rebuild(self.x,y,self.query,out,kernel)

    def test_unseen_image_does_not_refit_probe(self):
        y = run.labels(self.y)
        out = run.train(self.x,y,self.query,"linear","cpu")
        self.query["shift25"] *= 100
        changed = run.train(self.x,y,self.query,"linear","cpu")
        np.testing.assert_array_equal(out["own"],changed["own"])
        self.assertFalse(np.array_equal(out["shift25"],changed["shift25"]))

    def test_missing_orientation_cannot_score_even_at_zero_rotation(self):
        y = np.zeros_like(run.labels(self.y))
        y[...,4] = 1.
        pred = y.copy()
        pred[1,5,4] = 0.
        report,raw = audit.score(pred,y,True)
        self.assertEqual(report["joint"],13*11-1)
        self.assertFalse(raw["motion_joint"][1].any())
        self.assertEqual(report["motion"]["second"]["joint"],12)
        self.assertEqual(report["motion"]["first"]["joint"],12)


if __name__ == "__main__":
    unittest.main()

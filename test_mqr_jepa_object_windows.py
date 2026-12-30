import unittest

import numpy as np

from experiments import mqr_jepa_object_windows as study


class TestObjectWindows(unittest.TestCase):
    def test_five_causal_intervals_per_source(self):
        z = np.arange(11*192*3,dtype="f").reshape(3,11,192)
        u = np.arange(3*10*10,dtype="f").reshape(3,10,10)
        x,a = study.pack(z,u)
        self.assertEqual(a.shape,(15,5,10))
        for i in range(15):
            source,t = i//5,i%5+1
            np.testing.assert_array_equal(z[source,t],x[i])
            np.testing.assert_array_equal(u[source,t:t+5],a[i])
        z.fill(float("nan"))
        u.fill(float("nan"))
        self.assertTrue(np.isfinite(x).all() and np.isfinite(a).all())

    def test_prefix_has_neither_goal_nor_previous_command(self):
        z = np.ones((1,11,192),dtype="f")
        u = np.ones((1,10,10),dtype="f")
        z[:,0] = z[:,6:] = u[:,0] = np.nan
        x,a = study.pack(z,u)
        self.assertFalse(np.isnan(x).any() or np.isnan(a).any())
        with self.assertRaises(ValueError):
            study.pack(z,u[:,:9])

    def test_no_pose_probe_partition(self):
        self.assertEqual(len(study.keys("fit")),64)
        self.assertEqual(len(study.keys("evaluation")),6)
        with self.assertRaises(ValueError):
            study.keys("probe")

    def test_idle_condition_uses_physical_zero(self):
        x = np.ones((2,10,10),dtype="f")
        scale = dict(mean=[-.5,.25],std=[.25,.125])
        idle = study.zero_command(x,scale)
        np.testing.assert_array_equal(idle.reshape(-1,2)*scale["std"]+scale["mean"],0.)
        self.assertTrue((x==1.).all())


if __name__=="__main__":
    unittest.main()

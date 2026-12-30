"""Queue isolation, actual submitted commands and frozen Direct controls."""
import unittest

import numpy as np

from experiments import mqr_jepa_patch_world as world


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.,1.],[np.nan,np.nan],[2.,2.]],np.float32)
        y = np.repeat(self.x[:,None],25,axis=1)
        z = y.copy()
        z[0,0] = 3.
        z[2,-1] = 5.
        self.plans = dict(nominal=y,revised=z,eligible=np.array([True,False,True]))

    def test_physical_command_index(self):
        self.assertIs(world.issue(self.x,[0,2],24,{}),self.x)
        a = world.issue(self.x,[0,2],25,self.plans)
        self.assertTrue(np.array_equal(a[0],[3.,3.]))
        self.assertTrue(np.isnan(a[1]).all())
        self.assertTrue(np.array_equal(a[2],self.x[2]))
        b = world.issue(self.x,[2],49,self.plans)
        self.assertTrue(np.array_equal(b[2],[5.,5.]))
        self.assertTrue(np.array_equal(self.x[0],[1.,1.]))

    def test_forbid_reactivated_and_queue_drift(self):
        for slots in ([1,2],[2,0],[0,0],[-1],[3]):
            with self.assertRaises(ValueError):
                world.issue(self.x,slots,26,self.plans)
        self.x[2] += .001
        with self.assertRaises(ValueError):
            world.issue(self.x,[0,2],33,self.plans)

    def test_censoring(self):
        trace = dict(live_steps=[1,2],primitive_steps=2,
                     _executed=[np.ones((2,2),np.float32),np.array([[np.nan,np.nan],[2.,2.]],np.float32)])
        delivered = world.sent(trace,np.ones(2,dtype=bool))
        self.assertEqual(delivered.shape,(2,50,2))
        self.assertEqual(float(delivered.sum()),8.)
        self.assertFalse(delivered[0,1:].any())

    def test_reject_post_hit_or_early_failure(self):
        for second,won in (([1.,2.],True),([np.nan,np.nan],False)):
            trace = dict(live_steps=[1,2],primitive_steps=2,
                         _executed=[np.ones((2,2),np.float32),np.array([second,[2.,2.]],np.float32)])
            with self.assertRaises(ValueError):
                world.sent(trace,np.array([won,True]))

    def test_history_shape_only(self):
        proxy = world.HistoryRows(None)
        self.assertEqual(proxy.get_col_data("action").shape,(0,2))
        with self.assertRaises(ValueError):
            proxy.get_col_data("state")


if __name__=="__main__":
    unittest.main()

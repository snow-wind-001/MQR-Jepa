"""Censor-aware boundary checks do not require an installed simulator or a dataset."""
from types import SimpleNamespace
import unittest

import numpy as np

from analysis import mqr_jepa_push_limits as check
from experiments import mqr_jepa_push_limits as run


class LimitsTests(unittest.TestCase):
    def test_complete_reconstructed_queue(self):
        scale = SimpleNamespace(scale_=np.array([1.23,.64]),mean_=np.array([.1,.5]))
        def inverse(a):
            a *= scale.scale_
            a += scale.mean_
            return a
        scale.inverse_transform = inverse
        u = np.arange(100,dtype="f").reshape(2,5,10)/13.
        v = run.first_queue(u,scale)
        self.assertEqual(v.shape,(25,2,2))
        np.testing.assert_array_equal(v[:,0],inverse(u[0].copy().reshape(25,2)))
        alive = np.ones((25,2),bool)
        alive[4:,1] = False
        sent = v.clip(-1.,1.)
        sent[~alive] = 0.
        r = check.requests(dict(sent=sent,alive=alive),{"0_command":u},scale,"limited")
        np.testing.assert_array_equal(r[alive],v[alive])
        self.assertTrue(np.all(r[~alive]==0.))
        self.assertFalse((v[~alive]==0.).all())

    def test_bounds(self):
        good = np.array([0,512,0,512,2*np.pi,-512,512])
        x = np.array([-1.,1.])
        self.assertFalse(any(check.violations(x,good).values()))
        for i,k in enumerate(("pusher","pusher","block","block","angle","velocity","velocity")):
            y = good.copy()
            y[i] = 513
            a = check.violations(x,y)
            self.assertTrue(a[k] and a["state"] and not a["command"])
        self.assertTrue(check.violations(x*1.1,good)["command"])

    def test_axis_clip_not_vector_rescaling(self):
        u = np.array([[1.1,-.2],[.3,-2.]],np.float32)
        e = run.emit(u,"limited")
        np.testing.assert_array_equal(e,np.array([[1.,-.2],[.3,-1.]],np.float32))
        np.testing.assert_array_equal(run.emit(u,"native"),u)
        self.assertFalse(np.shares_memory(e,u))

    def test_changed_eligibility_shifts_rng(self):
        def example():
            return dict(alive=np.ones((50,3),bool),sent=np.zeros((50,3,2)),success=np.zeros(3,bool),
                        cameras=np.zeros((5,3,1,1,3)),**{"1_command":np.zeros((3,5,10))})
        a,b = example(),example()
        a["alive"][15:,1] = False
        a["success"][1] = True
        a["1_command"] = a["1_command"][:2]
        b["sent"][11,1,0] = 1.
        b["1_command"][2] = 1.
        d = check.effect(a,b)
        self.assertEqual((d["activated"],d["shifted"],d["plan"],d["lost"]),([1],[2],[2],[1]))
        b["1_command"][0] = 1.
        with self.assertRaises(ValueError):
            check.effect(a,b)

    def test_nan_only_in_inactive_rows(self):
        u = np.array([[1.2,-.2],[np.nan,np.nan]])
        with self.assertRaises(ValueError):
            run.emit(u,"native",np.array([True,False]))
        a = run.emit(u,"limited",np.array([False,True]))
        self.assertTrue(np.isnan(a[1]).all())
        self.assertEqual(a[0,0],1.)


if __name__ == "__main__":
    unittest.main()

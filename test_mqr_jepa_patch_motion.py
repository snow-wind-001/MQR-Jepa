import unittest

import numpy as np
import torch

from analysis import mqr_jepa_patch_motion as audit
from mqr.jepa import patch_motion as pm


class TestActuatorResponse(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(38843)
        self.a = torch.randn(8,50,2,dtype=torch.float64,generator=self.rng)
        displacement = 3.*self.a + .42*(self.a.roll(1,dims=1)-self.a)
        self.p = torch.cat((torch.zeros_like(self.a[:,:1]),displacement.cumsum(1)),1)[:,::5].clone()
        self.v = torch.ones_like(self.p[:,:,0],dtype=torch.bool)
        self.v[2,5] = False

    def test_known_linear_lag_and_independent_numpy(self):
        d = pm.examples(self.a,self.p,self.v)
        torch.testing.assert_close(pm.fit(d,"boundary"),self.a.new_tensor([3.,.42]))
        for kind in ("total","boundary","boundary25","full"):
            x,y,v = pm.design(d,kind)
            u,w,ok = audit.sample(self.a.numpy(),self.p.numpy(),self.v.numpy(),kind)
            np.testing.assert_allclose(x.numpy(),u,atol=1.e-13)
            np.testing.assert_array_equal(v.numpy(),ok)
            np.testing.assert_array_equal(y[v].numpy(),w[ok])
            ref = np.linalg.lstsq(u[ok].reshape(-1,u.shape[-1]),w[ok].ravel(),rcond=None)[0]
            np.testing.assert_allclose(pm.fit(d,kind).numpy(),ref,atol=1.e-10)

    def test_missing_points_do_not_affect_fit(self):
        self.p[~self.v] = float("nan")
        d = pm.examples(self.a,self.p,self.v)
        self.assertTrue(torch.isfinite(d.delta).all())
        torch.testing.assert_close(pm.fit(d,"boundary"),self.a.new_tensor([3.,.42]))
        with self.assertRaises(ValueError):
            pm.fit(pm.examples(self.a*0.,self.p,self.v),"total")
        with self.assertRaises(ValueError):
            pm.examples(self.a[:,:49],self.p,self.v)

    def test_no_clipping_hits_requested_image_change_and_reverse_is_matched(self):
        response = pm.Motion(3.,.42)
        prior,plan = self.a[:,4],self.a[:,5:30]
        target = self.a[:,0]*7.
        ok = self.v[:,5]
        target[~ok] = float("nan")
        revised,error,_ = response.revise(prior,plan,target,ok,42.)
        reverse = response.revise(prior,plan,target,ok,42.,reverse=True)[0]
        torch.testing.assert_close(response.predict(prior,revised)[ok],target[ok])
        torch.testing.assert_close(reverse-plan,plan-revised)
        self.assertTrue(torch.equal(revised[~ok],plan[~ok]))
        self.assertEqual(int(torch.count_nonzero(error[~ok])),0)

    def test_per_step_bound_and_invalid_plan(self):
        response = pm.Motion(3.,.42)
        prior,plan = self.a[:,4],self.a[:,5:30]
        revised,_,raw = response.revise(prior,plan,prior*1.e4,self.v[:,1],.054)
        self.assertLessEqual(float((revised-plan).norm(dim=-1).max()),.0540001)
        self.assertGreater(float(raw.norm(dim=-1).max()),.054)
        with self.assertRaises(ValueError):
            pm.Motion(1.,13.)
        with self.assertRaises(ValueError):
            response.revise(prior,plan,prior,self.v[:,1],0.)
        with self.assertRaises(ValueError):
            response.predict(prior,plan[:,:24])

    def test_mean_is_computed_over_origins(self):
        v = np.ones((2,1,3),bool)
        v[0,0,1:] = False
        y = np.zeros((2,1,3,2))
        p = y.copy()
        p[0,:,:,0] = 8.
        p[1,:,:,0] = 2.
        score,err,_ = audit.aggregate(p,y,v)
        self.assertEqual(score["mean"],5.)
        self.assertEqual(score["measured"],4)
        np.testing.assert_array_equal(err,[8.,2.])


if __name__ == "__main__":
    unittest.main()

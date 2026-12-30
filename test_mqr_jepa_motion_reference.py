"""Independent QR, complex rotations and per-lag contrast losses."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_motion_reference as r
from experiments import mqr_jepa_motion_training as m
from test_mqr_jepa_predictor_fusion import ToyModel


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(983)
        self.z = torch.randn(16,8,12,dtype=torch.double)
        self.u = torch.randn(16,8,4,dtype=torch.double)

    def test_prefix_and_variable_width_solver(self):
        x = self.u[:,:7]
        w = r.action_fit(self.z.numpy(),x.numpy())
        result = m.pm.action_fit(self.z,x)
        np.testing.assert_allclose(w,result.numpy(),atol=1.e-12)
        np.testing.assert_allclose(r.motion(x.numpy(),w),m.pm.motion(x,result).numpy(),atol=1.e-12)
        w[0,-1] = 1.
        with self.assertRaises(ValueError):
            r.motion(x.numpy(),w)

    def test_recurrent_step_all_controls(self):
        model = ToyModel().double().requires_grad_(False).eval()
        for kind in m.pm.MODES:
            net = m.pm.MotionMemory(kind,width=12,action_dim=4,memory=8,rank=3).double()
            for p in net.parameters():
                torch.nn.init.normal_(p,std=.15)
            params = m.fit.state(net)
            for method in m.pm.INTERVENTIONS:
                path = net.imagine(model,self.z[:,0],self.u[:,:7],method).detach()
                previous = torch.cat([self.z[:,:1],path[:,:-1]],1)
                raw = torch.stack([model.predict(previous[:,max(0,t-2):t+1],
                                                 self.u[:,max(0,t-2):t+1])[:,-1] for t in range(7)],1)
                rebuilt,_ = r.rebuild(previous.numpy(),self.u[:,:7].numpy(),raw.numpy(),params,kind,method)
                np.testing.assert_allclose(path.numpy(),rebuilt,rtol=1.e-12,atol=1.e-12)

    def test_loss_matches_numpy_values(self):
        model = ToyModel().double().eval().requires_grad_(False)
        target = self.z[:,1:]
        prediction = target+.2*torch.randn_like(target)
        base = torch.randn_like(prediction)
        def actor(x):
            return m.pm.fusion.response(model,x[:,:-1],self.z[:,-1],self.u[:,:-2]).numpy()
        for enabled in (True,False):
            loss,items = m.pm.objective(model,self.z,self.u,prediction,base,auxiliary=enabled)
            other = r.losses(self.z.numpy(),prediction.numpy(),base.numpy(),actor(prediction),
                             actor(target),enabled)
            self.assertEqual(set(other),set(items)|{"loss"})
            for k,v in dict(loss=loss,**items).items():
                self.assertAlmostEqual(float(v),other[k],places=12)

    def test_failure_on_missing_or_nonfinite(self):
        for v in (np.full(3,np.nan),np.arange(4),np.arange(3)+2.):
            with self.assertRaises(ValueError):
                r.deviation(v,np.arange(3),1.e-6,"fixture")


if __name__=="__main__":
    unittest.main()

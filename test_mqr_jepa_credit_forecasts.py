"""Forecast and action controls should fail on early access or altered temporal history."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_credit_forecasts as audit
from experiments import mqr_jepa_credit_forecasts as run
from mqr.jepa.predictive_memory import MotionMemory
from test_mqr_jepa_action_credit import Model


class ForecastTests(unittest.TestCase):
    def test_sensitive_only_along_active_recurrence(self):
        torch.manual_seed(5256)
        for dtype in (torch.float32,torch.float64):
            model = Model().to(dtype).eval().requires_grad_(False)
            z = torch.randn(9,8,12,dtype=dtype)
            u = torch.randn(9,8,4,dtype=dtype)
            for kind in ("ring","instant","gru","sum","plane"):
                net = MotionMemory(kind,width=12,action_dim=4,memory=8).eval().to(dtype)
                torch.nn.init.normal_(net.recurrent.output.weight,std=.1)
                net.requires_grad_(False)
                result = audit.path.response(model,net,z,u)
                self.assertGreater(result["p4"],0.)
                self.assertEqual(result["h1"] > 0,kind != "instant")
                self.assertEqual(audit.path.response(model,net,z,u,reset=True)["h1"],0.)
                self.assertEqual(audit.path.response(model,net,z[:,:6],u[:,:5]),result)
                self.assertTrue(all(p.grad is None for p in net.parameters()))
        with self.assertRaises(ValueError):
            audit.path.response(model,net,z[:,:5],u)

    def test_only_action_prefix_available(self):
        rng = np.random.default_rng(322)
        x = rng.normal(size=(80,8,10))
        x[:,1] = .8*x[:,0]
        y = rng.normal(size=(20,8,10))
        out = audit.autoregression(x,y)
        self.assertLess(np.mean((out[:,0]-.8*y[:,0])**2),.01)
        for t in range(1,5):
            wrong = y.copy()
            wrong[:,t:] *= -4
            np.testing.assert_array_equal(out[:,:t],audit.autoregression(x,wrong)[:,:t])

    def test_inactive_and_wrong_order(self):
        arrays = {name:{k:np.zeros((4,5,10)) for k in
                  ("issued","roll","plan","actor","mismatch","response","projected")} for name in run.ARMS}
        arrays["ring_swap"]["issued"][:,3] = 1.
        arrays["ring_reset"]["issued"][:,2] = 1.
        run.behavior(arrays)
        for name,field,t in (("ring_reset","actor",0), ("ring_swap","mismatch",1),
                             ("ring_swap","issued",2), ("ring_off","roll",4), ("gru","issued",0)):
            arrays[name][field][:,t] = 1.
            with self.assertRaises(ValueError):
                run.behavior(arrays)
            arrays[name][field][:,t] = 0.

    def test_scoring_prevents_timestep_broadcast(self):
        with self.assertRaises(ValueError):
            audit.error(np.ones((4,1,3)),np.ones((4,5,3)))

    def test_next_command_and_self_conditioned_plan_have_different_times(self):
        class Probe:
            def error(self, x, y):
                return dict(object=np.zeros(x.shape[:2]),yaw=np.zeros(x.shape[:2]),
                            pusher=np.ones(x.shape[:2]),speed=np.ones(x.shape[:2])*2.)
        rng = np.random.default_rng(101)
        u = rng.normal(size=(8,8,10))
        z = np.zeros((8,8,192))
        data = dict(projected=z,roll=z[:,1:],mismatch=z[:,1:],actor=u[:,1:5],
                    response=u[:,:4],issued=u[:,:5])
        rows = audit.prediction_metrics(Probe(),z[:,1:],data,u)
        np.testing.assert_array_equal(rows["actor"],0.)
        np.testing.assert_array_equal(rows["plan"],0.)
        self.assertEqual(rows["actor"].shape,(8,4))
        self.assertEqual(rows["plan"].shape,(8,5))
        np.testing.assert_array_equal(rows["roll_geometry"],0.)
        np.testing.assert_array_equal(rows["hold_pusher"],1.)
        np.testing.assert_array_equal(rows["mismatch_speed"],2.)
        self.assertGreater(rows["teacher"].mean(),0.)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for causal comparison, one-shot calibration and content scoring."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_erasure_forecast as audit
from mqr.jepa import erasure_inference as infer
from mqr.jepa import erasure_memory as mem


class Identity(nn.Module):
    def forward(self,x):
        return x[...,:2]


class TestErasedForecast(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(257)
        self.z = torch.randn(4,12,192)
        self.blank = torch.zeros(1,192)
        self.z[:,2:] = self.blank
        self.u = torch.randn(4,11,5,2)
        self.stats = torch.tensor([[0.,0.],[1.,1.]])
        self.prefix = mem.Prefix(self.z,self.u)
        self.bank = {key:mem.Observer(key) for key in mem.ARMS}

    def test_one_regularized_observation(self):
        self.u[:,0]=.5
        self.z[:,0]=0.
        self.z[:,1,:2] = torch.tensor([[.125,.125],[.15,.15],[-1.,-1.],[1.,1.]])
        c = infer.calibrate(Identity(),self.prefix,self.stats)
        torch.testing.assert_close(c.gain[:,0],torch.tensor([1.,1.+2./15.,.75,1.25]))
        self.z[:,2:]=torch.nan
        self.u[:,1:]=torch.inf
        self.assertTrue(torch.equal(c.gain,infer.calibrate(Identity(),self.prefix,self.stats).gain))

    def test_advance_agrees_with_full_prefix(self):
        chart = mem.Coordinates()
        model = infer.Observers(None,None,chart,self.bank,self.stats,self.blank)
        for name, net in self.bank.items():
            _, ref = net.infer(chart,self.prefix,self.blank,self.stats)
            torch.testing.assert_close(model(name,self.prefix), ref, rtol=2.e-5, atol=2.e-6)
        self.z[:,3,0]=1.
        with self.assertRaises(ValueError):
            model("ring",self.prefix)

    def test_reset_skip_and_decision_time_endpoints(self):
        chart = mem.Coordinates()
        model = infer.Observers(None,None,chart,self.bank,self.stats,self.blank)
        with torch.no_grad():
            self.bank["ring"].transport[-1].weight.normal_(0.,.02)
        gain = infer.calibrate(chart,self.prefix,self.stats).gain
        for name in mem.ARMS+infer.INTERVENTIONS:
            y = audit.manual(model,self.prefix,name,gain)
            self.assertTrue(torch.equal(y,model(name,self.prefix)))
        self.assertFalse(torch.equal(model("reverse", self.prefix),model("ring",self.prefix)))
        self.assertFalse(torch.equal(model("layer_swap", self.prefix),model("ring",self.prefix)))
        held = model("halt",self.prefix)
        self.u[:,1:].mul_(-1.)
        self.assertTrue(torch.equal(held,model("halt",self.prefix)))

    def test_hidden_supervision_rejected_and_ties_are_shared(self):
        x = np.array([[0.,1.],[0.,1.],[1.,0.],[0.,0.]])
        m,e = audit.metrics(x,x)
        self.assertEqual(m["mse"],0.)
        self.assertEqual(m["retrieval"],.75)
        self.assertEqual(m["ratio"],1.)
        np.testing.assert_array_equal(e[:,1],[.5,.5,1.,1.])
        m,_ = audit.metrics(x*0.,x)
        self.assertEqual(m["rank"],0.)
        self.assertEqual(m["retrieval"],.25)
        with self.assertRaises(ValueError):
            audit.metrics(x,x*0.)


if __name__ == "__main__":
    unittest.main()

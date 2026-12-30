"""Independent decisions, coupled deployment and live command tests."""
import unittest

import numpy as np
import torch
from torch import nn

from experiments import mqr_jepa_staged_control as run
from mqr.jepa import staged_control as core
from test_mqr_jepa_predictor_fusion import ToyModel


class StagedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(697)
        self.model = ToyModel().eval()
        self.model.intent_actor.law = nn.Linear(36,10)
        self.model.action_encoder = nn.Linear(10,12)
        self.model.eval().requires_grad_(False)
        self.net = core.PredictorFusion("ring",width=12,action_dim=10,dim=8).eval()
        for p in self.net.parameters():
            nn.init.normal_(p,std=.12)
        self.net.requires_grad_(False)
        self.policy = core.StagedController(self.net,core.Motion(17.,4.))
        self.u = torch.randn(3,25,2)*.05
        self.past = torch.randn(3,5,2)
        self.x = torch.zeros(3,2,9,dtype=torch.float64)
        self.x[:,0,7] = 1.
        self.g = self.x.clone()
        self.g[:,0,:2] = torch.tensor([4.,2.])

    def test_first_call_under_inference_mode(self):
        z,g,h = torch.randn(3,12),torch.randn(3,12),torch.randn(3,10)
        ref = core.adjoint.solve(self.model,self.net,z,g,h,core.adjoint.Rule())
        with torch.inference_mode():
            output = self.policy.first(self.model,z.clone(),g.clone(),h.clone())
        for a,b in zip(output,ref,strict=True):
            self.assertTrue(torch.equal(a,b))
        self.assertFalse(any(p.grad is not None for p in self.model.parameters()))

    def test_no_measurement_no_change(self):
        x = self.x.clone()
        x[0,0,7] = 0.
        x[1,0,0] = torch.nan
        result = self.policy.second(self.u,self.past,x,self.g,.2)
        self.assertTrue(torch.equal(result[:2],self.u[:2]))
        self.assertFalse(torch.equal(result[2],self.u[2]))
        self.assertTrue(torch.equal(self.policy.second(self.u,self.past,x,self.g,.2,False),self.u))

    def test_revise_only_pusher(self):
        result = self.policy.second(self.u,self.past,self.x,self.g,1.)
        self.g[:,1] = torch.randn_like(self.g[:,1])
        self.assertTrue(torch.equal(result,self.policy.second(self.u,self.past,self.x,self.g,1.)))
        new = self.past.clone()
        new[:,0] += 20.
        self.assertTrue(torch.equal(result,self.policy.second(self.u,new,self.x,self.g,1.)))
        new[:,-1] += .05
        self.assertFalse(torch.equal(result,self.policy.second(self.u,new,self.x,self.g,1.)))

    def test_exact_spatial_implementation(self):
        data = dict(cls_late=self.x.numpy(),goal_cls_late=self.g.numpy())
        expected = run.base.commands(type("Net",(),dict(pair=self.policy.response)),data,
                                     self.past.numpy(),self.u.numpy(),"late",.1,"cpu")
        actual = run.revised(self.policy,data,self.past.numpy(),self.u.numpy(),.1,True,"cpu")
        self.assertTrue(np.array_equal(expected,actual))

    def test_malformed_history(self):
        with self.assertRaises(ValueError):
            self.policy.second(self.u,self.past[:,:4],self.x,self.g,.5)

    def test_complete_factorial(self):
        self.assertEqual(set(run.METHODS.values()),{(k,v) for k in run.PREFIXES for v in (True,False)})
        self.assertEqual(run.METHODS[run.PRIMARY],("adjoint_ring",True))
        self.assertEqual(len(run.METHODS),22)

    def test_no_double_count_of_encoder_history(self):
        full = dict(encoder=[0,1],intent_actor=list(range(5)),action_encoder=list(range(11)),
                    predictor=[[[2,i,192]] for i in (1,2,3,3,3)])
        core = dict(full,encoder=[],action_encoder=full["action_encoder"][1:])
        run.check_budget(core,full)
        for bad in (full,dict(core,action_encoder=full["action_encoder"]),
                    dict(core,predictor=full["predictor"][:-1])):
            with self.assertRaises(ValueError):
                run.check_budget(bad,full)


if __name__=="__main__":
    unittest.main()

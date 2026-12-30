"""Actual Direct adapter with a test double using the official rollout contract."""
import unittest
from unittest.mock import patch

import torch

from mqr.jepa import intact_motion as m
from mqr.jepa.predictive_memory import MODES
from test_mqr_jepa_predictor_control import DirectToy


class SolverTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9340)
        self.model = DirectToy().double().eval().requires_grad_(False)
        self.info = {k:torch.randn(4,1,3,2,2,dtype=torch.double) for k in ("pixels","goal")}
        self.info["action"] = torch.randn(4,1,4,dtype=torch.double)

    def memory(self, kind="ring"):
        net = m.MotionMemory(kind,width=12,action_dim=4,memory=8,rank=4).double()
        for p in net.parameters():
            torch.nn.init.normal_(p,std=.13)
        return net.eval().requires_grad_(False)

    def test_equivalent_to_separate_actor_loop(self):
        for k in MODES:
            net = self.memory(k)
            for method in m.INTERVENTIONS:
                item = m.direct_plan(self.model,net,self.info,method=method)
                expected = net.plan(self.model,item.start,item.goal,self.info["action"][:,0],method=method)
                self.assertTrue(torch.equal(item.prediction,expected.prediction))
                self.assertTrue(torch.equal(item.actions,expected.actions))

    def test_real_time_order_and_no_memory_bleed(self):
        net = self.memory()
        y = m.direct_plan(self.model,net,self.info)
        off = m.direct_plan(self.model,net,self.info,method="off")
        changed = m.direct_plan(self.model,net,self.info,method="swap")
        self.assertTrue(torch.equal(self.model.get_action(self.info),off.actions))
        self.assertTrue(torch.equal(y.actions[:,:1],off.actions[:,:1]))
        self.assertFalse(torch.equal(y.actions[:,1:],off.actions[:,1:]))
        self.assertTrue(torch.equal(y.actions[:,:3],changed.actions[:,:3]))
        self.assertFalse(torch.equal(y.actions[:,3:],changed.actions[:,3:]))
        self.assertTrue(torch.equal(m.direct_plan(self.model,net,self.info).actions,y.actions))

    def test_only_fifth_prediction_cannot_influence_five_actions(self):
        net = self.memory()
        before = m.direct_plan(self.model,net,self.info)
        call = net.correct
        def terminal(z,u,p,state,method):
            value,s = call(z,u,p,state,method)
            return (value+100. if state.count==4 else value),s
        with patch.object(net,"correct",terminal):
            other = m.direct_plan(self.model,net,self.info)
        self.assertTrue(torch.equal(before.actions,other.actions))
        self.assertFalse(torch.equal(before.prediction,other.prediction))

    def test_forbid_unobservables_and_clean_after_failure(self):
        original = self.model.get_action(self.info)
        with self.assertRaises(ValueError):
            m.direct_plan(self.model,self.memory(),dict(self.info,state=torch.zeros(4,10)))
        with patch.object(self.model.predictor,"forward",side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError,"failure"):
                m.direct_plan(self.model,self.memory(),self.info)
        self.assertFalse(self.model.projector._forward_hooks)
        self.assertTrue(torch.equal(original,self.model.get_action(self.info)))


if __name__=="__main__":
    unittest.main()

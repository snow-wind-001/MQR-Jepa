"""The released solver may be in inference mode and only the first plan uses a gradient."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from experiments import mqr_jepa_staged_world as world
from mqr.jepa import staged_control as policy
from test_mqr_jepa_predictor_fusion import ToyModel


class StagedWorldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7591)
        self.model = ToyModel()
        self.model.intent_actor.law = nn.Linear(36,10)
        self.model.action_encoder = nn.Linear(10,12)
        self.model.eval().requires_grad_(False)
        self.model.encode = lambda data: dict(emb=data["pixels"])
        self.model._encode_goal = lambda data: data["goal"][:,-1]
        net = policy.PredictorFusion("ring",width=12,action_dim=10,dim=8)
        net.eval().requires_grad_(False)
        self.controller = policy.StagedController(net,policy.Motion(17.,4.))

    def test_inference_cannot_block_the_first_gradient(self):
        with torch.inference_mode(), patch.object(world.run.fit,"DEVICE","cpu"):
            info = dict(pixels=torch.randn(7,1,12),goal=torch.randn(7,1,12),action=torch.randn(7,1,10))
            action,record = world.opening(self.model,self.controller,info)
            info["state"] = torch.randn(7,16)
            other,submitted = world.opening(self.model,self.controller,info)
        self.assertTrue(torch.equal(action,other))
        self.assertEqual(record,submitted)
        self.assertEqual(record["backward"],1)
        self.assertIn("gradient",record["terms"])
        self.assertFalse(any(t.grad is not None for t in self.model.parameters()))

    def test_direct_does_not_replace_model(self):
        class Upstream:
            def __init__(self, *args):
                pass

        for name in ("frozen",world.run.LATE):
            solver = SimpleNamespace(model=self.model)
            with patch.object(world,"base_class",return_value=Upstream):
                ctrl = world.policy_class(None,{},(None,{},None),name)
                ctrl(SimpleNamespace(solver=solver),None)
            self.assertIs(solver.model,self.model)

    def test_replan_requires_first_call(self):
        class Upstream:
            def __init__(self, *args):
                self.t = 25

        solver = SimpleNamespace(model=self.model)
        with patch.object(world,"base_class",return_value=Upstream):
            ctrl = world.policy_class(None,{},(None,{},None),world.run.PRIMARY)
            ctrl(SimpleNamespace(solver=solver),None)
        with self.assertRaises(ValueError):
            solver.model.get_action({},horizon=5)


if __name__ == "__main__":
    unittest.main()

"""Numerical and information-boundary tests, without external data or CUDA."""
from __future__ import annotations

import ast
import inspect
import unittest

import numpy as np
import torch

from mqr.jepa import neural_push as policy
from experiments import mqr_jepa_neural_rollout as low


class NeuralPushTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(30911)
        self.x = self.rng.normal(size=(10,23)).astype("f4")
        self.x[:,22] = -self.x[:,5]
        self.x[:,21] = .38-self.x[:,4]
        self.x[4,5] = .25
        self.x[9,5] = -.27
        self.x[[4,9],22] = -self.x[[4,9],5]
        self.a = self.rng.normal(size=(8,2)).astype("f4")
        self.ids = np.array([0,4,8])
        self.obs = self.x[[0,1,2,3,5,6,7,8]]
        self.nxt = self.x[[1,2,3,4,6,7,8,9]]
        torch.manual_seed(8910)
        self.net = policy.NeuralPush(torch.zeros(23),torch.ones(23))

    def test_opposite_options_do_not_require_true_goal(self):
        body = torch.tensor(self.x)
        negative = -torch.ones(len(body))
        alt = policy.mirror(body,negative)
        self.assertTrue(torch.equal(body,policy.mirror(alt,negative)))
        for mode in policy.MODES:
            prev = torch.randn(len(body),32)
            a,f = self.net.step(body,negative,prev,mode)
            b,g = self.net.step(alt,-negative,prev,mode)
            self.assertTrue(torch.equal(a,policy.motor(b,negative)))
            self.assertTrue(torch.equal(f,g))
            self.assertLessEqual(float(a.detach().norm(dim=1).max()),1.000001)
        with self.assertRaises(ValueError):
            self.net.step(body,negative*0,None,"bc")

    def test_visible_state_gate(self):
        policy.assert_neutral(self.x)
        visible = np.tile([.38,0.],(10,1))
        policy.assert_neutral(self.x,visible)
        for j in (21,22):
            corrupt = self.x.copy()
            corrupt[3,j]+=.28
            with self.assertRaises(ValueError):
                policy.assert_neutral(corrupt,visible)
        with self.assertRaises(ValueError):
            policy.assert_neutral(np.zeros((1,27)))

    def test_history_reset_and_source_audit(self):
        data = policy.demonstrations(self.obs,self.nxt,self.a,self.ids)
        self.assertEqual(data["history"].tolist(),[False,True,True,True]*2)
        self.assertTrue(torch.equal(data["actions"][4:,1],-torch.tensor(self.a[4:,1])))
        for mode in ("jepa","bc"):
            v1 = policy.source_loss(self.net,data,torch.tensor([4]),mode)[0]
            broken = {k:v.clone() for k,v in data.items()}
            broken["current"][3] += 1.
            broken["actions"][3] += 1.
            v2 = policy.source_loss(self.net,broken,torch.tensor([4]),mode)[0]
            self.assertTrue(torch.equal(v1,v2))
        changed = self.obs.copy()
        changed[2,0] += .1
        with self.assertRaises(ValueError):
            policy.demonstrations(changed,self.nxt,self.a,self.ids)

    def test_forecast_detachment_and_measured_innovation(self):
        z = torch.randn(3,32,requires_grad=True)
        forecast = torch.randn(3,32)
        full = self.net.policy(z,forecast,"jepa")
        self.assertTrue(torch.equal(full.error,z.detach()-forecast))
        self.assertTrue(torch.equal(self.net.policy(z,None,"jepa").action,
                                    self.net.policy(z,forecast,"no_error").action))
        full.action.sum().backward()
        self.assertTrue(all(p.grad is None for p in self.net.forward_model.parameters()))
        full = self.net.policy(z,forecast,"bc")
        full.action.sum().backward()
        self.assertTrue(all(p.grad is not None for p in self.net.forward_model.parameters()))

    def test_same_conditioning_and_distinct_prediction_loss(self):
        data = policy.demonstrations(self.obs,self.nxt,self.a,self.ids)
        ids = torch.arange(8)
        supervised,s = policy.source_loss(self.net,data,ids,"bc")
        predictive,t = policy.source_loss(self.net,data,ids,"jepa")
        for k in s:
            self.assertTrue(torch.equal(s[k],t[k]))
        torch.testing.assert_close(predictive,supervised+.25*s["prediction"])
        self.assertGreater(float(t["prediction"]),0.)

    def test_hidden_direction_and_stop_time(self):
        sign = np.array([[.38,.26],[.38,-.26]])
        block = {"true_goal_xy":sign,"obs_goal_xy":np.array([[.38,0.],[.38,0.]])}
        low.paired_physics(block)
        block["obs_goal_xy"][1,1] = -.26
        with self.assertRaises(ValueError):
            low.paired_physics(block)
        n = np.array([[5,7],[12,6]])
        a = np.ones((2,2,75,2),dtype=np.float32)
        a[0,0,5] = 2.
        self.assertEqual(low.check_common(a,n),11)
        a[1,1,5] = 0.
        with self.assertRaises(ValueError):
            low.check_common(a,n)

    def test_actor_has_no_geometry_or_environment_dependency(self):
        tree = ast.parse(inspect.getsource(policy))
        used = {x.id for x in ast.walk(tree) if isinstance(x,ast.Name)}
        self.assertFalse(used & {"env","info","true_goal_xy","ContactServo","PushGeometry","FreeMotion"})
        params = inspect.signature(self.net.step).parameters
        self.assertEqual(tuple(params),("body","side","previous","mode"))


if __name__=="__main__":
    unittest.main()

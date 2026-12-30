"""Causal training, aligned controller, and fixed-coordinate content checks."""
import unittest

import torch

from mqr.jepa import predictive_memory as m
from test_mqr_jepa_predictor_fusion import ToyModel


class MotionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9432)
        self.model = ToyModel().double().eval().requires_grad_(False)
        self.x = torch.randn(9,8,12,dtype=torch.double)
        self.u = torch.randn(9,8,4,dtype=torch.double)

    def module(self, kind, trained=True):
        net = m.MotionMemory(kind,width=12,action_dim=4,memory=8,rank=5).double()
        if trained:
            for v in net.parameters():
                torch.nn.init.normal_(v,std=.15)
        return net

    def test_all_neutral_and_interventions(self):
        base = self.module("frozen")
        expected = base.imagine(self.model,self.x[:,0],self.u[:,:7])
        for kind in m.MODES:
            for active,method in ((False,"keep"),(True,"off")):
                net = self.module(kind,active)
                y = net.imagine(self.model,self.x[:,0],self.u[:,:7],method)
                self.assertTrue(torch.equal(y,expected))

    def test_full_recurrence_and_actor_feedback(self):
        net = self.module("ring")
        start,goal,previous = self.x[:,0],self.x[:,5],self.u[:,0]
        first = net.plan(self.model,start,goal,previous,method="off")
        after = net.plan(self.model,start,goal,previous)
        self.assertTrue(torch.equal(first.actions[:,0],after.actions[:,0]))
        self.assertFalse(torch.equal(first.actions[:,1],after.actions[:,1]))
        self.assertTrue(torch.equal(after.prediction,net.imagine(self.model,start,after.actions)))

    def test_dont_read_future_or_change_earlier_commands(self):
        net = self.module("ring")
        target = net.imagine(self.model,self.x[:,0],self.u)
        altered = self.u.clone()
        altered[:,5:] += 13.
        other = net.imagine(self.model,self.x[:,0],altered)
        self.assertTrue(torch.equal(target[:,:5],other[:,:5]))
        self.assertFalse(torch.equal(target[:,5],other[:,5]))
        swapped = net.imagine(self.model,self.x[:,0],self.u,"swap")
        self.assertTrue(torch.equal(target[:,:2],swapped[:,:2]))
        self.assertFalse(torch.equal(target[:,2],swapped[:,2]))
        with self.assertRaises(ValueError):
            net.advance(self.model,self.x[:,:2],self.u[:,:2],net.initial_state(9))

    def test_orthogonal_updates_and_no_recurrent_shortcuts(self):
        for kind in ("ring","last","instant","plane","no_action","no_velocity"):
            net = self.module(kind)
            state = net.initial_state(9)
            initial = state.h.norm(dim=1)
            for t in range(7):
                y,state = net.correct(self.x[:,t],self.u[:,t],self.x[:,t+1],state)
                torch.testing.assert_close(state.h.norm(dim=1),initial,atol=1.e-13,rtol=1.e-13)
            short,_ = net.correct(self.x[:,6],self.u[:,6],self.x[:,7],net.initial_state(9))
            self.assertEqual(torch.equal(y,short),kind in ("last","instant"))

    def test_outgoing_prefix_only_and_unit_ridge(self):
        u = self.u[:,:7]
        w = m.action_fit(self.x,u)
        original = m.motion(u,w)
        changed = u.clone()
        changed[:,4:] *= 3.
        self.assertTrue(torch.equal(original[:,:4],m.motion(changed,w)[:,:4]))
        for i in range(7):
            self.assertFalse(w[i,1+4*(i+1):].any())
        with self.assertRaises(ValueError):
            m.action_fit(self.x[:,:5],u)

    def test_pairing_penalizes_collapsed_and_wrong_motion(self):
        y = self.x[:,1:]
        exact,s = m.content(y,y)
        for z in (y.roll(2,0),torch.zeros_like(y)):
            loss,spread = m.content(z,y)
            self.assertGreater(loss,exact)
            self.assertTrue(torch.isfinite(spread))
        self.assertEqual(float(s),0.)
        self.assertGreater(m.content(torch.zeros_like(y),y)[1],.99)

    def test_no_target_grad_or_actor_parameter_updates(self):
        net = self.module("ring")
        ref = m.motion(self.u[:,:7],m.action_fit(self.x,self.u[:,:7]))
        y = net.imagine(self.model,self.x[:,0],self.u[:,:7])
        teacher = self.x.clone().requires_grad_(True)
        loss,_ = m.objective(self.model,teacher,self.u,y,ref,auxiliary=True)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(p.grad is not None and p.grad.norm()>0. for p in net.parameters()))

    def test_invalid_modes(self):
        with self.assertRaises(ValueError):
            self.module("unregistered")
        with self.assertRaises(ValueError):
            m.MotionMemory("ring",memory=7)
        with self.assertRaises(ValueError):
            m.content(self.x[:1],self.x[:1])


if __name__=="__main__":
    unittest.main()

"""A real prefix can enter a motion adapter without leaking goals or future command history."""
import unittest

import torch

from mqr.jepa import motion_history as m
from test_mqr_jepa_predictor_control import DirectToy


class MotionHistoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9314)
        self.model = DirectToy().double().eval().requires_grad_(False)
        self.past = m.Prefix(torch.randn(8,6,12,dtype=torch.double),torch.randn(8,5,4,dtype=torch.double))
        self.u = torch.randn(8,5,4,dtype=torch.double)
        self.goal = torch.randn(8,12,dtype=torch.double)
        self.net = m.MotionMemory("ring",width=12,action_dim=4,memory=6).double().eval()
        torch.nn.init.normal_(self.net.recurrent.output.weight,std=.18)

    def test_full_replay_uses_only_truth_through_each_anchor(self):
        for residual in (False,True):
            self.model.predict_residual = residual
            y = m.observed(self.model,self.past)
            z,u = self.past.z,self.past.actions
            targets = []
            for j in range(5):
                pred,_ = self.model.rollout_one_step(z[:,:j+1],u[:,j],u[:,:j+1],3)
                targets.append(pred[:,-1])
            self.assertTrue(torch.equal(y,torch.stack(targets,1)))
            later = z.clone()
            later[:,3:] += 1.
            other = m.observed(self.model,m.Prefix(later,u))
            self.assertTrue(torch.equal(y[:,:3],other[:,:3]))
            self.assertFalse(torch.equal(y[:,3:],other[:,3:]))

    def test_only_hidden_state_crosses_boundary(self):
        q = m.observed(self.model,self.past)
        seen = []
        for past in ("recent","all","swap","repeat"):
            a,b = (m.initialize(self.net,self.past,q,m.Recall(n,past)) for n in (1,3))
            self.assertTrue(torch.equal(a.h,b.h))
            self.assertEqual((a.count,b.count),(0,2))
            self.assertIsNone(b.first)
            self.assertIsNone(a.pending)
            self.assertFalse(any(torch.equal(a.h,x) for x in seen))
            seen.append(a.h)

    def test_cold_and_context_restore_exact_public_paths(self):
        p = self.past
        zero = m.MotionMemory("frozen",width=12,action_dim=4).double().eval()
        for k in (1,3):
            z = p.z[:,-k:]
            h = torch.cat((p.actions[:,6-k:],torch.zeros_like(self.u[:,:1])),1)
            for cmd in self.u.unbind(1):
                z,h = self.model.rollout_one_step(z,cmd,h,3)
            self.assertTrue(torch.equal(m.predict(self.model,zero,p,self.u,m.Recall(k)),z[:,k:]))
            off = m.predict(self.model,self.net,p,self.u,m.Recall(k,intervention="off"))
            self.assertTrue(torch.equal(off,z[:,k:]))

    def test_factual_actions_cannot_affect_an_earlier_forecast(self):
        y = m.observed(self.model,self.past)
        rule = m.Recall(3,"all")
        a = m.predict(self.model,self.net,self.past,self.u,rule,y)
        other = self.u.clone()
        other[:,3:] *= -1.
        b = m.predict(self.model,self.net,self.past,other,rule,y)
        self.assertTrue(torch.equal(a[:,:3],b[:,:3]))
        self.assertFalse(torch.equal(a[:,3:],b[:,3:]))

    def test_actor_does_not_use_estimates_without_replay(self):
        p = self.past
        q = m.observed(self.model,p)
        plan = m.propose(self.model,self.net,p,self.goal,m.Recall())
        original = self.net.plan(self.model,p.current,self.goal,p.actions[:,-1])
        self.assertTrue(torch.equal(plan.actions,original.actions))
        warm = m.propose(self.model,self.net,p,self.goal,m.Recall(1,"all"),q)
        self.assertTrue(torch.equal(plan.actions[:,0],warm.actions[:,0]))
        self.assertFalse(torch.equal(plan.actions[:,1:],warm.actions[:,1:]))
        other = m.Prefix(p.z.clone(),p.actions.clone())
        other.z[:,:-1] = 10.
        other.actions[:,:-1] = 10.
        again = m.propose(self.model,self.net,other,self.goal,m.Recall())
        self.assertTrue(torch.equal(plan.actions,again.actions))

    def test_reject_inconsistent_protocol(self):
        with self.assertRaises(ValueError):
            m.Recall(1,"swap","reset")
        with self.assertRaises(ValueError):
            m.initialize(self.net,self.past,None,m.Recall(1,"all"))
        with self.assertRaises(ValueError):
            m.propose(self.model,self.net,self.past,self.goal,m.Recall(3))
        with self.assertRaises(ValueError):
            m.predict(self.model,self.net,self.past,self.u,m.Recall(),self.goal)


if __name__=="__main__":
    unittest.main()

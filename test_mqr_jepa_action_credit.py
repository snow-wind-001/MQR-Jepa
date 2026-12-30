"""Verify causality, labels and gradient boundaries for actor supervision."""
import unittest
import copy

import torch
from torch import nn

from analysis import mqr_jepa_action_credit as audit
from mqr.jepa import action_credit as credit
from mqr.jepa.predictive_memory import MotionMemory
from test_mqr_jepa_predictor_fusion import ToyModel, ToyActor


class Actor(ToyActor):
    min_log_std = -5.
    max_log_std = 2.

    def forward(self, x, intent, prior):
        mean = self.action_mean(x, intent, prior)
        return mean, (.4*x[..., :4]).clamp(self.min_log_std, self.max_log_std)


class Model(ToyModel):
    def __init__(self):
        super().__init__()
        self.intent_actor = Actor()

    def action_nll(self, state, intent, previous, target):
        mean, log_std = self.intent_actor(state, intent, self.action_encoder(previous))
        loss = .5*((target-mean).square()*torch.exp(-2*log_std)+2*log_std).mean(-1).mean()
        return dict(mean=mean, log_std=log_std, loss=loss)


class CreditTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31701)
        self.model = Model().eval().double().requires_grad_(False)
        self.start = torch.randn(6,12,dtype=torch.double)
        self.x = torch.randn(6,4,12,dtype=torch.double,requires_grad=True)
        self.z = torch.randn(6,5,12,dtype=torch.double,requires_grad=True)
        self.u = torch.randn(6,5,4,dtype=torch.double,requires_grad=True)

    def test_actual_next_and_never_current_as_target(self):
        m = self.model
        result = credit.next_action(m, self.x, self.u, self.z)
        for j in range(4):
            v = m.action_nll(self.x[:,j], self.z[:,4]-self.x[:,j], self.u[:,j], self.u[:,j+1])
            torch.testing.assert_close(v["mean"],result.mean[:,j])
        torch.testing.assert_close(result.mse, (result.mean-self.u[:,1:]).square().mean())
        result.loss.backward()
        self.assertTrue((self.x.grad.norm(dim=2)>0.).all())
        self.assertIsNone(self.z.grad)
        self.assertIsNone(self.u.grad)

    def test_equal_forward_different_credit(self):
        live = credit.next_action(self.model,self.x,self.u,self.z)
        for mode in ("stop","fixed_scale"):
            self.x.grad = None
            alt = credit.next_action(self.model,self.x,self.u,self.z,mode)
            torch.testing.assert_close(live.loss,alt.loss,rtol=0,atol=0)
            alt.loss.backward()
            if mode == "stop":
                self.assertIsNone(self.x.grad)
                self.assertGreater(alt.inputs.grad.norm(),0)
            else:
                g = torch.autograd.grad(live.loss,self.x)[0]
                self.assertGreater((self.x.grad-g).norm(),0)

    def test_temporal_boundaries_under_recursive_rollout(self):
        net = MotionMemory("ring",width=12,action_dim=4,memory=8).double()
        nn.init.normal_(net.recurrent.output.weight,std=.1)
        def score(actions,truth):
            y = net.imagine(self.model,self.start,actions)
            return y,credit.next_action(self.model,y[:,:4],actions,truth)
        p,s = score(self.u,self.z)
        for t in range(1,5):
            command = self.u.detach().clone()
            command[:,t:] *= -2.
            truth = self.z.detach().clone()
            truth[:,:4] += 3.
            q,a = score(command,truth)
            for left,right in ((p,q),(s.mean,a.mean),(s.log_std,a.log_std)):
                self.assertTrue(torch.equal(left[:,:t],right[:,:t]))
        p2,v = score(self.u,-self.z)
        self.assertTrue(torch.equal(p2,p))
        self.assertFalse(torch.equal(v.mean,s.mean))

    def test_recursion_matters_only_after_opening_readout(self):
        net = MotionMemory("ring",width=12,action_dim=4,memory=8).double()
        for cold in (True,False):
            if not cold:
                nn.init.normal_(net.recurrent.output.weight,std=.2)
            state = net.initial_state(6)
            results = []
            for j in range(4):
                p,state = net.correct(self.x[:,j].detach(),self.u[:,j].detach(),self.z[:,j].detach(),state)
                results.append(p)
                if j == 0:
                    first = state.h
            check = credit.next_action(self.model,torch.stack(results,1),self.u,self.z)
            loss = (check.mean[:,-1]-self.u[:,4].detach()).square().mean()
            signal = torch.autograd.grad(loss,first)[0]
            self.assertEqual(bool(signal.norm()>0.),not cold)

    def test_teacher_and_demonstrations_are_distinct(self):
        a,b = [credit.next_action(self.model,self.x,self.u,self.z,mode)
               for mode in ("teacher_mean","mean_only")]
        torch.testing.assert_close(a.loss,.05*a.teacher)
        torch.testing.assert_close(b.loss,.05*b.mse)
        self.assertNotEqual(a.loss.item(),b.loss.item())

    def test_alignment_and_silent_loss(self):
        x = self.x.detach()
        self.assertAlmostEqual(credit.alignment(x,-2*x)["cosine"],-1.)
        self.assertIsNone(credit.alignment(x,x*0)["cosine"])
        self.assertIsNone(credit.alignment(x*0,x)["ratio"])

    def test_independent_likelihood_and_gradients(self):
        z = torch.randn(6,8,12,dtype=torch.double)
        u = torch.randn(6,8,4,dtype=torch.double)
        z[:,1:6] = self.z.detach()
        u[:,:5] = self.u.detach()
        for mode in credit.OBJECTIVES:
            p = self.x.detach().clone().requires_grad_(True)
            a = credit.next_action(self.model,p,u[:,:5],z[:,1:6],mode)
            a.loss.backward()
            for split in (True,False):
                values, terms = audit.query(self.model,p,z,u,mode,split)
                for x,y in zip((a.mean,a.log_std,a.inputs.grad),values):
                    torch.testing.assert_close(x,torch.from_numpy(y),rtol=1e-12,atol=1e-12)
                self.assertAlmostEqual(a.loss.item(),terms["extra"])

    def test_blocked_backward_preserves_old_gradient(self):
        z = torch.randn(6,8,12,dtype=torch.double)
        u = torch.randn(6,8,4,dtype=torch.double)
        ref = torch.zeros_like(z[:,1:])
        original = MotionMemory("ring",width=12,action_dim=4,memory=8).double()
        nn.init.normal_(original.recurrent.output.weight,std=.12)
        revised = copy.deepcopy(original)
        # The auxiliary leaf receives gradients, but no training step is performed.
        p = original.imagine(self.model,z[:,0],u[:,:7])
        value,_ = audit.run.pm.objective(self.model,z,u,p,ref,auxiliary=True)
        value.backward()
        q = revised.imagine(self.model,z[:,0],u[:,:7])
        value,_ = audit.run.pm.objective(self.model,z,u,q,ref,auxiliary=True)
        torch.autograd.grad(value,q,retain_graph=True)
        other = credit.next_action(self.model,q[:,:4],u[:,:5],z[:,1:6],"stop")
        (value+other.loss).backward()
        for a,b in zip(original.parameters(),revised.parameters()):
            self.assertTrue(torch.equal(a.grad,b.grad))

    def test_bad_slices_and_trainable_policy_rejected(self):
        for p,u,z in ((self.x[:,:3],self.u,self.z),(self.x,self.u[:,:4],self.z),
                      (self.x,self.u,self.z[:,:4])):
            with self.assertRaises(ValueError):
                credit.next_action(self.model,p,u,z)
        self.model.action_encoder.requires_grad_(True)
        with self.assertRaises(ValueError):
            credit.next_action(self.model,self.x,self.u,self.z)


if __name__ == "__main__":
    unittest.main()

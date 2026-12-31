"""In-memory reciprocal rollout tests without a checkpoint, CUDA or external data."""
import unittest

import torch
from torch import nn

from analysis import mqr_jepa_imagination as audit
from mqr.jepa import erasure_memory as mem
from mqr.jepa import imagination as core


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_encoder=nn.Linear(10,192)
        self.pred_proj=nn.Linear(192,192)

    def predictor(self,x,u):
        return (x+u).cumsum(1)/3.

    def predict(self,x,u):
        return self.pred_proj(self.predictor(x,u).flatten(0,1)).view_as(x)


class TestBidirectional(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9274)
        self.world=World().requires_grad_(False)
        self.chart=mem.Coordinates().requires_grad_(False)
        self.memory=mem.Observer("ring").requires_grad_(False)
        self.s=torch.tensor([[.01,-.03],[.86,.87]])
        self.z=torch.randn(16,192)
        self.u=torch.randn(16,5,10)
        self.y=torch.randn(16,5,192)
        self.coef=torch.full((5,2),.4)

    def make(self,mode="coupled"):
        return core.Coupled(self.world,self.chart,self.memory,self.s,mode)

    def test_calibration_matches_independent_replay(self):
        for mode in ("coupled","one_way"):
            m=self.make(mode)
            initial=m.anchors(self.z)
            output=m.calibrate(initial,self.u,self.y)
            repeat=m(initial,self.u,output.gains)
            visual,h,_=audit.replay(m,initial,self.u,output.gains,self.y)
            self.assertTrue(torch.equal(visual,output.code) and torch.equal(h,output.memory))
            self.assertTrue(torch.equal(output.code,repeat.code))
            with self.assertRaises(TypeError):
                m(initial,self.u,output.gains,self.y)

    def test_proper_rotation_and_counterfactual_feedback(self):
        model=self.make()
        start=model.anchors(self.z)
        x=model(start,self.u,self.coef)
        control=self.make("no_phase")(start,self.u,self.coef)
        self.assertGreater((x.memory-control.memory).norm().item(),0.)
        torch.testing.assert_close(x.memory.norm(dim=2),torch.full((16,5),8.))
        # Same visual signal returned at t=0, but a different subsequent state.
        gain=self.coef.clone()
        gain[0,0]=0.
        gain[0,1]=1.
        a=model(start,self.u,gain)
        gain[0,0]=.7
        b=model(start,self.u,gain)
        torch.testing.assert_close(a.code[:,0],b.code[:,0])
        self.assertGreater((a.code[:,1:]-b.code[:,1:]).norm().item(),.001)
        self.assertTrue(torch.equal(start.code,self.z))

    def test_causal_private_rollouts_and_terminal_cost(self):
        model=self.make()
        start=model.anchors(self.z)
        weights=self.coef
        obs=core.Start(self.z[:1].expand(16,-1),start.memory[:1].expand(16,-1))
        codes=model(obs,self.u,weights).code
        x=self.u.clone()
        x[0,3:]=0.
        counter=model(obs,x,weights).code
        self.assertTrue(torch.equal(codes[1:],counter[1:]))
        self.assertTrue(torch.equal(codes[:,:3],counter[:,:3]))
        self.assertFalse(torch.equal(codes[:1,3:],counter[:1,3:]))
        score=core.Objective(model,weights)
        score.set_memory(obs.memory[0])
        info=dict(emb=obs.code[None,:,None],goal_emb=self.z[None,:1,None])
        actual=score.get_cost(info,self.u[None])
        expected=(codes[:,-1]-self.z[:1]).square().sum(-1)
        torch.testing.assert_close(actual,expected[None])
        self.assertTrue(torch.equal(score.memory[0],obs.memory[0]))

    def test_closed_form_and_no_targets(self):
        v=torch.randn(8,9,dtype=torch.double)
        for target,expected in ((-v,0.),(v*.37,.37),(v*2.,1.)):
            self.assertAlmostEqual(core.coefficient(v,target).item(),expected,places=13)
        self.assertEqual(core.coefficient(torch.zeros_like(v),v).item(),0.)
        with self.assertRaises(ValueError):
            self.make("jepa").calibrate(self.make().anchors(self.z),self.u,self.y)

    def test_label_free_inference_for_all_priors(self):
        for mode in core.MODES:
            net=mem.Observer(core.prior_name(mode)).requires_grad_(False)
            model=core.Coupled(self.world,self.chart,net,self.s,mode)
            start=model.anchors(self.z)
            out=model(start,self.u,self.coef)
            y,h,_=audit.replay(model,start,self.u,out.gains)
            self.assertTrue(torch.equal(y,out.code))
            self.assertTrue(torch.equal(h,out.memory))


if __name__=="__main__":
    unittest.main()

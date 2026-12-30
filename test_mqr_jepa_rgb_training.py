"""Trainable heads, episode accounting, supply gradients and verified visual time order."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_rgb_training as audit

m = audit.run


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.projector = nn.Linear(192,192)
        self.action_encoder = nn.Linear(10,192)
        self.pred = nn.Linear(192,192)
        self.actor = nn.Linear(192,10)

    @staticmethod
    def intent(model,z,previous,actions,cfg):
        d = model.actor(z[:,:-1])
        local = (d-actions).square().mean()
        goal = (d-previous).square().mean()
        return dict(intent_loss=.10*local+.05*goal,local_nll=local,goal_nll=goal)

    @staticmethod
    def adjacent(model,z,u,context):
        return model.pred(z[:,:-1]+u[:,:-1])


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8472)
        self.h = torch.randn(32,8,192,requires_grad=True)
        self.action = torch.randn(32,8,10)
        self.previous = self.action.roll(1,1)
        self.anchor = torch.randn_like(self.h)
        self.model = Heads()
        self.fake = SimpleNamespace(predict_adjacent_latents=Heads.adjacent,
                                    paired_intent_action_loss=Heads.intent)

    def test_signature_is_identical_on_noncontiguous_inputs(self):
        a = np.arange(150,dtype=np.uint8).reshape(2,3,-1)
        for v in (a,a.transpose(0,2,1),a[0,::-1]):
            self.assertEqual(m.inputs.signature(v),m.digest(v))

    def test_resume_checks_pass_identity_and_all_snapshots(self):
        with TemporaryDirectory() as folder,patch.object(m,"OUT",Path(folder)), \
                patch.object(m,"CACHE",Path(folder)/"weights"):
            m.clips.save(m.OUT/"design.json",dict(a=1),False)
            snaps = {str(k):m.fit.retain(m.location(0,"intact",k),{"a":np.array([k])},False)
                     for k in m.SNAPSHOTS}
            m.clips.save(m.OUT/"s0-intact.json",dict(seed=0,name="intact",trace=[{}]*128,snapshots=snaps),False)
            self.assertFalse(m.pass_marker(0,"intact",False,True))
            self.assertTrue(m.pass_marker(0,"intact",False,False))
            self.assertFalse(m.pass_marker(0,"intact",True,True))
            self.assertTrue(m.pass_marker(0,"intact",False,True))
            np.savez(m.location(0,"intact",64),a=[12])
            with self.assertRaisesRegex(ValueError,"Changed arrays"):
                m.pass_marker(0,"intact",False,True)

    def test_full_image_order_for_all_trainable_models(self):
        orders = []
        for w in m.TRAIN:
            ids = m.order(w)
            self.assertEqual(ids.shape,(128,32))
            self.assertTrue(torch.equal(ids,m.order(w)))
            self.assertTrue(torch.equal(ids.flatten().sort().values,torch.arange(4096)))
            self.assertFalse(any(torch.equal(ids,d) for d in orders))
            orders.append(ids)

    def test_replay_autocast_ends_before_backpropagation(self):
        flags,seen = [],[]
        @contextmanager
        def context(*args,**kwargs):
            flags.append(True)
            try:
                yield
            finally:
                flags.pop()
        class Encoder(nn.Linear):
            def forward(self,x,**kwargs):
                seen.append(("forward",bool(flags)))
                return SimpleNamespace(last_hidden_state=super().forward(x.flatten(1))[:,None])
        encoder = Encoder(4,5)
        encoder.weight.register_hook(lambda grad:seen.append(("backward",bool(flags))))
        x = torch.randn(2,3,1,2,2)
        leaf = m.visual.encode_detached(encoder,x,3)
        leaf.sum().backward()
        seen.clear()
        with patch.object(torch,"autocast",context):
            m.visual.replay_encoder(m.MixedVision(encoder),x,leaf,3)
        self.assertEqual(seen,[("forward",True),("backward",False)]*2)

    def test_image_targets_change_loss_not_forecasts(self):
        bridge = SimpleNamespace(output_regularizer=lambda z:z.square().mean())
        net = m.visual.MotionMemory("ring")
        with patch.dict("sys.modules",train=self.fake):
            a,z,p,_ = m.heads(self.model,net,bridge,None,"content_ring",self.h,self.action,
                              self.previous,self.anchor)
            b,y,q,_ = m.heads(self.model,net,bridge,None,"content_ring",self.h,self.action,
                              self.previous,self.anchor*10.)
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(torch.equal(z,y) and torch.equal(p,q))

    def test_reference_target_gradient_stays_attached(self):
        bridge = SimpleNamespace(output_regularizer=lambda z:z.square().mean())
        net = m.visual.MotionMemory("frozen")
        with patch.dict("sys.modules",train=self.fake):
            loss,z,p,terms = m.heads(self.model,net,bridge,None,"no_sigreg",self.h,self.action,
                                     self.previous,self.anchor)
        grad = torch.autograd.grad(loss,z)[0][:,-1]
        expected = 2.*(z[:,-1]-p[:,-1])/p.numel()
        torch.testing.assert_close(grad,expected)
        self.assertEqual(float(terms["extra"]),0.)

    def test_neutral_before_clip_does_not_mean_same_clip(self):
        a = dict(submitted={"grad":"a"},norm=3.,gradients={"memory":0.,"predictor":3.})
        b = dict(submitted={"grad":"a"},norm=5.,gradients={"memory":4.,"predictor":3.})
        evidence = audit.initial_gradients(b,a)
        self.assertAlmostEqual(evidence["memory_fraction"],.64)
        self.assertLess(evidence["clip_factor"],evidence["reference_factor"])
        b["gradients"]["predictor"] -= .01
        with self.assertRaisesRegex(ValueError,"Non-neutral"):
            audit.initial_gradients(b,a)

    def test_bridge_receives_only_one_demand_and_extra_term(self):
        class Single:
            def __init__(self):
                self.calls = []
            def output_regularizer(self,z):
                self.calls.append(z.square().mean())
                return self.calls[-1]
            def __call__(self,h,endpoint,output_loss):
                self.shared = output_loss is self.calls[0]
                return dict(rvp_loss=h.square().mean(),bridge_active=h.new_tensor(1.))
        bridge = Single()
        net = m.visual.MotionMemory("frozen")
        with patch.dict("sys.modules",train=self.fake):
            loss,_,_,t = m.heads(self.model,net,bridge,None,"sadl",self.h,self.action,self.previous,self.anchor)
        self.assertTrue(bridge.shared and len(bridge.calls)==1)
        self.assertGreater(float(t["extra_gradient"]),0.)
        torch.testing.assert_close(loss,t["pred"]+.02*t["demand"]+t["intent"]+t["extra"])

    def test_trace_rejects_frequency_and_sample_drift(self):
        trace = []
        for i,ids in enumerate(m.order(0)):
            trace.append(dict(values=dict(active=0.,pred=1.,demand=1.,intent=.15,local=1.,goal=1.,
                loss=1.17,extra=0.,extra_gradient=0.),index=m.digest(ids.numpy()),seed=93001+i,
                norm=1.,submitted={k:"0"*64 for k in ("cls","z","p","grad")},
                gradients=dict(encoder=1.,projection=1.,predictor=1.,output=1.,action=1.,actor=1.,memory=0.)))
        x = dict(name="intact",seed=0,base=20947778,memory=0,trace=trace,
                 snapshots={str(i):{} for i in m.SNAPSHOTS})
        self.assertEqual(audit.verify_trace(x,"intact",0)["bridge_steps"],0)
        trace[0]["values"]["loss"] += 1.
        with self.assertRaisesRegex(ValueError,"loss"):
            audit.verify_trace(x,"intact",0)
        trace[0]["values"]["loss"] -= 1.
        trace[-1]["index"] = trace[0]["index"]
        with self.assertRaisesRegex(ValueError,"manifest"):
            audit.verify_trace(x,"intact",0)


if __name__=="__main__":
    unittest.main()

"""Offline synthetic E5 tests. No dependency on released weights, rendering or datasets."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_e5_study as audit
from experiments import mqr_jepa_e5_control as control
from experiments.mqr_jepa_e5_live import Endpoints


class Encoder(nn.Module):
    def forward(self, x, interpolate_pos_encoding=True):
        from types import SimpleNamespace
        z = x[:,0,0,:192]
        return SimpleNamespace(last_hidden_state=z[:,None])


class Actor(nn.Module):
    def forward(self, x, goal, previous):
        return .2*x[:,:10]+.1*goal[:,:10]-.3*previous,None


class Predictor(nn.Module):
    def forward(self, x, u):
        return x+.25*u.cumsum(1).repeat(1,1,20)[:,:,:192]


class Stub(nn.Module):
    """Preserve E5 replacement of the last action, with explicit effects at each lag."""
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()),requires_grad=False)
        self.encoder = Encoder()
        self.inverse_actor = Actor()
        self.action_encoder = nn.Identity()
        self.projector = nn.Identity()
        self.predictor = Predictor()

    def get_action_dim(self):
        return 10

    def predict(self, x, u):
        return self.predictor(x,u)

    def rollout_one_step(self, z, u, a, history_size):
        part = a[:,-history_size:].clone()
        part[:,-1] = u
        y = self.predict(z[:,-history_size:], self.action_encoder(part))[:,-1:]
        return torch.cat((z,y),1),torch.cat((a,u[:,None]),1)

    def get_action(self, inputs, horizon):
        def image(key):
            return self.projector(self.encoder(inputs[key][:,0]).last_hidden_state[:,0])
        z = image("pixels")[:,None]
        a = inputs["action"]
        self.action_encoder(a)
        goal = image("goal")
        commands = []
        for _ in range(horizon):
            u,_ = self.inverse_actor(z[:,-1],goal,self.action_encoder(a[:,-1:])[:,-1])
            commands.append(u)
            z,a = self.rollout_one_step(z,u,a,3)
        return torch.stack(commands,1)


class TestE5(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(1771)
        self.info = {k:torch.randn(3,1,3,224,224,generator=rng) for k in ("pixels","goal")}
        self.info["action"] = torch.randn(3,1,10,generator=rng)
        self.model = Stub().eval()

    def test_forward_and_gradient_match_independent_windows(self):
        m = self.model
        base,goal,leaves,calls = control.capture(m,m.get_action,self.info,True)
        z,u = audit.forward(m,self.info)
        self.assertEqual(calls,control.expected(3,10))
        np.testing.assert_array_equal(base.prediction.detach(),z[:,2:])
        np.testing.assert_array_equal(base.command.detach(),u)
        y,r,mem = control.decide(base,goal,leaves,"ring")
        self.assertGreater(mem.nbytes,0)
        np.testing.assert_array_equal(y,r.actions)
        current = audit.replay.trajectory(z,u)
        slope = audit.adjoint(m,*current,z[:,1],self.info["action"],np.zeros_like(z[:,1]))
        diff = audit.ref.verify_step({k:v.numpy() for k,v in r._asdict().items()},*current,"ring",slope)
        self.assertEqual(diff["count"],3)
        self.assertEqual(len(m.projector._forward_hooks),0)
        self.assertEqual(len(m.action_encoder._forward_pre_hooks),0)

    def test_direct_and_slicing(self):
        m = self.model
        args = control.capture(m,m.get_action,self.info,False)
        action,rev,mem = control.decide(*args[:3],"direct")
        self.assertIsNone(rev)
        self.assertIsNone(mem)
        torch.testing.assert_close(action,m.get_action(self.info,5),rtol=0,atol=0)
        _,_,old = control.decide(*control.capture(m,m.get_action,self.info,True)[:3],"ring")
        active = {k:v[[0,2]] for k,v in self.info.items()}
        scoped = control.capture(m,m.get_action,active,True)
        _,r,next_mem = control.decide(*scoped[:3],"ring",slots=[0,2],memory=old)
        self.assertIsNone(next_mem)
        self.assertTrue(torch.all(r.beta>0))
        self.assertEqual(len(r.actions),2)

    def test_reject_privileged_or_primitive_input(self):
        m = self.model
        for info in (dict(self.info,task="cube"),dict(self.info,action=self.info["action"][:,:,:2])):
            with self.assertRaises(ValueError):
                control.capture(m,m.get_action,info,True)

    def test_prior_only_and_endpoints(self):
        x = dict(ep_len=np.array([70]),ep_offset=np.array([0]),pixels=np.zeros((70,8,8,3),np.uint8),
                 state=np.arange(70),action=np.arange(70)[:,None].repeat(2,axis=1))
        rows = Endpoints("pusht",x,[[0,7]])
        seq = rows.load_chunk([0],[7],[33])[0]
        self.assertEqual(set(seq),{"state","pixels"})
        np.testing.assert_array_equal(seq["state"],[7,32])
        np.testing.assert_array_equal(rows.load_chunk([0],[2],[7])[0]["action"][:,0],np.arange(2,7))
        with self.assertRaises(ValueError):
            rows.load_chunk([0],[3],[8])

    def test_legacy_context_with_previous_action(self):
        states = [torch.zeros((1,192))]*3
        blocks = [torch.full((1,10),float(x)) for x in (100,1,2,3)]
        y = audit.predict(self.model,states,blocks)
        self.assertEqual(float(y[0,0]),.25*(100+1+3))


if __name__=="__main__":
    unittest.main()

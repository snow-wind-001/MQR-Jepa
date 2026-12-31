"""Causal and numerical invariants of the five-slot bidirectional readout."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_local_association as reference
from mqr.jepa import local_association as model


class LocalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29237)
        self.n = 17
        self.z = torch.randn(self.n,11,8,dtype=torch.float64)
        self.u = torch.randn(self.n,50,2,dtype=torch.float64)
        self.p = torch.randn(self.n,5,8,dtype=torch.float64)
        self.trajectory = torch.randn_like(self.p)
        self.data = {k:x.numpy() for k,x in dict(z=self.z,raw=self.u,one_step=self.p,context=self.trajectory).items()}

    def prefix(self, s=slice(None)):
        return model.Prefix(self.z[s,:6],self.u[s,:25],self.p[s])

    def test_explicit_association_and_no_query_dependence(self):
        n,prefix = 9,self.prefix()
        units = model.Units.fit(self.prefix(slice(n)))
        inputs = reference.observations(self.data,n)
        for name in model.FITS:
            if name=="none":
                continue
            for head in ("policy","f25"):
                expected = reference.features(head,inputs,n,name)
                if head=="policy":
                    result = model.policy_evidence(prefix,self.z[:,10],units,name)
                else:
                    result = model.forecast_evidence(prefix,self.u[:,25:],self.trajectory,units,name)
                for a,b in zip(expected,result,strict=True):
                    np.testing.assert_allclose(a,b.numpy(),rtol=1.e-11,atol=1.e-12)

    def test_history_is_ordered_and_local(self):
        x = self.u[:,:25].reshape(-1,5,10)
        v = self.p
        query = x.flip(1)
        y = model.local_read(x,query,(v,),"ring")[0]
        swap = model.local_read(x,query,(v,),"swap")[0]
        self.assertGreater((y-swap).abs().max().item(),.001)
        self.assertTrue(torch.allclose(y[:1],model.local_read(x[:1],query[:1],(v[:1],),"ring")[0]))
        idle = model.local_read(x,torch.zeros_like(x),(v,),"ring")[0]
        self.assertEqual(idle.abs().max().item(),0.)

    def test_invalid_inputs_and_no_fabricated_memory(self):
        x = self.prefix()
        units = model.Units.fit(x)
        with self.assertRaises(ValueError):
            model.forecast_evidence(x,self.u[:,25:49],self.trajectory,units,"ring")
        with self.assertRaises(ValueError):
            model.policy_evidence(x,self.z[:9,10],units,"ring")
        with self.assertRaises(ValueError):
            model.policy_evidence(x,self.z[:,10],units,"unknown")
        u = self.u[:,25:].clone()
        u[0,0,0] = float("nan")
        with self.assertRaises(ValueError):
            model.forecast_evidence(x,u,self.trajectory,units,"ring")

    def test_direct_head_ignores_future_information(self):
        init = slice(9)
        p = self.prefix(init)
        actor = model.AssociationHead("policy",p,(self.z[init,10],),self.u[init,25:].flatten(1))
        with self.assertRaises(ValueError):
            actor.submit(0,p,self.z[init,10],self.u[init,25:])
        with self.assertRaises(ValueError):
            actor.reveal(0,self.u[init,25:].flatten(1))
        y = actor.submit(0,p,self.z[init,10])
        with self.assertRaises(ValueError):
            actor.submit(0,p,self.z[init,10])
        with self.assertRaises(ValueError):
            actor.reveal(0,self.u[init,25:])
        before = y["ring"].clone()
        actor.reveal(0,self.u[init,25:].flatten(1))
        self.assertTrue(torch.equal(before,y["ring"]))
        with self.assertRaises(ValueError):
            actor.reveal(0,self.u[init,25:].flatten(1))

    def test_two_blocks_match_full_prefix_for_every_arm(self):
        ids = np.arange(self.n,dtype=int)
        for head in ("policy","f25"):
            _,label,cap = reference.source.task_features(self.data,head,9)
            def query(i):
                return (self.z[i,10],) if head=="policy" else (self.u[i,25:],self.trajectory[i])
            reader = model.AssociationHead(head,self.prefix(slice(9)),query(slice(9)),torch.tensor(label[:9]))
            outputs = {}
            for j in (0,1):
                ix = slice(9+4*j,13+4*j)
                y = reader.submit(j,self.prefix(ix),*query(ix))
                if j==0:
                    self.assertTrue(torch.equal(y["ring"],y["frozen"]))
                for k,v in y.items():
                    outputs.setdefault(k,[]).append(v.numpy())
                reader.reveal(j,torch.tensor(label[ix]))
            arrays = {k:np.vstack(v) for k,v in outputs.items()}
            errors = reference.rebuild(head,self.data,ids,arrays,9,cap)
            self.assertLess(max(errors.values()),1.e-11)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()

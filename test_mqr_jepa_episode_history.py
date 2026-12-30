"""Deterministic causal and budget tests for persistent observed-event history."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_episode_history as audit
from experiments import mqr_jepa_episode_history as trial
from mqr.jepa import episode_history as ring


class EpisodeHistory(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(25173)
        self.rand = lambda *shape: torch.randn(shape, generator=self.gen, dtype=torch.double)
        self.ids = np.repeat(np.arange(5), [1,5,2,4,3])
        self.flags = np.r_[True,self.ids[1:]!=self.ids[:-1]].tolist()
        self.v = .35*self.rand(len(self.ids),5,7,3).tanh()

    def test_matrix_reconstruction_and_order(self):
        for mode in ring.LONG:
            for operation in (("none",*ring.VARIANTS) if mode=="carry" else ("none",)):
                v = self.v.clone()
                value = ring.scan(v,self.flags,mode,operation)
                target = audit.replay(self.v.numpy(),self.ids,mode,operation)
                np.testing.assert_allclose(value.numpy(),target,rtol=1.e-13,atol=2.e-14)
                self.assertTrue(torch.equal(v,self.v))
        self.assertGreater((ring.scan(self.v,self.flags)-
                            ring.scan(self.v,self.flags,intervention="swap")).abs().max(),1.e-4)

    def test_no_future_no_cross_episode(self):
        v = self.v.clone()
        v[3].neg_()
        a,b = (ring.scan(x,self.flags) for x in (v,self.v))
        self.assertTrue(torch.equal(a[:3],b[:3]) and torch.equal(a[6:],b[6:]))
        self.assertTrue((a[3:6]!=b[3:6]).any(1).all())
        for key in ring.VARIANTS:
            x = ring.scan(self.v,self.flags,intervention=key)
            self.assertTrue(torch.equal(b[self.flags],x[self.flags]))
        short = ring.scan(self.v,self.flags,intervention="recent")
        self.assertTrue(torch.equal(short[1:3],b[1:3]))
        self.assertFalse(torch.equal(short[3],b[3]))
        for start, end in ((1,6),(6,8),(8,12)):
            self.assertTrue(torch.equal(b[start:end],ring.scan(self.v[start:end],self.flags[start:end])))

    def test_bound_and_feedback(self):
        samples, y = self.rand(361,20),self.rand(361,7)
        kernel = ring.dictionary(samples,torch.arange(356))
        x = kernel.features(samples)
        model = ring.Readout(x[:357],y[:357])
        kept = model.nbytes+kernel.nbytes
        self.assertEqual(kept,audit.expense(356,20,7,0,0,False)[0])
        with self.assertRaises(ValueError):
            model.reveal(0,y[:4])
        a = model.submit(0,x[357:])["online"]
        self.assertEqual(model.pending_bytes,8*4*356)
        with self.assertRaises(ValueError):
            model.submit(0,x[357:])
        self.assertTrue(torch.allclose(a,x[357:]@model.coefficients()+model.center))
        model.reveal(0,y[357:])
        self.assertEqual(model.nbytes+kernel.nbytes,kept)
        self.assertEqual(model.pending_bytes,0)
        self.assertFalse(torch.allclose(a,x[357:]@model.coefficients()+model.center))
        for ids in (torch.arange(357),torch.tensor([0,0]),torch.tensor(5)):
            with self.assertRaises(ValueError):
                ring.dictionary(samples,ids)
        with self.assertRaises(ValueError):
            model.submit(1,x[:129])

    def test_continuity_and_invalid_events(self):
        z, u = self.rand(3,11,7).numpy(),self.rand(3,50,2).numpy()
        z[1,:6] = z[0,5:11]
        u[1,:25] = u[0,25:]
        index = np.array([[4,0],[4,25],[5,0]])
        data = dict(z=z,raw=u,starts=index)
        trial.continuity(data)
        z[1,3,2] += .05
        with self.assertRaises(ValueError):
            trial.continuity(data)
        z[1,:6] = z[0,5:11]
        u[1,2,1] += .01
        with self.assertRaises(ValueError):
            trial.continuity(data)
        for k in ([[0,10]],[[0,0],[0,50]],[[0,0],[2,0]],[[0,0],[1,0],[0,0]]):
            with self.assertRaises(ValueError):
                trial.reset_flags(np.array(k))
        for x in (self.v.float(),self.v[:,:4],self.v*float("nan")):
            with self.assertRaises(ValueError):
                ring.scan(x,self.flags)
        for flags in ([False]*len(self.v),[1]*len(self.v),self.flags[:-1]):
            with self.assertRaises(ValueError):
                ring.scan(self.v,flags)
        with self.assertRaises(ValueError):
            ring.scan(self.v,self.flags,"clock","swap")

    def test_earlier_versus_current_information(self):
        prefix = ring.history.Prefix(self.rand(15,6,7),self.rand(15,25,2),self.rand(15,5,7))
        terms = tuple(self.rand(15,j) for j in (2,5,7,9))
        chart = ring.Chart.fit(prefix,terms,self.flags,"carry")
        raw = chart.inputs(prefix,terms,self.flags)
        self.assertEqual(chart.state_bytes,8*4*7)
        other = chart.inputs(prefix,tuple(t.flip(0) for t in terms),self.flags)
        self.assertTrue(torch.equal(raw[:,-28:],other[:,-28:]))
        self.assertFalse(torch.equal(raw[:,:-28],other[:,:-28]))
        with self.assertRaises(ValueError):
            chart.inputs(prefix,terms[:-1],self.flags)

    def test_collision_support_is_independent(self):
        x = self.rand(15,17).numpy()
        ids = self.ids
        a = audit.collision(self.v.numpy(),x,ids,8)
        x[8:] += 1.e3
        b = audit.collision(self.v.numpy(),x,ids,8)
        self.assertEqual((a["direct"],a["history"]),(b["direct"],b["history"]))
        self.assertEqual(b["rows"],[])
        self.assertTrue(all(i<8 for i in a["match"]))


if __name__=="__main__":
    unittest.main()

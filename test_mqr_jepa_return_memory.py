"""Facts about the episodic update, coordinates and attribution, independent of E1 archives."""
import unittest

import torch

from mqr.jepa import return_memory as rm


class ReturnTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2309)
        self.n, self.d = 7, 2
        self.s, self.g, self.obs = torch.randn(3,self.n,18,dtype=torch.double)
        self.z = torch.randn(self.n,5,18,dtype=torch.double)
        self.p = torch.randn(self.n,5,5,10,dtype=torch.double)
        self.u = torch.randn(self.n,5,2,dtype=torch.double)
        self.x = rm.events(self.obs,self.g,self.z,self.u,self.p)
        self.support = rm.Support(torch.randn_like(self.x.base),rm.evidence(self.s,self.obs,self.g,self.z))
        self.model = rm.ReturnMemory("ring",2).double()
        self.model.standardize(self.x.base)

    def test_orthogonality_and_order(self):
        a = torch.randn(self.n,rm.WIDTH,dtype=torch.double)
        b = torch.randn_like(a)
        h = rm.initial(a[:,None])
        for plane in (True,False):
            ab = rm.rotate(rm.rotate(h,a,plane),b,plane)
            ba = rm.rotate(rm.rotate(h,b,plane),a,plane)
            torch.testing.assert_close(ab.norm(dim=-1),h.norm(dim=-1),rtol=1.e-14,atol=1.e-14)
            self.assertEqual(float((ab-ba).abs().max())>1.e-6,not plane)

    def test_factored_ridge_equals_explicit_update(self):
        keys = torch.randn(7,16,dtype=torch.double)
        queries = torch.randn(7,5,16,dtype=torch.double)
        alpha = rm.similarity(keys,queries)
        x = keys/4.
        residual = self.obs-self.s
        eye = torch.eye(16,dtype=torch.double)
        system = eye+x[:,:,None]*x[:,None]
        full = torch.linalg.solve(system,x[:,:,None]*residual[:,None])
        torch.testing.assert_close(alpha[:,:,None]*residual[:,None],(queries/4.)@full)

    def test_frozen_zero_innovation_and_unseen_slot(self):
        baseline = self.model(self.x)
        no_update = self.model(self.x,self.support,"frozen")
        torch.testing.assert_close(baseline.probability,no_update.probability,rtol=0,atol=0)
        blank = rm.Support(self.support.issued,rm.evidence(self.obs,self.obs,self.g,self.z))
        torch.testing.assert_close(self.model(self.x,blank).probability,baseline.probability,rtol=0,atol=0)
        changed = self.support.evidence.clone()
        changed[2:] *= -30
        old = self.model(self.x,self.support)
        after = self.model(self.x,rm.Support(self.support.issued,changed))
        torch.testing.assert_close(old.probability[:2],after.probability[:2],rtol=0,atol=0)
        self.assertFalse(torch.equal(old.probability[2:],after.probability[2:]))
        self.assertFalse(torch.equal(old.probability,old.initial))
        self.assertGreater(float(old.beta.var(-1).max()),1.e-6)
        negative = self.model(self.x,self.support,"negative")
        reverse = rm.evidence(2*self.obs-self.s,self.obs,self.g,self.z)
        torch.testing.assert_close(reverse[:,-1],self.support.evidence[:,-1])
        torch.testing.assert_close(negative.beta,old.beta)
        torch.testing.assert_close(negative.adjustment,
                                   self.model(self.x,rm.Support(self.support.issued,reverse)).adjustment)

    def test_no_future_command_side_channel(self):
        # Only the nominal plan has a forecast. Each alternative can influence only its own score.
        new = self.p.clone()
        new[:,3] += .2
        other = rm.events(self.obs,self.g,self.z,self.u,new)
        changed = self.model(other,self.support)
        original = self.model(self.x,self.support)
        self.assertTrue(torch.equal(original.probability[:,[0,1,2,4]],changed.probability[:,[0,1,2,4]]))
        self.assertFalse(torch.equal(original.probability[:,3],changed.probability[:,3]))
        self.assertTrue(torch.equal(self.x.base,other.base))

    def test_model_coordinate_invariance(self):
        rot = torch.linalg.qr(torch.randn(18,18,dtype=torch.double)).Q
        bias = torch.randn(18,dtype=torch.double)
        s,g,obs,z = (v@rot+bias for v in (self.s,self.g,self.obs,self.z))
        x = rm.events(obs,g,z,self.u,self.p)
        torch.testing.assert_close(x.base,self.x.base)
        torch.testing.assert_close(rm.evidence(s,obs,g,z),self.support.evidence)

    def test_actions_only_and_static_controls(self):
        actor = rm.ReturnMemory("commands",2).double()
        y = rm.events(-self.obs,self.s,self.z.flip(1),self.u,self.p)
        torch.testing.assert_close(actor(y).probability,actor(self.x,self.support).probability)
        static = rm.ReturnMemory("static",2).double()
        self.assertTrue(torch.equal(static(self.x).probability,static(self.x,self.support).probability))

    def test_every_mode_and_gradient(self):
        for d in (2,5):
            x = rm.Events(torch.randn(3,5,4*d+12),torch.randn(3,5,5,5*d))
            w = rm.Support(torch.randn_like(x.base),torch.randn(3,7))
            y = torch.rand(3,5)>.5
            for mode in rm.KINDS:
                model = rm.ReturnMemory(mode,d)
                model.standardize(x.base)
                prediction = model(x,w)
                rm.loss(prediction.probability,y).backward()
                for k,p in model.named_parameters():
                    self.assertIsNotNone(p.grad,(d,mode,k))
                    self.assertTrue(torch.isfinite(p.grad).all())
                if mode=="ring":
                    for intervention in rm.TESTS:
                        effect = model(x,w,intervention)
                        self.assertTrue(torch.equal(effect.initial,prediction.initial))
                        self.assertFalse(torch.equal(effect.adjustment,prediction.adjustment))

    def test_choose_against_direct_and_penalize_uncertainty(self):
        p = torch.full((3,3,5),.4)
        p[:,1,1:3] = .46
        p[:,2,1] = torch.tensor([.9,.9,.1])
        p[:,2,4] = .45
        choice,_ = rm.select(p)
        self.assertEqual(choice.tolist(),[0,1,4])
        p[0,0,1] = float("nan")
        with self.assertRaises(ValueError):
            rm.select(p)

    def test_invalid_episode_and_empty_support(self):
        with self.assertRaises(ValueError):
            self.model(self.x,rm.Support(self.x.base[:-1],self.support.evidence))
        with self.assertRaises(ValueError):
            rm.similarity(self.s,self.z[:5])
        with self.assertRaises(ValueError):
            rm.evidence(self.s[:2],self.obs,self.g,self.z)
        x = rm.Events(self.x.base[:0],self.x.delta[:0])
        for kind in rm.KINDS:
            p = rm.ReturnMemory(kind,2).double()(x)
            self.assertEqual(p.probability.shape,(0,5))
            self.assertEqual(float(rm.loss(p.probability,p.probability).detach()),0.)


if __name__=="__main__":
    unittest.main()

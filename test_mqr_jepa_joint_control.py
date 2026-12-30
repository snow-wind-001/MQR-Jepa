"""Paired constrained projection and saturation tests, with no simulation dependency."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from analysis import mqr_jepa_joint_control as audit
from mqr.jepa import joint_control as ctrl


class Joint(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(4857)
        sample = lambda *shape:torch.randn(24,*shape,dtype=torch.float64,generator=gen)
        self.info = ctrl.Linearization(sample(4),sample(4,8),sample(4),torch.ones(24,dtype=torch.bool))
        self.u,self.g = sample(5,10),sample(5,10)
        self.sigma = torch.tensor([.38,.14],dtype=torch.double)
        self.a = torch.tensor(audit.adjoint.adjustment(self.g.numpy(),np.ones(24)*3.,"blocks"))

    def evaluate(self,variant="joint"):
        matched = variant in ("positive","negative")
        value = ctrl.solve(self.u,self.g,self.a,self.sigma,self.info,protect=variant!="free",
                           common_radius=matched,reverse=variant=="negative")
        report = {k:x.numpy() for k,x in value._asdict().items()}
        local = {k:x.numpy() for k,x in self.info._asdict().items()}
        audit.verify_one(self.g.numpy(),self.a.numpy(),self.u.numpy(),self.sigma.numpy(),
                         local, report,variant)
        return value

    def test_kkt_and_identical_early_step(self):
        v = self.evaluate()
        self.assertTrue(v.conflict.any() and (~v.conflict).any())
        self.assertLess(float(v.derivative.max()),1.e-11)
        self.assertGreaterEqual(float(v.pose_gain.min()),-1.e-11)
        self.assertLess(float(v.contact.sum(1).abs().max()),1.e-12)
        self.assertTrue(torch.equal(v.actions[:,-1],(self.u+self.a)[:,-1]))
        free = self.evaluate("free")
        self.assertGreater(float(free.derivative.max()),0.)
        self.assertTrue(torch.equal(free.actions[~v.conflict],v.actions[~v.conflict]))

    def test_positive_negative_same_size(self):
        pos,neg = self.evaluate("positive"),self.evaluate("negative")
        self.assertTrue(torch.equal(pos.fraction,neg.fraction))
        self.assertTrue(torch.equal(pos.contact,-neg.contact))
        self.assertGreater(float(pos.contact.abs().max()),0.)

    def test_invalid_pose_is_local(self):
        v = self.evaluate()
        self.info.pose[0] = float("nan")
        self.info.derivative[2].zero_()
        self.info.valid[1] = False
        z = ctrl.solve(self.u,self.g,self.a,self.sigma,self.info)
        self.assertFalse(z.enabled[:3].any())
        self.assertTrue(torch.equal(z.actions[:3],(self.u+self.a)[:3]))
        self.assertTrue(torch.equal(v.actions[3:],z.actions[3:]))

    def test_tangent_saturation_and_unlimited(self):
        base = torch.zeros((5,25,2),dtype=torch.double)
        y = base.clone()
        base[:,0,0] = .2
        y[0,0,0],y[1,0,0],y[2,0,1],y[4,1,1] = .1,-.8,.1,.4
        torch.testing.assert_close(ctrl.reach(base,y),base.new_tensor([0.,.5,0.,1.,.5]))

    def test_zero_contact_is_exact(self):
        self.info.derivative.zero_()
        v = self.evaluate()
        self.assertTrue(torch.equal(v.actions,self.u+self.a))
        self.assertFalse(v.enabled.any())

    def test_bad_input_and_unpaired_sign(self):
        args = (self.u,self.g,self.a)
        for sigma in (self.sigma*-1,self.sigma[:1]):
            with self.assertRaises(ValueError):
                ctrl.solve(*args,sigma,self.info)
        with self.assertRaises(ValueError):
            ctrl.solve(*args,self.sigma,self.info,reverse=True)
        with self.assertRaises(ValueError):
            ctrl.solve(self.u,self.g,self.a+1.,self.sigma,self.info)

    def test_tamper_detection(self):
        v = self.evaluate()
        v.fraction[0] += .01
        local = {k:x.numpy() for k,x in self.info._asdict().items()}
        with self.assertRaisesRegex(ValueError,"fraction"):
            audit.verify_one(self.g.numpy(),self.a.numpy(),self.u.numpy(),self.sigma.numpy(),
                             local,{k:x.numpy() for k,x in v._asdict().items()},"joint")


if __name__=="__main__":
    unittest.main()

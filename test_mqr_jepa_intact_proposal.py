"""Deterministic CPU tests of the trajectory-conditioned proposal law."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.mqr_jepa_intact_proposal import label
from mqr.jepa.intact_proposal import MODES, Moments, Proposal, encode


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(70311)
        self.actions = self.rng.normal(size=(128,5,10)).astype("f4")
        self.paths = self.rng.normal(size=(128,6,9)).astype("f4")
        self.paths[:,0] = self.paths[0,0]
        self.goal = self.rng.normal(size=9).astype("f4")
        self.raw = self.actions.copy()
        self.raw[2:] *= .5

    def test_unobserved_update_and_slot_isolation(self):
        p = Proposal("ring")
        with self.assertRaises(ValueError):
            p.revise(self.raw,self.raw[0])
        p.update(self.actions,self.paths,self.goal)
        for a,z,g in ((self.actions+1.,self.paths,self.goal),(self.actions,self.paths+.1,self.goal),
                      (self.actions,self.paths,self.goal+2.)):
            with self.assertRaises(ValueError):
                p.update(a,z,g)
        self.assertEqual(p.count,1)
        p.update(self.actions,self.paths,self.goal)
        with self.assertRaises(ValueError):
            p.update(self.actions,self.paths,self.goal)
        with self.assertRaises(ValueError):
            label("official","ring")
        with self.assertRaises(ValueError):
            Proposal("other")

    def test_vectorized_rotations_and_order(self):
        delta = self.rng.normal(size=(8,5,3))
        v = np.diff(delta,axis=1,prepend=np.zeros_like(delta[:,:1]))
        swapped = v[:,[0,2,1,3,4]].cumsum(axis=1)
        z = encode(delta,.4,"ring")
        self.assertTrue(np.all((z*z).sum(1) <= 1.+1e-12))
        self.assertGreater(np.max(abs(z-encode(swapped,.4,"ring"))),.01)
        np.testing.assert_allclose(encode(swapped,.4,"ring"),encode(delta,.4,"swap"),atol=1e-12)
        np.testing.assert_allclose(encode(swapped,.4,"sum"),encode(delta,.4,"sum"),atol=1e-12)
        for i,row in enumerate(v):
            h = np.eye(4)[-1]
            for step in row:
                d = np.linalg.norm(step)
                unit = step/d
                a = np.arctan2(d,.4)
                ortho = np.eye(4)
                ortho[:3,:3] += (np.cos(a)-1.)*np.outer(unit,unit)
                ortho[3,3] = np.cos(a)
                ortho[:3,3] = np.sin(a)*unit
                ortho[3,:3] = -np.sin(a)*unit
                h = ortho@h
            np.testing.assert_allclose(z[i],h[:-1],atol=1e-12)

    def test_moments_equal_full_refit(self):
        x = self.rng.normal(size=(256,10))
        y = self.rng.normal(size=(256,21))
        target = self.rng.normal(size=21)
        m = Moments.from_batch(x[:128],y[:128])
        n = m.nbytes
        m.add(Moments.from_batch(x[128:],y[128:]))
        self.assertEqual((m.n,m.nbytes),(256,n))
        a,b = x-x.mean(0),y-y.mean(0)
        lhs = np.vstack((a,np.sqrt(.05*np.square(a).sum()/10)*np.eye(10)))
        rhs = np.vstack((b,np.zeros((10,21))))
        j = np.linalg.lstsq(lhs,rhs,rcond=None)[0]
        A = np.vstack((j.T,np.sqrt(.05*np.square(j).sum()/10)*np.eye(10)))
        B = np.r_[target-y.mean(0)+x.mean(0)@j,np.zeros(10)]
        d = np.linalg.lstsq(A,B,rcond=None)[0]
        d *= min(1.,.75/np.sqrt(np.mean(d*d)))
        np.testing.assert_allclose(d,m.command(target),atol=1e-12)

    def test_anchors_elite_budget_and_rounds(self):
        outputs = {}
        original = self.raw.copy()
        for mode in MODES:
            p = Proposal(mode)
            p.update(self.actions,self.paths,self.goal)
            proposed = p.revise(self.raw,self.raw[0])
            self.assertTrue(np.array_equal(self.raw,original))
            self.assertTrue(np.array_equal(proposed[:65],original[:65]))
            self.assertEqual(proposed.shape,(128,5,10))
            if mode == "neutral":
                self.assertTrue(np.array_equal(proposed,original))
                continue
            d = (proposed[65:]-original[0]).reshape(63,5,5,2)
            np.testing.assert_allclose(d,d.mean(2,keepdims=True)+np.zeros_like(d),atol=3e-7)
            np.testing.assert_allclose(d[0]*2,d[21],atol=4e-7)
            np.testing.assert_allclose(d[0]*3,d[42],atol=6e-7)
            self.assertLessEqual(np.sqrt((p.offset*p.offset).mean()),.7500001)
            outputs[mode] = p.offset.copy()
            p.update(proposed,self.paths,self.goal)
            self.assertEqual(p.receipt()["regression_rows"],
                             0 if mode=="coherent" else (128 if mode=="recent" else 256))
        self.assertTrue(np.array_equal(outputs["recent"],outputs["ring"]))
        self.assertGreater(np.linalg.norm(outputs["swap"]-outputs["ring"]),.01)

    def test_unexcited_or_already_at_goal(self):
        zeros = np.broadcast_to(self.paths[:1],self.paths.shape)
        for mode in MODES:
            for z,g in [(zeros,self.goal),(self.paths,self.paths[0,-1])]:
                p = Proposal(mode)
                p.update(self.actions,z,g)
                self.assertIsNone(p.offset)
                self.assertTrue(np.array_equal(self.raw,p.revise(self.raw,self.raw[0])))

    def test_rank_deficient_and_zero_response(self):
        x = np.zeros((128,3))
        y = self.rng.normal(size=(128,2))
        np.testing.assert_array_equal(Moments.from_batch(x,y).command(y[0]),np.zeros(3))
        x[:,0] = y[:,0]
        x[:,1] = y[:,0]
        np.testing.assert_array_equal(Moments.from_batch(x,y*0.).command(y[0]),np.zeros(3))
        self.assertTrue(np.isfinite(Moments.from_batch(x,y).command(y[0])).all())


if __name__ == "__main__":
    unittest.main()

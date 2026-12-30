"""Synthetic checks for paired Direct continuations. No task data or hardware is needed."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_content_update as check
from experiments import mqr_jepa_content_update as run
from mqr.jepa import content_update as model


class ContentUpdateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2186731)

    def batch(self,width: int=10,n: int=3) -> run.Inputs:
        def rand(*dims):
            return self.rng.standard_normal((n,2,*dims)).astype(np.float32)
        return run.Inputs(rand(192),rand(192),rand(5,192),rand(5,width),
                          self.rng.integers(256,size=(n,3,224,224,3),dtype=np.uint8))

    def paths(self, v):
        return ([model.Path(*(torch.from_numpy(k[:,i]) for k in (v.start,v.predictions,v.actions)))
                 for i in range(2)],torch.from_numpy(v.goal),torch.from_numpy(run.camera.image_code(v.pixels)),
                torch.from_numpy(run.plan.variants(v.actions[:,1])))

    def test_explicit_tensor_products_and_risks(self):
        for width,local in ((10,True),(25,False)):
            v = self.batch(width)
            pixels = v.pixels[:,2]
            if local:
                pixels,_ = run.plan.sensor.local_frame(v.pixels[:,0],pixels)
            observed = run.digest(pixels)
            c,u = run.arrays(v,local,observed)
            data = run.record(v,c,u,"cpu")
            data.update(codes=c,requests=u)
            self.assertLess(check.verify(v,local,observed,data),1.e-9)
            data["choice"][0,0] = (data["choice"][0,0]+1)%5
            with self.assertRaises(ValueError):
                check.verify(v,local,observed,data)

    def test_causal_pole_and_swap(self):
        v = self.batch()
        paths,*_ = self.paths(v)
        first = model.prefix(paths[0],"ring")
        swap = model.prefix(paths[0],"swap")
        self.assertTrue(torch.equal(first[:,:3],swap[:,:3]))
        self.assertGreater((first[:,3]-swap[:,3]).abs().max(),1.e-4)
        self.assertLess((first.norm(dim=2)-1).abs().max(),1.e-14)
        self.assertTrue((first[:,0,-1]==1.).all() and (first[:,0,:-1]==0.).all())
        v.predictions[:,0,4] *= -3
        self.assertTrue(torch.equal(model.prefix(paths[0],"ring"),first))

    def test_mixed_write_preserves_nominal_model(self):
        paths,g,c,u = self.paths(self.batch())
        a = model.evaluate(*paths,g,c,u)
        b = model.evaluate(*paths,g,c,u,"frozen")
        for mode in model.HYBRID:
            hybrid = model.evaluate(*paths,g,c,u,mode)
            self.assertTrue(torch.equal(a.variance,hybrid.variance))
            self.assertTrue(torch.equal(a.confidence,hybrid.confidence))
            self.assertFalse(torch.equal(a.beta,hybrid.beta))
            self.assertFalse(torch.equal(a.prediction,hybrid.prediction))
            self.assertTrue(torch.allclose((hybrid.prediction-b.prediction).norm(dim=-1),hybrid.correction))

    def test_zero_residual_and_zero_support(self):
        for residual in (True,False):
            v = self.batch()
            if residual:
                v.predictions[:,0,4] = v.start[:,1]
            else:
                v.actions[:,0] = 0.
            paths,g,c,u = self.paths(v)
            a = model.evaluate(*paths,g,c,u)
            b = model.evaluate(*paths,g,c,u,"frozen")
            self.assertTrue(torch.equal(a.prediction,b.prediction))
            self.assertTrue(torch.equal(a.risk,b.risk))
            self.assertTrue(torch.equal(a.choice,b.choice))
            self.assertFalse(a.correction.any())

    def test_confidence_endpoints(self):
        c = torch.tensor([[[0.,0.],[1.,0.],[1.,1.]]]*3)
        z = c.clone()
        z[1,2] = 0.
        c[2,1] = 0.
        self.assertTrue(torch.equal(model.confidence(c,z),torch.tensor([1.,.2,0.],dtype=torch.double)))

    def test_sign_cap_and_zero_goal(self):
        v = self.batch()
        paths,g,c,u = self.paths(v)
        g[:2,1] = paths[1].start[:2]
        g[1,1,1] += 1.e-4
        a = model.evaluate(*paths,g,c,u)
        b = model.evaluate(*paths,g,c,u,"negative")
        f = model.evaluate(*paths,g,c,u,"frozen")
        self.assertFalse(a.correction[0].any())
        self.assertLessEqual(a.correction[1].max(),.000051)
        self.assertTrue(torch.allclose(a.prediction+b.prediction,2*f.prediction,rtol=0.,atol=1.e-14))
        self.assertTrue(torch.equal(f.prediction[:,0],paths[1].prediction.double()))

    def test_bad_input_and_tie(self):
        paths,g,c,u = self.paths(self.batch())
        risk = torch.tensor([[1.e-13,1.,0.,0.,0.],[2.,3.,.1,.2,.1]])
        self.assertEqual(model.decide(risk).tolist(),[0,2])
        u[1,0,0,0] += 1.
        with self.assertRaises(ValueError):
            model.evaluate(*paths,g,c,u)
        with self.assertRaises(ValueError):
            model.decide(risk*torch.inf)
        with self.assertRaises(ValueError):
            model.prefix(paths[1],"missing")

    def test_early_historical_control(self):
        def outcome(n):
            return dict(stop=np.full((2,n),50),sent=np.zeros((2,n,25,2)),effective=np.zeros((2,n,25,2)),
                        success=np.zeros((2,n),bool))
        raw,local = outcome(5),outcome(10)
        live = np.array([True,False])
        local["active"] = np.repeat(live[:,None],10,1)
        a = np.zeros((2,2,len(run.NAMES)),int)
        for panel in (raw,local):
            panel["stop"][1] = 25
            panel["success"][1] = True
        raw["stop"][0,1] = 29
        raw["success"][0,1] = True
        a[0,0,1] = 1
        raw["sent"][0,1,4] = 1.
        with self.assertRaises(ValueError):
            check.align(a,live,raw,local)
        raw["sent"][0,1,3] = 1.
        r = check.align(a,live,raw,local)
        self.assertEqual(r["success"][:,0,1].sum(),2)
        self.assertFalse(r["effective"].any())
        self.assertTrue(r["sent"][0,0,0])
        self.assertTrue(r["direct_sent"][0,0,1])
        raw["success"][1,2] = False
        with self.assertRaises(ValueError):
            check.align(a,live,raw,local)
        raw["success"][1,2] = True
        a[1,0,1] = 1
        with self.assertRaises(ValueError):
            check.align(a,live,raw,local)

    def test_cached_first_leg_includes_predictions_and_columns(self):
        for width in (2,5):
            h = check.history(width)
            self.assertEqual(h["policy_input_bytes"],4*(192*7+25*width)+192*2*8)
            self.assertEqual(h["prefix_width"]["write_lag"],5*(192+width)+1)
            self.assertGreater(h["retained_input_bytes"],224**2*6)

    def test_complete_family_and_signed_interaction(self):
        y = np.zeros((768,2,len(run.NAMES)),bool)
        y[:,0,check.RING] = True
        y[:,1,check.OFF] = True
        v = {"success":y,"weight":np.repeat(check.TRAIN,256)}
        stats = check.statistics([v]*4,draws=64)
        self.assertEqual(len(stats),17)
        self.assertEqual(stats["interaction"]["mean"],-2)
        self.assertEqual(stats["raw_ring_minus_direct"]["weights"],[1024]*3)
        self.assertEqual(stats["raw_ring_minus_direct"]["weight_p"],.25)
        self.assertEqual(stats["local_direct_minus_raw_direct"]["holm"],1.)


if __name__=="__main__":
    unittest.main()

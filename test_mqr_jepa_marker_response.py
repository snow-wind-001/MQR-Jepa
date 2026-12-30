"""Offline synthetic invariants of the no-search, image-conditioned policy."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_marker_response as check
from experiments import mqr_jepa_marker_response as run
from mqr.jepa import marker_response as marker


def make(d: int=2):
    rng = np.random.default_rng(581729)
    def normal(*size):
        return rng.normal(size=size).astype("f")
    pictures = np.full((3,3,224,224,3),210,np.uint8)
    r,c = np.indices((224,224))
    for row in range(3):
        for j,x in enumerate((40,116,90)):
            pictures[row,j,(c-x)**2+(r-100-3*j)**2<=36] = [10,90,180]
    pictures[1,0] = 0
    actions = normal(3,2,5,5*d)*.02
    actions[:,0,:,::d] += 1.
    actions[:,1,:,::d] += .4
    actions[2,0,:,::d] *= -1
    initial = run.inputs.Inputs(normal(3,2,192),normal(3,2,192),normal(3,2,5,192),actions,pictures)
    previous = normal(3,d)*.05
    scale = np.stack((np.zeros(d),np.linspace(.8,1.4,d)))
    return initial,previous,scale


class ResponseTests(unittest.TestCase):
    def test_independent_2_and_5_axis(self):
        for d in (2,5):
            v,old,scale = make(d)
            r = run.propose(v,old,scale,"cpu")
            self.assertLess(check.verify(v,old,scale,r),1.e-9)
            self.assertTrue(r["eligible"][0].all())
            self.assertFalse(r["eligible"][1:].any())
            self.assertTrue(np.all(r["command"][1:]==r["nominal"][1:,None]))
            self.assertTrue(np.all(r["command"][...,2:]==r["nominal"][:,None,:,2:]))
            r["command"][0,0,0,0] += .1
            with self.assertRaises(ValueError):
                check.verify(v,old,scale,r)

    def test_endpoint_preserved_before_limiting(self):
        values = run.propose(*make(),"cpu")
        for j,k in enumerate(marker.MODES):
            delta = values["uncapped"][:,j]
            effect = delta.sum(1)-(0 if k=="plain" else .25)*delta[:,-1]
            np.testing.assert_allclose(effect,(-1 if k=="reverse" else 1)*values["wanted"][:,j],atol=1.e-12)
        self.assertFalse(np.allclose(values["command"][0,0],values["command"][0,1]))
        np.testing.assert_array_equal(values["gain"][:,0],values["gain"][:,1])
        np.testing.assert_array_equal(values["predicted"][:,0],values["predicted"][:,1])

    def test_unidentifiable_or_static(self):
        v,old,scale = make()
        v.actions[0,0] = 0.
        old[0] = 0.
        self.assertFalse(run.propose(v,old,scale,"cpu")["eligible"].any())
        v.actions[0,0,:,::2] = 1.
        v.pixels[:,2] = v.pixels[:,0]
        self.assertFalse(run.propose(v,old,scale,"cpu")["eligible"].any())

    def test_color_consistency_and_fragmentation(self):
        v,_,_ = make()
        x = v.pixels[:1]
        self.assertTrue(check.visible(check.markers(x)[0]))
        x[:,2] = x[:,2,...,::-1]
        self.assertFalse(check.visible(check.markers(x)[0]))
        y,_,_ = make()
        b = y.pixels[:1]
        b[:,0,130:141,155:166,:] = [10,90,180]
        self.assertFalse(check.visible(check.markers(b)[0]))
        self.assertFalse(marker.compatible(torch.from_numpy(marker.detect(b))).any())

    def test_step_limit_and_no_cross_slot_exchange(self):
        v,old,scale = make()
        v.actions[0,1] *= 25
        a = run.propose(v,old,scale,"cpu")
        limit = np.sqrt(np.mean(scale[1]**2))
        diff = np.linalg.norm(a["command"]-a["nominal"][:,None],axis=-1)
        self.assertLessEqual(diff.max(),limit+2.e-6)
        self.assertGreater(diff.max(),limit-2.e-6)
        v.predictions[1:] += 50.
        v.pixels[1:] = v.pixels[0]
        b = run.propose(v,old,scale,"cpu")
        for k,t in a.items():
            np.testing.assert_array_equal(t[0],b[k][0])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            marker.detect(np.ones((1,224,224,3)))
        with self.assertRaises(ValueError):
            marker.compatible(torch.zeros(3,8))
        a,p,s = make()
        a.predictions[0,0,3,6] = np.nan
        with self.assertRaises(ValueError):
            run.propose(a,p,s,"cpu")


if __name__=="__main__":
    unittest.main()

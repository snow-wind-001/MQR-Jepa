import unittest

import numpy as np
import torch

from experiments import mqr_jepa_object_control as ctl


class TestObjectControl(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(733)
        n = 6
        rng = np.random.default_rng(401)
        self.current = rng.uniform(90.,120.,(n,2,9))
        self.current[...,7:] = 1.
        self.current[:,1,4:6] = [.8,.6]
        self.goal = self.current.copy()
        self.goal[:,0,:2] += [2.,-1.]
        self.goal[:,1,:2] += [14.,-7.]
        self.goal[:,1,4:6] = [0.,1.]
        self.fields = dict(cls_late=self.current,goal_cls_late=self.goal,
                           start=rng.normal(size=(n,192)).astype(np.float32),
                           path=rng.normal(size=(n,5,192)).astype(np.float32))
        self.past = (.02*rng.normal(size=(n,5,2))).astype(np.float32)
        self.u = (.04*rng.normal(size=(n,25,2))).astype(np.float32)
        self.scale = .17
        actuator = ctl.base.Models(ctl.cp.od.Motion(17.,4.),None,None,None)
        nets = {m:ctl.cp.od.ObjectDynamics(m,.72).double().eval() for m in ctl.cp.od.MODES}
        for net in nets.values():
            with torch.no_grad():
                net.output.weight.normal_(std=.12)
        self.nets = ctl.Networks(actuator,nets)

    def plan(self,choices=ctl.PREFIXES):
        return ctl.plans(self.nets,self.fields,self.past,self.u,self.scale,choices,"cpu")

    def test_controls_and_zero_gradient(self):
        plans,receipt = self.plan()
        self.assertEqual(len(ctl.BRANCHES),22)
        self.assertEqual(len(plans),len(ctl.PREFIXES))
        np.testing.assert_array_equal(plans["off"],self.u)
        np.testing.assert_array_equal(plans["a"],plans["dream"])
        np.testing.assert_array_equal(receipt["ring_command"][:,20:],0.)
        self.assertFalse(receipt["dream_enabled"].any())
        self.assertTrue(receipt["ring_enabled"].all())
        self.assertTrue(any(np.any(v!=self.u) for v in plans.values()))

    def test_matching_physical_endpoints_under_rounding(self):
        plans,_ = self.plan()
        for k,p in plans.items():
            if k in ("off","a"):
                continue
            reference = self.u if k=="b" else plans["a"]
            np.testing.assert_array_equal(p[:,20:],reference[:,20:])
            gap = p.astype(float)-reference
            np.testing.assert_allclose(gap.sum(1),0.,atol=5.e-8)
            self.assertTrue((np.linalg.norm(p-self.u,axis=2)<self.scale+1.e-7).all())
            self.assertTrue((np.linalg.norm(gap,axis=2)<self.scale*.15+1.e-7).all())

    def test_sign_and_time_matched_corrections_and_same_both(self):
        plans,_ = self.plan(("a","b","ring","opposite","reverse"))
        p = plans["ring"].astype(float)-plans["a"]
        self.assertGreater(float(np.linalg.norm(p)),.001)
        np.testing.assert_allclose(p,plans["a"].astype(float)-plans["opposite"],atol=2.e-8)
        np.testing.assert_allclose(p,plans["b"].astype(float)-self.u,atol=2.e-8)
        np.testing.assert_allclose(p[:,:20],(plans["reverse"].astype(float)-plans["a"])[:,:20][:,::-1],
                                   atol=2.e-8)

    def test_missing_object_preserves_pusher_and_missing_pusher_restores_direct(self):
        self.goal[0,1,8] = 0.
        self.current[1,0,7] = 0.
        plans,record = self.plan(("a","ring","b"))
        self.assertFalse(record["ring_valid"][:2].any())
        np.testing.assert_array_equal(plans["ring"][:2],plans["a"][:2])
        np.testing.assert_array_equal(plans["b"][:2],self.u[:2])
        np.testing.assert_array_equal(plans["ring"][1],self.u[1])
        self.assertFalse(np.array_equal(plans["a"][0],self.u[0]))

    def test_prefixes_and_stage_specific_interventions(self):
        self.assertEqual(ctl.BRANCHES["first"],("ring","a"))
        self.assertEqual(ctl.BRANCHES["second"],("a","ring"))
        for k in ctl.PREFIXES:
            self.assertEqual(ctl.estimator(k) is None,k in ("a","off"))
        with self.assertRaises(ValueError):
            self.plan(("a","a"))
        with self.assertRaises(ValueError):
            self.plan(("unexpected",))

    def test_solves_are_independent_by_origin_and_order(self):
        p,_ = self.plan(("a","ring","b"))
        i = [5,1,3]
        fields = {k:v[i] for k,v in self.fields.items()}
        other,_ = ctl.plans(self.nets,fields,self.past[i],self.u[i],self.scale,("b","ring","a"),"cpu")
        for k,x in other.items():
            np.testing.assert_array_equal(p[k][i],x)


if __name__=="__main__":
    unittest.main()

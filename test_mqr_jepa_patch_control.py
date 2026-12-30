import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_patch_control as audit
from experiments import mqr_jepa_patch_control as run


class LocalMap:
    def map(self,f,items,chunksize):
        return map(f,items)


class TestSpatialController(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8913)
        self.u = self.rng.normal(size=(4,25,2)).astype(np.float32)
        self.last = self.rng.normal(size=(4,5,2)).astype(np.float32)
        self.old = self.rng.normal(size=(4,2,9))
        self.next = self.rng.normal(size=(4,2,9))
        self.old[...,7] = self.next[...,7] = 1.
        self.views = dict(cls_late=self.old,goal_cls_late=self.next)
        self.coeff = dict(total=[17.8],boundary=[17.85,4.7])
        self.nets = SimpleNamespace(pair=run.motion.pm.Motion(*self.coeff["boundary"]),
                                    total=run.motion.pm.Motion(17.8,0.))

    def test_independent_reconstruction_of_float_commands(self):
        self.u[0,4,0] = 9.253
        self.next[2,0,7] = 0.
        self.u[1] = 0.
        self.next[1,0,:2] = [195.,193.]
        for kind in ("off","late","reverse","sum"):
            x = run.commands(self.nets,self.views,self.last,self.u,kind,.23,"cpu")
            gap,stats = audit.validate_plan(self.views,kind,self.last,self.u,x,self.coeff,{},.23)
            self.assertLess(gap,1.e-6)
            np.testing.assert_array_equal(x[2],self.u[2])
            if kind!="off":
                self.assertFalse(stats["visible"][2])
                self.assertTrue(stats["clipped"].any())
            x[3,2,1] += .00025
            with self.assertRaises(ValueError):
                audit.validate_plan(self.views,kind,self.last,self.u,x,self.coeff,{},.23)

    def test_censoring_and_visibility_not_applicable(self):
        stats = dict(change=np.ones((2,25,2)),visible=np.ones(2,bool),clipped=np.zeros((2,25),bool),
                     requested=np.ones(2),revised=np.ones(2))
        stats["clipped"][:,10:] = True
        part = audit.delivered(stats,1,5,"late")
        self.assertTrue(part["clipped"] and part["visible"])
        self.assertFalse(part["live_clipped"])
        self.assertAlmostEqual(part["delivered"],np.sqrt(50.))
        self.assertTrue(audit.delivered(stats,1,11,"late")["live_clipped"])
        self.assertIsNone(audit.delivered(stats,1,25,"joint")["visible"])

    def test_no_pose_measurement_or_non_actuator_channel_used(self):
        ref = run.commands(self.nets,self.views,self.last,self.u,"late",1.,"cpu")
        self.old[:,1] = self.next[:,1] = np.nan
        self.old[:,0,2:7] = np.nan
        self.views["state"] = np.full((4,7),np.nan)
        alt = run.commands(self.nets,self.views,self.last,self.u,"late",1.,"cpu")
        np.testing.assert_array_equal(ref,alt)
        with self.assertRaises(ValueError):
            run.commands(self.nets,self.views,self.last,self.u,"oracle",1.,"cpu")

    def test_replan_only_on_own_survivors(self):
        states = [np.zeros((27,10)) for _ in range(4)]
        def simulate(item):
            i = item[1]-101
            return (3 if i%2 else 25,bool(i%2),states[i],None if i%2 else np.full((1,),i))
        with patch.object(run.physical,"simulate",simulate):
            _,idx,_ = run.active(list(range(4)),101,self.u,LocalMap())
        np.testing.assert_array_equal(idx,[0,2])
        after = dict(slots=idx,cls_late=self.next[idx])
        val = audit.observed("late",self.views,after,self.u,self.last,self.coeff)
        self.assertTrue(np.isfinite(val[idx]).all())
        self.assertTrue(np.isnan(val[[1,3]]).all())

    def test_all_early_stop_never_sends_more_commands_or_requests_a_frame(self):
        record = [(2,True,np.zeros((27,10)),None) for _ in range(4)]
        slots = np.empty(0,dtype=np.int64)
        pairs = [(np.zeros(7),np.zeros(7)) for _ in range(4)]
        after = dict(slots=slots,prefix=np.zeros((27,4,10)))
        result = run.observer.continue_from(pairs,3,self.u,self.u[:0],record,slots,LocalMap())
        def play(item):
            self.assertEqual(len(item[3]),2)
            return np.zeros((27,10)),np.zeros(10),np.zeros(3),None
        with patch.object(audit.replay,"play",play):
            images,_ = audit.delivery(pairs,3,LocalMap(),self.u,after,result)
        self.assertEqual(images.shape,(0,224,224,3))
        self.assertFalse(result["sent"][:,2:].any())

    def test_second_global_matches_shared_observer(self):
        torch.manual_seed(31)
        c = run.observer.ao.Coordinates(8)
        c.scale_z.fill_(1.)
        c.scale_r.fill_(1.)
        c.std.fill_(.2)
        c.joint.copy_(torch.randn_like(c.joint))
        self.nets.coordinates = c
        views = {k:self.rng.normal(size=(4,8)).astype(np.float32) for k in run.observer.IMAGES}
        plan = run.commands(self.nets,views,self.last,self.u,"joint",.21,"cpu")
        delta,_ = audit.validate_plan(views,"joint",self.last,self.u,plan,self.coeff,run.fit.state(c),.21)
        self.assertLess(delta,1.e-6)


if __name__=="__main__":
    unittest.main()

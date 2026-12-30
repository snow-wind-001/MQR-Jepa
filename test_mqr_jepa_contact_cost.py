"""Paired contact timing order, byte alignment and peak-allocation checks."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from analysis import mqr_jepa_contact_cost as m


def examples(trial):
    return [dict(name=name,block=b,ns=1000*(b+1)*(m.ARMS.index(name)+1),
                 before=100,peak=101,extra=1)
            for b in range(m.REPEAT) for name in m.order(trial,b)]


class ContactCostTests(unittest.TestCase):
    def test_paired_and_balanced(self):
        for i in range(m.REPEAT):
            self.assertEqual(m.order("a",i),m.order("b",i)[::-1])
        for trial in m.TRIALS:
            for name in m.ARMS:
                pos = [m.order(trial,i).index(name) for i in range(m.REPEAT)]
                self.assertEqual(list(np.bincount(pos)),[3]*6)

    def test_tamper(self):
        data = examples("a")
        m.validate(data,"a")
        with self.assertRaises(ValueError):
            m.validate(data[:-1],"a")
        with self.assertRaises(ValueError):
            m.validate(data,"b")
        data[10]["extra"] = 0
        with self.assertRaises(ValueError):
            m.validate(data,"a")

    def test_ratios(self):
        stats = m.summary([m.validate(examples(k),k) for k in m.TRIALS])
        self.assertEqual(stats["gpu_gru"]["median_ratio"]["actuator"],3.)
        self.assertEqual(stats["actuator"]["samples"],36)
        self.assertEqual(stats["tangent"]["cuda_extra"],1)

    def test_correction_agreement(self):
        rng = np.random.default_rng(2734)
        torch.manual_seed(234)
        cp = m.schedule.cp
        net = cp.od.ObjectDynamics("ring").double().eval().requires_grad_(False)
        net.output.weight.normal_(std=.2)
        motion = cp.od.Motion(17.,4.)
        cfg = SimpleNamespace(nets=SimpleNamespace(actuator=SimpleNamespace(pair=motion)),cpu=net,
                              fast=m.tangent.TangentPath(net,motion),limit=.21)
        image = np.ones((5,2,9),float)
        image[:,1,5] = 0.
        goal = image.copy()
        goal[:,:,0] = 0.
        def rand(*s):
            return rng.normal(0.,.1,size=s).astype(np.float32)
        history = rand(5,5,2)
        fields = dict(cls_late=image,goal_cls_late=goal,start=rand(5,192),path=rand(5,5,192),
                      nominal=rand(5,25,2))
        results = {k:m.correct(cfg,fields,history,k) for k in ("direct","actuator","tangent","cpu_ring")}
        self.assertEqual(m.digest(results["cpu_ring"]),m.digest(results["tangent"]))
        self.assertNotEqual(m.digest(results["cpu_ring"]),m.digest(results["direct"]))
        self.assertNotEqual(m.digest(results["actuator"]),m.digest(results["direct"]))


if __name__ == "__main__":
    unittest.main()

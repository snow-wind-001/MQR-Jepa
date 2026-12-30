"""Every active derivative, physical rounding and correct path for a migrated local frame."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_linearization as m
from test_mqr_jepa_contact_live import example


class LinearizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p,nets,motion = example()
        cls.plan = p
        learners = m.run.streams("cpu")
        for name,s in learners.items():
            if name!="frozen":
                s.base.weight.normal_(std=.17)
        _,cls.records = m.run.incoming(p,motion,nets,learners)
        first = m.run.cpu(dict(nominal=p.nominal,adjusted=p.actuator(motion),cls_late=p.image,
                               goal_cls_late=p.goal,start=p.initial,path=p.path))
        readers = {k:(s.snapshot().kind,s.snapshot().weight.numpy()) for k,s in learners.items()}
        for k,(parent,mode) in m.run.FORKS.items():
            choice = m.run.fork(learners[parent].snapshot(),mode)
            readers[k] = choice.kind,choice.weight.numpy()
        params = {k:m.run.fit.state(n) for k,n in nets.items()}
        cls.op = m.Operation(first,p.previous.numpy(),[17.,4.],params,readers)

    def test_all_columns_and_issued_paths(self):
        features,errors = m.verify(self.op,self.records,self.plan.limit)
        self.assertEqual(set(features),set(m.run.online.ARMS))
        self.assertLess(errors["derivative"],1.e-7)
        self.assertLess(errors["arrival"],1.e-10)
        self.assertTrue(np.any(self.records["local_ring"]["issued"]!=self.op.u))
        for k in ("double","local_ring","local_ring_current","path_ring"):
            forecast,_ = self.op.arrival(k,self.op.u)
            self.assertGreater(abs(forecast-self.records[k]["forecast"]).max(),1.e-10)

    def test_forged_adjustment_fails(self):
        values = self.records["local_ring"]
        for field in ("factor","command","issued","derivative"):
            changed = dict(values)
            changed[field] = values[field].copy()
            changed[field].flat[0] += .02
            if field=="derivative":
                changed[field][1,0,0] += .1
            with self.assertRaises(ValueError):
                m.adjustment(changed,self.op.u,self.op.a,self.plan.limit)

    def test_qr_snapshot_and_interventions(self):
        auditors = {k:m.ref.Auditor(k) for k in ("grow","double")}
        rng = np.random.default_rng(7182)
        s = auditors["double"].base
        s.update(rng.normal(size=(120,s.d)),rng.normal(size=(120,4)))
        w = m.weights(auditors)
        self.assertEqual(w["grow_swapped"][0],"single")
        self.assertEqual(w["double_swapped"][0],"swap")
        np.testing.assert_array_equal(w["double_masked"][1],w["double"][1][:53])
        np.testing.assert_array_equal(w["double_swapped"][1],w["double"][1])
        self.assertEqual(s.count(),120)


if __name__=="__main__":
    unittest.main()

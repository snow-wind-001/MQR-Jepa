"""Synthetic original-camera online learning controls. No measurements or model files needed."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from analysis import mqr_jepa_raw_growth as study

run = study.run


class RawGrowthTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(19562)
        torch.manual_seed(7123)
        self.scale = np.array([[.231,-.014],[1.9,.7]])
        self.models = [run.run.net.ReturnMemory("ring",2).double().eval() for _ in range(3)]

    def plans(self, n=6):
        def random(*shape):
            return self.rng.normal(size=(n,10,*shape)).astype("f")
        return dict(start=random(192),target=random(192),paths=random(5,192),requests=random(5,10))

    def test_only_nominal_content_can_reach_controller(self):
        arrays = self.plans()
        rows = np.array([1,2,5])
        history = self.rng.normal(size=(3,5,2)).astype("f")
        a = run.nominal(arrays,rows,history,False)
        for v in arrays.values():
            v[:,1:] = np.nan
        b = run.nominal(arrays,rows,history,False)
        for k in vars(a):
            x, y = getattr(a,k), getattr(b,k)
            np.testing.assert_array_equal(x,y)
            self.assertFalse(np.shares_memory(x,y))
            self.assertTrue(np.isfinite(x).all())
        self.assertFalse(np.shares_memory(a.history,history))

    def test_zero_update_equals_full_prospective_readout(self):
        x = self.plans()
        x.update(start=x["start"][:,0],goal=x["target"][:,0])
        old = run.nominal(x,np.arange(6),np.zeros((6,5,2),"f"),True)
        slots = np.array([1,3,4])
        for mode in run.modes:
            core = run.live.FrameController(self.models,self.scale,"grade",mode=mode,device="cpu")
            first = core.issue(0,old)
            new = run.nominal(self.plans(),slots,first.commands[slots,-5:],False)
            decision = core.replan(0,slots,new,receipt=first.receipt)
            ref = run.single(self.models,old,new,slots,self.scale)
            self.assertTrue(torch.equal(ref,decision.plans.scores[0]))
            self.assertTrue(torch.equal(decision.plans.action,run.trial.decision(ref,False)))
            core.feedback(0,slots,np.zeros(3,bool),receipt=decision.receipt)
        self.assertEqual(run.single(self.models,old,None,np.array([],int),self.scale).shape,(3,0,5))

    def test_feedback_only_from_actual_choice(self):
        slots = np.array([1,3])
        record = dict(sent=np.zeros((4,5,25,2),"f"),stop=np.full((4,5),25,np.int16),
                      success=np.ones((4,5),bool))
        record["stop"][slots] = 50
        record["success"][1,3] = False
        record["sent"][1,3] = 1.
        record["stop"][3,2] = 26
        answer = SimpleNamespace(plans=SimpleNamespace(action=torch.tensor([3,2])),
                                 commands=record["sent"][slots,[3,2]].copy())
        before, count = run.feedback(record,slots,answer)
        self.assertEqual(count,26)
        record["success"][slots,0] = False
        record["sent"][slots,0] = np.nan
        after, _ = run.feedback(record,slots,answer)
        np.testing.assert_array_equal(before,after)
        np.testing.assert_array_equal(before,[False,True])
        record["sent"][3,2,1] = 1.
        with self.assertRaises(ValueError):
            run.feedback(record,slots,answer)

    def test_nonadditive_camera_interaction(self):
        first = dict(source=np.arange(8).reshape(4,2),weight=np.zeros(4,int),live=np.ones(4,bool),
                     success=np.zeros((4,len(study.NAMES)),bool))
        second = {k:v.copy() for k,v in first.items()}
        first["success"][:2,study.PRIMARY] = True
        second["success"][0,study.NAMES.index("mask")] = True
        out = study.comparison(first,second)
        self.assertEqual(out["mask"]["interaction"],3)
        self.assertEqual(out["mask"]["histogram"],[0,0,2,1,1])
        self.assertEqual(out["single"]["interaction"],2)
        second["source"][0,0] += 3
        with self.assertRaises(ValueError):
            study.comparison(first,second)

    def test_must_have_changed_actual_request_to_change_outcome(self):
        arms = np.zeros((2,len(study.NAMES)),int)
        arms[:,1] = 5
        arms[1,study.PRIMARY] = 3
        raw = dict(sent=np.zeros((2,5,25,2),"f"),effective=np.zeros((2,5,25,7)),
                   stop=np.array([[25]*5,[50]*5]),success=np.array([[True]*5,[False]*5]))
        local = {k:np.concatenate((v,v),1) for k,v in raw.items()}
        live = np.array([False,True])
        raw["success"][1,3] = True
        with self.assertRaises(ValueError):
            study.result(arms,raw,local,live,2)
        raw["sent"][1,3,-1] = .5
        seen = study.result(arms,raw,local,live,2)
        self.assertTrue(seen["sent"][1,0])
        self.assertFalse(seen["effective"][1,0])
        with self.assertRaises(ValueError):
            study.result(arms,raw,local,live,1)
        arms[0,3] = 4
        with self.assertRaises(ValueError):
            study.result(arms,raw,local,live,2)

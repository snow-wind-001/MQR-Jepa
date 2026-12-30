"""Check stage-specific physical pairing without loading a dataset or using CUDA."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_imagined_control as audit
from analysis.mqr_jepa_intact_audit import TRAIN, digest
from experiments import mqr_jepa_imagined_control as study
from mqr.jepa.imagined_policy import ImaginedPolicy
from test_mqr_jepa_predictor_control import DirectToy


class TestActorControl(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(86291)
        self.arrays = dict(first=rng.normal(size=(2,5,10)).astype("f"),
                           second=rng.normal(size=(1,5,10)).astype("f"),
                           prefix=rng.normal(size=(27,2,10)), stops=np.array([25,30]),
                           success=np.array([True,True]), slots=np.array([1]))
        self.arrays.update(first_delta=np.zeros_like(self.arrays["first"]),
                           second_delta=np.zeros_like(self.arrays["second"]))
        self.meta = dict(calls=[dict(inputs=j, rgb="old", goal="g", preceding="a",
                                     adjustment=digest(self.arrays[key+"_delta"]))
                                for j,key in enumerate(("first","second"))])
        self.previous = {k: self.arrays for k in ("frozen",study.PRIMARY)}
        self.recs = {k: dict(receipt=self.meta) for k in self.previous}

    def test_separate_stages(self):
        expected = {"frozen": ("off","off"), study.PRIMARY: ("keep","keep"),
                    study.FIRST: ("keep","off"), study.SECOND: ("off","keep")}
        for name, schedule in expected.items():
            for j,code in enumerate(schedule):
                self.assertEqual(study.setting(name,j), (study.PRIMARY,code))
        with self.assertRaises(ValueError):
            study.setting("policy_ring",2)
        with self.assertRaises(ValueError):
            study.setting("policy_bad",0)
        self.assertEqual(len(set(study.ARMS)),18)

    def test_disallowed_future_effect(self):
        for name in (study.FIRST,study.SECOND):
            x = deepcopy(self.arrays)
            study.check_pair(name,self.meta,x,self.previous,self.recs)
            x["prefix"][-1,1,1] += .01
            with self.assertRaisesRegex(ValueError, "First solve"):
                study.check_pair(name,self.meta,x,self.previous,self.recs)
            a = deepcopy(self.meta)
            a["calls"][1]["rgb"] = "some other slot"
            with self.assertRaisesRegex(ValueError, "arrival"):
                study.check_pair(name,a,self.arrays,self.previous,self.recs)

    def test_intervention_prefixes(self):
        for suffix,k in (("_reset",1),("_swap",2)):
            name = study.PRIMARY+suffix
            for key in ("first","second"):
                x = deepcopy(self.arrays)
                x[key][:,k] += 1
                study.check_pair(name,self.meta,x,self.previous,self.recs)
                x[key][:,k-1] += 1
                with self.assertRaisesRegex(ValueError, "Early action"):
                    study.check_pair(name,self.meta,x,self.previous,self.recs)

    def test_disabled_reproduces_every_field(self):
        name = study.PRIMARY+"_off"
        x = deepcopy(self.arrays)
        study.check_pair(name,self.meta,x,self.previous,self.recs)
        x["second"][0,-1,0] *= -1
        with self.assertRaisesRegex(ValueError, "Disabled"):
            study.check_pair(name,self.meta,x,self.previous,self.recs)

    def test_off_rejects_nonzero_residual(self):
        x, rec = deepcopy((self.arrays,self.meta))
        x["first_delta"][0,0,0] = .3
        rec["calls"][0]["adjustment"] = digest(x["first_delta"])
        with self.assertRaisesRegex(ValueError, "residual"):
            study.check_pair(study.SECOND,rec,x,self.previous,self.recs)

    def test_separate_replay_matches_direct(self):
        torch.manual_seed(61729)
        model = DirectToy().double().eval().requires_grad_(False)
        net = ImaginedPolicy("ring", width=12, action_dim=4, dim=8).double().eval().requires_grad_(False)
        torch.nn.init.normal_(net.readout.weight, std=.08)
        for name in (study.FIRST,study.SECOND,study.PRIMARY+"_swap"):
            calls, data, plans = [], {}, []
            for j,key in enumerate(("first","second")):
                n = 5-j
                info = {k:torch.randn(n,1,3,2,2,dtype=torch.double) for k in ("pixels","goal")}
                info["action"] = torch.randn(n,1,4,dtype=torch.double)
                row, delta = study.learned.live.solve(model,net,info,study.setting(name,j)[1])
                plans.append((row,info["action"][:,0]))
                calls.append(dict(adjustment=digest(delta.numpy())))
                data[key+"_delta"] = delta.numpy()
            adapter = audit.Planner({study.PRIMARY: net},name,calls,data)
            for row,prior in plans:
                out = adapter.plan(model,row.start,row.goal,prior,method=name)
                self.assertTrue(torch.equal(row.actions,out.actions))
                self.assertTrue(torch.equal(row.prediction,out.prediction))
            with self.assertRaisesRegex(ValueError, "solve"):
                adapter.plan(model,row.start,row.goal,prior,method=name)

    def test_match_by_source(self):
        data = [dict(source=j, start=j%3, draw=j//100, slot=j%100, weight=w,
                     arms={"a":dict(issued="0",success=0),"b":dict(issued="1",success=int(j==0))})
                for w in TRAIN for j in range(600)]
        result = audit.stage_effect(data[::-1],"b","a")
        self.assertEqual(result["rescued"],3)
        self.assertAlmostEqual(result["contrast"]["mean"],1/600)
        self.assertEqual(result["contrast"]["n"],600)
        data[600]["source"] = 3
        with self.assertRaisesRegex(ValueError,"Unmatched"):
            audit.stage_effect(data,"b","a")


if __name__ == "__main__":
    unittest.main()

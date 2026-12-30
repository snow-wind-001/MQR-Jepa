"""Only executed commands count. Conditioned state history cannot change earlier commands."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_motion_control as audit
from test_mqr_jepa_predictor_control import DirectToy

run = audit.run


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(28124)
        self.item = dict(first=np.zeros((2,5,10)),second=np.zeros((1,5,10)),slots=np.array([1]),
                         prefix=np.zeros((27,2,10)),sent=np.zeros((2,50,2),dtype=np.float32),
                         stops=np.array([21,50]),success=np.array([True,False]))
        self.receipt = dict(calls=[dict(inputs="initial"),dict(inputs="active")])
        self.refs = {k:self.item for k in ("frozen","ring")}
        self.book = {k:dict(receipt=self.receipt) for k in self.refs}

    def copy(self):
        return {k:v.copy() for k,v in self.item.items()}

    def test_opposite_gate_history_takes_effect_only_later(self):
        for name,boundary in (("ring",1),("ring_reset",2),("ring_swap",3)):
            item = self.copy()
            item["first"][:,boundary] = 1.
            run.validate(name,item,self.receipt,self.refs,self.book)
            item["first"][:,boundary-1] = 1.
            with self.assertRaises(ValueError):
                run.validate(name,item,self.receipt,self.refs,self.book)
        item = self.copy()
        item["sent"][0,11] = .1
        with self.assertRaisesRegex(ValueError,"Off"):
            run.validate("ring_off",item,self.receipt,self.refs,self.book)

    def test_changed_observation_not_a_false_prefix_violation(self):
        item = self.copy()
        item["second"][0,0] = 1.
        with self.assertRaisesRegex(ValueError,"replan"):
            run.validate("gru",item,self.receipt,self.refs,self.book)
        other = dict(calls=[dict(inputs="initial"),dict(inputs="distinct")])
        run.validate("gru",item,other,self.refs,self.book)
        item["prefix"][11] = 1.
        with self.assertRaises(ValueError):
            run.validate("ring_reset",item,other,self.refs,self.book)

    def test_hook_free_plan_and_double_corrections(self):
        model = DirectToy().eval().requires_grad_(False)
        start,goal,previous = torch.randn(5,12),torch.randn(5,12),torch.randn(5,4)
        for kind in ("ring","gru","last","linear","instant","plane","sum","frozen"):
            net = run.intact_motion.MotionMemory(kind,width=12,action_dim=4,memory=8,rank=4)
            for p in net.parameters():
                torch.nn.init.normal_(p,std=.07)
            wrapper = audit.Independent(net.eval())
            for mode in run.intact_motion.INTERVENTIONS:
                issued = wrapper.plan(model,start,goal,previous,mode)
                self.assertEqual(issued.actions.shape,(5,5,4))
                self.assertLess(wrapper.checks[-1]["correction"],2.e-5)
            self.assertEqual(len(wrapper.checks),len(run.intact_motion.INTERVENTIONS))

    def test_first_change_is_computed_on_co_live_rows(self):
        items = {k:self.copy() for k in run.ARMS}
        meta = dict(weight=42,draw=0)
        origins = [[0,2],[1,6]]
        ends = {k:np.zeros((2,3)) for k in items}
        items["ring_swap"]["sent"][0,23,1] = 3.
        items["ring_swap"]["sent"][1,15,1] = 5.
        rows = audit.records(items,ends,meta,origins)
        self.assertEqual(rows[0]["arms"]["ring_swap"]["first_to_primary"],0)
        self.assertEqual(rows[1]["arms"]["ring_swap"]["first_to_primary"],16)
        items["ring_swap"]["sent"][1,14,1] = 1.
        with self.assertRaisesRegex(ValueError,"memory effect"):
            audit.records(items,ends,meta,origins)

    def test_replan_cost_and_swap_write_are_counted(self):
        base = audit.budget("ring",1800,400)
        self.assertEqual(base["writes"],11000)
        self.assertEqual(base["extra_mac"],2200*155200)
        self.assertEqual(base["parameter_bytes"],125056)
        self.assertEqual(audit.budget("ring_swap",2,1)["per_solve_mac"],161344)
        self.assertEqual(audit.budget("linear",2,1)["extra_mac"],3*158220)
        self.assertEqual(audit.budget("ring_off",2,1)["extra_mac"],0)
        with self.assertRaises(ValueError):
            audit.budget("ring",1,2)

    def test_classify_very_small_or_late_effects(self):
        d = np.array([1,1,-1,0])
        t = np.array([6,27,30,0])
        size = np.array([1.e-4,.03,1.e-8,0.])
        result = audit.flips_by_action(d,t,size)
        self.assertEqual(result["small"],dict(saved=1,lost=1))
        self.assertEqual(result["replan_only"],dict(saved=1,lost=1))
        with self.assertRaises(ValueError):
            audit.flips_by_action(d,t*0,size)

    def test_paired_direction_and_cluster_interaction(self):
        rows = []
        for w in run.TRAIN:
            for i in range(600):
                arms = {}
                for k in run.ARMS:
                    hit = int(i==0 and k in ("ring","plain_gru"))
                    arms[k] = dict(stop=50,success=hit,issued=str(hit),first=6*hit,peak=hit,rms=hit,
                                   first_to_primary=6*(int(i==0)-hit),peak_to_primary=int(i==0)-hit,
                                   final_error=[1.,2.,3.])
                rows.append(dict(source=i,start=2,weight=w,draw=i//100,slot=i%100,arms=arms))
        def fast(x):
            return {"mean":float(x.mean())}
        with patch.object(audit.replay,"contrast",side_effect=fast):
            result = audit.score(rows)
            d = result["primary_minus"]["frozen"]
            self.assertEqual((d["saved"],d["lost"],d["net"]),(3,0,3))
            self.assertEqual(d["weights"],[1]*3)
            self.assertEqual(d["signs"]["p"],1.)
            self.assertAlmostEqual(result["content_interaction"]["mean"],2./600)
            with self.assertRaisesRegex(ValueError,"repeated"):
                audit.complete({k:rows for k in run.PANELS})
            rows[-1]["source"] = rows[0]["source"]
            with self.assertRaises(ValueError):
                audit.score(rows)


if __name__=="__main__":
    unittest.main()

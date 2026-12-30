"""Check action timing, replan alignment, control contrasts and memory accounting."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_protected_control as audit
from mqr.jepa.predictive_memory import MotionMemory
from test_mqr_jepa_predictor_fusion import ToyModel

run = audit.run


def controls():
    traces = {k:dict(first=np.zeros((2,5,10)),second=np.zeros((1,5,10)),prefix=np.zeros((27,2,10)),
                     slots=np.array([1]),sent=np.zeros((2,50,2),np.float32),success=np.array([True,False]),
                     stops=np.array([2,50])) for k in run.SPECS}
    entries = {k:dict(receipt=dict(calls=[dict(inputs="x",preceding="u",rgb="r",goal="g",calls={}),
                                           dict(inputs="z")])) for k in traces}
    tapes = {k:[np.zeros((v,5,192)) for v in (2,1)] for k in traces}
    return traces,entries,tapes


class ProtectedControlTest(unittest.TestCase):
    def test_shared_origins_first_call_and_strict_arm_counts(self):
        _,entries,_ = controls()
        self.assertEqual(len(entries),17)
        self.assertEqual(len(run.MAIN),7)
        cell = dict(weight=42,origins=[[43,1],[99,20]],arms=entries)
        run.matched(cell,cell)
        entries[run.PRIMARY]["receipt"]["calls"][0]["preceding"] = "other"
        with self.assertRaises(ValueError):
            run.matched(cell,cell)

    def test_replay_consumes_matched_rows_only(self):
        traces,_,tapes = controls()
        actual = audit.align(tapes,traces)
        self.assertFalse(any(tapes.values()))
        self.assertEqual(actual[run.PRIMARY][1].shape,(1,5,192))
        with self.assertRaises(ValueError):
            audit.align(tapes,traces)
        traces,_,tapes = controls()
        tapes[run.PRIMARY][1] = np.zeros((2,5,192))
        with self.assertRaises(ValueError):
            audit.align(tapes,traces)

    def test_interventions_edit_a_prediction_before_an_action(self):
        for mode,t in (("current",1),("off",1),("hold",1),("reset",2),("swap",3)):
            traces,entries,plans = controls()
            key = run.PRIMARY+"_"+mode
            traces[key]["first"][0,t] += 1.
            with self.assertRaisesRegex(ValueError,"earlier latent"):
                audit.causal(traces,entries,plans)
            plans[key][0][0,t-1] = .01
            report = audit.causal(traces,entries,plans)
            self.assertEqual(report[key]["first"]["requests"][t],1)
            traces[key]["second"][0,0] = 1.
            with self.assertRaises(ValueError):
                audit.causal(traces,entries,plans)
            entries[key]["receipt"]["calls"][1]["inputs"] = "different image"
            self.assertNotIn("second",audit.causal(traces,entries,plans)[key])
            traces[key]["first"][1,t-1] += 1.
            with self.assertRaises(ValueError):
                audit.causal(traces,entries,plans)

    def test_interventions_cannot_change_a_stopped_slot(self):
        traces,_,_ = controls()
        errors = {k:np.zeros((2,3)) for k in traces}
        test = traces[run.PRIMARY]
        test["success"][1] = True
        with self.assertRaises(ValueError):
            audit.rows(0,37,[[1,3],[5,6]],traces,errors)
        test["sent"][1,10] = .1
        a,b = audit.rows(0,37,[[1,3],[5,6]],traces,errors)
        pair = run.PRIMARY+"_minus_fixed"
        self.assertEqual(a["pairs"][pair][0],0)
        self.assertEqual(b["pairs"][pair][0],11)
        test["sent"][0,10] = .1
        with self.assertRaises(ValueError):
            audit.rows(0,37,[[1,3],[5,6]],traces,errors)

    def test_fixed_input_bytes_and_recurrent_budget(self):
        for k in run.SPECS:
            self.assertEqual(audit.cost(k,50,25)["solves"],75)
        self.assertEqual(audit.cost("fixed",50,25)["encoder_bytes"],4120)
        self.assertEqual(audit.cost("diagonal_ring",50,25)["trainable_image_parameters"],384)
        self.assertEqual(audit.cost("bounded_ring",50,25)["writes"],375)
        self.assertEqual(audit.cost("bounded_ring_off",50,25)["writes"],0)
        self.assertEqual(audit.cost("bounded_ring_swap",50,25)["writes"],450)

    def test_holding_observation_is_checked_on_all_rows(self):
        class TestNet:
            kind = "ring"

            def plan(self, model, start, goal, previous, method):
                value = start[:,None].expand(-1,5,-1).clone()
                value[-1,-1] += model
                return type("TestPlan",(),dict(prediction=value))

        calls = []
        wrapper = audit.Capture(TestNet(),calls,True)
        for n in (3,7):
            wrapper.plan(0.,torch.ones(n,192),None,None,"off")
        with self.assertRaises(ValueError):
            wrapper.plan(.01,torch.ones(3,192),None,None,"off")
        self.assertEqual(len(calls),2)

    def test_same_observations_replayed_for_every_live_row(self):
        torch.manual_seed(81837)
        model = ToyModel().eval().requires_grad_(False)
        tapes = {}
        for label,kind in ((run.PRIMARY,"ring"),("bounded","frozen")):
            net = MotionMemory(kind,width=12,action_dim=4,memory=8).eval().requires_grad_(False)
            if kind=="ring":
                net.recurrent.output.weight.normal_(std=.1)
            wrapper = audit.Capture(net,[],False,tapes.setdefault(label,[]))
            for n in (2,1):
                args = (model,torch.randn(n,12),torch.randn(n,12),torch.randn(n,4))
                result = wrapper.plan(*args,"keep")
                self.assertTrue(torch.equal(result.actions,net.plan(*args).actions))
        table = audit.align_shadow(tapes,controls()[0])
        self.assertFalse(any(tapes.values()))
        row = table[run.PRIMARY]["second"]
        self.assertEqual(row["off"]["rows"],1)
        self.assertEqual(row["swap"]["actions"][:3],[0,0,0])
        self.assertEqual(row["reset"]["actions"][:2],[0,0])
        self.assertEqual(row["hold"]["changed"],1)
        self.assertEqual(table["bounded"]["first"]["hold"]["rows"],2)

    def test_complete_panels_and_nonvisual_source_identity(self):
        traces,_,_ = controls()
        errors = {k:np.zeros((2,3)) for k in traces}
        template = audit.rows(0,0,[[0,0],[1,1]],traces,errors)[0]
        groups,cells,table = {},{},{}
        for p in range(2):
            panel = str(p)
            origins = [dict(source=600*p+i,start=i%90,slot=i%100,draw=i//100,
                            arms={k:dict(success=0,stop=50) for k in audit.null.BASES})
                       for i in range(600)]
            cells[panel] = origins
            table[panel] = dict(panel=panel,weight=0)
            groups[panel] = [dict(template,weight=w,**{k:x[k] for k in ("source","start","slot","draw")})
                             for w in audit.TRAIN for x in origins]
        # Keep all source and budget checks. Expensive resampling is covered by separate tests.
        with patch.object(audit.old,"compare",return_value={}):
            self.assertEqual(audit.score(groups["0"])["counts"][run.PRIMARY]["success"],1800)
            for group in (groups["0"][:-1],groups["0"][:-1]+[groups["0"][0]]):
                with self.assertRaises(ValueError):
                    audit.score(group)
        mock = dict(code="match",source="match",cells=cells)
        with patch.object(run,"sha",return_value="match"),patch.object(run.rgb,"verified",return_value=mock), \
                patch.object(audit.null.replay,"contrast",return_value=dict(interval=[1.,1.])):
            mock["panels"] = audit.null.report(cells,groups)
            values = audit.null_tests(groups,table)
            self.assertEqual(values["1"]["last"]["paired"][run.PRIMARY]["weight_p"],.25)
            wrong = copy.deepcopy(groups)
            wrong["1"][0]["draw"] += 1
            with self.assertRaises(ValueError):
                audit.null_tests(wrong,table)


if __name__=="__main__":
    unittest.main()

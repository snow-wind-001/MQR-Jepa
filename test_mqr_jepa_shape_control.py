"""Physical timing, source alignment and comparisons for the admitted image code."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_shape_control as audit

run = audit.run


def traces():
    x = {k:dict(first=np.zeros((2,5,10)),second=np.zeros((1,5,10)),prefix=np.zeros((27,2,11)),
                slots=np.array([1]),sent=np.zeros((2,50,2),np.float32),success=np.array([True,False]),
                stops=np.array([2,50])) for k in run.SPECS}
    entries = {k:dict(receipt=dict(calls=[dict(inputs="x",preceding="u",rgb="r",goal="g",calls={}),
                                           dict(inputs="z")])) for k in x}
    plans = {k:(np.zeros((2,5,192)),np.zeros((1,5,192))) for k in x}
    return x,entries,plans


class ShapeControlTest(unittest.TestCase):
    def test_heldout_cells_exclude_the_source_panel(self):
        table = {f"{w}.{p}.{i}":dict(weight=w,panel=p) for w in audit.TRAIN
                 for p in ("source","validation","replication") for i in range(6)}
        self.assertEqual(len(table),54)
        keys = audit.evaluation_cells(table)
        self.assertEqual(len(keys),36)
        self.assertFalse(any(".source." in k for k in keys))
        del table["42.validation.4"]
        with self.assertRaises(ValueError):
            audit.evaluation_cells(table)

    def test_first_call_and_control_count(self):
        _,entries,_ = traces()
        self.assertEqual(len(entries),12)
        self.assertEqual(len(run.MAIN),7)
        cell = dict(weight=42,origins=[[43,1],[99,20]],arms=entries)
        ref = copy.deepcopy(cell)
        ref["arms"]["intact"] = ref["arms"][run.PRIMARY]
        run.matched(cell,ref)
        entries["rotated_bounded"]["receipt"]["calls"][0]["goal"] = "other"
        with self.assertRaises(ValueError):
            run.matched(cell,ref)

    def test_prediction_must_precede_action_change(self):
        x,e,plans = traces()
        swap = run.PRIMARY+"_swap"
        x[swap]["first"][0,3] = 2.
        with patch.object(audit.previous,"SPECS",run.SPECS):
            with self.assertRaises(ValueError):
                audit.previous.causal(x,e,plans)
            plans[swap][0][0,2] = 1.
            audit.previous.causal(x,e,plans)
            x[swap]["first"][0,2] = 3.
            with self.assertRaises(ValueError):
                audit.previous.causal(x,e,plans)

    def test_comparison_requires_same_physical_start(self):
        row = dict(source=11,start=8,slot=3,draw=12,weight=42,arms={},pairs={})
        old = dict(row,arms={"bounded_ring":dict(success=1)})
        audit.append_old(row,"code_ring",old,4,.1)
        self.assertEqual(row["arms"]["code_ring"]["success"],1)
        old["source"] += 1
        with self.assertRaises(ValueError):
            audit.append_old(row,"code_ring",old,0,.0)

    def test_interaction_and_view_accounting(self):
        records = []
        spec = dict(models={"chosen":dict(buffers=31),"rotated":dict(buffers=37)})
        for w in audit.TRAIN:
            x,e,_ = traces()
            for k,v in x.items():
                v["success"][0] = k in ("bounded_ring", "rotated_bounded")
                v["stops"][0] = 2 if v["success"][0] else 50
                v["sent"][0,0,0] = float(v["success"][0])
            with patch.multiple(audit.previous,SPECS=run.SPECS,MECHANISMS=audit.MECHANISMS):
                empty = {k:np.zeros((2,3)) for k in run.SPECS}
                item = audit.previous.rows(w,0,[[11,8],[12,5]],x,empty)[0]
            for i in range(600):
                records.append(dict(item,source=i,slot=i%100,draw=i//100))
        with patch.object(audit,"compare",return_value={}), patch.object(audit.previous.replay,"contrast",return_value={}):
            result = audit.score(records,spec)
        self.assertEqual(result["interaction"]["net"],3600)
        self.assertEqual(result["counts"]["rotated_bounded"]["encoder_bytes"],37)
        self.assertEqual(result["counts"]["bounded_ring"]["encoder_bytes"],31)
        records[0]["source"] = 3
        with self.assertRaises(ValueError):
            audit.align_records(records,set(run.SPECS))


if __name__ == "__main__":
    unittest.main()

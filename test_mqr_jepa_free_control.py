"""Causal and source-pairing checks without a model, network, environment or GPU."""
from copy import deepcopy
import unittest

import numpy as np

from analysis import mqr_jepa_free_control as study


class TestNoReferenceControl(unittest.TestCase):
    def test_earliest_action_and_replan(self):
        z = {k:dict(first=np.zeros((2,5,10)),second=np.zeros((1,5,10)),prefix=np.zeros((27,2,3)),
                    slots=np.array([1])) for k in study.SPECS}
        entries = {k:dict(receipt=dict(calls=[{},dict(inputs="same")])) for k in z}
        for name,n in (("swap",3),("reset",2),("current",1),("plain_hold",1),("off",1)):
            x = deepcopy(z)
            x[name]["first"][:,n] = 2.
            x[name]["prefix"][2+5*n] = 3.
            study.causal(x,entries)
            x[name]["second"][:,n-1] = 1.
            with self.assertRaises(ValueError):
                study.causal(x,entries)
            x[name]["second"] *= 0.
            x[name]["prefix"][1+5*n] = 1.
            with self.assertRaises(ValueError):
                study.causal(x,entries)

    def test_two_references_and_one_family(self):
        self.assertEqual(len(study.SPECS),8)
        self.assertEqual(len(study.run.TESTS),6)
        self.assertNotIn((study.RING,study.PLAIN),study.run.TESTS)
        entries = {k:dict(receipt=dict(calls=[dict(inputs="i",rgb="r",preceding=0,goal=0,calls=5)]))
                   for k in study.SPECS}
        cell = dict(origins=[[33,42]],weight=42,arms=entries)
        prior = deepcopy(cell)
        study.run.matched(cell,prior)
        prior["arms"][study.PLAIN]["changed"] = True
        with self.assertRaises(ValueError):
            study.run.matched(cell,prior)

    def test_scores_require_effect_and_native_completion(self):
        rows = [dict(source=n,start=22,weight=w,draw=n//100,slot=n%100,
                     arms={k:dict(success=0,stop=50,sent="a") for k in study.SPECS},
                     effects={k+"-"+v:[0,0.] for k,v in study.PAIRS})
                for w in study.TRAIN for n in range(600)]
        rows[0]["arms"]["swap"]["success"]=1
        with self.assertRaises(ValueError):
            study.score(rows)
        rows[0]["arms"]["swap"]["sent"]="b"
        diff=rows[0]["effects"][study.RING+"-swap"]
        diff[:]=[15,1.]
        with self.assertRaises(ValueError):
            study.score(rows)
        diff[0]=16
        self.assertEqual(study.score(rows)["comparisons"][study.RING+"-swap"]["lost"],1)
        rows[0]["arms"]["reset"]["stop"]=49
        with self.assertRaises(ValueError):
            study.score(rows)


if __name__=="__main__":
    unittest.main()

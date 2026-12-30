"""Offline contracts for the additional PushT comparison and matched source tests."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from analysis import mqr_jepa_predictor_confirmation as audit
from experiments import mqr_jepa_predictor_confirmation as study


class TestConfirmation(unittest.TestCase):
    def test_allocations_are_predeclared_and_disjoint(self):
        all_draws = study.sources.DRAWS
        self.assertEqual(study.DRAWS, all_draws[12:36])
        self.assertEqual(len({d+i for d in all_draws for i in range(100)}),4800)
        self.assertEqual(len(study.ARMS),9)
        self.assertEqual(study.PRIMARY,"multi_ring")
        with self.assertRaises(ValueError):
            study.directory("pilot",Path("/tmp/unsupported"))
        with self.assertRaises(ValueError):
            study.directory("novel",study.HOME/"cache/probe")

    def test_same_source_can_occur_twice_but_is_one_cluster(self):
        effects = np.tile([1,1,-1.],(3,1))
        x = audit.clustered(effects,np.array([23,23,91]))
        self.assertEqual((x["origins"],x["occurrences"]),(2,3))
        self.assertEqual(x["source_mean"],0.)
        self.assertEqual(x["mean"],1./3)
        self.assertEqual(x["p"],.25)
        self.assertEqual(x["interval"],[-1.,1.])
        with self.assertRaises(ValueError):
            audit.clustered(effects[:2],np.arange(3))
        with self.assertRaises(ValueError):
            audit.clustered(effects,np.arange(4))

    def test_null_and_holm(self):
        zero = audit.clustered(np.zeros((3,6)),np.arange(6))
        self.assertEqual(zero["p"],1.)
        self.assertEqual(zero["interval"],[0.,0.])
        values = audit.holm(dict(d=.5,b=.02,c=.021,a=.009))
        np.testing.assert_allclose([values[k] for k in "abcd"],[.036,.06,.06,.5])
        with self.assertRaises(ValueError):
            audit.holm({"corrupted":float("nan")})

    def test_grid_does_not_silently_drop_or_duplicate_episodes(self):
        spec = dict(weights=[0,42,3072],draws=[7,8],n=2,inputs={str(d):dict(starts=[[d,0],[d+2,3]])
                                                            for d in (7,8)})
        rows = [dict(weight=w,draw=d,slot=j,source=e,start=t,arms=dict.fromkeys(study.ARMS))
                for w in spec["weights"] for d in spec["draws"]
                for j,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])]
        self.assertEqual(audit.verify_grid(rows[::-1],spec),rows)
        for extraneous in ([], [rows[0]], [rows[-1],rows[-1]]):
            with self.assertRaises(ValueError):
                audit.verify_grid(rows[:-1]+extraneous,spec)
        partial = deepcopy(rows)
        partial[-1]["arms"].pop(study.PRIMARY)
        with self.assertRaises(ValueError):
            audit.verify_grid(partial,spec)

    def test_control_off_and_matched_first_prefix(self):
        first = np.zeros((3,5,10),dtype=np.float32)
        x = dict(first=first,prefix=np.zeros((27,3,10)),slots=np.array([0,1,2]))
        previous = {"frozen":x,study.PRIMARY:x}
        route = dict(calls=[dict(inputs=dict(test=7))])
        rows = {k:dict(receipt=route) for k in previous}
        for name in ("multi_ring_reset","multi_ring_swap","multi_ring_off"):
            study.validate_execution(name,x,route,previous,rows)
            data = deepcopy(x)
            data["first"][2,1] = 4.
            with self.assertRaises(ValueError):
                study.validate_execution(name,data,route,previous,rows)
        early = deepcopy(x)
        early["first"][:,2] = 1.
        study.validate_execution("multi_ring_reset",early,route,previous,rows)
        with self.assertRaises(ValueError):
            study.validate_execution("multi_ring_swap",early,route,previous,rows)

    def test_statistics_count_frozen_weight_only_once(self):
        entries = [[95,0],[95,5],[83,2]]
        spec = dict(group="published",weights=[0,42,3072],draws=[7],origins=2,n=3,
                    inputs={"7":dict(starts=entries)})
        rows = []
        for w in spec["weights"]:
            for j,(s,t) in enumerate(entries):
                arms = {}
                for k in study.ARMS:
                    changes = k == study.PRIMARY and j != 2
                    arms[k] = dict(stop=12 if changes else 50,success=int(changes),issued=str(changes),
                                   first=6 if changes else 0,first_to_primary=6 if j != 2 and not changes else 0)
                rows.append(dict(weight=w,draw=7,slot=j,source=s,start=t,arms=arms))
        out = audit.score(rows,spec)
        row = out["comparisons"]["frozen"][study.PRIMARY]
        self.assertEqual(row["rescued"],6)
        self.assertEqual(row["harmed"],0)
        self.assertEqual(row["contrast"]["source_mean"],.5)
        self.assertEqual(row["early"],6)
        self.assertEqual(len(out["structural_holm"]),6)
        self.assertIsNone(out["consistent"])


if __name__ == "__main__":
    unittest.main()

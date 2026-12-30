"""Paired effects and intervention timing for the fixed-prefix PushT panels."""
from copy import deepcopy
import unittest

import numpy as np

from analysis import mqr_jepa_patch_replan as audit
from experiments import mqr_jepa_patch_replan as trial


def sample() -> tuple:
    spec = dict(group="novel",weights=list(trial.TRAIN),draws=[1,2],n=2,origins=3,
                inputs={"1":dict(starts=[[4,1],[5,2]]),"2":dict(starts=[[4,3],[6,1]])})
    rows = []
    for weight in spec["weights"]:
        for draw in spec["draws"]:
            for i,(origin,t) in enumerate(spec["inputs"][str(draw)]["starts"]):
                arms = {}
                for method,mode in trial.METHODS.items():
                    active = mode=="late" and i==0
                    arms[method] = dict(stop=32 if active else 50,success=int(active),issued=str(active),
                                        first=26 if active else 0,first_to_primary=26 if not active and i==0 else 0,
                                        clipped=False,live_clipped=False,missing=False)
                rows.append(dict(source=origin,start=t,weight=weight,draw=draw,slot=i,arms=arms))
    return rows,spec


class ReplanTests(unittest.TestCase):
    def test_repeat_units(self):
        rows,spec = sample()
        report = audit.score(rows[::-1],spec)
        primary = report["comparisons"]["frozen"][trial.PRIMARY]
        self.assertEqual(primary["halves"],[3,3])
        self.assertEqual(primary["source_signs"]["wins"],1)
        self.assertEqual(primary["source_signs"]["origins"],3)
        self.assertEqual(primary["contrast"]["net"],[2,2,2])
        self.assertEqual(primary["contrast"]["mean"],.5)
        self.assertEqual(primary["contrast"]["p"],.25)
        self.assertAlmostEqual(primary["contrast"]["source_mean"],1/3)
        self.assertEqual(report["comparisons"][trial.PRIMARY]["frozen"]["lost"],6)

    def test_missing_or_substituted_source(self):
        rows,spec = sample()
        for data in (rows[1:], rows[:-1]+rows[:1], rows+rows[:1]):
            with self.assertRaises(ValueError):
                audit.ordered(data,spec)
        rows[0]["source"] += 1
        with self.assertRaises(ValueError):
            audit.ordered(rows,spec)

    def test_reject_early_or_invisible_edit(self):
        for key,x in (("first",25),("first",33),("issued","False"),("stop",25)):
            rows,spec = sample()
            rows[0]["arms"][trial.PRIMARY][key] = x
            with self.assertRaises(ValueError):
                audit.score(rows,spec)

    def test_hidden_work_in_original_plan(self):
        old = dict(rgb="a",goal="b",preceding="c",plan="d",inputs={},calls={})
        current = dict(old,issued=old["preceding"])
        trial.check_calls([current],[old])
        for key in ("rgb","goal","issued","plan","inputs","calls"):
            with self.assertRaises(ValueError):
                trial.check_calls([{**current,key:"other"}],[old])

    def test_positive_halves_required(self):
        rows,spec = sample()
        report = audit.score(rows,spec)
        report.update(weights_and_interval=True)
        pair = dict(published=report,novel=deepcopy(report))
        self.assertTrue(audit.decision(pair)["repeat"])
        pair["novel"]["both_halves"] = False
        self.assertFalse(audit.decision(pair)["repeat"])

    def test_undeclared_inputs_never_open(self):
        for key in ("reserve","pilot","unseen","all",""):
            with self.assertRaises(ValueError):
                trial.audited(key)
        x = np.array([[0.,0.],[1.,2.]])
        fact = dict(action_statistics_sha256=trial.digest(x))
        cfg = trial.scaler(fact,dict(scale=x.tolist()))
        self.assertTrue(np.array_equal(cfg.scale_,x[1]))
        with self.assertRaises(ValueError):
            trial.scaler(fact,dict(scale=(2*x).tolist()))


if __name__=="__main__":
    unittest.main()

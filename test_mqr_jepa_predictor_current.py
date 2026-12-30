"""Exercise the current-only comparison and the independent consistency gates."""
from unittest.mock import patch
import unittest

import numpy as np

from analysis import mqr_jepa_predictor_current as current

audit, study = current.audit, current.study


class TestImmediate(unittest.TestCase):
    def test_readout_uses_the_same_trained_weights(self):
        ref = study.forecast.VARIANTS[study.PRIMARY]
        arm = study.forecast.VARIANTS[current.NAME]
        self.assertEqual(arm.trained, ref.trained)
        self.assertEqual(arm.intervention, "current")

    def test_preceding_equal_input_at_replan(self):
        def rollout():
            return dict(first=np.zeros((3,5,10)),prefix=np.zeros((27,3,10)),second=np.zeros((2,5,10)),
                        slots=np.array([0,2]))
        observed = dict(calls=[dict(inputs=k) for k in (12,13)])
        previous = {k:rollout() for k in ("frozen",study.PRIMARY)}
        rows = {k:dict(receipt=observed) for k in previous}
        x = rollout()
        x["second"][0,1] = -1.
        with self.assertRaises(ValueError):
            study.validate_execution("multi_ring_reset",x,observed,previous,rows)
        study.validate_execution("multi_ring_reset",x,dict(calls=[dict(inputs=k) for k in (12,14)]),
                                 previous,rows)

    def test_comparison_counts_and_early_intervention(self):
        frozen = dict(sent=np.zeros((3,50,2)),stops=np.full(3,50),success=np.array([1,0,1]))
        active = dict(sent=frozen["sent"].copy(),stops=frozen["stops"],success=np.array([0,1,1]))
        active["sent"][:2,5] = 1.
        pairs = dict.fromkeys(current.BASE,frozen)
        x = current.compare(pairs,active)
        self.assertEqual(x["frozen"]["net"],[1,-1,0])
        self.assertEqual(x["frozen"]["large"],2)
        active["sent"][2,4] = 1.
        with self.assertRaises(ValueError):
            current.compare(pairs,active)

    def test_thresholds_are_strict(self):
        draws = range(24)
        facts = {str(d):dict(starts=[[100*d+i,0] for i in range(100)]) for d in draws}
        spec = dict(weights=study.TRAIN,draws=list(draws),n=100,inputs=facts,origins=2400,group="novel")
        rows = []
        for w in study.TRAIN:
            for d in draws:
                for j,(s,t) in enumerate(facts[str(d)]["starts"]):
                    rows.append(dict(source=s,start=t,draw=d,weight=w,slot=j))
        def evaluate(enabled, lower):
            for r in rows:
                active = enabled(r)
                win = dict(stop=9,success=1,issued="x",first=6,first_to_primary=0)
                off = dict(stop=50,success=0,issued="y",first=0,first_to_primary=6*active)
                r["arms"] = {k:win if active and k == study.PRIMARY else off for k in study.ARMS}
            def conditional(x, origins):
                return dict(mean=float(x.mean()),net=x.sum(1).tolist(),p=.25,interval=[lower,.9])
            with patch.object(audit,"clustered",conditional):
                return audit.score(rows,spec)["consistent"]
        self.assertTrue(evaluate(lambda r:True,.01))
        self.assertFalse(evaluate(lambda r:True,0.))
        self.assertFalse(evaluate(lambda r:r["weight"] != 42,.01))
        self.assertFalse(evaluate(lambda r:r["draw"] < 12,.01))


if __name__ == "__main__":
    unittest.main()

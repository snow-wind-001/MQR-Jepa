"""Enforce time-of-effect and the branch-independent control reporting rules."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_credit_control as audit
from experiments import mqr_jepa_credit_control as run


class CreditControlTests(unittest.TestCase):
    def test_policy_count_and_interventions(self):
        self.assertEqual(len(run.ARMS),17)
        self.assertEqual(len(run.FAMILY),6)
        self.assertEqual(run.SPECS["ring_off"].trained,"ring")
        self.assertEqual(run.SPECS["ring_swap"].intervention,"swap")
        self.assertEqual(run.SPECS["stop_ring"].intervention,"keep")

    def test_prefix_early_action_and_changed_input(self):
        names = ("frozen","ring","ring_swap","ring_reset")
        x = {k:dict(first=np.zeros((3,5,10)),second=np.zeros((1,5,10)),slots=np.array([2]),
                    prefix=np.zeros((27,3,4))) for k in names}
        reports = {k:dict(receipt=dict(calls=[dict(inputs=1),dict(inputs=2)])) for k in names}
        x["ring_swap"]["first"][:,3] = 1.
        x["ring_reset"]["first"][:,2] = 1.
        for k in names:
            run.prefix(k,x,reports)
        x["ring_swap"]["second"][:,2] = 1.
        with self.assertRaises(ValueError):
            run.prefix("ring_swap",x,reports)
        reports["ring_swap"]["receipt"]["calls"][1]["inputs"] = 7
        run.prefix("ring_swap",x,reports)

    def test_shared_observations_are_necessary(self):
        old = dict(scale=[1],origins=[7],arms={k:k for k in ("frozen","ring","gru","instant")})
        grid = dict(scale=[1],origins=[7],arms={k:k.removeprefix("stop_") for k in run.ARMS})
        run.validate_baselines(grid,old)
        grid["arms"]["stop_ring"] = "different"
        with self.assertRaises(ValueError):
            run.validate_baselines(grid,old)

    def test_success_and_failure_at_last_step(self):
        def run_pair(n,s):
            return dict(sent=np.zeros((2,50,2)),stops=np.array([n,50]),success=np.array(s,dtype=bool))
        direct = run_pair(25,[True,False])
        ring = run_pair(50,[False,True])
        ring["sent"][:,6] = 1
        a = audit.rows(dict(frozen=direct,ring=ring),dict(frozen=np.zeros((2,3)),ring=np.zeros((2,3))),
                       [(2,6),(5,0)],dict(weight=0,draw=32))
        self.assertEqual([x["arms"]["ring"]["success"] for x in a],[0,1])
        self.assertEqual(a[0]["arms"]["ring"]["first"],7)

    def test_progression_needs_both_controls_on_each_panel(self):
        records = {p:[dict(source=j*600+i) for i in range(600)] for j,p in enumerate(run.PANELS)}
        def response(n):
            return dict(primary_minus={k:dict(net=n if k=="stop_ring" else 3,signs=dict(p=.02))
                                       for k in run.FAMILY})
        for net in (-1,0,1):
            with patch.object(audit,"score",side_effect=[response(1),response(net)]):
                out = audit.complete(records)
                self.assertEqual(len(out["holm"]),12)
                self.assertEqual(out["repeat"],net>0)


if __name__ == "__main__":
    unittest.main()

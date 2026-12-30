"""Causality and intervention tests for the split 25+25 waypoint comparison."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_waypoint_control as audit
from experiments import mqr_jepa_waypoint_control as run


class WaypointControlTests(unittest.TestCase):
    def test_full_factorial_and_radius(self):
        self.assertEqual(len(run.ARMS), 17)
        self.assertEqual(tuple(run.ARMS), audit.METHODS)
        rng = np.random.default_rng(173)
        u = rng.normal(size=(4, 5, 10)).astype(np.float32)
        m = np.full_like(u, .01)
        np.testing.assert_array_equal(run.amended(u, None), u)
        np.testing.assert_array_equal(run.amended(u, m), u+m)
        for bad in (m.astype(float), m[:3], m*20., m*np.nan):
            with self.assertRaises(ValueError):
                run.amended(u, bad)

    def test_no_call_on_empty_or_privileged_camera(self):
        with patch.object(run.fork, "observed") as observer:
            self.assertEqual(run.act(None, None, {}), (dict(inputs={}, calls={}), dict(proposal={})))
            with self.assertRaises(ValueError):
                run.act(None, None, dict(rgb=1, target=1, history=1, positions=1))
            observer.assert_not_called()

    def test_first_terminal_and_own_live_slot(self):
        u = np.array([np.full((5,10), i, np.float32) for i in (1,2,3)])
        pos = np.zeros((3,25,2), np.float64)
        first = dict(actions=u, hits=np.array([True,False,True]), stops=np.array([1,25,25]), positions=pos)
        base = dict(task="pusht", starts=[0,1,2], eval_seed=33)
        def execute(env, task, pair, draw, slot, a):
            np.testing.assert_array_equal(a[:25], slot+1)
            if slot == 1:
                np.testing.assert_array_equal(a[25:], 4)
            else:
                self.assertEqual(len(a), 25)
            return slot != 1, np.zeros(((1,50,25)[slot],2))
        with patch.object(run.prior, "initial", return_value=None), patch.object(run.prior,"execute",execute):
            row = run.execute(None, None, base, np.array([[0.,0.],[1.,1.]]), first, dict(slots=[1]),
                              dict(nominal=u[:1]*4))
        np.testing.assert_array_equal(row["stops"], [1,50,25])
        np.testing.assert_array_equal(row["sent"][0,1:], 0.)
        np.testing.assert_array_equal(row["sent"][2,25:], 0.)
        np.testing.assert_array_equal(row["sent"][1,25:], 4.)

    def test_prefix_proposal_join_does_not_admit_stopped_input(self):
        prefix = dict(log=dict(slots=[]), data=dict(camera={}, first={}))
        with self.assertRaises(ValueError):
            run.assemble(prefix, dict(log=dict(calls={"encoder":2}), data=dict(proposal={"nominal":1})))

    def test_interaction_differs_from_total(self):
        counts = dict(ring=[1,1,1], raw_ring=[0,0,1], none=[1,0,0], raw_none=[0,0,0])
        item = dict(starts=[[1,4],[2,6],[3,0]], summary={k:dict(hits=v) for k,v in counts.items()})
        result = audit.interaction({"x-s0-e0":item}, ["x"], [0])
        self.assertEqual(result["all"]["net"], 1)
        self.assertEqual(result["x"]["per_weight"], [1])
        self.assertEqual(result["x"]["p"], 1.)


if __name__ == "__main__":
    unittest.main()

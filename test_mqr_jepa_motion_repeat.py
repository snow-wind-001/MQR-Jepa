"""Paired control-denominator and temporal checks without downloaded trajectories."""
import copy
import unittest

from analysis import mqr_jepa_motion_repeat as audit
from experiments import mqr_jepa_motion_repeat as study


class Repeat(unittest.TestCase):
    def make(self):
        starts = [[20, 1], [20, 3], [10, 7]]
        spec = dict(n=3, origins=2, weights=list(audit.TRAIN), draws=[1], inputs={"1": dict(starts=starts)})
        rows = []
        for w in audit.TRAIN:
            for i, (e, t) in enumerate(starts):
                methods = {}
                for k in study.ARMS:
                    active = k not in ("frozen", "ring_off")
                    success = active and i == 0
                    methods[k] = dict(success=int(success), stop=21 if success else 50,
                                      first=6 if active else 0, first_to_primary=0 if active else 6,
                                      peak=.01 if active else 0., peak_to_primary=0. if active else .01,
                                      issued=str(active))
                rows.append(dict(weight=w, draw=1, slot=i, source=e, start=t, arms=methods))
        return rows, spec

    def test_source_cluster_and_initial_closure(self):
        rows, spec = self.make()
        summary = audit.score(rows, spec)
        self.assertEqual(len(summary["counts"]), 17)
        diff = summary["primary_minus"]["frozen"]
        self.assertEqual(diff["effects"]["origins"], 2)
        self.assertEqual(diff["effects"]["net"], [1., 1., 1.])
        self.assertEqual(summary["counts"]["ring"]["budget"]["solves"], 15)
        self.assertEqual(len(study.UPSTREAM), 7)

    def test_missing_and_wrong_stop(self):
        rows, spec = self.make()
        for mistake in ("missing", "slot", "stop", "action"):
            bad = copy.deepcopy(rows)
            if mistake == "missing":
                bad.pop()
            if mistake == "slot":
                bad[4]["slot"] = 2
            if mistake == "stop":
                bad[4]["arms"]["frozen"]["stop"] = 49
            if mistake == "action":
                bad[4]["arms"]["ring"]["first"] = 0
            with self.assertRaises(ValueError):
                audit.score(bad, spec)

    def test_measurement_eligibility(self):
        self.assertIn(study.PRIMARY, study.UPSTREAM)
        self.assertTrue(set(study.motion.COMPARISONS) <= set(study.UPSTREAM))
        self.assertTrue({"ring_reset", "ring_swap"} <= set(study.UPSTREAM))
        self.assertEqual(set(study.ARMS), set(study.FORECAST.MATCHED))

    def test_frozen_controller_has_no_patch_hook(self):
        trace = dict(initial_history_sha256="past",action_statistics_sha256="scale",
                     module_inputs=["a","b"],first_plan_executed_sha256="first",
                     all_actions_sha256="raw",live_steps=[3,26,50],
                     solver_calls=[dict(step=0,slots=[0,1,2]),dict(step=25,slots=[1,2])])
        ref = dict(trace=trace,episode_successes=[True,True,False],paired_reset="ok",starts=[[i,0] for i in range(3)])
        row = copy.deepcopy(ref)
        row.update(arm="frozen",success=row.pop("episode_successes"))
        study.compare_direct(row,ref)
        for change in (dict(revision={}),dict(path=[]),dict(all_actions_sha256="other")):
            broken = copy.deepcopy(row)
            broken["trace"].update(change)
            with self.assertRaises(ValueError):
                study.compare_direct(broken,ref)
        row["trace"]["solver_calls"][1]["slots"] = [1]
        ref["trace"] = row["trace"]
        with self.assertRaisesRegex(ValueError,"slots"):
            study.compare_direct(row,ref)


if __name__ == "__main__":
    unittest.main()

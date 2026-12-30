"""Ensure effect accounting excludes pending fits, inactive time and unmatched prior trajectories."""
import unittest

import numpy as np

from analysis import mqr_jepa_lattice_execution as audit
from experiments import mqr_jepa_lattice_execution as execute
from experiments import mqr_jepa_motor_lattice as study
from test_mqr_jepa_motor_stream import fake


class ExecutionTests(unittest.TestCase):
    def test_reject_permutation_of_two_histories_for_one_reset(self):
        key = ("k", "C")
        entries = [("mixed", 0), ("stable", 0)]
        with self.assertRaises(ValueError):
            execute.same_groups({key: entries}, {key: entries[::-1]})

    def test_observed_prefix_and_unique_command_suffix(self):
        data = fake(74, 50, .82)
        proposals, _ = study.submit(study.policies("cpu"), data, .73, "cpu")
        positions, sent, lookup = execute.dispatch(data, "C", [proposals, proposals])
        np.testing.assert_array_equal(lookup[0], lookup[1])
        self.assertEqual(len(set((i, u.tobytes()) for i, u in zip(positions, sent))), len(positions))
        for j, k in enumerate(study.ARMS):
            x = np.zeros((100, 50, 2), np.float32)
            x[:, :25] = data["first"]
            x[data["slots"], 25:] = proposals[k]
            ref = audit.sensor.response(x, "C")
            np.testing.assert_array_equal(ref[data["slots"]], sent[lookup[0, j, data["slots"]]])

    def test_usage_and_delayed_admission(self):
        banks = study.policies("cpu")
        context = audit.fresh()
        for stage, (channel, pole) in enumerate(zip("CABACB", (.82, 0., .35, 0., .82, .35))):
            data = fake(105+stage, 100, pole)
            arrays, events = study.submit(banks, data, .73, "cpu")
            route = arrays["route_lattice"]
            won = np.zeros((len(audit.METHODS), 100), int)
            both = np.zeros_like(won, bool)
            for j, k in enumerate(audit.ARMS):
                both[j] = (arrays["lattice"] != arrays[k]).any(axis=(1, 2))
            before = sum(e["changed"] for e in context["levels"].values())
            report, revisit, steps = audit.timed(events["lattice"], stage, context, channel, route, won, both,
                                                data["first"].astype(float)/.73, data["valid"])
            self.assertEqual(report["stable"]+report["temporary"], int((route != 0).sum()))
            self.assertEqual(report["reused"], sum(revisit[k]["changed"] for k in ("short", "history")))
            self.assertEqual(len(steps), 4)
            self.assertEqual(sum(e["changed"] for e in context["levels"].values())-before, both[audit.DROP].sum())
        self.assertTrue(context["levels"])
        self.assertTrue(any("first_sent" in e for e in context["levels"].values()))
        for e in context["levels"].values():
            if "first_sent" in e:
                self.assertGreaterEqual(e["first_sent"]-e["created"], 2)

    def test_revisit_requires_full_dormant_batch(self):
        def count(sleep, dormant_on_return):
            events = [dict(active=a, stable=[1], pending=[], temporary=[], versions=[1], poles=[])
                      for a in (1, 1, 0, 0)]
            winners = np.zeros((len(audit.METHODS), 100), int)
            changed = np.zeros_like(winners, dtype=bool)
            changed[audit.LATE] = changed[audit.ALT] = True
            c = audit.fresh()
            c.update(known={1}, heads={1: dict(depth=0)})
            for j, ch in enumerate("BAB"):
                route = np.ones(100, int)
                if j == 2 and dormant_on_return:
                    events[0]["active"] = 0
                if j == 1 and sleep:
                    route[-25:] = 0
                result, _, _ = audit.timed(events, j, c, ch, route, winners, changed,
                                           np.zeros((100, 25, 2)), np.ones(100, bool))
            return result["reused"]
        self.assertEqual(count(False, True), 0)
        self.assertEqual(count(True, False), 0)
        self.assertEqual(count(True, True), 25)


if __name__ == "__main__":
    unittest.main()

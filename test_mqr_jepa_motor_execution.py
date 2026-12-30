"""Synthetic physical bookkeeping, including versions and inactive windows."""
import importlib.util
import unittest

import numpy as np

from analysis import mqr_jepa_motor_execution as audit
from experiments import mqr_jepa_motor_execution as production
from test_mqr_jepa_motor_stream import fake


def choices(evidence):
    return {"slots": evidence["slots"],
            **{arm: evidence["direct" if arm == "direct" else "late"].copy()
               for arm in audit.METHODS}}


def info(active, versions, **extra):
    return dict(active=active, versions=versions, **extra)


class MotorExecutionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("stable_worldmodel"), "needs original E1 environment")
    def test_native_physics_with_synthetic_state_and_deliberate_corruption(self):
        class Serial:
            @staticmethod
            def map(function, values, chunksize):
                return map(function, values)

        start = np.array([150., 180., 340., 300., .3, 0., 0.])
        goal = start.copy()
        goal[0] += 100.
        inputs = [(start, start.copy()), (start, goal), (start, goal)]
        actions = np.zeros((3, 50, 2), np.float32)
        actions[1, 25:, 0] = .5
        values = production.execute(inputs, 3, Serial(), np.arange(3), actions, np.arange(3))
        self.assertEqual(values["stops"][0], 1)
        self.assertTrue(25 < values["stops"][1] < 50)
        np.testing.assert_array_equal(values["success"], [True, True, False])
        for i, t in enumerate(values["stops"]):
            args = (inputs[i], 3+i, values["sent"][i, :t], values["success"][i], values["trajectory"][i], False)
            self.assertIsNone(audit.replay(args))
            values["trajectory"][i, t+1, 0] += .00001
            with self.assertRaises(ValueError):
                audit.replay(args)

    def test_share_only_within_a_reset_and_full_response(self):
        visible = fake(4, 67, .4)
        a, b = choices(visible), choices(visible)
        b["ring1"][0, 24] += 1.
        pos, full, lookup = production.dispatch(visible, "D", [a, b])
        self.assertEqual(len(pos), 168)
        self.assertTrue((pos[lookup] == np.arange(100)).all())
        idx = audit.METHODS.index("ring1")
        self.assertEqual((lookup[0, idx] != lookup[1, idx]).sum(), 1)
        for j, branch in enumerate((a, b)):
            prefix = visible["first"][visible["slots"]]
            expected = audit.sensor.response(np.concatenate((prefix, branch["ring1"]), 1), "D")
            self.assertTrue(np.array_equal(full[lookup[j, idx, visible["slots"]]], expected))

    def test_censored_action_difference(self):
        u = np.zeros((2, 4, 25, 2))
        u[:, :, 5] = 1.
        mask = audit.differing(u, u[1]*0., np.array([[3, 4, 5, 6], [9, 0, 5, 2]]))
        np.testing.assert_array_equal(mask, [[0, 0, 0, 1], [1, 0, 0, 0]])
        with self.assertRaises(ValueError):
            audit.tally(np.ones_like(mask, dtype=int), mask)

    def test_requires_prior_use_and_actual_sleep_before_reuse(self):
        state = dict(kinds={}, use={}, sleep={})
        first = [info(0, [0], admit=[1, "ring3", -1]), info(1, [0, 1])]
        used = np.zeros(50, dtype=np.int64)
        used[-1] = 1
        actual = used == 1
        audit.used(first, "B", used, actual, actual, 0, state)
        idle = np.zeros(25, dtype=np.int64)
        false = idle > 1
        audit.used([info(1, [0, 1])], "C", idle, false, false, 2, state)
        revisit = [info(0, [0, 1])]
        y = idle+1
        old, ring = audit.used(revisit, "B", y, false, ~false, 3, state)
        self.assertFalse((old|ring).any())
        audit.used(revisit, "C", idle, false, false, 4, state)
        old, ring = audit.used(revisit, "B", y, ~false, np.arange(25) < 3, 5, state)
        self.assertFalse(old.any())
        self.assertEqual(ring.sum(), 3)
        _, ring = audit.used(revisit, "B", y, ~false, ~false, 6, state)
        self.assertFalse(ring.any())

    def test_do_not_count_version_with_same_condition_after_replacement(self):
        state = dict(kinds={1: "static"}, use={(1, "B"): 0}, sleep={(1, "C"): 1})
        idle = np.zeros(25, np.int64)
        no, yes = idle > 0, idle == 0
        audit.used([info(0, [0, 1], evict=1, admit=[2, "static", -1])], "C", idle, no, no, 2, state)
        old, ring = audit.used([info(0, [0, 2])], "B", idle+2, yes, yes, 3, state)
        self.assertFalse((old|ring).any())

    def test_identity_and_three_weight_floor(self):
        self.assertEqual(audit.tests([0, 0, 0]), 1.)
        self.assertEqual(audit.tests([2, 1, 4]), .25)
        self.assertEqual(audit.tests([-2, 1, 4]), .75)
        evidence = fake(12, 16, .35)
        plans = choices(evidence)
        pos, commands, index = production.dispatch(evidence, "A", [plans])
        stops = np.where(np.isin(pos, evidence["slots"]), 50, 12)
        commands[np.arange(50) >= stops[:, None]] = 0.
        data = dict(sent=commands, lookup=index, success=stops < 50, stops=stops)
        plans["route_dynamic"] = np.zeros(16, np.int64)
        plans["pred_dynamic"] = np.zeros((100, 2))
        log = [info(0, [0], history_bytes=800, pending_bytes=0, model_bytes=0, **{"next": 0}) for _ in range(4)]
        row = audit.outcomes(data, plans, dict(dynamic=log), evidence, .73, "A", 0, 0,
                             dict(kinds={}, use={}, sleep={}, labels={}))
        self.assertEqual(row["arms"]["dynamic"]["won"], 84)
        self.assertEqual(row["arms"]["direct"]["changed"], 16)
        self.assertEqual(audit.summarize([row]*6)["arms"]["late"]["won"], 504)


if __name__ == "__main__":
    unittest.main()

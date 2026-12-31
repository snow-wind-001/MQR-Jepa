"""The crossed doorway cannot be solved from one sensor, axis or time block."""
import unittest

import numpy as np

from analysis import mqr_jepa_door_interaction as audit

task = audit.task


class DoorInteractionTests(unittest.TestCase):
    def test_crossed_hidden_modes_balance_every_partial_key(self):
        cases, key = task.scenarios(3)
        labels = np.prod(key[:, 1:], 1) > 0
        actions = np.vstack([r.motors for r in cases])
        views = [c.start.tobytes() for c in cases for _ in range(2)]
        goals = [c.goal.tobytes() for c in cases for _ in range(2)]
        limits = audit.limitations(views, goals, actions, labels)
        self.assertEqual(len(limits), 16)
        self.assertEqual(set(limits.values()), {.5})
        full = [(a, b.tobytes()) for a, b in zip(views, actions)]
        self.assertEqual(audit.upper_bound(full, labels), 1.)

    def test_balanced_history_and_native_hits(self):
        cases, key = task.scenarios(1)
        with task.data.room.native.simulator("tworoom") as env:
            obs, logs = task.door.simulate(env, cases)
            repeated, hit, _, checks = audit.execute(env, cases, logs, key)
        for k, v in repeated.items():
            np.testing.assert_array_equal(v, obs[k])
        self.assertEqual(len(hit), 16)
        self.assertEqual(set(checks.values()), {.5})

    def test_leakage_can_break_the_bound(self):
        cases, key = task.scenarios(1)
        actions = np.vstack([r.motors for r in cases])
        result = key[:, 1:].prod(1) > 0
        observed = audit.limitations(result.tolist(), [0]*len(actions), actions, result)
        self.assertEqual(observed["camera"], 1.)


if __name__ == "__main__":
    unittest.main()

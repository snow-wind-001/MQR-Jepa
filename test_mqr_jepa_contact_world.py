"""Native vs upstream history constraints for equal and different first actions."""
from copy import deepcopy
import unittest

import numpy as np

from experiments import mqr_jepa_contact_world as world


class ContactWorldTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.arange(8, dtype=np.float32).reshape(4, 2)
        self.queue = dict(at=0, active=np.ones(4, bool), nominal=np.repeat(self.raw[:, None], 25, axis=1),
                          plan=np.ones((4, 25, 2), np.float32))
        self.r = dict(arm="frozen", starts=[[1, 0]],
                      trace=dict(initial_history_sha256="H", action_statistics_sha256="A",
                                 solver_calls=[1, 2], module_inputs=[3, 4], first_plan_executed_sha256="P",
                                 decisions=[1, 2]), paired_reset=dict(seeds=[5], physical_prefix=["X"]))

    def test_per_slot_controls_replace_only_active_rows(self):
        action = world.issue(self.raw, [0, 2], 24, self.queue)
        np.testing.assert_array_equal(action[[0, 2]], np.ones((2, 2)))
        np.testing.assert_array_equal(action[[1, 3]], self.raw[[1, 3]])
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            world.issue(self.raw, [2], 25, self.queue)
        self.queue["at"] = 25
        self.queue["active"][1] = False
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            world.issue(self.raw, [1], 26, self.queue)

    def test_reject_changed_queue_input(self):
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            world.issue(-self.raw, [0, 1], 5, self.queue)

    def test_allow_different_motion_after_contact(self):
        a = deepcopy(self.r)
        a["arm"] = "ring_both"
        a["paired_reset"]["physical_prefix"][0] = "Y"
        a["trace"]["solver_calls"][1] = 98
        a["trace"]["first_plan_executed_sha256"] = "Q"
        world.matching_opening(a, self.r)
        a["trace"]["solver_calls"][0] = 99
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            world.matching_opening(a, self.r)

    def test_reject_drift_with_identical_actions(self):
        a = deepcopy(self.r)
        a["arm"] = "late_second"
        world.matching_prefix(a, self.r)
        a["paired_reset"]["physical_prefix"][0] = "Y"
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            world.matching_prefix(a, self.r)


if __name__ == "__main__":
    unittest.main()

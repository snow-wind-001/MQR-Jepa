"""Pairing and input limits of the PushT training simulator, with synthetic arrays only."""
import unittest

import numpy as np

from analysis import mqr_jepa_intervention_physics as audit
from experiments import mqr_jepa_intervention_physics as run


class Interventions(unittest.TestCase):
    def test_command_and_reset_pairing(self):
        u = np.arange(800, dtype=np.float32).reshape(16, 25, 2)
        expected = run.twins.intervention(u)
        visited = []
        for i, k, source, action in audit.assignments(u):
            visited.append((i, k))
            np.testing.assert_array_equal(expected[i, k], action)
            np.testing.assert_array_equal(u[i, :5], action[:5])
            np.testing.assert_array_equal(u[i, 15:], action[15:])
            self.assertEqual(source, i if k < 2 else i ^ 1)
        self.assertEqual(len(set(visited)), 64)
        with self.assertRaises(ValueError):
            list(audit.assignments(u[:-1]))

    def test_only_complete_fit_slices(self):
        run.validate_block(4080, list(range(16)), False)
        run.validate_block(0, list(range(4)), True)
        for i, n, pilot in ((-16, 16, False), (4096, 16, False), (2, 16, False),
                            (16, 4, True), (0, 14, False), (0, 16, True)):
            with self.assertRaises(ValueError):
                run.validate_block(i, list(range(n)), pilot)

    def test_wrong_source_or_time_is_rejected(self):
        raw = dict(ep_offset={4: 0}, ep_len={4: 32}, episode_idx=np.full(32, 4), step_idx=np.arange(32),
                   state=np.arange(32), action=np.arange(64).reshape(-1, 2), pixels=np.arange(32))
        state, actions, _ = audit.inputs(raw, [(4, 3)])
        np.testing.assert_array_equal(state, [[3, 28]])
        np.testing.assert_array_equal(actions[0], raw["action"][3:28])
        raw["step_idx"][10] = 1
        with self.assertRaises(ValueError):
            audit.inputs(raw, [(4, 3)])
        with self.assertRaises(ValueError):
            audit.inputs(raw, [(4, 7)])


if __name__ == "__main__":
    unittest.main()

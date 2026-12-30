"""Hidden transfer is causal and is never an argument to the online learner."""
import unittest

import numpy as np

from analysis import mqr_jepa_motor_observation as audit
from experiments import mqr_jepa_motor_observation as trial


class MotorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = np.random.default_rng(1954).normal(size=(13, 50, 2)).astype(np.float32)

    def test_clipped_history_does_not_change_executed_prefix(self) -> None:
        for name in trial.CHANNELS:
            y = trial.actuator(self.x, name)
            np.testing.assert_array_equal(y, audit.response(self.x, name))
            np.testing.assert_array_equal(y[:, :25], trial.actuator(self.x[:, :25], name))
            for ids in ([0, 2, 5, 11], [], [12]):
                slots = np.asarray(ids, dtype=np.int64)
                tail = trial.suffix(self.x[:, :25], slots, self.x[slots, 25:], name)
                np.testing.assert_array_equal(tail, y[slots, 25:])

    def test_a_is_identity_and_does_not_alias_data(self) -> None:
        y = trial.actuator(self.x, "A")
        self.assertTrue(np.array_equal(self.x, y))
        self.assertFalse(np.shares_memory(y, self.x))

    def test_two_different_histories_reach_same_steady_state(self) -> None:
        x = np.ones((1, 160, 2), np.float32)
        a, b = (trial.actuator(x, name) for name in ("B", "C"))
        self.assertLess(float(np.linalg.norm(b[:, 0])), float(np.linalg.norm(a[:, 0])))
        np.testing.assert_array_equal(a[:, -1], b[:, -1])

    def test_delivery_keeps_pending_movement_without_new_command(self) -> None:
        x = self.x.copy()
        x[:, 25:] = 0.
        for name in ("B", "C", "D"):
            response = trial.actuator(x, name)
            self.assertGreater(np.linalg.norm(response[:, 25]), 0.)
            np.testing.assert_allclose(response[:, 25], trial.CHANNELS[name][0]*response[:, 24], rtol=2.e-7)

    def test_no_privileged_information_in_learner_inputs(self) -> None:
        rgb = np.ones((13, 2, 9))
        y = rgb.copy()
        y[:, 0, :2] += 5
        y[2, 0, 7] = 0
        first = dict(cls_late=rgb)
        live = dict(cls_late=y, slots=np.arange(13), private="C")
        info = trial.visible(first, self.x[:, :5], self.x[:, :25], live, self.x[:, 25:], self.x[:, 25:])
        self.assertEqual(set(info), {"prior", "first", "slots", "delta", "valid", "late", "direct"})
        self.assertFalse(info["valid"][2])
        self.assertTrue((info["delta"][2] == 0).all())
        self.assertTrue((info["delta"][0] == 5).all())

    def test_reject_out_of_order_or_unknown(self) -> None:
        with self.assertRaises(ValueError):
            trial.suffix(self.x[:, :25], np.array([1, 0]), self.x[:2, 25:], "A")
        with self.assertRaises(ValueError):
            trial.actuator(self.x, "oracle")


if __name__ == "__main__":
    unittest.main()

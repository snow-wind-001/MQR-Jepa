"""CPU checks for lateral drive calibration on a frozen P1 controller."""
from copy import copy
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_action_skills as run


class DriveFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73)
            model = run.p1.BidirectionalMQRJEPAWorldModel(run.p1.RouteAP1Config())
        cls.model = model.cpu().eval().requires_grad_(False)
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        cls.episodes = [run.f.episode(env, 18101, name, i, split="support")
                        for i, name in enumerate(("nominal", "heavy_sticky"))]
        cls.phase = run.Head("phase", (-.3, .8, .1, .3, .2, -.1, .1, .2))

    def test_default_and_positive_signs_match_all_fields(self):
        heads = [run.BASE, self.phase]
        default = run.execute(self.model, self.episodes, heads)
        for sign in (None, np.ones(2)):
            with self.subTest(sign=sign):
                result = run.execute(self.model, self.episodes, heads, lateral_sign=sign)
                self.assertEqual(default.keys(), result.keys())
                for k, values in default.items():
                    np.testing.assert_array_equal(result[k], values)

    def test_reject_invalid_signs_and_broadcasts(self):
        for sign in (np.array(1.), np.ones(1), np.ones(3), np.ones((2, 1)),
                     np.array([1., 0.]), np.array([.5, -1.]), np.array([1., np.nan])):
            with self.subTest(sign=sign), self.assertRaises(ValueError):
                run.execute(self.model, self.episodes, [run.BASE] * 2, lateral_sign=sign)

    def test_reverse_drive_preserves_rollout_and_hashes_physical_commands(self):
        # Reverse probe commands along with the drive so the observed prefix stays valid.
        forward = self.episodes[1]
        reverse = copy(forward)
        reverse.env_params = dict(forward.env_params, gear_ratio_y=-1.)
        reverse.hist_actions = forward.hist_actions.copy()
        reverse.hist_actions[:, 1] *= -1
        advance = run.f.advance
        traces = {}
        feedback = []
        step = self.model.step_online_rings

        def record_feedback(obs, prev, state):
            feedback.append(np.asarray(prev).copy())
            return step(obs, prev, state)

        def record_step(env, action):
            command = action.copy()
            result = advance(env, action)
            traces.setdefault(env, []).append((command, result[0].copy()))
            return result

        def rollout(ep, signs):
            traces.clear()
            feedback.clear()
            with patch.object(run.f, "advance", side_effect=record_step), \
                    patch.object(self.model, "step_online_rings", side_effect=record_feedback):
                result = run.execute(self.model, [self.episodes[0], ep], [run.BASE, self.phase],
                                     lateral_sign=signs)
            self.assertEqual(len(traces), 2)
            trace = list(traces.values())[1]
            self.assertEqual(len(trace), result["steps"][1])
            commands = np.stack([a for a, _ in trace])
            states = np.stack([s for _, s in trace])
            self.assertEqual(result["commands"][1], sha256(commands.tobytes()).hexdigest())
            return result, commands, states, np.stack(feedback)

        # Keep each episode in the same batch row to compare exact CPU float32 traces.
        ref, commands, states, history = rollout(forward, None)
        result, sent, observed, calibrated = rollout(reverse, np.array([1., -1.]))
        for name in ("success", "collision", "utility", "steps"):
            np.testing.assert_array_equal(result[name], ref[name])
        self.assertEqual(result["commands"][0], ref["commands"][0])
        self.assertGreater(len(commands), 1)
        self.assertTrue(np.any(commands[:, 1] != 0.))
        expected = commands.copy()
        expected[:, 1] *= -1
        np.testing.assert_array_equal(sent, expected)
        self.assertEqual(result["commands"][1], sha256(expected.tobytes()).hexdigest())
        np.testing.assert_array_equal(observed, states)
        # Verify canonical feedback directly even if the random MPC ignores its history.
        np.testing.assert_array_equal(calibrated, history)
        prev = np.vstack((np.zeros(2), forward.hist_actions, commands[:-1]))
        np.testing.assert_array_equal(calibrated[:len(prev), 1], prev)
        np.testing.assert_array_equal(reverse.hist_actions, forward.hist_actions * [1., -1.])


if __name__ == "__main__":
    unittest.main()

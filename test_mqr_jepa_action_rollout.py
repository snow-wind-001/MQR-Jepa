"""CPU integration checks for the learned PushCube command residuals."""
from copy import copy
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_action_skills as run


class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73)
            model = run.p1.BidirectionalMQRJEPAWorldModel(run.p1.RouteAP1Config())
        cls.model = model.cpu().eval().requires_grad_(False)
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        cls.episodes = [run.f.episode(env, 18101, setting, i, split="support")
                        for i, setting in enumerate(("nominal", "slippery_light"))]

    def test_probe_keys_use_only_ten_real_transitions(self):
        # Expose no expert trajectory, goal, metadata or physical parameters.
        limited = [SimpleNamespace(obs_seq=e.obs_seq.copy(), hist_actions=e.hist_actions.copy())
                   for e in self.episodes]
        for e in limited:
            e.obs_seq[11:] = np.nan
            e.hist_actions[10:] = np.nan
        obs = np.stack([e.obs_seq[:11] for e in limited])
        actions = np.stack([e.hist_actions[:10] for e in limited])
        errors = run.innovations(self.model, obs, actions)
        altered = obs.copy()
        altered[:, 10, 0] += .5
        later = run.innovations(self.model, altered, actions)
        np.testing.assert_array_equal(later[:, :-1], errors[:, :-1])
        self.assertGreater(np.linalg.norm(later[:, -1] - errors[:, -1]), 1e-5)
        for mode in ("ring", "mean", "last"):
            key = run.keys(self.model, limited, mode)
            np.testing.assert_array_equal(key, run.signature(errors, mode))
            np.testing.assert_array_equal(key, run.keys(self.model, self.episodes, mode))
        with self.assertRaises(ValueError):
            run.innovations(self.model, obs[:, :-1], actions)
        with self.assertRaises(ValueError):
            run.innovations(self.model, obs, actions[:, 1:])

    def test_terminal_reward_uses_goal_gap_and_capped_cube_speed(self):
        obs = np.full((3, 16), 15.)
        obs[:, 10:12] = [[0., 0.], [.3, .4], [-3., 4.]]
        obs[:, 6:8] = [[0., 0.], [-.4, .3], [0., 7.]]
        value = run.utility(np.array([1, 0, 0], bool), np.array([0, 0, 1], bool), obs)
        np.testing.assert_allclose(value, [2., -.5-.12, -1.-5.-.48], atol=1.e-12, rtol=0.)

    def test_outcomes_preserve_start_identity_and_reject_duplicate_geometry(self):
        outcome = dict(success=[True, False], collision=[False, True])
        rows = run.outcomes(self.episodes, outcome)
        self.assertEqual(rows, {run.f.start_id(self.episodes[0]): (True, False),
                                run.f.start_id(self.episodes[1]): (False, True)})
        with self.assertRaises(ValueError):
            run.outcomes(self.episodes[:1], outcome)
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        shifted = run.f.episode(env, 18101, "heavy_sticky", 0, split="support")
        with self.assertRaisesRegex(ValueError, "Duplicate geometry"):
            run.outcomes([self.episodes[0], shifted], outcome)

    def test_base_matches_original_p1_step_for_step_without_expert(self):
        env = run.p1.PushCubeV4Env(run.p1.make_p1_env_config())
        ep = self.episodes[0]
        record, ref = run.p1.rollout_closed_loop_episode(env, self.model, ep)
        # Provide only simulator reset inputs, observed prefix and public goal.
        fields = ("goal_xy", "init_qpos", "init_qvel", "env_params", "obs_seq", "hist_actions", "goal_obs")
        sparse = SimpleNamespace(**{k: getattr(ep, k) for k in fields})
        with patch.object(run.p1.PushCubeV4Env, "expert_action", side_effect=AssertionError):
            result = run.execute(self.model, [sparse], [run.BASE])
        self.assertEqual(result["commands"][0], sha256(ref["actions"].tobytes()).hexdigest())
        self.assertEqual(result["steps"][0], ref["steps"])
        self.assertEqual(result["success"][0], ref["success"])
        self.assertEqual(result["collision"][0], ref["collided"])
        expected = run.utility(result["success"], result["collision"], record.obs_seq[-1:])
        np.testing.assert_allclose(result["utility"], expected, atol=1.e-7)

    def test_mask_changes_only_execution_and_preserves_route(self):
        eps = self.episodes
        keys = tuple(map(tuple, run.keys(self.model, eps, "ring").tolist()))
        head = run.Head("static", (-1., -.5, 0., 0.))
        bank = run.Library(keys, (run.BASE, head))
        before = bank.pack()
        ref = run.execute(self.model, eps, [run.BASE, run.BASE])
        # Erase both expert navigation arrays and the first desired command.
        erased = [copy(e) for e in eps]
        for e in erased:
            for field in ("nav_actions", "nav_obs", "first_action_target"):
                setattr(e, field, np.full_like(getattr(e, field), np.nan))
        with patch.object(run.p1.PushCubeV4Env, "expert_action", side_effect=AssertionError):
            live, routes = run.routed(self.model, bank, erased)
            masked, after = run.routed(self.model, bank, erased, mask=1)
        np.testing.assert_array_equal(routes, [0, 1])
        np.testing.assert_array_equal(routes, after)
        for name, values in ref.items():
            np.testing.assert_array_equal(masked[name], values)
            self.assertEqual(live[name][0], values[0])
        self.assertEqual(run.paired(ref, live)["changed"], 1)
        self.assertEqual(before, bank.pack())

    def test_terminated_rows_receive_no_further_commands(self):
        calls = {}
        obs = np.zeros(16, np.float32)

        def step(env, action):
            calls.setdefault(env, []).append(action.copy())
            if env is next(iter(calls)):
                return obs, False, True
            return obs, len(calls[env]) == 2, False

        with patch.object(run.f, "advance", side_effect=step):
            result = run.execute(self.model, self.episodes, [run.BASE] * 2)
        np.testing.assert_array_equal(result["steps"], [1, 2])
        np.testing.assert_array_equal(result["utility"], [-1., 2.])
        self.assertEqual([len(actions) for actions in calls.values()], [1, 2])
        for digest, commands in zip(result["commands"], calls.values(), strict=True):
            self.assertEqual(digest, sha256(np.stack(commands).tobytes()).hexdigest())

    def test_support_feedback_is_paired_and_isolated_by_head_family(self):
        learners = [run.Search(mode, 907) for mode in run.MODES]
        expected, calls = {}, []
        support = list(range(8))

        def execute(model, eps, proposals):
            i = len(calls) * 4
            self.assertEqual(eps, support[i:i+4] * 3)
            rewards = np.array([[0., 1., 2., 3.], [3., 2., 1., 0.], [0., 0., 0., 0.]])
            for j, learner in enumerate(learners):
                self.assertEqual(learner.propose(4), proposals[4*j:4*(j+1)])
                expected[learner.mode] = learner.update(rewards[j])
            calls.append(i)
            return dict(success=np.zeros(12, bool), collision=np.zeros(12, bool),
                        utility=rewards.ravel(), steps=np.ones(12, int))

        with patch.object(run, "BATCH", 4), patch.object(run, "ROUNDS", 2), \
                patch.object(run, "execute", side_effect=execute):
            learned, trace = run.fit(self.model, support, 907)
            with self.assertRaises(ValueError):
                run.fit(self.model, support[:-1], 907)
        self.assertEqual(learned, expected)
        self.assertEqual(calls, [0, 4])
        self.assertEqual(trace, [{name: [0, 0, 4] for name in run.MODES}] * 2)


if __name__ == "__main__":
    unittest.main()

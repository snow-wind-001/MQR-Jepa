"""Run the synchronous Reacher adapter on fake slots, with no simulator or checkpoint."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from mqr.jepa import lewm_reacher as runtime
from mqr.jepa.coast import cancel_impulse


class FakeRecorder:
    def reset(self) -> None:
        self.calls = 0

    def take(self, n: int) -> runtime.ElitePlan:
        return runtime.ElitePlan(torch.ones(n, 5, 192), torch.zeros(n, 5, 10))


class FakePolicy:
    def __init__(self, recorder):
        self.recorder = recorder

    def set_env(self, env):
        self.n = env.num_envs

    def get_action(self, info):
        if "pixels" in info:
            assert set(info) == {"pixels", "goal", "terminated", "action"}
            assert not info["action"].any()
            self.recorder.calls += 30*int((~info["terminated"]).sum())
        else:
            assert set(info) == {"terminated"}
        y = np.full((self.n, 2), .2, np.float32)
        y[info["terminated"]] = np.nan
        return y


class Live(unittest.TestCase):
    def test_dispatched_command_matches_whole_queue(self) -> None:
        g = np.random.default_rng(19)
        u = g.standard_normal((80, 25, 2)).astype("f")
        p = g.standard_normal((80, 2))
        ref = cancel_impulse(u, p)
        for i in range(5):
            np.testing.assert_array_equal(runtime.corrected(u[:, i], p), ref[:, i])
        self.assertLessEqual(np.linalg.norm(u[:, 0]-ref[:, 0], axis=1).max(), .120001)

    def test_no_unexecuted_commands_or_camera_reads(self) -> None:
        rec = FakeRecorder()
        actor = runtime.MomentumPolicy(FakePolicy(rec), rec)
        env = SimpleNamespace(num_envs=3)
        actor.set_env(env)
        frames = np.zeros((3, 1, 224, 224, 3), np.uint8)
        frames[:, :, 100:117, 120:138, 0] = 235
        for t in range(50):
            obs = dict(terminated=np.array([t >= 9, False, t >= 27]), action=np.full((3, 2), np.nan),
                       state=object(), goal_state=object())
            if t in (0, 25):
                obs.update(pixels=frames, goal=frames)
            action = actor.get_action(obs)
            if 25 <= t < 30:
                self.assertFalse(np.all(action[1] == .2))
            else:
                self.assertTrue(np.all(action[1] == .2))
        self.assertEqual(rec.calls, 150)
        self.assertFalse(actor.history[0, 9:].any())
        self.assertFalse(actor.equivalent[0].any())
        self.assertIsNone(actor._first)
        with self.assertRaises(RuntimeError):
            actor.get_action({})
        actor.set_env(env)
        self.assertFalse(actor.history.any())
        self.assertFalse(actor.equivalent.any())

    def test_missing_measurement_falls_back_per_row(self) -> None:
        g = np.random.default_rng(132)
        obs = (np.array([.1, -.3]), np.array([True, False]))
        a = g.standard_normal((2, 25, 2)).astype("f")
        first = FakeRecorder().take(2)
        z = torch.zeros(2, 192)
        pred = runtime.impulse(first, a, obs, obs, z)
        self.assertFalse(pred[1].any())
        a[1] = -a[1]
        np.testing.assert_array_equal(runtime.impulse(first, a, obs, obs, z), pred)

    def test_recorder_preserves_original_cost(self) -> None:
        class M(torch.nn.Module):
            def get_cost(self, info, u):
                return info["costs"]

        rec = runtime.EliteRecorder(M())
        g = torch.Generator().manual_seed(76)
        u = torch.randn(1, 300, 5, 10, generator=g)
        z = torch.randn(1, 300, 6, 192, generator=g)
        costs = torch.rand(1, 300, generator=g)
        for i in range(30):
            self.assertIs(rec.get_cost(dict(costs=costs, predicted_emb=z), u), costs)
        result = rec.take(1)
        pick = costs.topk(30, largest=False).indices[0]
        self.assertTrue(torch.equal(result.commands, u[:, pick].mean(1)))
        self.assertTrue(torch.equal(result.trajectory[0], z[0, pick].mean(0)[:5]))


if __name__ == "__main__":
    unittest.main()

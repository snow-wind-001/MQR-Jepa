"""Offline context alignment tests, with no upstream checkpoints or graphics backend."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_context as independent
from mqr.jepa import forecast_context as context


class ExampleActor(nn.Module):
    def action_mean(self, x, intent, history):
        return .4*x+.2*history+.1*intent


class ExampleJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = nn.Module()
        self.predictor.register_buffer("pos_embedding", torch.ones(1, 3, 10))
        self.action_encoder = nn.Identity()
        self.intent_actor = ExampleActor()

    def predict(self, z, u):
        return (z+.3*u+.1*z.mean(1, keepdim=True)).tanh()

    def goal_intent(self, z, goal, t):
        return (goal-z)/t

    def rollout_one_step(self, states, command, past, window):
        recorded = past.clone()
        recorded[:, -1] = command
        result = self.predict(states[:, -window:], recorded[:, -window:])
        return torch.cat((states, result[:, -1:]), 1), torch.cat((recorded, command[:, None]), 1)

    def get_action(self, info, horizon):
        z, u = info["pixels"], info["action"]
        out = []
        for t in range(horizon):
            goal = self.goal_intent(z[:, -1], info["goal"], horizon-t)
            block = self.intent_actor.action_mean(z[:, -1], goal, u[:, -1])
            out.append(block)
            z, u = self.rollout_one_step(z, block, u, 3)
        return torch.stack(out, 1)


class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7774)
        self.z = torch.randn(6, 6, 10)
        self.u = torch.randn(6, 5, 10)
        self.path = context.temporal.Path(self.z[:, 0], self.z[:, 1:], self.u)
        self.rows = [0, 3, 5]
        self.info = dict(pixels=torch.randn(3, 1, 10), action=torch.randn(3, 1, 10), goal=torch.randn(3, 10))
        self.world = ExampleJEPA().eval()

    def test_update_actor_order_and_full_prediction_window(self):
        baseline = self.world.get_action(self.info, 5)
        advance = self.world.rollout_one_step
        for name in independent.METHODS:
            memory = context.Context.store(self.path, name)
            result = context.replan(self.world, self.info, memory, self.rows)
            self.assertEqual(advance, self.world.rollout_one_step)
            a, b, gap = independent.stage(name, self.z[self.rows].numpy(), self.u[self.rows].numpy(),
                                          self.info["pixels"][:, 0].numpy(), self.info["action"].numpy(),
                                          result["beta"].numpy())
            self.assertLess(gap, 1.e-12)
            np.testing.assert_array_equal(a, result["initial"].numpy())
            np.testing.assert_array_equal(b, result["previous"].numpy())
            x, u = independent.reproduce(self.world, torch.tensor(a), torch.tensor(b), self.info["goal"])
            np.testing.assert_array_equal(x, result["forecast"].numpy())
            np.testing.assert_array_equal(u, result["actions"].numpy())
            self.assertTrue(torch.equal(result["actions"][:, 0], baseline[:, 0]))
            self.assertEqual(torch.equal(result["actions"], baseline), name == "direct")
        self.assertTrue(torch.equal(self.world.get_action(self.info, 5), baseline))

    def test_real_endpoint_retained_and_zero_error_no_correction(self):
        memory = context.Context.store(self.path)
        actual = self.z[self.rows, -1:]
        frames, past = memory.fill(self.rows, actual, self.info["action"])
        self.assertTrue(torch.equal(frames, self.z[self.rows, -3:]))
        self.assertTrue(torch.equal(past[:, -1:], self.info["action"]))
        self.assertTrue(torch.equal(past[:, -2:], self.info["action"].expand(-1, 2, -1)))
        self.assertTrue(torch.equal(past[:, 0], self.u[self.rows, 3]))
        self.assertEqual(memory.nbytes, 6*(4*(30+10)+16))

    def test_reject_unknown_slot_and_restore_after_failure(self):
        memory = context.Context.store(self.path)
        original = self.world.rollout_one_step
        for invalid in ([0, 2, 2], [-1, 1, 3], [0, 2, 6], [2, 1, 3], [], [1, 2]):
            with self.assertRaises(ValueError):
                context.replan(self.world, self.info, memory, invalid)
            self.assertEqual(self.world.rollout_one_step, original)

    def test_rows_are_isolated_and_sequences_are_owned(self):
        memory = context.Context.store(self.path)
        old = context.replan(self.world, self.info, memory, self.rows)
        self.z[1:3].fill_(40.)
        self.u[1:3].fill_(-65.)
        second = context.Context.store(self.path)
        other = context.replan(self.world, self.info, second, self.rows)
        for k in old:
            self.assertTrue(torch.equal(old[k], other[k]))
        self.u.zero_()
        self.z.zero_()
        self.info["pixels"][2].add_(1.)
        changed = context.replan(self.world, self.info, memory, self.rows)
        self.assertTrue(torch.equal(changed["actions"][:2], old["actions"][:2]))
        self.assertFalse(torch.equal(changed["actions"][2], old["actions"][2]))

    def test_zero_events_follow_time_only_and_no_future_weight(self):
        q = torch.zeros(7, 5, 12)
        t = torch.tensor([[.6, .8]], dtype=torch.double).expand(7, 2)
        for mode in ("ring", "swap", "sum", "lag", "instant", "time", "rbf"):
            torch.testing.assert_close(context.weights(q, mode), t)
        r = torch.randn_like(q)
        self.assertGreater((context.weights(r, "ring")-context.weights(r, "swap")).norm().item(), .001)
        with self.assertRaises(ValueError):
            context.weights(r[:, :-1], "ring")


if __name__ == "__main__":
    unittest.main()

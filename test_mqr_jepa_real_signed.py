"""Offline real action queries must not be conditioned on hidden future commands or state."""
import unittest

import torch

from mqr.jepa.real_signed import Query, actor, imagine_past, proposals, visible


class FakeModel:
    def __init__(self):
        self.intent_actor = self.predictor = self
        self.pos_embedding = torch.ones(1, 3)
        self.calls = 0

    def goal_intent(self, z, goal, k):
        return (goal-z)/k

    def action_encoder(self, x):
        return x

    def action_mean(self, z, intent, previous):
        return previous*.3+intent[:, :10]

    def rollout_one_step(self, z, a, prior, size):
        self.calls += 1
        return torch.cat((z, z[:, -1:]+a[:, None]), 1), torch.cat((prior, a[:, None]), 1)


class TestRealSigned(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(41253)
        self.z = torch.randn(11, 11, 10, generator=g)
        self.u = torch.randn(11, 10, 10, generator=g)

    def test_future_mask_and_storage(self):
        q = visible(self.z, self.u)
        previous = q.previous.clone()
        before = actor(FakeModel(), q)
        self.u[:, 5:] = float("nan")
        self.z[:, 6:10] = float("nan")
        self.z[:, :5] = float("nan")
        self.assertTrue(torch.equal(before, actor(FakeModel(), visible(self.z, self.u))))
        self.u[:, 4] += 100.
        self.assertTrue(torch.equal(previous, q.previous))
        self.assertFalse(torch.equal(before, actor(FakeModel(), visible(self.z, self.u))))

    def test_history_and_length(self):
        model = FakeModel()
        q = visible(self.z, self.u)
        self.assertEqual(actor(model, q).shape, (11, 5, 10))
        self.assertEqual(model.calls, 5)
        path = imagine_past(model, self.z[:, 0], self.u[:, :5])
        torch.testing.assert_close(path, self.z[:, :1]+self.u[:, :5].cumsum(1))
        with self.assertRaises(ValueError):
            imagine_past(model, self.z[:, 0], self.u)
        with self.assertRaises(ValueError):
            Query(q.start, q.goal, self.u[:, :, :2])

    def test_bounded_tail_and_signed_unbounded_total(self):
        q = visible(self.z, self.u)
        initial = actor(FakeModel(), q).reshape(11, 25, 2)
        head = torch.arange(20, dtype=torch.float64).reshape(10, 2)
        planned, target = proposals(q, initial, {"a": head, "b": -head}, .01)
        self.assertTrue(torch.equal(target[0], -target[1]))
        self.assertTrue(torch.equal(planned[0, :, :10], initial[:, :10]))
        self.assertLessEqual((planned-initial).norm(dim=3).max(), .010001)


if __name__ == "__main__":
    unittest.main()

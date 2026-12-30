"""Separate the preconditioner and one-shot update in closed-loop variants."""
import unittest
import torch
from mqr.jepa import temporal_control as policy
from mqr.jepa import temporal_trust as method


class TestTwoPlan(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91213)
        self.initial = self.plan(8)[0]
        self.current, self.goal, self.leaves = self.plan(3)
        self.slots = [0, 2, 6]

    @staticmethod
    def plan(n):
        z = torch.randn(n, 9)
        u = [torch.randn(n, 10, requires_grad=True) for _ in range(5)]
        x = torch.stack(u, 1)
        y = z[:, None] + x[:, :, :9].sin().cumsum(1)
        return method.Path(z, y, x), torch.randn_like(z), u

    def decide(self, key):
        mode = policy.VARIANTS[key]
        mem = policy.store(self.initial, mode)
        return policy.decide(self.current, self.goal, self.leaves, mode,
                             previous=mem, slots=self.slots, retain_graph=True)

    def test_first_actions_same_regardless_of_subsequent_feedback(self):
        outputs = {}
        for name, mode in policy.VARIANTS.items():
            plan = policy.decide(self.current, self.goal, self.leaves, mode, retain_graph=True)
            if mode.first == "direct":
                self.assertIsNone(plan)
                continue
            old = outputs.setdefault(mode.first, plan.actions)
            self.assertTrue(torch.equal(old, plan.actions), name)
            self.assertFalse(plan.beta.any())
        self.assertEqual(set(outputs), set(method.MODES))

    def test_two_by_two_feedback_and_metric(self):
        for name in ("direct", "first_adjoint", "first_ring"):
            self.assertIsNone(self.decide(name))
        on = self.decide("ring")
        off = self.decide("ring_off")
        no = self.decide("ring_adjoint")
        pure = self.decide("ring_feedback")
        self.assertTrue(torch.equal(no.gradient, off.gradient))
        self.assertTrue(torch.equal(pure.gradient, on.gradient))
        self.assertFalse(torch.equal(on.actions, off.actions))
        self.assertFalse(torch.equal(on.actions, pure.actions))
        self.assertFalse(torch.equal(no.actions, pure.actions))
        self.assertTrue(torch.equal(self.decide("ring_negative").beta, -on.beta))
        self.assertTrue((self.decide("ring_fixed").beta == .25).all())
        torch.testing.assert_close(self.decide("full").beta, self.decide("lag").beta)
        self.assertTrue(all(x.grad is None for x in self.leaves))

    def test_lifetime_isolation(self):
        config = policy.VARIANTS["ring"]
        mem = policy.store(self.initial, config)
        self.assertFalse(mem.end.requires_grad or mem.key.requires_grad)
        self.assertEqual(mem.nbytes, 8*(9*4+11*8))
        with self.assertRaises(ValueError):
            policy.decide(self.current, self.goal, self.leaves, config, previous=mem)
        with self.assertRaises(ValueError):
            policy.decide(self.current, self.goal, self.leaves, config, slots=self.slots)
        with self.assertRaises(ValueError):
            policy.decide(self.current, self.goal, self.leaves, policy.VARIANTS["lag"],
                          previous=mem, slots=self.slots)
        with self.assertRaises(ValueError):
            policy.decide(self.current, self.goal, self.leaves, config, previous=mem, slots=[0, 1, 1])
        with self.assertRaises(ValueError):
            policy.Variant("none", "ring", "learn")


if __name__ == "__main__":
    unittest.main()

"""Orthogonal memory, maturity and ablation contracts for the local forecaster."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa import contact_memory as memory
from mqr.jepa.neural_push import NeuralPush


def stats(mode: str = "ring") -> memory.Prior:
    return memory.Prior(mode, torch.tensor(1.), torch.eye(5).double().repeat(10, 1, 1),
                        torch.zeros(10, 5).double(), torch.ones(10).long())


class ContactMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91124)
        self.net = NeuralPush(torch.zeros(23), torch.ones(23)).requires_grad_(False).eval()
        x = torch.randn(42, 23)
        self.samples = {"current": x, "future": x.roll(-1, 0), "actions": torch.randn(42, 2),
                        "history": torch.arange(42)%7 != 0}
        self.ref = memory.Reference.fit(self.net, self.samples)

    def test_exact_deadzone_order_and_norm(self):
        window = torch.randn(16, 4, 32).double()
        scale = torch.tensor(1.8).double()
        h, s = memory.residual_ring(window, scale, "ring")
        norm = (h/scale).square().sum(1, keepdim=True)+s.square()
        self.assertLess(float((norm-1).abs().max()), 2.e-15)
        self.assertGreater(float((h-memory.residual_ring(window, scale, "swap")[0]).norm()), .1)
        zero, scalar = memory.residual_ring(torch.zeros_like(window), scale, "ring")
        self.assertFalse(zero.any())
        self.assertTrue((scalar == 1).all())
        perm = window[:, (0, 2, 1, 3)]
        torch.testing.assert_close(memory.residual_ring(perm, scale, "sum")[0],
                                   memory.residual_ring(window, scale, "sum")[0])
        self.assertFalse(torch.equal(memory.residual_ring(window, scale, "recent")[0],
                                     memory.residual_ring(perm, scale, "recent")[0]))

    def test_episodes_own_every_window(self):
        indices, valid = memory.history_indices(~self.samples["history"])
        self.assertFalse(valid[::7].any())
        self.assertEqual(indices[10][valid[10]].tolist(), [7, 8, 9])
        priors = memory.fit(self.net, self.ref, self.samples)
        for p in priors.values():
            self.assertEqual(p.counts.view(2, 5).sum(0).tolist(), [42, 36, 30, 24, 18])
            self.assertTrue((torch.linalg.eigvalsh(p.gram) > 0.).all())
        self.assertTrue(torch.equal(priors["ring"].gram, priors["frozen"].gram))
        self.assertTrue(torch.equal(priors["ring"].rhs, priors["frozen"].rhs))

    def test_zero_tickets_and_overlapping_maturity(self):
        state = memory.PendingFits(3, stats())
        x = torch.randn(3, 32)
        y = torch.randn(3, 32)
        f = torch.randn(3, 32, 5)
        phase = torch.tensor([False, True, True])
        for k in range(3):
            t = torch.tensor([0, 1, 3])-torch.tensor([0, 0, k])
            state.commit(x, f, t, phase)
            with self.assertRaises(ValueError):
                state.commit(x, f, t, phase)
            err, count = state.advance(y)
            self.assertEqual(count.tolist(), [0, 1, 0 if k < 2 else 3])
            self.assertEqual(float(err[0]), 0.)
            self.assertTrue(torch.equal(state.gram[0], stats().gram))
            if k < 2:
                self.assertTrue(torch.equal(state.gram[2], stats().gram))
        self.assertFalse(state.tickets)
        self.assertGreater(float(state.rhs[2].norm()), 0.)
        with self.assertRaises(ValueError):
            state.advance(y)

    def test_does_not_learn_from_other_rows(self):
        x = torch.randn(3, 32)
        f = torch.randn(3, 32, 5)
        phase = torch.tensor([True, False, True])
        a, b = [memory.PendingFits(3, stats()) for _ in range(2)]
        for t in range(8):
            one = a.commit(x, f, torch.full((3,), 2), phase)
            two = b.commit(x, f, torch.full((3,), 2), phase)
            self.assertTrue(torch.equal(one[0], two[0]))
            alt = x.clone()
            alt[1:] += 3.
            a.advance(x)
            b.advance(alt)
        self.assertFalse(torch.equal(one[1:], two[1:]))

    def test_frozen_and_no_horizon(self):
        state = memory.PendingFits(3, stats("frozen"))
        x = torch.randn(3, 32)
        f = torch.randn(3, 32, 5)
        for _ in range(4):
            pred = state.commit(x, f, torch.tensor([0, 1, 2]), torch.zeros(3, dtype=torch.bool))
            self.assertTrue(torch.equal(pred[0], x[0]))
            state.advance(x+.3)
        self.assertTrue(torch.equal(state.gram[0], state.gram[2]))
        self.assertFalse(state.rhs.any())

    def test_removed_features_have_zero_value(self):
        z, b, j, velocity = torch.randn(4, 5, 32)
        (errors, lag, scale) = (torch.randn(5, 4, 32), torch.ones(5).long(), torch.tensor(.8))

        def design(mode, body=b, pred=j, hist=errors):
            return memory.design(z, body, pred, velocity, hist, lag, scale, mode)

        self.assertTrue(torch.equal(design("no_jepa"), design("no_jepa", pred=j+.1)))
        self.assertTrue(torch.equal(design("latent_only"), design("latent_only", body=b+.1, hist=errors+.2)))
        self.assertTrue(torch.equal(design("no_error"), design("no_error", hist=errors+.2)))
        self.assertTrue(torch.equal(design("current"), design("current", hist=errors[:, [2, 0, 1, 3]])))
        self.assertFalse(torch.equal(design("ring"), design("swap")))

    def test_original_no_delay_actor_and_frozen_weights(self):
        sign = torch.tensor([-1., 1., 1.])
        policy = memory.ContactExecutor(self.net, self.ref, sign, stats(), known=0)
        original = memory.Executor(self.net, self.ref, sign, "direct")
        before = self.net.fingerprint()
        for t in range(7):
            x = self.samples["current"][t:t+3]
            y = self.samples["future"][t:t+3]
            self.assertTrue(torch.equal(policy.issue(x)[0], original.issue(x)[0]))
            self.assertTrue(torch.equal(policy.observe(y), original.observe(y)))
            self.assertFalse(policy.latest_count.any())
        self.assertEqual(self.net.fingerprint(), before)


if __name__ == "__main__":
    unittest.main()

"""Contracts for the local, causal command-delay observer."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.delay_observer import (
    CONTROLS, MAX_DELAY, CommandHistory, DelayControl, DelayObserver,
    SourceTransition, evidence, linear_next, ridge,
)
from mqr.jepa.neural_push import NeuralPush, mirror, motor


class TestDelayObserver(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(8825)
        self.model = NeuralPush(torch.zeros(23), torch.ones(23)).eval().requires_grad_(False)
        self.x = torch.randn(8, 23)
        self.s = torch.tensor([1., -1.] * 4)
        self.source = SourceTransition.fit(self.model, {
            "current": self.x, "actions": torch.randn(8, 2), "future": torch.randn(8, 23),
        })

    def observer(self, name: str, **kw) -> DelayObserver:
        return DelayObserver(self.model, self.source, self.s, CONTROLS[name], **kw)

    def test_causal_order(self):
        op = self.observer("ring")
        with self.assertRaises(ValueError):
            op.observe(self.x)
        _, lag = op.issue(self.x)
        self.assertFalse(lag.any())
        self.assertEqual(op.steps, 0)
        with self.assertRaises(ValueError):
            op.issue(self.x)
        with self.assertRaises(ValueError):
            op.observe(self.x * torch.nan)
        y = self.x + .2
        prediction = op.latent[:, 0].clone()
        expected = (self.model.encode(mirror(y, self.s)) - prediction).square().mean(1)
        self.assertTrue(torch.equal(op.observe(y), expected))
        self.assertEqual(op.steps, 1)
        with self.assertRaises(ValueError):
            op.observe(y)

    def test_delay_must_be_private(self):
        for name, cfg in CONTROLS.items():
            if cfg.evidence == "known":
                with self.assertRaises(ValueError):
                    self.observer(name)
            else:
                with self.assertRaises(ValueError):
                    self.observer(name, known=3)
        for value in [-1, 1., True, MAX_DELAY+1]:
            with self.assertRaises(ValueError):
                self.observer("known", known=value)
        with self.assertRaises(ValueError):
            DelayControl(order="random")
        with self.assertRaises(ValueError):
            DelayControl(extrapolate="future")
        with self.assertRaises(ValueError):
            DelayControl(evidence="target")
        self.model.train()
        with self.assertRaises(ValueError):
            self.observer("ring")

    def test_direct_equals_original_at_every_step(self):
        base = self.observer("direct")
        known = self.observer("known", known=0)
        prev = None
        for _ in range(9):
            x = torch.randn_like(self.x)
            expected, prev = self.model.step(x, self.s, prev, "jepa")
            for op in [base, known]:
                y, t = op.issue(x)
                self.assertTrue(torch.equal(y, expected))
                self.assertFalse(t.any())
                op.observe(x + .2)
                self.assertTrue(torch.equal(prev, op.previous))
        self.assertEqual(base.calls, 18)
        self.assertEqual(known.calls, 27)

    def test_oldest_first_and_fifo(self):
        bank = {k: CommandHistory(self.s, k) for k in ("causal", "fifo", "reverse", "mean", "last", "zero")}
        for i in range(9):
            for h in bank.values():
                h.push(torch.full((8, 2), float(i+1)))
        delay = torch.arange(8) % 6
        expected = torch.tensor([7., 8., 9., 0., 0.])
        self.assertTrue(torch.equal(bank["causal"].pending(delay)[3, :, 0], expected))
        self.assertTrue(torch.equal(bank["causal"].pending(delay), bank["fifo"].pending(delay)))
        self.assertEqual(bank["reverse"].pending(delay)[3, :, 0].tolist(), [9., 8., 7., 0., 0.])
        self.assertEqual(bank["mean"].pending(delay)[3, :, 0].tolist(), [8., 8., 8., 0., 0.])
        self.assertEqual(bank["last"].pending(delay)[3, :, 0].tolist(), [9., 9., 9., 0., 0.])
        self.assertFalse(bank["zero"].pending(delay).any())
        with self.assertRaises(ValueError):
            bank["causal"].pending(delay+1)

    def test_queued_rollout_matches_manual_policy_and_sham(self):
        full = self.observer("known", known=3)
        empty = self.observer("known_sham", known=3)
        for _ in range(5):
            x = torch.randn_like(self.x)
            z = self.model.encode(mirror(x, self.s))
            pred = z
            for t in (2, 1, 0):
                pred = pred + self.model.increment(pred, full.ring.data[:, t])
            for op, state in ((full, pred), (empty, z)):
                expected = motor(self.model.policy(state, state, "jepa").action, self.s)
                cmd, _ = op.issue(x)
                self.assertTrue(torch.equal(cmd, expected))
                op.observe(x)
            self.assertEqual(full.calls, empty.calls)
            self.assertEqual(full.rows, empty.rows)
        self.assertFalse(torch.equal(full.ring.data, empty.ring.data))

    def test_shared_first_action_and_slot_isolation(self):
        first = self.observer("direct").issue(self.x)[0]
        for name, cfg in CONTROLS.items():
            if cfg.evidence == "known":
                continue
            a, b = self.observer(name), self.observer(name)
            for i in range(4):
                v = self.x + i
                corrupted = v.clone()
                corrupted[2::2] += 100.
                left, i1 = a.issue(v)
                right, i2 = b.issue(corrupted)
                if i == 0:
                    self.assertTrue(torch.equal(left, first))
                self.assertTrue(torch.equal(left[:2], right[:2]))
                self.assertTrue(torch.equal(i1[:2], i2[:2]))
                a.observe(v)
                b.observe(corrupted)

    def test_score_uses_previous_committed_move_and_current_feedback(self):
        op = self.observer("ring")
        for t in range(8):
            x = self.x+t
            original = op.ring.data.clone()
            move, _ = op.issue(x)
            u = motor(move, self.s)
            actions = torch.cat([u[:, None], original], 1)
            z = self.model.encode(mirror(x, self.s))
            pred = torch.stack([z+self.model.increment(z, a) for a in actions.unbind(1)], 1)
            torch.testing.assert_close(pred, op.proposed, rtol=1e-5, atol=1e-6)
            target = self.model.encode(mirror(x+.5, self.s))
            expected = op.score + evidence(op.proposed, target)
            op.observe(x+.5)
            self.assertTrue(torch.equal(expected, op.score))

    def test_evidence_bounds_and_degenerate_cases(self):
        pred = self.x[:, None].repeat(1, 6, 1)
        self.assertFalse(evidence(pred, self.x+1.).any())
        pred[:, 3] += 5.
        diff = evidence(pred, self.x+5.)
        self.assertTrue((diff.min(1).indices == 3).all())
        self.assertTrue((diff >= 0).all() and (diff <= 1).all())

    def test_source_ridge_uses_deltas(self):
        x = torch.randn(512, 4)
        u = torch.randn(512, 2)
        y = x + torch.cat([u, -u], -1) + .2
        w = ridge(x, u, y)
        self.assertLess(float((linear_next(w, x, u) - y).square().mean()), 1.e-5)


if __name__ == "__main__":
    unittest.main()

"""Interventions in the original prediction loop, independent of weights or downloads."""
import unittest
from types import SimpleNamespace

import torch

from mqr.jepa.predictive_control import RULES, physical, revise, solve


class Tiny:
    def __init__(self):
        self.predictor = SimpleNamespace(pos_embedding=torch.empty(1, 3))
        self.intent_actor = self
        self.actors = []
        self.forward = []

    def goal_intent(self, z, goal, r):
        return (goal-z)/r

    def action_encoder(self, h):
        return h

    def action_mean(self, z, intent, previous):
        self.actors.append(previous.clone())
        return .2*previous + .3*intent+.1*z

    def rollout_one_step(self, emb, cmd, hist, size):
        assert size == 3
        self.forward.append(cmd.clone())
        return (torch.cat([emb, emb[:, -1:]+cmd[:, None]], 1),
                torch.cat([hist[:, :-1], cmd[:, None], cmd[:, None]], 1))


class PredictiveControlTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(3341)
        self.data = [torch.randn(8, 10, generator=rng) for _ in range(3)]
        self.head = torch.randn(10, 2, generator=rng, dtype=torch.float64)
        self.stats = torch.tensor([[.003, -.002], [.11, .98]], dtype=torch.float64)

    def probe(self, arm, cold=False):
        model = Tiny()
        output = solve(model, *self.data, self.stats, None if cold else self.head, arm)
        self.assertEqual(len(model.actors), 5)
        self.assertEqual(len(model.forward), 5)
        return output, torch.stack(model.actors, 1), torch.stack(model.forward, 1)

    def test_cold_is_identity(self):
        base, _, _ = self.probe("frozen")
        for name in RULES:
            cold, _, _ = self.probe(name, True)
            self.assertTrue(all(torch.equal(base[k], cold[k]) for k in base))

    def test_changed_action_enters_both_paths(self):
        base = self.probe("frozen")[0]
        x, a, p = self.probe("coupled")
        self.assertTrue(torch.equal(a[:, 1:], x["commands"][:, :-1]))
        self.assertTrue(torch.equal(p, x["commands"]))
        self.assertTrue(torch.equal(x["commands"][:, :2], base["commands"][:, :2]))
        self.assertTrue(torch.equal(x["proposals"][:, :3], base["proposals"][:, :3]))
        self.assertFalse(torch.equal(x["path"][:, 2], base["path"][:, 2]))
        self.assertFalse(torch.equal(x["proposals"][:, 3], base["proposals"][:, 3]))

    def test_negative_controls(self):
        base, _, _ = self.probe("frozen")
        off, _, _ = self.probe("detached")
        self.assertTrue(torch.equal(base["path"], off["path"]))
        self.assertTrue(torch.equal(base["commands"], off["proposals"]))
        for name in ("actor_only", "predictor_only"):
            x, a, p = self.probe(name)
            self.assertTrue(torch.equal(a[:, 1:], x["commands" if name == "actor_only" else "proposals"][:, :-1]))
            self.assertTrue(torch.equal(p, x["commands" if name == "predictor_only" else "proposals"]))
            self.assertTrue(torch.equal(x["commands"][:, :3], off["commands"][:, :3]))

    def test_command_reader_does_not_read_predicted_state(self):
        z, goal, u = self.data
        total = torch.zeros(8, 2, dtype=torch.float64)
        def probe(arm, q):
            return revise(RULES[arm], u, z, q, goal, total, self.stats, self.head, 3)[1]
        self.assertTrue(torch.equal(probe("command", z), probe("command", -z)))
        self.assertFalse(torch.equal(probe("coupled", z), probe("coupled", -z)))

    def test_limited_physical_change(self):
        for k in RULES:
            out, _, _ = self.probe(k)
            a, b = [physical(out[t].flatten(0, 1), self.stats) for t in ("commands", "proposals")]
            self.assertLessEqual((a-b).norm(dim=2).max(), self.stats[1].square().mean().sqrt()+1.e-6)

    def test_late_has_no_actor_feedback_effect(self):
        x, a, _ = self.probe("frozen")
        y, b, _ = self.probe("late")
        self.assertTrue(torch.equal(a, b) and torch.equal(x["proposals"], y["proposals"]))
        self.assertFalse(torch.equal(x["commands"], y["commands"]))


if __name__ == "__main__":
    unittest.main()

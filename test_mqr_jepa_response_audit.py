"""Causal derivative and intervention checks using a small independent window model."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_temporal_response as verify
from experiments import mqr_jepa_temporal_response as run


class Window:
    def __init__(self):
        self.predictor = SimpleNamespace(pos_embedding=torch.zeros(1, 3, 7))
        self.matrix = torch.randn((10, 7), generator=torch.Generator().manual_seed(4379))*.4

    def action_encoder(self, actions):
        return actions@self.matrix

    def predict(self, z, command):
        value = torch.tanh(.6*z+command)
        return .8*value+.2*value.mean(1, keepdim=True)


class Audit(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(6027)
        self.model = Window()

    def case(self, n):
        commands = torch.randn(n, 5, 10, generator=self.gen)
        start = torch.randn(n, 7, generator=self.gen)
        goal = torch.randn(n, 7, generator=self.gen)
        path = verify.ref.raw.graph(self.model, start, commands)
        seen = torch.cat((start[:, None], goal[:, None], path[:, 1:]), 1)
        args = run.prior.graph(SimpleRollout(self.model), seen.numpy(), commands.numpy(), "cpu")
        return (path.numpy(), commands.numpy()), args

    def test_all_interventions(self):
        first, (p, t, leaves) = self.case(8)
        after, (p1, t1, leaves1) = self.case(3)
        slots = [1, 3, 7]
        outputs = {}
        for name, v in run.ARMS.items():
            a = run.policy.decide(p, t, leaves, v, retain_graph=True)
            start = run.record(a, p)
            verify.ref.verify(self.model, first, t.numpy(), start, v.first, None, "cpu")
            episode = run.policy.Episode.store(p, a, v) if v.feedback!="off" else None
            b = run.policy.decide(p1, t1, leaves1, v, slots=slots, previous=episode, retain_graph=True)
            answer = run.record(b, p1)
            verify.ref.verify(self.model, after, t1.numpy(), answer, v.second, (first, start, slots, v), "cpu")
            outputs[name] = (start, answer)
        verify.drop_check(outputs["ring"][0], outputs["drop"][0])
        verify.drop_check(outputs["ring"][1], outputs["ring_drop"][1])
        record = verify.boundary_error(outputs["ring"][0], first, after[0], slots)
        self.assertEqual(len(record["nominal"]), len(slots))
        self.assertNotEqual(record["nominal"], record["revised"])

    def test_tampered_plan_rejected(self):
        traj, args = self.case(4)
        a = run.record(run.policy.decide(*args, run.ARMS["ring"]), args[0])
        for k in ("actions", "displacement", "shrink", "gradient", "response", "weights", "beta"):
            bad = {**a, k:a[k].copy()}
            bad[k].flat[0] += .1
            with self.assertRaises((ValueError, AssertionError)):
                verify.ref.verify(self.model, traj, args[1].numpy(), bad, "ring", None, "cpu")

    def test_clamped_actions_and_stopped_suffix(self):
        x = dict(stops=np.array([4, 50]), hits=np.array([True, False]), sent=np.ones((2, 50, 2)))
        y = dict(x, sent=x["sent"].copy())
        y["sent"][0, 12] = -1.
        y["sent"][1, 15] = 1.02
        diff = verify.replay.common(x, y, "tworoom")
        self.assertEqual((diff["issued"], diff["post_clamp"]), (1, 0))
        self.assertEqual(verify.replay.common(x, y, "reacher")["first"], [0, 16])


class SimpleRollout:
    def __init__(self, model):
        self.model = model
        self.predictor = model.predictor

    def rollout_one_step(self, z, leaf, actions, window):
        history = torch.cat((actions, leaf[:, None]), 1)
        code = self.model.action_encoder(history[:, 1:][:, -window:].contiguous())
        end = self.model.predict(z[:, -window:], code)[:, -1:]
        return torch.cat((z, end), 1), history


if __name__ == "__main__":
    unittest.main()

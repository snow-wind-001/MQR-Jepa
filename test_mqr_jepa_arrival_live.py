"""Check the live actor adapter against a separate recurrence with changing survivors."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from analysis.mqr_jepa_motion_pairs import measure
from mqr.jepa.arrival_control import Readout, plan
from mqr.jepa.arrival_live import ArrivalMixin, LiveConfig
from mqr.jepa.arrival_memory import Path


class Actor(nn.Module):
    action_dim = 3

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.full((), .25, dtype=torch.float64))

    def action_mean(self, current, intent, previous):
        return self.gain*current+.3*intent+.1*previous


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.intent_actor = Actor()
        self.predictor = nn.Module()
        self.predictor.register_buffer("pos_embedding", torch.zeros(1, 3))

    def goal_intent(self, current, goal, remaining):
        return goal-current

    def action_encoder(self, u):
        return u

    def rollout_one_step(self, states, action, history, history_size):
        displacement = action+.2*states[:, -1]
        h = torch.cat((history, action[:, None]), 1)
        z = torch.cat((states, states[:, -1:]+displacement[:, None]), 1)
        return z, h

    def get_action(self, info, horizon):
        if set(info) != {"pixels", "goal", "action"}:
            raise AssertionError("A private input entered the actor")
        states, history = info["pixels"], info["action"]
        commands = []
        for k in range(horizon):
            raw = states[:, -1]
            intent = self.goal_intent(raw, info["goal"][:, 0], horizon-k)
            action = self.intent_actor.action_mean(raw, intent, history[:, -1])
            states, history = self.rollout_one_step(states, action, history, 3)
            commands.append(action)
        return torch.stack(commands, 1)


class Adapted(ArrivalMixin, World):
    coefficients = {f"{j}_{k}_ring": {"coef": {"joint": [.05]*(2+2*(k > 1)+2*j)}}
                    for j in range(2) for k in range(1, 5)}
    store_trace = staticmethod(lambda values: {k: v.clone() for k, v in values.items()})


class PolicyTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5711)
        x = torch.randn(4, 9, 1, 3, dtype=torch.float64, generator=g)
        self.slot = torch.tensor([1, 2, 5])
        self.new = x[3, self.slot]
        self.origin = dict(pixels=x[0], goal=x[1], action=x[2], _ring_slot=torch.arange(9), state=1,
                           goal_action=torch.full((9, 5), torch.nan), success=True)

    def test_three_placements_reproduce_independent_planner(self):
        baseline = World()
        for mode in ("first", "second", "both"):
            model = Adapted()
            keys = [id(v) for v in model.parameters()]
            model.reset_ring(LiveConfig("joint_ring", mode, "unused"))
            self.assertEqual(keys, [id(v) for v in model.parameters()])
            first = model.get_action(self.origin, 5)
            read = Readout.fitted("frozen" if mode == "second" else "joint_ring",
                                  model.coefficients, "cpu", 0)
            raw = self.origin["pixels"][:, 0]
            expected, z, inputs = plan(baseline, raw, self.origin["goal"][:, 0], self.origin["action"][:, 0],
                                       read, None)
            torch.testing.assert_close(first, expected)
            torch.testing.assert_close(model.ring_log[0]["evidence"]["inputs"], inputs)
            recent = first[self.slot, -1:]
            active = dict(self.origin, action=recent, pixels=self.new, goal=self.origin["goal"][self.slot],
                          _ring_slot=self.slot)
            second = model.get_action(active, 5)
            read = Readout.fitted("frozen" if mode == "first" else "joint_ring", model.coefficients, "cpu", 1)
            history = read.retain(Path(raw, z, first))
            context = history.select(self.slot) if history is not None else None
            expected, _, inputs = plan(baseline, self.new[:, 0], active["goal"][:, 0], recent[:, 0], read, context)
            torch.testing.assert_close(second, expected)
            torch.testing.assert_close(model.ring_log[1]["evidence"]["inputs"], inputs)
            self.assertEqual(model.ring_log[1]["online_updates"], 0 if mode == "first" else len(self.slot))
            self.assertIsNone(model._retained)
            with self.assertRaises(ValueError):
                model.get_action(active, 5)

    def test_changed_history_is_detected(self):
        model = Adapted()
        model.reset_ring(LiveConfig("joint_ring", "second", "unused"))
        first = model.get_action(self.origin, 5)
        with self.assertRaises(ValueError):
            model.get_action(dict(self.origin, action=first[:, -1:]+1.), 5)

    def test_routing_is_numeric_only_and_never_accepts_duplicates(self):
        model = Adapted()
        model.reset_ring(LiveConfig("joint_ring", "second", "unused"))
        with self.assertRaises(ValueError):
            model.get_action(dict(self.origin, _ring_slot=torch.zeros(9)), 5)
        with self.assertRaises(ValueError):
            model.get_action(self.origin, 4)
        with self.assertRaises(ValueError):
            model.get_action(self.origin, 5, self.origin["action"])

    def test_motion_pair_equivalence_and_tie(self):
        rng = np.random.default_rng(45632)
        p, q = rng.normal(size=(2, 13, 3, 12))
        x, y = rng.normal(size=(2, 13, 12))
        normal = ((p-x[:, None])**2+(q-y[:, None])**2).mean(2)
        reverse = ((p-y[:, None])**2+(q-x[:, None])**2).mean(2)
        np.testing.assert_array_equal(measure(q-p, y-x)["pair"], normal < reverse)
        np.testing.assert_array_equal(measure(0.*p, y-x)["pair"], .5)


if __name__ == "__main__":
    unittest.main()

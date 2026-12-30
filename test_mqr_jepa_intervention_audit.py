"""Verify the intervention gradient audit without checkpoints or real datasets."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_intervention_control as audit
from mqr.jepa.intervention_memory import InterventionMemory

run = audit.run


class Dynamics(nn.Module):
    predict_residual = False

    def __init__(self):
        super().__init__()
        self.action_encoder = nn.Linear(10, 8)
        self.pred_proj = nn.Linear(8, 8)

    def predictor(self, z, a):
        return (.7*z + .35*a + .1*a.cumsum(1)).tanh()

    def rollout_one_step(self, z, u, previous, size):
        h = z[:, -size:]
        a = previous[:, -size:].clone()
        a[:, -1] = u
        p = self.pred_proj(self.predictor(h, self.action_encoder(a.contiguous())).flatten(0, 1))
        y = p.reshape_as(h)[:, -1:]
        next_block = previous.clone()
        next_block[:, -1] = u
        return torch.cat((z, y), 1), torch.cat((next_block, u[:, None]), 1)

    def goal_intent(self, z, goal, remaining):
        return (goal-z)/remaining

    @torch.inference_mode()
    def get_action(self, z, goal, history):
        commands = []
        for j in range(5):
            a = history[:, -1] + .1*torch.nn.functional.pad(self.goal_intent(z[:, -1], goal, 5-j), (0, 2))
            z, history = self.rollout_one_step(z, a, history, 3)
            commands.append(a)
        return torch.stack(commands, 1), z[:, 1:]


def observation(model, processor, scale, rgb, goal, history, *args):
    u, path = model.get_action(rgb[:, None], goal, history[:, None])
    return dict(start=rgb.numpy(), goal=goal.numpy(), commands=u.numpy(), path=path.numpy()), {}


class InterventionAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(23)
        cls.model = Dynamics().requires_grad_(False).eval()
        cls.nets = {}
        for key, (kind, _) in run.training.run.RECIPES.items():
            net = InterventionMemory(kind, torch.ones(4), width=12, dim=8).requires_grad_(False).eval()
            net.output.weight.normal_(std=.04)
            cls.nets[key] = net
        cls.beta = torch.arange(1., 6.).double()*.2
        cls.scale = np.array([[1., -1.], [3., 5.]])
        z, g = torch.randn(2, 8, 8)
        history = torch.randn(8, 10)
        with patch.object(run.base.scene, "observe", observation), patch.object(run.fit, "DEVICE", "cpu"):
            cls.views, _, cls.plans = run.first(cls.model, None, None,
                (unittest.mock.Mock(), cls.nets, cls.beta), z, g, history)

    def test_full_panel(self):
        self.assertEqual((len(run.RULES), len(run.ARMS), len(run.MAIN)), (23, 26, 10))
        result = audit.derivatives(self.model, self.nets, self.beta, self.views, self.plans, self.scale)
        self.assertEqual(len(result["methods"]), 22)
        self.assertLess(result["routes"]["mixed_error"], 1.e-5)
        parts = result["routes"]["components"]
        self.assertEqual(parts["history"]["raw"][-1], 0.)
        self.assertTrue(all(sum(x["projected"]) > 0 for x in parts.values()))
        self.assertEqual(result["methods"]["constant"]["capped"], 0)

    def test_no_bad_route(self):
        for name, field in (("path", "gradient"), ("value", "terminal"), ("cut", "loss")):
            x = self.plans[name][field].copy()
            x.flat[-1] += 1.
            with self.assertRaises(ValueError):
                run.validate(self.views, {**self.plans, name: {**self.plans[name], field:x}})

    def test_injected_wrong_step(self):
        data = self.plans["ring"]
        with self.assertRaises(ValueError):
            audit.check_update(data["gradient"], data["loss"], dict(data, step=-data["step"]),
                               "blocks", self.views["commands"], self.scale)

    def test_physical_prefix_and_common_stopping(self):
        a = dict(stops=np.array([50, 5]), success=np.array([False, True]),
                 sent=np.zeros((2, 50, 2), dtype="f"))
        b = dict(a, sent=a["sent"].copy())
        b["sent"][:, 26] = 1.
        traces = {k:a for k in run.ARMS}
        traces["ring"] = b
        errors = {k:np.zeros((2, 3)) for k in run.ARMS}
        args = dict(weight=0, draw=0), [(2, 0), (8, 4)], traces, errors
        rows = audit.records(*args)
        self.assertEqual(rows[0]["arms"]["ring"]["first"], 27)
        self.assertEqual(rows[1]["arms"]["ring"]["first"], 0)
        b["sent"][0, 24] = 1.
        with self.assertRaises(ValueError):
            audit.records(*args)

    def test_common_family(self):
        def panel(i):
            return dict(primary_minus={k:dict(net=1 if k!="backward" else i,
                                              signs=dict(p=.001)) for k in run.ARMS})
        groups = {p:[dict(source=j+600*i) for j in range(600)] for i,p in enumerate(audit.PANELS)}
        with patch.object(audit, "score", side_effect=[panel(1), panel(0)]):
            answer = audit.complete(groups)
            self.assertFalse(answer["candidate"])
            self.assertEqual(len(answer["holm"]), 20)
            self.assertEqual(min(answer["holm"].values()), .02)
        with self.assertRaises(ValueError):
            audit.complete({p:groups[audit.PANELS[0]] for p in groups})


if __name__ == "__main__":
    unittest.main()

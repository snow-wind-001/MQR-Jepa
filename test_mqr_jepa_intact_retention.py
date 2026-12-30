"""No-data invariants for using history in the second visual decision."""
from __future__ import annotations

from dataclasses import asdict
import unittest

import numpy as np
import torch
from torch import nn

import test_mqr_jepa_intact_ring as fixtures
from analysis.mqr_jepa_intact_retention import embed, reconstruct
from experiments import mqr_jepa_intact_panel as panel
from mqr.jepa.intact_retention import MODES, RetentionConfig, RetentionMixin, factor
from mqr.jepa.intact_ring import PathMemory, PlanTrace


class Actor(nn.Module):
    action_dim = 8

    def __init__(self):
        super().__init__()
        self.history = []

    def action_mean(self, x, intent, previous):
        return self(x, intent, previous)[0]

    def forward(self, x, intent, previous):
        self.history.append(previous.clone())
        return .8 * intent - .1 * previous + .1 * x, None


class RetentionTest(unittest.TestCase):
    def test_registration_including_pusht_recovery(self):
        spec = panel.design("retention_ring", ["retention_swap", "retention_fixed", "retention_last"], .5, .75, 4)
        for task in ("tworoom", "pusht", "reacher", "cube"):
            self.assertEqual(panel.entrypoint(tuple(spec["modes"]), task), panel.RETENTION_PATH)
            self.assertEqual(panel.entrypoint(("retention_last",), task), panel.RETENTION_PATH)
        self.assertEqual(panel.entrypoint(("identity",), "pusht"), panel.RESET_PATH)
        self.assertEqual(spec["adapters"]["retention_swap"], asdict(RetentionConfig("retention_swap")))
        with self.assertRaises(ValueError):
            panel.design("retention_ring", ["retention_fixed"], .5, .1, 1)

    def test_independent_memory_replay(self):
        torch.manual_seed(13309)
        first = torch.randn(24, 7, 5, dtype=torch.float64)
        now = torch.randn(24, 2, 5, dtype=torch.float64)
        now[:, 1] = first[:, 1]
        results = {}
        for mode in MODES:
            cfg = RetentionConfig(mode)
            trace = PlanTrace.start(first[:, 0], first[:, 0, :2])
            memory = PathMemory.start(first[:, 0], first[:, 1], 5)
            for j, step in enumerate(first[:, 2:].unbind(1)):
                memory.write_block(step-trace.endpoint, cfg.write_mode, j, 5)
                trace.write(step, step[:, :2], 5, cfg.write_mode)
            actual = factor(cfg, trace, memory, now[:, 0], now[:, 1]).flatten().numpy()
            expected = [reconstruct(a, b, asdict(cfg)) for a,b in zip(first.numpy(), now.numpy())]
            np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=1e-13)
            self.assertLessEqual(np.max(np.abs(actual-1.)), cfg.gain)
            results[mode] = actual
        self.assertGreater(np.max(abs(results["retention_ring"]-results["retention_swap"])), .01)
        np.testing.assert_allclose(results["retention_reverse"] + results["retention_ring"], 2.)

    def test_limits(self):
        start = torch.zeros(3, 4)
        goal = torch.ones_like(start)
        trace = PlanTrace.start(start, start)
        path = PathMemory.start(start, goal, 5)
        path.h[1] = 1.
        path.h[2] = -1.
        cfg = RetentionConfig("retention_ring")
        torch.testing.assert_close(factor(cfg, trace, path, start, goal).flatten(), torch.tensor([1.,1.,.5]))
        for mode in MODES:
            torch.testing.assert_close(factor(RetentionConfig(mode), trace, path, goal, goal), torch.ones(3,1))
        with self.assertRaises(ValueError):
            factor(cfg, trace, path, start, goal[:2])
        with self.assertRaises(ValueError):
            factor(cfg, trace, path, start, goal * float("inf"))

    def test_released_embedder_reconstruction(self):
        torch.manual_seed(1933)
        patch = nn.Conv1d(4, 5, 1).double()
        stack = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 8)).double()
        blocks = torch.randn(6, 4, dtype=torch.float64)
        expected = stack(patch(blocks[:, :, None]).squeeze(-1)).detach().numpy()
        params = {prefix+k:v.numpy() for prefix, m in [("patch_embed.",patch), ("embed.",stack)]
                  for k,v in m.state_dict().items()}
        np.testing.assert_allclose(embed(blocks.numpy(), params), expected, atol=1e-13)


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DirectContractTests.setUpClass()
        cls.direct = fixtures.DirectContractTests.direct

        class Adapter(RetentionMixin, cls.direct):
            pass

        cls.adapter = Adapter

    def setUp(self):
        torch.manual_seed(92024)
        self.actor = Actor()
        deps = dict(encoder=fixtures._Encoder(), predictor=fixtures._Predictor(),
                    action_encoder=nn.Identity(), intent_actor=self.actor)
        self.original = self.direct(**deps).eval()
        self.model = self.adapter(**deps).eval()
        self.data = {k:torch.randn(4, 1, 8) for k in ("pixels", "goal", "action")}
        self.data["_ring_slot"] = torch.arange(4)
        self.initial = self.original.get_action(self.data, horizon=5)
        self.later = {**self.data, "pixels":self.data["pixels"]+1.5, "action":self.initial[:, -1:].clone()}
        self.control = self.original.get_action(self.later, horizon=5)

    def test_only_block_zero_modified_no_contamination(self):
        order = [3, 0]
        for mode in MODES:
            self.model.reset_ring(RetentionConfig(mode))
            self.actor.history.clear()
            first = self.model.get_action({**self.data, "state":"forbidden"}, horizon=5)
            self.assertTrue(torch.equal(first, self.initial))
            self.assertNotIn("factor", self.model.ring_log[0])
            data = {k:t[order] for k,t in self.later.items()}
            copy = data["action"].clone()
            second = self.model.get_action(data, horizon=5)
            self.assertTrue(torch.equal(data["action"], copy))
            log = self.model.ring_log[1]
            self.assertEqual(log["slots"], order)
            self.assertEqual(log["actor_block"], 0)
            self.assertFalse(torch.equal(second, self.control[order]))
            self.assertTrue(torch.equal(self.actor.history[5], copy[:,0]*torch.tensor(log["factor"])[:,None]))
            self.assertTrue(torch.equal(torch.stack(self.actor.history[6:], dim=1), second[:, :-1]))
            self.assertEqual(len(self.actor._forward_pre_hooks), 0)
            self.assertEqual(len(self.actor.history), 10)
            with self.assertRaises(ValueError):
                self.model.get_action(data, horizon=5)
            self.assertTrue(torch.equal(self.original.get_action(self.later, horizon=5), self.control))

    def test_zero_gain_and_hook_cleanup_on_exception(self):
        self.model.reset_ring(RetentionConfig("retention_ring", 0.))
        self.model.get_action(self.data, horizon=5)
        second = self.model.get_action(self.later, horizon=5)
        self.assertTrue(torch.equal(second, self.control))
        self.assertEqual(self.model.ring_log[-1]["nonzero_updates"], 0)
        self.model.reset_ring(RetentionConfig("retention_ring"))
        self.model.get_action(self.data, horizon=5)
        with self.assertRaisesRegex(RuntimeError, "executed"):
            self.model.get_action({**self.later, "action":self.later["action"]+.1}, horizon=5)
        self.assertIsNone(self.model._retention)
        self.assertFalse(self.actor._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main()

"""Check the progress gate independently of the public visual checkpoints."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_intact_progress as replay
from experiments import mqr_jepa_intact_panel as panel
from experiments.mqr_jepa_intact_progress import DRAWS, fresh_pools, registered, e1
from mqr.jepa.intact_progress import MODES, ProgressConfig, ProgressMixin, gate
from mqr.jepa.intact_ring import RingConfig
import test_mqr_jepa_intact_ring as template


class ProgressTests(unittest.TestCase):
    def test_strict_boundary_zero_and_shapes(self):
        goal = torch.zeros(5, 1, dtype=torch.float64)
        start = torch.tensor([[5.], [5.], [5.], [0.], [1.e-7]], dtype=torch.float64)
        current = torch.tensor([[4.], [4.0001], [3.999], [5.], [6.]])
        self.assertEqual(gate(start, current, goal).flatten().tolist(), [False, True, False, False, False])
        with self.assertRaises(ValueError):
            gate(start, current[:1], goal)
        with self.assertRaises(ValueError):
            gate(start, current, goal * float("nan"))

    def test_invalid_configuration_and_factory_restoration(self):
        with self.assertRaises(ValueError):
            ProgressConfig("path_ring")
        with self.assertRaises(ValueError):
            ProgressConfig("progress_swap", harmonic=1.2)
        old = (e1.run_cell, e1.MODES)
        with self.assertRaises(RuntimeError):
            with registered():
                self.assertIn("progress_swap", e1.MODES)
                raise RuntimeError()
        self.assertEqual((e1.run_cell, e1.MODES), old)

    def test_disjoint_new_draws_same_training_pool(self):
        lengths = np.full(1900, 95)
        lengths[920] = 25
        old = dict(train=list(range(550, 1900)), val=list(range(150)), test=list(range(150, 550)))
        batches = fresh_pools(lengths, old)
        self.assertEqual(tuple(batches), DRAWS)
        test = set()
        for split in batches.values():
            self.assertEqual(len(split["test"]), 100)
            self.assertEqual(split["train"], batches[DRAWS[0]]["train"])
            self.assertEqual(sorted(sum(split.values(), [])), list(range(1900)))
            test.update(split["test"])
        self.assertEqual(len(test), 600)
        self.assertTrue(test <= set(old["train"]) - {920})
        self.assertFalse(test.intersection(split["train"]))

    def test_requires_matched_arms_and_recoverable_dispatch(self):
        self.assertEqual(MODES, replay.ARMS)
        self.assertEqual(DRAWS, replay.DRAWS)
        spec = panel.design(MODES[0], list(MODES[1:]), .5, .75, 12)
        self.assertEqual(len(panel.filenames(spec)), 36*8)
        for name in MODES:
            self.assertEqual(panel.entrypoint((name,), "pusht"), panel.PROGRESS_PATH)
            self.assertEqual(spec["adapters"][name]["mode"], name)
        with self.assertRaises(ValueError):
            panel.design(MODES[0], list(MODES[1:-1]), .5, .75, 12)
        with self.assertRaises(ValueError):
            panel.design(MODES[0], list(MODES[1:]), 1., .75, 12)


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        template.DirectContractTests.setUpClass()
        cls.original = template.DirectContractTests.direct
        cls.ungated = template.DirectContractTests.adapted
        cls.adapter = type("Adapter", (ProgressMixin, cls.original), {})

    def setUp(self):
        torch.manual_seed(123)
        modules = dict(encoder=template._Encoder(), predictor=template._Predictor(),
                       action_encoder=nn.Identity(), intent_actor=template._Actor())
        self.direct = self.original(**modules).eval()
        self.gated = self.adapter(**modules).eval()
        self.path = self.ungated(**modules).eval()
        self.initial = {k: torch.randn(6, 1, 8) for k in ("pixels", "goal", "action")}
        self.initial["_ring_slot"] = torch.arange(6)
        self.first = self.direct.get_action(self.initial, 5)
        rows = [4, 0, 2, 5]
        data = {k: v[rows] for k, v in self.initial.items()}
        data["action"] = self.first[rows, -1:]
        data["pixels"] = data["pixels"].clone()
        data["pixels"][:2] += torch.randn_like(data["pixels"][:2]) * 7
        data["pixels"][2:] = .25 * data["pixels"][2:] + .75 * data["goal"][2:]
        self.actual = data

    def test_mixed_survivors_match_exact_reference_per_row(self):
        baseline = self.direct.get_action(self.actual, 5)
        for mode in MODES:
            cfg = ProgressConfig(mode)
            self.gated.reset_ring(cfg)
            self.path.reset_ring(RingConfig(cfg.internal().mode))
            for controller in (self.path, self.gated):
                self.assertTrue(torch.equal(controller.get_action(self.initial, 5), self.first))
            full = self.path.get_action(self.actual, 5)
            blind = dict(self.actual, state=torch.full((4, 1, 8), float("nan")))
            actual = self.gated.get_action(blind, 5)
            k = 4 if mode == "progress_always" else 2
            self.assertEqual(self.gated.ring_log[1]["admitted"], [True]*k + [False]*(4-k))
            self.assertTrue(torch.equal(actual[:k], full[:k]))
            self.assertTrue(torch.equal(actual[k:], baseline[k:]))
            self.assertEqual(self.gated.ring_log[1]["nonzero_updates"], k)
            self.assertEqual(len(self.gated.ring_log[1]["rotation_trace"]), 5)
            self.assertFalse(torch.equal(baseline[:2], full[:2]))

    def test_zero_gain_and_budget(self):
        self.gated.reset_ring(ProgressConfig("progress_ring", gain=0))
        with self.assertRaises(ValueError):
            self.gated.get_action(self.initial, 4)
        self.gated.get_action(self.initial, 5)
        actual = self.gated.get_action(self.actual, 5)
        self.assertTrue(torch.equal(actual, self.direct.get_action(self.actual, 5)))
        with self.assertRaises(ValueError):
            self.gated.get_action(self.actual, 5)

    def test_numpy_replay_detects_an_altered_forecast(self):
        # The upstream fixture defaults to displacement intents.
        from dataclasses import asdict
        from unittest.mock import patch
        cfg = ProgressConfig("progress_ring")
        self.gated.reset_ring(cfg)
        first = self.initial["pixels"][:, 0].clone()
        self.assertEqual(self.gated.intent_mode, "goal_displacement")
        predictions = []
        original = self.gated.rollout_one_step

        def capture(*args, **kwargs):
            output = original(*args, **kwargs)
            predictions.append(output[0][:, -1].numpy())
            return output

        with patch.object(self.gated, "rollout_one_step", side_effect=capture):
            self.gated.get_action(self.initial, 5)
        self.gated.get_action(self.actual, 5)
        item = self.gated.ring_log[1]
        source = np.stack([first.numpy(), self.initial["goal"][:, 0].numpy(), *predictions], 1)
        seq = np.array(item["rotation_trace"])
        for i, j in enumerate(item["slots"]):
            current = np.vstack([self.actual["pixels"][i, 0].numpy(), source[j, 1], seq[:, 3, i]])
            values = seq[:, :, i].copy()
            out = replay.reconstruct(source[j].astype(float), current, values, asdict(cfg))
            self.assertEqual(out["admitted"], i < 2)
            self.assertAlmostEqual(out["angle"], item["rotation_angle"][i], places=5)
            values[3, 3, 0] += .05
            with self.assertRaises(ValueError):
                replay.reconstruct(source[j].astype(float), current, values, asdict(cfg))


if __name__ == "__main__":
    unittest.main()

"""Offline checks for the physical letter task, learned turning and the film panel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from experiments.mqr_jepa_letters import DEFAULT, OUTPUT, summarize
from mqr.jepa.letter_predictor import TurnModel, read_weights
from mqr.jepa.letter_scene import GOAL_XY, LetterScene, metrics, scatter


class Letters(unittest.TestCase):
    def test_split(self):
        for key in ("train", "dev", "test"):
            cases = [scatter(key, i) for i in range(24)]
            self.assertEqual(len({tuple(q[:, 0].argsort()) for q in cases}), 24)
            for q in cases:
                distances = np.linalg.norm(q[:, None, :2] - q[None, :, :2], axis=2)
                self.assertGreater(distances[np.triu_indices(4, 1)].min(), .102)
        self.assertEqual(scatter("film", 4)[:, 0].argsort().tolist(), [3, 2, 1, 0])

    def test_gap_and_yaw(self):
        goal = np.column_stack((GOAL_XY, np.full(4, .012)))
        pose = goal.copy()
        self.assertTrue(metrics(pose, np.zeros(4), goal)["precise"])
        pose[1, 0] -= .003
        pose[2, 0] += .003
        self.assertFalse(metrics(pose, np.zeros(4), goal)["precise"])
        self.assertFalse(metrics(goal, np.full(4, .1), goal)["precise"])

    def test_published_checkpoint(self):
        """Check the released weights without downloads or episode records."""
        folder = Path(__file__).resolve().parent / "artifacts/letters"
        report = json.loads((folder / "metrics.json").read_text())
        path = folder / "turn_ring.npz"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), report["checkpoint"]["sha256"])
        model = read_weights(path, "ring")
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(count, report["training"]["ring"]["trainable_parameters"])

        # Two synthetic observations of J differ only in their pre-grasp yaw.
        history = torch.zeros(2, 3, 10)
        history[:, :2, 0] = torch.tensor([-.5, .5])[:, None]
        history[:, :2, 1] = 1.
        history[:, 0, 2] = history[:, 1, 3] = history[:, 2, 4] = 1.
        history[:, :, 6] = 1.
        turns, scores = model.plan(history)
        self.assertTrue(torch.isfinite(scores).all())
        torch.testing.assert_close(turns, -history[:, 1, 0], atol=.05, rtol=0.)

    def test_history_clear(self):
        torch.manual_seed(7)
        model = TurnModel("ring").eval()
        x = torch.zeros(2, 3, 10)
        x[0, :2, 0] = .7
        x[1, :2, 0] = -.6
        _, cost = model.plan(x, clear=True)
        torch.testing.assert_close(cost[0], cost[1], atol=1e-7, rtol=1e-6)
        # Deployment scores one command at a time, identical CPU kernel layout.
        self.assertTrue(torch.equal(model.plan(x[:1], clear=True)[1],
                                    model.plan(x[1:], clear=True)[1]))
        self.assertEqual(cost.shape[1], 545)

    @unittest.skipUnless((OUTPUT / "film_ring.json").exists(), "no local film dataset")
    def test_film_decisions(self):
        film = json.loads((OUTPUT / "film_ring.json").read_text())
        self.assertEqual(summarize(film["rows"]), film["summary"])
        model = read_weights(OUTPUT / "turn_ring.npz", "ring")
        for row in film["rows"]:
            for move in row["moves"]:
                x = torch.tensor(move["x"])[None]
                self.assertEqual(float(x[0, 2, 0]), 0.)
                action, _ = model.plan(x)
                self.assertEqual(float(action), move["turn"])
                self.assertAlmostEqual(float(action), move["applied"])

    @unittest.skipUnless((DEFAULT / "sim/jepa.xml").exists() and
                         (OUTPUT / "film_ring.json").exists(), "no pinned assets or trace")
    def test_original_step_and_contacts(self):
        scene = LetterScene(DEFAULT)
        row = json.loads((OUTPUT / "film_ring.json").read_text())["rows"][4]
        scene.reset("film", 4)
        with np.load(OUTPUT / "replay/ring_04.npz") as data:
            for action in data["requested"]:
                scene.advance(action)
            np.testing.assert_array_equal(scene.data.qpos, data["final"])
        result = scene.result()
        self.assertEqual(result["final"], row["final"])
        self.assertTrue(result["sorted_and_lifted"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

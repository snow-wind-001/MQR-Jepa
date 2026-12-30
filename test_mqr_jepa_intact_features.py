"""Check E1 per-solve representation diagnostics without a checkpoint or renderer."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from analysis.mqr_jepa_intact_conditioning import evaluate_draw, initial_blocks, replay, variants
from analysis.mqr_jepa_intact_features import inspect_identity, motion, spectrum, unpack
from analysis.mqr_jepa_intact_render import retrieval, view_gap
from experiments.mqr_jepa_intact_eval import packed_array
from test_mqr_jepa_intact_audit import record


class FeatureTests(unittest.TestCase):
    def test_restoration_nearest_neighbour_excludes_collapsed_ties(self):
        z = np.eye(6)
        self.assertEqual(retrieval(z, z)["strict_top1"], 6)
        self.assertEqual(retrieval(z, z[::-1])["strict_top1"], 0)
        self.assertEqual(retrieval(z*0, z*0)["strict_top1"], 0)
        x = np.zeros((4, 2, 2, 3), dtype=np.uint8)
        y = x.copy()
        y[2] = 255
        result = view_gap(x, y)
        self.assertEqual(result["equal_frames"], 3)
        self.assertEqual(result["mae"], 255/4)
        with self.assertRaisesRegex(ValueError, "RGB"):
            view_gap(x, y.astype(float))

    def test_offline_replay_keeps_the_real_start_and_five_executed_blocks(self):
        class Predictor:
            predictor = SimpleNamespace(pos_embedding=torch.zeros(1, 3, 2))

            def rollout_one_step(self, z, action, history, n):
                step = .9 * z[:, -1] + action[:, :2]
                return torch.cat([z, step[:, None]], 1), torch.cat([history, action[:, None]], 1)

        model = Predictor()
        direct, replayed = record(), record("identity")
        rng = np.random.default_rng(932)
        cmd = rng.normal(size=(3, 5, 10)).astype(np.float32)
        for entry in (direct, replayed):
            call = entry["trace"]["solver_calls"][0]
            call.update(plan_sha256=packed_array(cmd)["sha256"],
                        per_slot_sha256=[packed_array(row)["sha256"] for row in cmd])
        trace = replayed["trace"]
        trace["initial_blocks"] = packed_array(cmd)
        x = torch.from_numpy(initial_blocks(replayed))
        for flag in ("reverse_blocks", "swap_2_3"):
            torch.testing.assert_close(variants(x)[flag].sum(1), x.sum(1))
        first = np.zeros((3, 7, 2), dtype=np.float32)
        first[:, 0] = rng.normal(size=(3, 2))
        first[:, 2:] = replay(model, torch.from_numpy(first[:, 0]), x)
        follow = first[1:].copy()
        follow[:, 0] = first[1:, -1]
        trace["identity_latents"] = [packed_array(first), packed_array(follow)]
        trace["plans"][1].update(endpoint_mse=[0., 0.],
                                 persistence_mse=np.square(follow[:, 0]-first[1:, 0]).mean(1).tolist())
        result = evaluate_draw(direct, replayed, model, "cpu")
        self.assertEqual(result["mean_mse"]["executed"], 0.)
        self.assertEqual(result["slots"], [1, 2])
        self.assertGreater(result["mean_mse"]["reverse_blocks"], 0.)
        trace["initial_blocks"] = packed_array(cmd[:, ::-1])
        with self.assertRaisesRegex(ValueError, "first plan"):
            initial_blocks(replayed)

    def test_insufficient_rank_and_zero_variance(self):
        self.assertEqual(spectrum(np.ones((4, 10)))["rank"], 0.)
        self.assertIsNone(spectrum(np.ones((1, 4)))["rank_fraction"])
        row = spectrum(np.eye(6, dtype=np.float32))
        self.assertEqual(row["rank_ceiling"], 5)
        self.assertAlmostEqual(row["rank_fraction"], 1.)
        self.assertAlmostEqual(spectrum(np.arange(15).reshape(5, 3))["rank"], 1.)

    def test_mismatched_motion_excludes_same_episode(self):
        a = np.array([[1.], [2.], [4.]])
        out = motion(a, a, np.array([1, 1, 3]))
        self.assertEqual(out["vs_persistence"], 0.)
        self.assertAlmostEqual(out["cross_episode_mse"], (9 + 4 + 6.5)/3)
        self.assertIsNone(motion(a, a, np.ones(3))["vs_cross_episode"])

    def test_prediction_scores_only_survivors_not_goals(self):
        base, replay = record(), record("identity")
        first = np.zeros((3, 7, 4), dtype=np.float32)
        first[:, 1] = 10.
        first[:, -1] = 2.
        second = np.ones((2, 7, 4), dtype=np.float32)
        second[:, 0] = 4.
        second[:, 1] = 10.
        trace = replay["trace"]
        trace["identity_latents"] = [packed_array(first), packed_array(second)]
        trace["plans"][1].update(endpoint_mse=[4., 4.], persistence_mse=[16., 16.])
        r = inspect_identity(base, replay)
        self.assertEqual(r["replanned"], 2)
        self.assertEqual(r["motion"]["vs_persistence"], .25)
        self.assertEqual(r["initial"]["rows"], 3)
        self.assertEqual(r["max_relative_goal_error"], 0.)
        second[1, 1] = 7.
        trace["identity_latents"][1] = packed_array(second)
        with self.assertRaisesRegex(ValueError, "Goal changed"):
            inspect_identity(base, replay)
        second[1, 1] = 10.
        trace["identity_latents"][1] = packed_array(second)
        with self.assertRaisesRegex(ValueError, "align"):
            trace["plans"][1]["endpoint_mse"][0] = 16.
            inspect_identity(base, replay)
        with self.assertRaisesRegex(ValueError, "digest"):
            blob = trace["identity_latents"][0]
            blob["sha256"] = "wrong"
            unpack(blob, 3)


if __name__ == "__main__":
    unittest.main()

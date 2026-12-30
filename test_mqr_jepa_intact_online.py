"""No-network, deterministic tests of learning only from completed E1 batches."""
import unittest

import numpy as np
import torch

from analysis.mqr_jepa_intact_prequential import score_stream
from experiments.mqr_jepa_intact_eval import packed_array
from mqr.jepa.intact_online import BlockRidge, CompletedBatchMemory, plan_features
from test_mqr_jepa_intact_audit import record


def synthetic_batch(seed, episodes, offset):
    r = record("identity")
    r.update(eval_seed=seed, starts=[[i, 0] for i in episodes], rollout_started_ns=10*seed,
             rollout_finished_ns=10*seed+4, actuator="nominal", render_environment={}, motor_sha256="m1")
    trace = r["trace"]
    blocks = np.ones((3, 5, 10), dtype=np.float32)
    trace["initial_blocks"] = packed_array(blocks)
    trace["solver_calls"][0].update(plan_sha256=trace["initial_blocks"]["sha256"],
                                    per_slot_sha256=[packed_array(row)["sha256"] for row in blocks])
    first = np.zeros((3, 7, 4), dtype=np.float32)
    first[:, 1] = 8.
    first[:, -1] = 2.
    follow = first[1:].copy()
    follow[:, 0] = 2. + np.asarray(offset)[:, None]
    trace["identity_latents"] = [packed_array(first), packed_array(follow)]
    trace["plans"][1]["endpoint_mse"] = np.square(offset).tolist()
    return r


class CompletedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1703)
        self.z, self.goal = torch.randn(2, 4, 9, dtype=torch.float64)
        self.forecast = torch.randn(4, 5, 9, dtype=torch.float64)
        self.commands = torch.randn(4, 5, 10, dtype=torch.float64)
        self.inputs = (self.z, self.goal, self.forecast, self.commands)

    def test_online_qr_matches_all_rows_ridge(self):
        a = torch.randn(13, 7, dtype=torch.float64)
        y = torch.randn(13, 9, dtype=a.dtype)
        model = BlockRidge.start(a, 9, ridge=.5)
        self.assertEqual(model.predict(a).count_nonzero(), 0)
        for lo, hi in [(0, 3), (3, 8), (8, 13)]:
            model.observe(a[lo:hi], y[lo:hi])
            expected = torch.linalg.solve(a[:hi].T @ a[:hi] + .5 * torch.eye(7), a[:hi].T @ y[:hi])
            torch.testing.assert_close(model.predict(a), a @ expected, rtol=1e-12, atol=1e-12)
            self.assertEqual(model.count, hi)

    def test_barrier_and_episode_dedup_include_early_terminations(self):
        bank = CompletedBatchMemory()
        cold, keep = bank.predict([1, 2, 3, 4], 10, *self.inputs)
        self.assertEqual(keep, [0, 1, 2, 3])
        for k, p in cold.items():
            expected = {"persistence": self.z, "expert_goal": self.goal}.get(k, self.forecast[:, -1])
            torch.testing.assert_close(p, expected)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            bank.predict([5, 6, 7, 8], 15, *self.inputs)
        self.assertEqual(bank.count, 0)
        actual = self.forecast[:, -1] + 3.
        self.assertEqual(bank.finish(20, [0, 2], actual[[0, 2]]), 2)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            bank.predict([1, 2, 5, 6], 17, *self.inputs)
        warm, keep = bank.predict([1, 2, 5, 6], 23, *self.inputs)
        self.assertEqual(keep, [2, 3])
        torch.testing.assert_close(warm["history_mean"], actual)
        self.assertFalse(torch.equal(warm["path_ring"], cold["path_ring"]))
        actual[:2] += 100.
        self.assertEqual(bank.finish(45, [0, 1, 3], actual[[0, 1, 3]]), 1)
        after, _ = bank.predict([5, 6, 7, 8], 46, *self.inputs)
        torch.testing.assert_close(after["history_mean"], self.forecast[:, -1] + 3.)
        self.assertEqual(bank.finish(47, [], actual[:0]), 0)
        self.assertEqual(bank.count, 3)
        with self.assertRaisesRegex(ValueError, "before"):
            bank.finish(47, [], actual[:0])

    def test_features_keep_matched_readout_dim_and_isolate_slots(self):
        features = plan_features(*self.inputs)
        rows = [3, 0]
        subset = plan_features(*(x[rows] for x in self.inputs))
        for k, v in features.items():
            self.assertTrue(torch.equal(v[:, 0], torch.ones_like(v[:, 0])))
            torch.testing.assert_close(subset[k], v[rows])
        for k in ("path_ring", "path_swap", "path_sum", "path_last", "start", "endpoint"):
            self.assertEqual(features[k].shape, (4, 10))
        self.assertFalse(torch.allclose(features["path_ring"], features["path_swap"]))

    def test_score_stream_alignment_and_temporal_barrier(self):
        early = synthetic_batch(501, [2, 3, 4], [1., 2.])
        mid = synthetic_batch(502, [1, 2, 7], [80., 3.])
        late = synthetic_batch(503, [8, 9, 10], [2., 2.])
        result = score_stream([late, early, mid], "cpu")
        self.assertEqual(result["warm_scored"], 3)
        self.assertEqual(result["n_started"], 9)
        self.assertEqual(result["unique_episodes"], 8)
        self.assertEqual(result["total_written"], 5)
        self.assertEqual(result["batches"][1]["eligible_slots"], [2])
        self.assertEqual(result["batches"][1]["n_replanned_excluded"], 1)
        self.assertAlmostEqual(result["warm_mse"]["history_mean"], .75)
        self.assertAlmostEqual(result["warm_mse"]["goal_interpolation"], .75)
        self.assertAlmostEqual(result["warm_batch_macro_mse"]["history_mean"], 1.125)
        self.assertAlmostEqual(result["warm_mse"]["frozen"], 17/3)
        late["actuator"] = "lag1"
        with self.assertRaisesRegex(ValueError, "contamination"):
            score_stream([early, late], "cpu")

    def test_all_repeated_batches_have_no_warm_denominator(self):
        rows = [synthetic_batch(i, [2, 3, 4], [2., 1.]) for i in (501, 502)]
        result = score_stream(rows, "cpu")
        self.assertEqual(result["warm_scored"], 0)
        self.assertEqual(result["warm_batches"], 0)
        self.assertEqual(result["warm_mse"], {})
        self.assertEqual(result["total_written"], 2)


if __name__ == "__main__":
    unittest.main()

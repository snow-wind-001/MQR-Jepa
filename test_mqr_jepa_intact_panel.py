"""Network-free E1 protocol and time-split checks without official samples."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis.mqr_jepa_intact_shrinkage import CUT, aggregate, fixed_scale, score
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_eval import array_digest, packed_array


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.spec = panel.design("frame_ring", ["frame_swap", "frame_sum"], .5, .75, 4)

    def test_complete_grid_and_controls(self):
        paths = panel.filenames(self.spec)
        self.assertEqual(len(paths), 36*5)
        self.assertEqual(len(set(paths.values())), len(paths))
        self.assertEqual(self.spec["workers"], dict(tworoom=1, pusht=1, reacher=1, cube=4))
        self.assertEqual(paths["official-cube-s3072-e1-frame_ring.json"], ("cube", 3072, 1, "frame_ring"))
        for modes in ([], ["frame_ring"], ["frame_sum"]*2, ["transport_ring"], ["identity"]):
            with self.assertRaises(ValueError):
                panel.design("frame_ring", modes, .5, .75, 1)
        with self.assertRaises(ValueError):
            panel.design("path_ring", ["path_swap"], 0., .75, 1)

    def test_missing_pusht_seed_must_be_bound_even_on_resume(self):
        self.assertEqual(self.spec["missing_reset_seed"], {"pusht":reset.RULE})
        for mode in ("direct", "identity", "inverse_sum", "replan_ring", "frame_swap"):
            self.assertEqual(panel.entrypoint((mode,), "pusht"), panel.RESET_PATH)
        row = {"task":"pusht", "eval_seed":0, "n_eval":2, "trace":{"primitive_steps":50},
               "environment_seeds":None}
        with self.assertRaisesRegex(ValueError, "missing"):
            reset.validate(row)
        row["paired_reset"] = dict(rule=reset.RULE, seeds=[0, 1], implementation=reset.implementation(),
                                   reset_sha256="01"*32, restored_sha256="02"*32,
                                   physical_prefix=["03"*32]*25)
        reset.validate(row)
        with self.assertRaisesRegex(ValueError, "outside"):
            reset.validate({**row, "task":"cube"})
        for key, value in (("seeds", [1, 2]), ("physical_prefix", ["aa"*32]*24), ("rule", "random"),
                           ("implementation", "ab"*32), ("reset_sha256", "x"*64)):
            with self.assertRaises(ValueError):
                reset.validate({**row, "paired_reset":{**row["paired_reset"], key:value}})
        altered = deepcopy(row)
        altered["paired_reset"]["physical_prefix"][-1] = "04"*32
        with self.assertRaisesRegex(ValueError, "prefix"):
            panel.validate_pair(row, altered)

    def test_physical_prefix_includes_25_and_excludes_post_intervention_steps(self):
        class World:
            num_envs = 2

            def reset(self, seed=None, options=None):
                self.envs = SimpleNamespace(seeds=[seed, seed+1], step=self.step)
                self.t = 0
                return options

            def step(self):
                self.t += 1

            def _run(self):
                for _ in range(50):
                    self.envs.step()
                return self.t

        original_reset, original_run = World.reset, World._run
        with patch.object(reset, "physics", side_effect=lambda w: bytes([w.t])), \
                reset.common_prefix(World, 0) as receipt:
            w = World()
            with self.assertRaisesRegex(ValueError, "dataset seed"):
                w.reset(seed=0)
            self.assertEqual(w.reset(options={"a":7}), {"a":7})
            self.assertEqual(w._run(), 50)
            self.assertEqual(receipt["seeds"], [0, 1])
            self.assertEqual(receipt["physical_prefix"],
                             [reset.sha256(bytes([i])).hexdigest() for i in range(1, 26)])
            with self.assertRaises(ValueError):
                w.reset()
        self.assertIs(World.reset, original_reset)
        self.assertIs(World._run, original_run)

    def test_replan_dispatch_and_source_binding_including_partial_resume(self):
        spec = panel.design("replan_ring", ["replan_fixed", "replan_swap"], .5, .75, 4)
        self.assertEqual(panel.entrypoint(tuple(spec["modes"])), panel.REPLAN_PATH)
        self.assertEqual(panel.entrypoint(("replan_fixed",)), panel.REPLAN_PATH)
        self.assertEqual(panel.entrypoint(("direct", "identity")), panel.EVAL_PATH)
        for arm in ("replan_ring", "replan_fixed", "replan_swap"):
            settings = spec["adapters"][arm]
            self.assertEqual(settings["mode"], arm)
            self.assertEqual(settings["gain"], .5)
            self.assertEqual(settings["sources"], {
                str(p.relative_to(panel.ROOT)):panel.evaluator.sha256_file(p) for p in (
                    panel.REPLAN_PATH, panel.ROOT/"mqr/jepa/intact_replan.py")})
        with self.assertRaisesRegex(ValueError, "harmonic"):
            panel.design("replan_ring", ["replan_fixed"], .5, .5, 4)

    def test_fixed_gain_changes_intent_without_learning_endpoint_error(self):
        item = {"uses_endpoint_error": False, "slots": [4, 7, 9]}
        cell = {"mode": "replan_fixed", "trace": {"plans": [{}, item]}}
        replay = {"replanned": 3, "active_each_block": [2, 3, 3, 2, 0], "active_any_block": 3,
                  "nonzero_updates": 2, "changed_executed": 2, "rescued": 1, "harmed": 0}
        evidence = panel.replan_counts(cell, replay)
        self.assertEqual(evidence["uses_prediction_error"], 0)
        self.assertEqual(evidence["changed_first_intent"], 2)
        self.assertEqual(evidence["changed_any_intent"], 3)
        self.assertEqual(evidence["changed_sent"], 2)
        cell["mode"] = "replan_ring"
        with self.assertRaisesRegex(ValueError, "Feedback"):
            panel.replan_counts(cell, replay)
        item["uses_endpoint_error"] = True
        self.assertEqual(panel.replan_counts(cell, replay)["uses_prediction_error"], 3)

    def test_precommit_and_input_checks(self):
        with TemporaryDirectory() as tmp, patch.object(panel, "environment", return_value={}), \
                patch.object(panel, "sources", return_value={"script":"one"}):
            folder = Path(tmp)
            panel.make_lock(folder, self.spec, "synthetic no evaluation")
            lock = panel.read(folder/"design.json")
            self.assertEqual(self.spec, panel.validate_lock(lock))
            with self.assertRaises(FileExistsError):
                panel.make_lock(folder, self.spec, "overwrite")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                panel.inventory(folder, lock, True)
            corrupt = deepcopy(lock)
            corrupt["design"]["adapters"]["frame_ring"]["gain"] = .75
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                panel.validate_lock(corrupt)
            lock["code"]["script"] = "two"
            with self.assertRaisesRegex(ValueError, "changed"):
                panel.validate_lock(lock)
            (folder/"dev-tworoom-s0-e100-identity.json").touch()
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                panel.inventory(folder, lock)
            with self.assertRaisesRegex(ValueError, "before evaluation"):
                panel.make_lock(folder, self.spec, "after")

    def test_intervention_must_follow_selection(self):
        lock = {"design":self.spec, "created_ns":100, "code":{}}
        key = ("pusht", 3072, 0, "direct")
        row = dict(zip(("task","train_seed","eval_seed","mode"), key))
        row.update(rollout_started_ns=99, rollout_finished_ns=101)
        with self.assertRaisesRegex(ValueError, "predates"):
            panel.validate_row(lock, row, key)

    def test_resume_cannot_exchange_candidate_or_register_past_cell(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            panel.create(folder/"design.json", {"design":self.spec})
            h = panel.evaluator.sha256_file(folder/"design.json")
            name = "official-pusht-s3072-e0-direct.json"
            panel.bind_cell(folder, name, h, before=True)
            request = panel.read(folder/"requests"/name)
            panel.bind_cell(folder, name, h, before=True)
            self.assertEqual(request, panel.read(folder/"requests"/name))
            panel.create(folder/name, {"rollout_started_ns":request["requested_ns"]+1})
            panel.bind_cell(folder, name, h)
            with self.assertRaisesRegex(ValueError, "Existing cell"):
                panel.bind_cell(folder, name, h, before=True)
            unbound = "official-pusht-s3072-e1-direct.json"
            panel.create(folder/unbound, {"rollout_started_ns":1})
            with self.assertRaisesRegex(ValueError, "retrospectively"):
                panel.bind_cell(folder, unbound, h, before=True)
            (folder/"design.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Different selection"):
                panel.bind_cell(folder, name, h)
            altered = panel.evaluator.sha256_file(folder/"design.json")
            with self.assertRaisesRegex(ValueError, "Request"):
                panel.bind_cell(folder, name, altered)


class ShrinkageTests(unittest.TestCase):
    def test_scalar_bounds(self):
        x = np.arange(8.).reshape(2, 4)
        self.assertAlmostEqual(fixed_scale(x, .152*x), .152/1.05)
        self.assertEqual(fixed_scale(x, -8.*x), -.5)
        self.assertEqual(fixed_scale(np.zeros_like(x), x), 0.)
        with self.assertRaises(ValueError):
            fixed_scale(x, x[:1])

    def samples(self, change: float):
        raw, seen, predictions = [], [], []
        for b in range(28):
            starts = [[b*24+i, 0] for i in range(24)]
            base = {"batch":b, "starts":starts}
            z = np.ones((24, 7, 3), dtype=np.float32)
            z[:, 0] = 0.
            stats = np.array([[0., 0.], [1., 1.]])
            actions = np.zeros((24, 5, 10), np.float32)
            trace = {"identity_latents":[packed_array(z)], "live_steps":[25]+[7]*23,
                     "initial_blocks":packed_array(actions), "primitive_mean_scale":stats.tolist(),
                     "action_statistics_sha256":array_digest(stats),
                     "solver_calls":[{"plan_sha256":array_digest(actions),
                                      "per_slot_sha256":[array_digest(x) for x in actions]}]}
            raw.append({**base, "rollout":{"trace":trace}, "hidden":"nominal"})
            target = np.full((1, 3), 1.25 if b < CUT else change, dtype=np.float32)
            seen.append({**base, "measurements":{"25":{"embedding":packed_array(target), "live":[0]}}})
            err = [float((target[0, 0]-1.)**2)]
            coefficient = .25/1.05 if b == CUT else 0.
            corrected = [(1.+coefficient-float(target[0, 0]))**2]
            predictions.append({"batch":b, "condition":"nominal", "live":[0], "part":"other",
                                "before":{"longitudinal":coefficient, "ring":0.},
                                "squared_errors":{"frozen":err, **{m:corrected for m in
                                    ("longitudinal","ring","sum","swap","ema")}}})
        return raw, seen, predictions

    def test_calibration_prefix_and_survival(self):
        raw, obs, pred = self.samples(2.)
        a = score(raw, obs, 5, pred)
        other, seen, reports = self.samples(-8.)
        b = score(other, seen, 5, reports)
        self.assertEqual(a["scale"], b["scale"])
        self.assertAlmostEqual(a["scale"]["longitudinal"], .25/1.05)
        self.assertEqual(a["n_calibration"], CUT)
        self.assertEqual(aggregate(a["rows"], True)["all"]["n"], 28-CUT)
        self.assertNotIn("static", a["rows"][0]["mse"])
        self.assertNotEqual(a["rows"][-1]["mse"]["static"], b["rows"][-1]["mse"]["static"])
        raw[-1]["starts"][0] = raw[0]["starts"][0]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            score(raw, obs, 5, pred)


if __name__ == "__main__":
    unittest.main()

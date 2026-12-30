"""Network-free checks of causal paired E1 evaluation."""
from __future__ import annotations

import base64
from copy import deepcopy
from hashlib import sha256
import unittest
import zlib

import numpy as np

from analysis.mqr_jepa_intact_audit import (
    REVISION, applied, check_cell, dev_starts, executed, paired, starts_from_rows, summarize,
)
from analysis.mqr_jepa_intact_effects import compare, contrast
from experiments.mqr_jepa_intact_eval import (
    ACTUATORS, HiddenActuator, canonical_pairs, array_digest, packed_array, validate_actuator,
)


def action_log(t, changed=False):
    a = np.zeros((t["primitive_steps"], len(t["live_steps"]), 2), dtype="<f4")
    for i, steps in enumerate(t["live_steps"]):
        a[steps:, i] = np.nan
    if changed:
        a[25, 1] = 0.2
    t.update(executed={"shape": list(a.shape), "dtype": a.dtype.str,
                       "zlib_base64": base64.b64encode(zlib.compress(a.tobytes())).decode("ascii")},
             all_actions_sha256=sha256(a.tobytes()).hexdigest(),
             first_plan_executed_sha256=sha256(a[:25].tobytes()).hexdigest())


def record(mode="direct"):
    calls = [
        {"step": 0, "slots": [0, 1, 2], "inputs": {"pixels": "a", "goal": "b", "action": "c"},
         "plan_sha256": "A", "per_slot_sha256": ["a", "b", "c"]},
        {"step": 25, "slots": [1, 2], "inputs": {"pixels": "x", "goal": "y", "action": "z"},
         "plan_sha256": "B", "per_slot_sha256": ["d", "e"]},
    ]
    t = {"solver_calls": calls, "primitive_steps": 50, "live_steps": [4, 50, 36],
         "initial_history_sha256": "hist", "action_statistics_sha256": "stats",
         "first_plan_executed_sha256": "first", "all_actions_sha256": "all"}
    action_log(t)
    if mode != "direct":
        t["plans"] = [
            {"online_updates": 0, "nonzero_updates": 0, "batch": 3, "slots": [0, 1, 2], "forward_calls": 5},
            {"online_updates": 2 if mode == "ring" else 0, "nonzero_updates": 0, "slots": [1, 2],
             "batch": 2, "forward_calls": 5, "max_previous_action_error": 0.},
        ]
    fields = ("get_cost_calls", "candidate_action_sequences", "candidate_action_steps",
              "configured_candidate_sequences_per_solve", "final_mean_rescored_sequences")
    return {
        "mode": mode, "split": "dev", "statistics": "exclude_dev_and_reserved", "manifest_sha256": "m",
        "n_eval": 3, "trace": t, "eval_seed": 512, "train_seed": 0, "task": "tworoom",
        "reference_commit": REVISION, "sdpa": {"effective_policy": "math_only"},
        "action_history": {"mode": "expert_continuation", "slots": 5, "target_action_visible": False,
                           "current_dataset_row_action_used": False},
        "contract": {"solver_target": "direct_solver.DirectSolver", "search_initialization": "none-zero-search"},
        "H": 5, "RH": 5, "action_block": 5, "goal_offset": 25, "primitive_budget": 50,
        "evaluation_config": {"eval": {"num_eval": 3, "dataset_name": "tworoom", "goal_offset_steps": 25,
                                       "eval_budget": 50}, "world": {"num_envs": 3}, "seed": 512, "policy": "a",
                              "plan_config": {"horizon": 5, "receding_horizon": 5, "action_block": 5}},
        "checkpoint": {"policy_id": "a"}, "successes": 2, "episode_successes": [1, 0, 1],
        "starts": [[11, 0], [12, 3], [13, 7]], "versions": {}, "torch": "fake",
        "runtime_source_sha256": {}, "physical_gpu_uuid": "fixture", "environment_seeds": [0, 1, 2],
        "script_sha256": "r", "adapter_sha256": "a",
        "adapter": None if mode == "direct" else {"mode": mode, "gain": .5},
        "solver_timing": {"num_solves": 2, "forward_calls_sum": 10, **{k+"_sum": 0 for k in fields}},
    }


class E1Tests(unittest.TestCase):
    def test_check_real_forward_counts_and_context_independently_of_solver_counters(self):
        direct, identity = record(), record("identity")
        for data in (direct, identity):
            data.update(world_sha256="b"*64, frame_sha256="a"*64, simulation_workers=1)
            data["trace"]["module_inputs"] = [
                {"encoder": [[n, 3, 224, 224]]*2,
                 "predictor": [[n, l, 192] for l in (1, 2, 3, 3, 3)],
                 "intent_actor": [[n, 192]]*5,
                 "action_encoder": [[n, l, 10] for l in (1, 1, 1, 1, 2, 1, 3, 1, 3, 1, 3)]}
                for n in (3, 2)]
            check_cell(data)
        paired(direct, identity)
        for k in ("encoder", "predictor", "intent_actor", "action_encoder"):
            manipulated = deepcopy(identity)
            manipulated["trace"]["module_inputs"][1][k].pop()
            with self.assertRaisesRegex(ValueError, "calls"):
                check_cell(manipulated)
        corrupted = deepcopy(identity)
        corrupted["trace"]["module_inputs"][0]["predictor"][1][1] = 3
        with self.assertRaisesRegex(ValueError, "context"):
            check_cell(corrupted)
        with self.assertRaisesRegex(ValueError, "call sizes"):
            paired(direct, corrupted)

    def test_path_attribution_requires_same_cost_and_same_endpoint(self):
        x, y = record("path_ring"), record("path_swap")
        for row in (x, y):
            row["trace"]["plans"][1].update(online_updates=2, max_path_norm2_error=2e-7,
                                            endpoint_mse=[.1, .2], persistence_mse=[.3, .4])
            for plan in row["trace"]["plans"]:
                plan["forecast_bytes"] = 12 * plan["batch"]
        x["trace"]["solver_calls"][1].update(plan_sha256="C", per_slot_sha256=["f", "e"])
        action_log(x["trace"], changed=True)
        x.update(successes=3, episode_successes=[1, 1, 1])
        out = contrast([(x, y)])
        self.assertEqual(out["counts"]["rescued"], 1)
        self.assertEqual(out["counts"]["n_changed_l2_over_1e_4"], 1)
        self.assertAlmostEqual(out["macro_delta"], 1/3)
        for key, value in (("forecast_bytes", 25), ("endpoint_mse", [.1, .1])):
            edited = deepcopy(y)
            edited["trace"]["plans"][1][key] = value
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                compare(x, edited)

    def test_actuator_is_hidden_and_excluded_from_official_trials(self):
        for kind in ACTUATORS[1:]:
            with self.assertRaises(ValueError):
                validate_actuator("official", "tworoom", kind)
            with self.assertRaises(ValueError):
                validate_actuator("dev", "reacher", kind)
            validate_actuator("dev", "pusht", kind)
            r = record()
            r["actuator"] = kind
            trace = r["trace"]
            action_log(trace, changed=True)
            before = executed(r)
            buf = np.full_like(before, np.nan)
            for i, steps in enumerate(trace["live_steps"]):
                received = []
                port = HiddenActuator(received.append, kind)
                for x in before[:steps, i]:
                    port(x)
                buf[:steps, i] = received
            trace["applied"] = packed_array(buf)
            np.testing.assert_equal(applied(r), buf)
            np.testing.assert_equal(executed(r), before)
            self.assertFalse(np.array_equal(before, buf, equal_nan=True))
            if kind == "lag1":
                np.testing.assert_equal(buf[26, 1], before[25, 1])
            with self.assertRaisesRegex(ValueError, "actuator"):
                paired(r, record("identity"))
            trace["applied"] = packed_array(before)
            with self.assertRaisesRegex(ValueError, "trajectory"):
                applied(r)
            r["split"] = "official"
            with self.assertRaisesRegex(ValueError, "actuator"):
                applied(r)

    def test_dev_sampler_and_canonical_draw_are_independently_reproducible(self):
        lengths = np.arange(46, 88)
        ep = np.repeat(np.arange(len(lengths)), lengths)
        step = np.concatenate([np.arange(n) for n in lengths])
        canonical = canonical_pairs(ep, step, 1)
        self.assertEqual([list(k) for k in canonical], starts_from_rows(ep, step, 1))
        self.assertEqual(100, len(set(canonical)))
        self.assertNotIn((41, int(lengths[-1] - 26)), canonical)
        dev = dev_starts(list(range(6, 30)), lengths, 12, 87)
        self.assertEqual(len(set(k[0] for k in dev)), 12)
        self.assertTrue(all(6 <= i < 30 and 0 <= t < lengths[i] - 25 for i, t in dev))

    def test_early_termination_preserves_full_denominator(self):
        a = record()
        b = record("ring")
        b["trace"]["solver_calls"][1].update(plan_sha256="C", per_slot_sha256=["f", "e"])
        b["trace"].update(all_actions_sha256="diff", primitive_steps=36, live_steps=[4, 30, 36])
        action_log(b["trace"], changed=True)
        b["trace"]["plans"][1]["nonzero_updates"] = 1
        b.update(episode_successes=[1, 1, 1], successes=3)
        check_cell(a)
        check_cell(b)
        row = paired(a, b)
        self.assertEqual((row["rescued"], row["harmed"], row["replanned"]), (1, 0, 2))
        self.assertAlmostEqual(row["delta_replanned"], .5)
        self.assertAlmostEqual(row["delta"], 1/3)

    def test_single_solve_success(self):
        r = record()
        r["trace"]["solver_calls"].pop()
        r["trace"].update(live_steps=[1, 4, 9], primitive_steps=9)
        action_log(r["trace"])
        r["solver_timing"].update(num_solves=1, forward_calls_sum=5)
        r.update(successes=3, episode_successes=[1, 1, 1])
        check_cell(r)
        r["solver_timing"]["candidate_action_sequences_sum"] = 1
        with self.assertRaisesRegex(ValueError, "search"):
            check_cell(r)

    def test_identity_and_shuffled_starts_rejected(self):
        a, b = record(), record("identity")
        self.assertEqual(paired(a, b)["delta"], 0)
        for key in ("initial_history_sha256", "all_actions_sha256", "first_plan_executed_sha256"):
            changed = deepcopy(b)
            changed["trace"][key] = "bad"
            with self.assertRaises(ValueError):
                paired(a, changed)
        b["starts"].reverse()
        with self.assertRaisesRegex(ValueError, "starts"):
            paired(a, b)

    def test_unexecuted_suffix_cannot_explain_new_outcome(self):
        b = record("ring")
        b["trace"]["solver_calls"][1].update(plan_sha256="C", per_slot_sha256=["d", "f"])
        self.assertEqual(paired(record(), b)["changed_executed"], 0)
        b["successes"], b["episode_successes"] = 3, [1, 1, 1]
        with self.assertRaisesRegex(ValueError, "without action change"):
            paired(record(), b)

    def test_two_room_effective_command_after_clipping(self):
        a, b = record(), record("ring")
        b["trace"]["solver_calls"][1].update(plan_sha256="X", per_slot_sha256=["new", "e"])
        for r, value in ((a, 1.2), (b, 1.7)):
            trace = r["trace"]
            vals = np.zeros((50, 3, 2), dtype="<f4")
            for i, end in enumerate(trace["live_steps"]):
                vals[end:, i] = np.nan
            vals[26, 1, 0] = value
            trace.update(executed=packed_array(vals), all_actions_sha256=sha256(vals.tobytes()).hexdigest(),
                         first_plan_executed_sha256=sha256(vals[:25].tobytes()).hexdigest())
        stats = paired(a, b)
        self.assertEqual(stats["changed_executed"], 1)
        self.assertEqual(stats["effective_changed_after_clamp"], 0)
        self.assertEqual(stats["adapted_clipped_steps"], 1)
        b.update(successes=3, episode_successes=[1, 1, 1])
        with self.assertRaisesRegex(ValueError, "effective control"):
            paired(a, b)

    def test_train_seed_replication_and_hashes(self):
        pairs = []
        for train in (0, 42, 3072):
            a, b = record(), record("ring")
            a["train_seed"] = b["train_seed"] = train
            b["trace"]["solver_calls"][1].update(plan_sha256="C", per_slot_sha256=["f", "e"])
            action_log(b["trace"], changed=True)
            b["successes"], b["episode_successes"] = 3, [1, 1, 1]
            pairs.append((a, b))
        result = summarize(pairs)
        self.assertEqual(result["sign_flip_p_two"], .25)
        self.assertEqual(result["unique_start_count"], 3)
        arr = np.arange(12).reshape(3, 4)
        self.assertEqual(array_digest(arr), array_digest(np.asfortranarray(arr)))
        self.assertNotEqual(array_digest(arr), array_digest(arr.ravel()))


if __name__ == "__main__":
    unittest.main()

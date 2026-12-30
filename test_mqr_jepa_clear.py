"""Data-free invariants for the supplemental CLEAR-LeWM v0.8 evaluation."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_clear_sources as sources
from analysis import mqr_jepa_clear_stopping as stopping
from analysis.mqr_jepa_clear_audit import subset
from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze
from experiments import mqr_jepa_clear as runner
from experiments import mqr_jepa_cube_reset as cube
from experiments.mqr_jepa_intact_eval import packed_array, write_json


class TestClearContracts(unittest.TestCase):
    def test_cube_sequential_reset_pairs_all_rng_sources_and_restores_global_state(self):
        class Box:
            def seed(self, value):
                self.random = np.random.default_rng(value)

        class Env:
            _mode = "task"

            def __init__(self):
                self.variation_space = Box()

            @property
            def action_space(self):
                return Box()

            def reset(self, seed, options):
                self.variation_space.seed(None)
                return (np.random.randint(100), self.np_random.random(),
                        self.variation_space.random.random(),
                        self.action_space.random.random(), self.action_space.random.random())

        def trial(draw, slot):
            obj = Env()
            result = cube._seeded_reset(obj, Env.reset, draw, slot, draw+slot, None)
            self.assertIsNot(obj.action_space, obj.action_space)
            self.assertNotIn("seed", vars(obj.variation_space))
            return result

        state = np.random.get_state()
        result = trial(1, 3)
        after = np.random.get_state()
        self.assertTrue(np.array_equal(state[1], after[1]))
        self.assertEqual(state[2:], after[2:])
        self.assertEqual(result, trial(1, 3))
        self.assertNotEqual(result, trial(2, 2))
        self.assertNotEqual(result[3], result[4])
        with self.assertRaisesRegex(ValueError, "ordered"):
            cube._seeded_reset(Env(), Env.reset, 1, 2, 4, None)

    def test_cube_digest_detects_warmstart_drift_without_position_change(self):
        class CubeEnv:
            _mode = "task"

            def reset(self, **kwargs):
                pass

        class World:
            def reset(self, seed=None, options=None):
                for i, env in enumerate(self.envs.envs):
                    env.unwrapped.reset(seed=seed+i, options=options)

            def _run(self):
                for _ in range(27):
                    self.envs.step()

        world = World()
        world.envs = SimpleNamespace(envs=[SimpleNamespace(unwrapped=CubeEnv())], step=lambda: None)
        with patch.object(cube, "_physics", return_value="b"*64), \
                patch.object(cube, "_seeded_reset"), cube.common_prefix(World, 7) as receipt:
            world.reset()
            world._run()
            with self.assertRaisesRegex(ValueError, "repeated"):
                world._run()
        row = dict(task="cube", n_eval=1, eval_seed=7, cube_reset=receipt, trace=dict(primitive_steps=27))
        cube.validate(row)
        self.assertEqual(len(receipt["physical_prefix"]), 25)
        changed = deepcopy(row)
        changed["cube_reset"]["physical_prefix"][24] = "a"*64
        with self.assertRaisesRegex(ValueError, "integration"):
            cube.validate(changed, receipt)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            cube.validate(dict(row, task="pusht"))

    def test_success_requires_consecutive_post_action_holds(self):
        path = np.array([True, True, False, True, True, True, True])
        self.assertEqual(stopping.first_hit(path, 3), 6)
        self.assertEqual(stopping.first_hit(path, 1), 1)
        self.assertIsNone(stopping.first_hit(path[:5], 3))
        self.assertIsNone(stopping.first_hit(path[:1], 2))
        with self.assertRaises(ValueError):
            stopping.first_hit(path, 0)

    def test_pusht_object_and_joint_thresholds_do_not_mix(self):
        trajectory = np.array([[30., 0, 0, 0, 2*np.pi-.04], [0., 0, 10., 0, 0],
                               [0., 0, 0, 0, np.pi/12]])
        strict, hold = stopping.physical_hits("pusht", "strict", trajectory, np.zeros(5))
        other, brief = stopping.physical_hits("pusht", "moderate", trajectory, np.zeros(5))
        self.assertEqual((hold, brief), (3, 1))
        self.assertEqual(strict.tolist(), [True, False, False])
        self.assertEqual(other.tolist(), [False, True, True])

    def test_reacher_periodic_shoulder_only_vs_endpoint(self):
        states = np.array([[2*np.pi+.01, 0., 0., .02], [0., 2*np.pi+.01, 0., .01]])
        a, b = stopping.physical_hits("reacher", "moderate", states, np.zeros(2))
        x, y = stopping.physical_hits("reacher", "strict", states, np.zeros(4))
        self.assertEqual((a.tolist(), b), ([True, False], 1))
        self.assertEqual((x.tolist(), y), ([False, True], 2))

    def test_cube_symmetry_is_a_proper_rotation(self):
        states = np.zeros((4, 7))
        angles = np.deg2rad([0., 90., 180., 45.])/2
        states[:, 3], states[:, 6] = np.cos(angles), np.sin(angles)
        target = states[0].copy()
        states[0, 1] = .04
        ok, hold = stopping.physical_hits("cube", "strict", states, target)
        self.assertEqual((ok.tolist(), hold), ([False, True, True, False], 3))
        self.assertTrue(stopping.physical_hits("cube", "moderate", states, target)[0].all())

    def test_prefix_compares_real_states_and_target_only_through_first_plan(self):
        base = dict(task="pusht", physical=[dict(target=[1, 2], after=[[t] for t in range(50)])])
        row = deepcopy(base)
        row["physical"][0]["after"][25] = [-1]
        stopping.prefix(row, base)
        row["physical"][0]["after"][24] = [-1]
        with self.assertRaisesRegex(ValueError, "Physical"):
            stopping.prefix(row, base)

    def test_upstream_json_normalizes_tuples_but_rejects_modified_output(self):
        raw = dict(edges=[(1, 2)], outcomes=[True, False])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"world.json"
            write_json(path, raw)
            self.assertEqual(runner.upstream_record(path, raw)["edges"], [[1, 2]])
            with self.assertRaisesRegex(ValueError, "raw record"):
                runner.upstream_record(path, dict(raw, outcomes=[True, True]))
            with self.assertRaises(ValueError):
                runner.upstream_record(path, dict(raw, extra=float("nan")))

    def test_exclude_whole_source_and_label_exact_points_separately(self):
        starts = [(1, 1), (3, 7), (4, 8), (6, 3), (4, 7)]
        status = sources.overlap(starts, {"e1": {(4, 8), (5, 2)},
                                         "pool": {(1, -1)}, "dev": {(4, 3), (3, 7)}})
        self.assertEqual(status["outside"], [3])
        self.assertEqual(status["groups"]["e1"]["same_episode"], [2, 4])
        self.assertEqual(status["groups"]["e1"]["same_start"], [2])
        self.assertEqual(status["groups"]["pool"]["unique_starts"], 0)

    def test_actual_draw_cannot_use_unrun_rows(self):
        length = np.full(400, 96)
        eligible = list(range(len(length)))
        with TemporaryDirectory() as tmp, patch.object(sources, "OUT", Path(tmp)/"clear_v08"):
            path = Path(tmp)/"e1_development/check/dev-pusht-s0-e32171-plain.json"
            valid = sources.dev_starts(eligible, length, 12, 32171)
            write_json(path, dict(starts=valid))
            self.assertEqual(sources.actual_draw("pusht", 32171, 12, eligible, length), valid)
            with self.assertRaises(FileNotFoundError):
                sources.actual_draw("pusht", 32171, 100, eligible, length)
            write_json(path, dict(starts=valid[::-1]))
            with self.assertRaisesRegex(ValueError, "draw"):
                sources.actual_draw("pusht", 32171, 12, eligible, length)

    def test_cluster_sampling_keeps_weights_and_start_repetitions_together(self):
        base = Outcomes(np.array(["a"]*12), np.repeat([0, 42, 3072], 4),
                        np.array([[7, 1], [7, 2], [8, 3], [7, 2]]*3), np.ones(12, dtype=bool),
                        {"direct": np.array([0, 1, 0, 1]*3), "new": np.array([1, 1, 1, 1]*3)})
        sub = subset(base, np.array([True, True, False, True]*3))
        result = analyze(sub, "new", [], repeats=20)["comparisons"]["direct"]
        self.assertEqual(result["by_task"]["a"]["unique_episodes"], 1)
        self.assertEqual(result["by_task"]["a"]["unique_starts"], 2)
        self.assertEqual(result["training_sign_flip_p_two"], .25)
        self.assertAlmostEqual(result["overall"]["delta"], 1/3)
        with self.assertRaisesRegex(ValueError, "mask"):
            subset(base, np.arange(12))

    def test_e1_weights_and_gates_reused(self):
        spec = runner.panel.design("progress_ring", list(runner.panel.MATCHED["progress_ring"]), .5, .75, 12)
        for task in runner.ORDER:
            for arm in runner.arms(task):
                self.assertEqual(runner.panel.settings(arm, .5, .75), spec["adapters"][arm])
        self.assertEqual(18*sum(len(runner.arms(t)) for t in runner.ORDER), 270)
        self.assertEqual(runner.manifest_name("strict", 42), "strict-seed42-n100.json")

    def test_budget_rejects_extra_queries_and_unreported_network_rows(self):
        actions = np.ones((25, 2, 2), np.float32)
        digest = sha256(actions.tobytes()).hexdigest()
        modules = dict(encoder=[[2, 3, 224, 224]]*2, predictor=[[2, n, 192] for n in (1, 2, 3, 3, 3)],
                       intent_actor=[[2, 192]]*5, action_encoder=[[2, 1, 10]]*11)
        trace = dict(budget=[5, 5, 5], primitive_steps=25, live_steps=[25, 25],
                     executed=packed_array(actions), all_actions_sha256=digest, first_plan_executed_sha256=digest,
                     solver_calls=[dict(slots=[0, 1], step=0, per_slot_sha256=["a", "b"],
                                        inputs=dict(pixels="p", goal="g", action="a"))], module_inputs=[modules])
        timing = dict(num_solves=1, forward_calls_sum=5, candidate_action_sequences_sum=0,
                      candidate_action_steps_sum=0, get_cost_calls_sum=0, configured_candidate_sequences_per_solve_sum=0,
                      final_mean_rescored_sequences_sum=0)
        row = dict(n_eval=2, mode="direct", task="pusht", trace=trace, solver_timing=timing, episode_successes=[1, 1])
        runner.budget(row)
        for key in ("forward_calls_sum", "candidate_action_steps_sum", "get_cost_calls_sum"):
            changed = deepcopy(row)
            changed["solver_timing"][key] += 1
            with self.assertRaises(ValueError):
                runner.budget(changed)
        for name in modules:
            changed = deepcopy(row)
            changed["trace"]["module_inputs"][0][name][0][0] += 1
            with self.assertRaisesRegex(ValueError, "network"):
                runner.budget(changed)
        trace["solver_calls"][0]["step"] = 1
        with self.assertRaisesRegex(ValueError, "survivors"):
            runner.budget(row)


if __name__ == "__main__":
    unittest.main()

"""Exercise a single native branch and its audit in memory without any recorded rollouts."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_frame_live as audit
from experiments import mqr_jepa_frame_live as run
from mqr.jepa.frame_controller import DirectPlan, FrameController
from mqr.jepa.return_memory import ReturnMemory


class FrameLiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.rng = np.random.default_rng(99147)
        self.handles = ExitStack()
        self.addCleanup(self.handles.close)
        self.stub(run.finish, "execute_step", self.step)
        self.stub(run.sim, "color", lambda env: np.full((224, 224, 3), env.t, np.uint8))
        self.stub(run.sim, "snapshot", lambda env, task: np.array([env.t], float))
        self.stub(run.native, "reset", self.reset)
        self.stub(run.native, "initial", lambda task, f, origin: origin)
        self.stub(run.src, "visible", self.inputs)
        self.stub(run, "direct", self.plan)
        self.calls = []

    def stub(self, obj, name, function):
        self.handles.enter_context(patch.object(obj, name, function))

    @staticmethod
    def reset(env, task, origin, seed, slot):
        if env.resets or env.t:
            raise AssertionError("No replay is allowed")
        env.resets.append((origin, seed, slot))

    @staticmethod
    def step(env, task, u):
        if env.t >= env.hit:
            raise AssertionError("Stepped a terminated environment")
        env.t += 1
        env.log.append(u.copy())
        return env.t == env.hit, dict(position=np.array([env.t]), raw=u, effective=u/2,
                                      sent=u, clipped=np.zeros(4, bool), inner=1)

    @staticmethod
    def inputs(archive, origins, width):
        rgb = np.zeros((len(origins), 224, 224, 3), np.uint8)
        return rgb, rgb+5, np.zeros((len(origins), 5, width), np.float32)

    def plan(self, net, process, rgb, goal, history):
        self.calls.append((rgb, goal, history))
        n, _, d = history.shape
        def draw(*dims):
            return self.rng.normal(size=(n, *dims)).astype(np.float32)
        return DirectPlan(draw(192), draw(192), draw(5, 192), draw(5, d*5), history), {}

    def case(self, stops, d=2):
        envs = [SimpleNamespace(hit=k, resets=[], log=[], t=0) for k in stops]
        models = [ReturnMemory("ring", d).double().eval() for _ in range(3)]
        ctrl = FrameController(models, np.array([[0.]*d, [1.]*d]), "test", device="cpu")
        origins = [[i, 1] for i in range(len(stops))]
        row = run.batch(ctrl, envs, "cube" if d==5 else "pusht", None, None, None, origins, 99, d)
        for i, e in enumerate(envs):
            self.assertEqual(e.t, min(e.hit, 50))
            self.assertEqual(e.resets, [(origins[i], 97471+((99+i)//100)*100, (99+i)%100)])
        self.assertEqual(ctrl.batch, 1)
        self.assertEqual(row["rule_after"], audit.after(row["rule"], row["event"]))
        return row, envs

    def test_only_received_continuation_feedback(self):
        out, envs = self.case([5, 25, 26, 40, 50, 99])
        self.assertEqual(out["slots"], [2, 3, 4, 5])
        self.assertEqual(len(self.calls), 2)
        np.testing.assert_array_equal(self.calls[1][2], [e.log[20:25] for e in envs[2:]])
        self.assertEqual(out["label"], audit.digest(np.array([True, True, True, False])))
        self.assertEqual(out["rule_after"]["total"], 4)
        self.assertEqual(out["continuation"]["stop"], audit.digest(np.array([26,40,50,50], np.int16)))

    def test_all_success_no_labels(self):
        out, _ = self.case([1, 15, 20, 25], 5)
        self.assertEqual(out["slots"], [])
        self.assertIsNone(out["again"])
        self.assertEqual(out["continuation"], {})
        self.assertEqual(out["rule_after"]["total"], 0)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(out["label"], audit.digest(np.empty(0, bool)))

    def test_nonzero_discontinuous_arms(self):
        choices = torch.tensor([4, 1, 3, 2])
        def pick(scores):
            return choices.clone(), None
        self.stub(run.live.value, "select", pick)
        captured = []
        original = run.live.alternatives
        def alternatives(actions):
            captured.append(original(actions))
            return captured[-1]
        self.stub(run.live, "alternatives", alternatives)
        out, envs = self.case([7, 26, 12, 40, 50, 25, 99])
        self.assertEqual(out["slots"], [1, 3, 4, 6])
        for j, i in enumerate(out["slots"]):
            actual = np.stack(envs[i].log[25:])
            expected = captured[0][j, choices[j]].reshape(25, 2)[:len(actual)]
            default = captured[0][j, 0].reshape(25, 2)[:len(actual)]
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(np.array_equal(actual, default))

    def test_count_even_an_extra_reset_or_command(self):
        raw = SimpleNamespace(reset=lambda seed: None, step=lambda u: (None, 0., True, False, {}))
        wrapped = run.ObservedSlot(raw)
        u = np.array([1., -1.], np.float32)
        with self.assertRaises(ValueError):
            wrapped.step(u)
        wrapped.reset(seed=11)
        with self.assertRaises(ValueError):
            wrapped.reset(seed=11)
        wrapped.step(u)
        with self.assertRaises(ValueError):
            wrapped.step(u)
        prior = dict(sent=u.reshape(1,1,1,2), success=np.array([[True]]), stop=np.array([[1]]))
        slots = np.array([], np.int64)
        audit.boundaries([wrapped.receipt()], prior, slots, {})
        with self.assertRaises(ValueError):
            audit.boundaries([dict(wrapped.receipt(), steps=2)], prior, slots, {})

    def test_reject_inconsistent_slots_before_environment(self):
        for ids in ([0, 0], [1, 0], [-1, 0], [0, 2]):
            with self.assertRaises(ValueError):
                run.execute([None, None], "reacher", np.array(ids), np.ones((2,25,2), np.float32), 0)
        with self.assertRaises(ValueError):
            run.execute([None], "cube", np.array([0]), np.ones((1,25,2), np.float32), 25)

    def test_falsified_receipts(self):
        out, _ = self.case([9, 34], 5)
        with self.assertRaises(ValueError):
            audit.compare("selected", out["continuation"], dict(out["continuation"], success="wrong"))
        with self.assertRaises(ValueError):
            audit.compare("pre", {}, out["physical"])
        with self.assertRaises(ValueError):
            audit.after(out["rule"], dict(out["event"], event="admit"))

    def test_no_precomputed_branch_data_in_reader(self):
        forbidden = {"submitted.json", "choices.json", "outcomes.json", "audit.json", "replay.json"}
        for task in ("tworoom", "pusht", "reacher", "cube"):
            with patch.object(run, "sha", return_value="hash"):
                files = run.files(SimpleNamespace(task=task, pilot=0))
            self.assertFalse({p.split("/")[-1] for p in files} & forbidden)

    def test_guard_denies_an_actual_open_during_decision(self):
        opts = SimpleNamespace(task="pusht", pilot=1)
        with tempfile.TemporaryDirectory() as tmp:
            area = Path(tmp)
            with patch.object(run.src, "CACHE", area), patch.object(run, "ROOT", area):
                params, dest = run.run.roots(run.parent(opts))
                for folder in (params, run.src.roots("pusht", 1)[0]):
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder/"design.json").touch()
                models = {}
                for s in run.run.SEEDS:
                    models[str(s)] = dict(selected="1")
                    p = dest/"ring"/str(s)/"1.npz"
                    p.parent.mkdir(parents=True)
                    p.touch()
                import json
                (params/"fit.json").write_text(json.dumps(dict(models=dict(ring=models))))
                pooled = area/"rewards.npz"
                np.savez(pooled, labels=np.ones(2))
                with run.read_guard(opts) as seen:
                    for p in [params/"design.json",run.src.roots("pusht", 1)[0]/"design.json",
                              *(dest/"ring"/str(s)/"1.npz" for s in run.run.SEEDS)]:
                        p.read_bytes()
                    with self.assertRaises(ValueError):
                        np.load(pooled)
                    self.assertEqual(len(seen), 6)
                self.assertTrue(pooled.read_bytes())


if __name__ == "__main__":
    unittest.main()

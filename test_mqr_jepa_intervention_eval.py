"""Evaluation contracts for JEPA calibration on physical action-order pairs."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_intervention_eval as audit
from analysis.mqr_jepa_intact_audit import TRAIN, digest
from experiments import mqr_jepa_intervention_eval as run


class TestOrderEvaluation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3807)
        self.path = self.rng.normal(size=(6, 4, 5, 192)).astype("f")
        self.path[:, 1::2, 0] = self.path[:, ::2, 0]
        self.probe = audit.score.StateProbe(np.zeros(192), np.ones(192),
                                           np.zeros(8), np.ones(8), np.eye(192, 8))

    def test_intervention_guard(self):
        valid = {k: self.path.copy() for k in run.METHODS}
        run.validate(valid)
        self.assertEqual(len(valid), 17)
        for k, block in (("ring_cut", 4), ("ring_off", 2), ("ring_swap", 1),
                         ("ring_reset", 0), ("own_gru", 0)):
            alt = valid[k].copy()
            alt[0, 0, block, 2] += .1
            with self.assertRaises(ValueError):
                run.validate({**valid, k: alt})
        for k in run.METHODS:
            if k in ("frozen", "scale"):
                with self.assertRaises(ValueError):
                    run.variant(k)
            else:
                name, mode = run.variant(k)
                self.assertIn(name, run.run.RECIPES)
                self.assertIn(mode, run.run.memory.MODES)

    def test_no_future_read_and_partner(self):
        with TemporaryDirectory() as d, patch.object(run.clips, "CACHE", Path(d)):
            x = np.full((64, 9, 192), np.nan, dtype="f")
            u = np.full((64, 8, 10), np.nan, dtype="f")
            x[:, 0] = self.rng.normal(size=(64, 192))
            u[:, :5] = self.rng.normal(size=(64, 5, 10))
            for folder, data in (("0/original", x), ("command", u)):
                dest = Path(d)/folder
                dest.mkdir(parents=True)
                np.save(dest/"fit-000.npy", data)
            z, a = run.predictors(0, {"samples": {"fit-000": {}}}, True)
            np.testing.assert_array_equal(z[0, 2], x[1, 0])
            np.testing.assert_array_equal(a[1, 3], u[1, [0, 2, 1, 3, 4]])

    def test_ordinary_forecasts_are_not_interactions(self):
        err = np.zeros_like(self.path)
        err[:, 0:2, -1] = 3.
        result, fields = audit.metrics(self.path, self.path+err, np.zeros((6, 4, 5, 8)), self.probe)
        self.assertAlmostEqual(result["ordinary"][-1], 9., places=5)
        self.assertAlmostEqual(result["all"][-1], 4.5, places=5)
        self.assertLess(fields["latent"]["mse"].max(), 1.e-12)

    def test_real_shapes_of_pilot_and_scoring_labels(self):
        for pilot, n, size in ((True, 64, 16), (False, 372, 12)):
            with self.subTest(pilot=pilot), ExitStack() as ctx:
                module = run.run.checked
                cache = Path(ctx.enter_context(TemporaryDirectory()))
                ctx.enter_context(patch.object(module if pilot else audit.earlier, "CACHE", cache))
                s = self.rng.normal(size=(n, 4, 26, 7))
                states = {}
                for i in range(0, n, size):
                    data = s[i:i+size]
                    sig = {"state": run.clips.array(cache/"physics"/str(i)/"state.npy", data, False)}
                    states[str(i)] = {"rows": sig} if pilot else sig
                raw = self.rng.normal(size=(n, 9, 7))
                z = self.rng.normal(size=(n, 9, 192))
                arrays = dict(start=z[:, 0], commands=np.zeros((n, 4, 5, 10)),
                              frozen=np.zeros((n, 4, 5, 192)), truth=np.zeros((n, 4, 6, 192)))
                arrays["truth"][:, :, 0] = -1.
                arrays["truth"][:, :, 5] = 1.
                panel = {}
                if pilot:
                    ctx.enter_context(patch.object(run.clips, "CACHE", cache))
                    ctx.enter_context(patch.object(audit, "read", return_value=dict(gpu="fixture")))
                    ctx.enter_context(patch.object(module, "training", return_value={}))
                    ctx.enter_context(patch.object(module, "inputs", return_value=arrays))
                    ctx.enter_context(patch.object(module.run.physical, "training",
                                                   return_value=dict(shards=states)))
                    sig = {}
                    for k, where, data in (("original", "0/original", z), ("state", "state", raw)):
                        sig[k] = run.clips.array(cache/where/"fit-000.npy", data, False)
                    panel = {"samples": {"fit-000": sig}}
                else:
                    labels = audit.score.state_axes(raw)
                    probe = audit.score.StateProbe.fit(z, labels)
                    target = audit.score.state_target(s[:, :, 5::5], probe)
                    checks = dict(probe=digest(probe.coefficients), labels=digest(target))
                    ctx.enter_context(patch.object(audit, "old_truth", return_value=(
                        {"weights": {"0": {}}}, {"weights": {"0": checks}})))
                    ctx.enter_context(patch.object(run.paired, "archive",
                                                   return_value=([], {}, dict(shards=states))))
                    ctx.enter_context(patch.object(audit.fit, "retrieve", return_value=arrays))
                    ctx.enter_context(patch.object(audit.fit, "features",
                                                   return_value=dict(original=torch.from_numpy(z))))
                    ctx.enter_context(patch.object(audit.earlier.prior, "target", return_value=labels))
                truth, target, probe = audit.labels(0, panel, panel, arrays, pilot)
                np.testing.assert_array_equal(truth[:, :, 0], 0.)
                np.testing.assert_array_equal(truth[:, :, -1], 1.)
                np.testing.assert_array_equal(target, audit.score.state_target(s[:, :, 5::5], probe))
                with self.assertRaises(ValueError):
                    audit.labels(0, panel, panel, dict(arrays, frozen=arrays["frozen"]+.01), pilot)

    def test_group_comparisons(self):
        methods = (*run.METHODS, "image", "null")
        rows = {}
        state = np.zeros((6, 4, 5, 8))
        state[0, 0, -1, 2] = 1.
        for w in TRAIN:
            rows[str(w)] = {k: audit.metrics(self.path, self.path if k in ("ring", "image")
                                              else self.path*0., state, self.probe)[1]
                            for k in methods}
        with patch.object(audit.score, "samples", return_value=np.array([[0, 1, 2], [2, 2, 0]])):
            report = audit.comparisons(rows)
        self.assertEqual(report["pairs"], 3)
        self.assertEqual(report["near_zero_object"], 5)
        self.assertAlmostEqual(report["ring_minus"]["frozen"]["latent"]["ratio"]["mean"], -1.)
        self.assertEqual(report["ring_minus"]["image"]["all"]["mean"], 0.)
        self.assertIsNone(report["ring_minus"]["frozen"]["speed"]["ratio"])
        self.assertEqual(report["training"]["latent"]["interaction"]["p"], .25)


if __name__ == "__main__":
    unittest.main()

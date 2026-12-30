"""Invariants of source-only population estimation, independent of GPU or public weights."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_rgb_calibration as audit
from experiments import mqr_jepa_rgb_calibration as run
from mqr.jepa import rgb_calibration as bn


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 13), nn.BatchNorm1d(13), nn.GELU(), nn.Linear(13, 4))

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def forward(self, z, u):
        return (z + u).cumsum(1)


class Example(nn.Module):
    def __init__(self):
        super().__init__()
        self.projector = Projection()
        self.pred_proj = Projection()
        self.action_encoder = nn.Linear(2, 4)
        self.predictor = Predictor()
        self.dropout = nn.Dropout(.5)

    def predict(self, z, u):
        h = self.predictor(z, u)
        return self.pred_proj(h.flatten(0, 1)).reshape_as(h)


def adjacent(model, z, u, length):
    def tail(x):
        return torch.cat([x[:, j - 2:j + 1] for j in range(3, 7)])
    model.predict(z[:, :length], u[:, :length])
    model.predict(tail(z), tail(u))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(812)
        self.model = Example().eval().requires_grad_(False)
        self.h = 5. + torch.randn(64, 8, 4)
        self.u = torch.randn(64, 8, 2)

    def fit(self):
        return bn.estimate(self.model, self.h, self.u, adjacent)

    def test_population_is_per_input_row(self):
        x = torch.randn(41, 4) + 4096
        x[:, -1] = 100.
        rows = bn.Population(4, "cpu")
        for chunk in x.split([1, 8, 32]):
            rows.add(chunk)
        mu, var = rows.finish(len(x))
        self.assertTrue(torch.equal(mu, x.double().mean(0).float()))
        self.assertTrue(torch.equal(var, x.double().var(0, unbiased=False).float()))
        self.assertEqual(var[-1], 0.)
        with self.assertRaises(ValueError):
            rows.finish(39)

    def test_all_15_prediction_inputs_are_required(self):
        with self.assertRaises(ValueError):
            bn.estimate(self.model, self.h, self.u, lambda m, x, a, _: m.predict(x[:, :7], a[:, :7]))
        self.assertFalse(self.model.pred_proj.net[1]._forward_pre_hooks)

    def test_independent_projection_reconstruction(self):
        stats = self.fit()
        values = {"h": self.h.numpy(), **{k: v.numpy() for k, v in stats.items()}}
        report = audit.rebuild(self.model, values, self.u.numpy(), "cpu")
        self.assertEqual(report["p_given_old"]["rows"], 960)
        self.assertFalse(torch.equal(stats["p_given_old.running_mean"], stats["p_given_new.running_mean"]))
        values["p_given_old.running_var"][1] += .5
        with self.assertRaises((RuntimeError, AssertionError, ValueError)):
            audit.rebuild(self.model, values, self.u.numpy(), "cpu")

    def test_only_the_requested_buffers_change_and_restore_on_exception(self):
        before = run.storage.hashes(self.model)
        stats = self.fit()
        for tag, changed in (("base", set()), ("z", {"projector"}), ("p", {"pred_proj"}),
                            ("cross", {"projector", "pred_proj"}), ("both", {"projector", "pred_proj"})):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with bn.setting(self.model, stats, tag):
                    during = run.storage.hashes(self.model)
                    self.assertEqual({k for k, v in before.items() if during[k] != v},
                                     {a + ".net.1." + b for a in changed for b in bn.FIELDS})
                    raise RuntimeError("stop")
            self.assertEqual(before, run.storage.hashes(self.model))

    def test_fail_closed_for_dropout_extra_bn_and_malformed_stats(self):
        stats = self.fit()
        bad = {**stats, "p_given_new.running_var": -torch.ones(13)}
        before = run.storage.hashes(self.model)
        with self.assertRaises(ValueError), bn.setting(self.model, bad, "both"):
            pass
        self.assertEqual(before, run.storage.hashes(self.model))
        self.model.dropout.train()
        with self.assertRaises(ValueError):
            self.fit()
        self.model.eval()
        self.model.actor = nn.BatchNorm1d(2).eval().requires_grad_(False)
        with self.assertRaises(ValueError):
            self.fit()

    def test_calibration_never_reads_non_training_rows(self):
        data = dict(pixels=np.zeros(2), command=np.zeros(2), previous=np.ones(2))
        with patch.object(run.old.inputs, "raw_part", return_value=data) as call:
            self.assertEqual(set(run.training({}, True)), {"pixels", "command"})
            call.assert_called_once_with({}, "fit", True)

    def test_predictor_only_does_not_change_visual_embedding(self):
        stats = self.fit()
        x = self.h.flatten(0, 1)
        z = self.model.projector(x)
        with bn.setting(self.model, stats, "p"):
            self.assertTrue(torch.equal(z, self.model.projector(x)))
        with bn.setting(self.model, stats, "cross"):
            new_z = self.model.projector(x)
            old_p = self.model.pred_proj(new_z)
        with bn.setting(self.model, stats, "both"):
            self.assertFalse(torch.equal(z, new_z))
            self.assertTrue(torch.equal(new_z, self.model.projector(x)))
            self.assertFalse(torch.equal(old_p, self.model.pred_proj(new_z)))

    def test_window_order_is_preserved(self):
        x = torch.arange(16).view(2, 8, 1)
        prefix, tail = audit.windows(x)
        self.assertTrue(torch.equal(prefix, x[:, :3]))
        self.assertEqual(tail[:, -1, 0].tolist(), [3, 11, 4, 12, 5, 13, 6, 14])


if __name__ == "__main__":
    unittest.main()

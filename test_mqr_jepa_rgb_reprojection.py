"""Checks for frozen input identities and out-of-range latent predictions."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_rgb_reprojection as audit
from experiments import mqr_jepa_rgb_reprojection as study


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(891)
        self.base = {k + "_" + f: str(i) for i, k in enumerate(study.old.PARTS) for f in ("h", "z")}
        self.base["keep"] = "original"
        self.modes = {k: deepcopy(self.base) for k in study.MODES}
        for k in ("z", "cross", "both"):
            self.modes[k]["evaluation_z"] = "changed"
        for mode in study.MODES[1:]:
            self.modes[mode]["keep"] = mode

    def test_whole_grid_is_required(self):
        study.consistency(self.base, self.modes)
        del self.modes["cross"]
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            study.consistency(self.base, self.modes)

    def test_no_relabeling_p_as_z(self):
        self.modes["p"]["evaluation_z"] = "changed"
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            study.consistency(self.base, self.modes)

    def test_predictor_swap_at_same_z_is_rejected_by_independent_replay(self):
        from test_mqr_jepa_rgb_calibration import Example, adjacent
        torch.manual_seed(439)
        model = Example().eval().requires_grad_(False)
        x = torch.randn(32, 8, 4) + 2.
        stats = study.bn.estimate(model, x, torch.randn(32, 8, 2), adjacent)
        h = x.flatten(0, 1)
        with study.bn.setting(model, stats, "cross"):
            z = model.projector(h)
            p = model.pred_proj(z).numpy()
        with audit.buffers(model, stats, "both"):
            audit.identity(z.numpy(), model.projector(h))
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                audit.identity(p, model.pred_proj(z))
        with audit.buffers(model, stats, "cross"):
            audit.identity(p, model.pred_proj(z))

    def test_cannot_change_base_or_upstream_cls(self):
        for mode, key in (("both", "probe_h"), ("base", "keep")):
            grid = deepcopy(self.modes)
            grid[mode][key] = "tampered"
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                study.consistency(self.base, grid)

    def test_out_of_range_in_probe_coordinates(self):
        z = np.tile([1., 2.], (8, 8, 1))
        z[::2] += 2.
        unit = z.mean((0, 1))
        data = dict(probe_z=z, evaluation_z=z, keep=z[:, 1:] + 10.,
                    mismatch=z[:, 1:], neutral=np.broadcast_to(unit, (8, 7, 2)))
        scales = audit.standardized(data)
        self.assertEqual(scales["evaluation_z"]["full"], 1.)
        self.assertEqual(scales["neutral"]["full"], 0.)
        self.assertAlmostEqual(scales["keep"]["times"][4], np.sqrt(101.))

    def test_respects_original_micro_batches(self):
        model = nn.Module()
        model.projector = nn.Identity()
        model.eval()
        batches = []
        model.projector.register_forward_pre_hook(lambda _, a: batches.append(len(a[0])))
        x = self.rng.standard_normal((35, 8, 192)).astype(np.float32)
        self.assertTrue(np.array_equal(x, study.project(model, x, "cpu")))
        self.assertEqual(batches, [128, 128, 24])
        model.train()
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            study.project(model, x, "cpu")


if __name__ == "__main__":
    unittest.main()

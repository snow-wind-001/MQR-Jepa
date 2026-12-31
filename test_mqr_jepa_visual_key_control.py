"""Reacher control comparisons with synthetic observations, actions and paired hits."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_visual_key_control as audit
from experiments import mqr_jepa_visual_key_control as run
from test_mqr_jepa_visual_control import fake


class RefitControls(unittest.TestCase):
    def test_estimates_queues_and_saturation(self) -> None:
        torch.manual_seed(791)
        models = {k: run.base.vp.Observer(kind) for k, (kind, _) in run.keys.VARIANTS.items()}
        raw = fake()
        ids, h = run.base.extract(raw, "cpu")
        residual = run.prepare(models, h)
        self.assertEqual(residual.shape, (12, 3, 2))
        raw["1_command"] = np.random.default_rng(734).standard_normal((3, 5, 10)).astype("f")
        scale = np.array([[.1, -.2], [.8, .6]])
        inputs = [run.digest(v.numpy()) for v in h]
        params = {k: run.archive.state(net) for k, net in models.items()}
        nominal = run.base.queue(raw["1_command"], scale)
        queue = np.stack([run.base.coast.cancel_impulse(nominal, s) for s in residual])
        plan = dict(slots=ids, residual=residual, queues=queue)
        self.assertLess(audit.validate(raw, plan, inputs, params, scale), .0001)
        self.assertLessEqual(float(np.linalg.norm(queue-nominal, axis=-1).max()), .120001)
        raw["0_path"][:, 0] = np.nan
        raw["1_path"][:, 2:] = np.nan
        raw["sent"][25:] = np.nan
        self.assertLess(audit.validate(raw, plan, inputs, params, scale), .0001)
        queue[0, 0, 6, 1] -= .1
        with self.assertRaises((AssertionError, ValueError, RuntimeError)):
            audit.validate(raw, plan, inputs, params, scale)

    def test_primary_contrasts_and_disjoint_subsets(self) -> None:
        hits = np.tile([7, 25, 36, 0, 0, 0], (len(audit.NAMES), 1))
        hits[1] = [7, 25, 0, 26, 50, 47]
        changed = hits != hits[1]
        table = dict(first=hits, changed=changed, force=changed, clipped=np.array([1, 0, 1, 0, 1, 0], bool))
        panel = audit.summary([table, table])
        self.assertEqual((panel["n"], panel["replan"], panel["over"]), (12, 8, 4))
        self.assertEqual(len(panel["comparisons"]), 12)
        self.assertEqual(panel["models"]["ring"]["inside"], 4)
        self.assertEqual(panel["models"]["ring"]["by_step"], [4, 6, 6, 6, 6, 10])
        for r in panel["comparisons"].values():
            self.assertEqual((r["saved"], r["lost"], r["first"]), (6, 2, 8))
            self.assertEqual(r["p"], 2*(1+8+28)/256)
            self.assertEqual(r["holm"], 1.)


if __name__ == "__main__":
    unittest.main()

"""Observation boundaries and conditional gates for the deployed scene forecast."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_scene_bridge as audit
from experiments import mqr_jepa_scene_bridge as run


class TestSceneBridge(unittest.TestCase):
    def test_current_only(self) -> None:
        rng = np.random.default_rng(25)
        d = {k: rng.normal(size=s) for k, s in dict(late=(2, 2, 256, 192), z=(2, 10, 192),
             physical=(2, 45, 2), prediction=(2, 5, 5, 192)).items()}
        orig = run.observe(d)
        for k, v in d.items():
            v[:, (25 if k == "physical" else 1):] = np.nan
        for a, b in zip(orig, run.observe(d), strict=True):
            self.assertTrue(np.isfinite(b).all())
            np.testing.assert_array_equal(a, b)
        d["physical"][0, 0] = 99999.
        self.assertFalse((orig[2][0, 0] == 99999.).any())

    def test_failed_images_use_frozen(self) -> None:
        torch.manual_seed(48)
        net = run.sm.ScenePredictor("ring", 1., torch.ones(5))
        x = run.sm.Inputs(torch.randn(2, 192), torch.randn(2, 5, 192), torch.randn(2, 5, 22))
        with torch.no_grad():
            net.repair[-1].bias.fill_(1.)
            y = run.forecast(net, (x, None, torch.tensor([True, False])))
        for k in ("ring", *run.sm.ABLATIONS):
            np.testing.assert_array_equal(y[k+"_codes"][1], x.rollout[1].numpy())
            self.assertFalse(y[k+"_pose"][1].any())
            self.assertFalse(np.array_equal(y[k+"_codes"][0], x.rollout[0].numpy()))

    def test_output_gates_intersect(self) -> None:
        qualified = dict(pose=True, code=True, online=False, reader=False)
        metrics = dict(pose_static=dict(mean=-.01), code_frozen=dict(mean=0.))
        self.assertEqual(audit.gate(qualified, metrics, True),
                         dict(reader=True, code=False, pose=True, online=False))
        metrics["code_frozen"]["mean"] = -1.
        self.assertFalse(audit.gate(dict(qualified, code=False), metrics, False)["code"])
        self.assertFalse(audit.gate(qualified, metrics, False)["reader"])


if __name__ == "__main__":
    unittest.main()

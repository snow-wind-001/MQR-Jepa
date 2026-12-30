"""Unit tests for native and high-precision control audits without external data."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_intervention_precision as numerical
from analysis import mqr_jepa_intervention_control as audit
import test_mqr_jepa_intervention_audit as base


class Pointwise(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv1d(10, 7, 1)
        self.embed = nn.Sequential(nn.Linear(7, 8), nn.SiLU())

    def forward(self, x):
        return self.embed(self.patch_embed(x.float().transpose(1, 2)).transpose(1, 2))


class Dynamics(base.Dynamics):
    def __init__(self):
        super().__init__()
        self.action_encoder = Pointwise()
        self.network = Predictor()

    @property
    def predictor(self):
        return self.network


class Predictor(nn.Module):
    def forward(self, z, a):
        return (.7*z + .35*a + .1*a.cumsum(1)).tanh()


class Precision(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1501)

    def test_pointwise(self):
        encoder = Pointwise().eval()
        x = torch.randn(4, 3, 10)
        precise = numerical.DoubleCommand(encoder)
        torch.testing.assert_close(precise(x.double()), encoder(x).double(), atol=2.e-7, rtol=1.e-6)
        x = x.double().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(precise, x))
        encoder.patch_embed = nn.Conv1d(10, 7, 2)
        with self.assertRaises(ValueError):
            numerical.DoubleCommand(encoder)

    def test_local_and_global(self):
        base.InterventionAudit.setUpClass()
        sample = base.InterventionAudit
        model = Dynamics().requires_grad_(False).eval()
        z, g = torch.randn(2, 8, 8)
        history = torch.randn(8, 10)
        with patch.object(audit.run.base.scene, "observe", base.observation), patch.object(
                audit.run.fit, "DEVICE", "cpu"):
            views, _, plans = audit.run.first(model, None, None,
                (unittest.mock.Mock(), sample.nets, sample.beta), z, g, history)
        result = audit.derivatives(model, sample.nets, sample.beta, views, plans, sample.scale,
                                   segmented=True)
        self.assertEqual(set(result["local"]), set(plans)-{"backward","direct","scale"})
        self.assertTrue(result["routes"]["native"]["passed"])
        self.assertTrue(result["double"]["identities"]["passed"])
        self.assertFalse(result["original_derivatives"]["ring"]["failed"])
        self.assertTrue(all(t.dtype==torch.float32 for t in model.parameters()))
        bad = dict(plans["gru"], gradient=plans["gru"]["gradient"].copy())
        bad["gradient"].flat[0] += .01
        with self.assertRaisesRegex(ValueError, "Incorrect command derivative"):
            audit.derivatives(model, sample.nets, sample.beta, views, dict(plans, gru=bad),
                              sample.scale, segmented=True)

    def test_original_failure_cannot_pass(self):
        zeros = np.zeros((3, 5, 10))
        sol = {k:{"gradient":zeros.copy()} for k in ("ring","slope","path","cut","command","value","backward")}
        sol["slope"]["gradient"][1, 2, 0] = 1.e-3
        with self.assertRaises(ValueError):
            audit.identity(sol, zeros)
        found = audit.identity(sol, zeros, diagnostic=True)["native"]
        self.assertFalse(found["passed"])
        self.assertEqual(found["mixed"]["failed"], [1])
        self.assertEqual(found["mixed"]["failures_by_block"], [0,0,1,0,0])
        sol["path"]["gradient"][0, 1, 0] = .1
        with self.assertRaises(ValueError):
            audit.identity(sol, zeros, diagnostic=True)


if __name__=="__main__":
    unittest.main()

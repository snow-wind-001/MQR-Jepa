"""Numerical verification on a small frozen model. No CUDA or data required."""
import unittest

import torch
from torch import nn

from analysis import mqr_jepa_adjoint_precision as check_fp
from test_mqr_jepa_predictor_fusion import ToyModel


class TestDirections(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(50977)
        self.model = ToyModel()
        self.model.intent_actor.law = nn.Linear(36, 10)
        self.model.action_encoder = nn.Linear(10, 12)
        self.model = self.model.double().eval().requires_grad_(False)
        self.net = check_fp.fit.pf.PredictorFusion("ring", width=12, action_dim=10, dim=8).double()
        nn.init.normal_(self.net.head.feedback.weight, std=.05)
        self.net.eval().requires_grad_(False)
        self.a, self.b = (torch.randn(7,12,dtype=torch.double) for _ in range(2))
        p = torch.randn(7,10,dtype=torch.double)
        self.plan = check_fp.ctl.solve(self.model, self.net, self.a, self.b, p, check_fp.ctl.Rule())

    def test_direction_support_and_replicability(self):
        x = check_fp.masks(self.plan.step, 34)
        y = check_fp.masks(self.plan.step, 34)
        for k, v in x.items():
            self.assertTrue(torch.equal(v, y[k]))
            torch.testing.assert_close(v.flatten(1).norm(dim=1), torch.ones_like(self.a[:, 0]))
        self.assertFalse(x["first"][:, 1:].any())
        self.assertFalse(x["last"][:, :-1].any())
        with self.assertRaises(ValueError):
            check_fp.masks(0*self.plan.step, 34)

    def test_check_correct_and_reject_reversed_gradient(self):
        x = check_fp.masks(self.plan.step, 321)
        args = (self.model, self.net, self.a, self.b, self.plan.proposed)
        trial = check_fp.difference(*args, self.plan.gradient, x)
        self.assertTrue(all(row["scaled"] < 1.e-8 for row in trial.values()))
        with self.assertRaises(ValueError):
            check_fp.difference(*args, -self.plan.gradient, x)
        with self.assertRaises(ValueError):
            check_fp.difference(*args, self.plan.gradient.float(), x)
        with self.assertRaises(ValueError):
            check_fp.difference(*args, self.plan.gradient, dict(wrong=2*x["first"]))

    def test_double_keeps_input_perturbations(self):
        original = nn.Module()
        original.patch_embed = nn.Conv1d(10, 10, 1)
        original.embed = nn.Sequential(nn.Linear(10, 20), nn.SiLU(), nn.Linear(20, 9))
        copy = check_fp.ExactAction(original)
        x = self.plan.proposed.float()
        baseline = original.embed(original.patch_embed(x.permute(0,2,1)).permute(0,2,1))
        self.assertTrue(torch.equal(baseline, copy(x)))
        copy = copy.double()
        self.assertFalse(torch.equal(copy(x.double()), copy(x.double()+1.e-11)))
        self.assertEqual(original.patch_embed.weight.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()

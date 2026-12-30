"""Numerical and causal contracts for the inverse pass, without recordings or network access."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_ur5_inverse as audit
from experiments import mqr_jepa_ur5_inverse as run
from mqr.jepa import goal_feedback as feedback


class ExampleWorld(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.action_encoder = nn.Linear(10, d, bias=False)
        self.pred_proj = nn.Linear(d, d)

    def predictor(self, x, u):
        return (.3*x+u+.1*x.mean(1, keepdim=True)).tanh()

    def rollout_one_step(self, z, u, past, size):
        sequence = torch.cat((past[:, -size:-1], u[:, None]), 1)
        h = self.predictor(z[:, -size:], self.action_encoder(sequence))
        y = self.pred_proj(h.flatten(0, 1)).reshape_as(h)
        return torch.cat((z, y[:, -1:]), 1), torch.cat((sequence, u[:, None]), 1)


def synthesize():
    rng = np.random.default_rng(954)
    n = 320
    ids = np.repeat(np.arange(80), 4)
    x = rng.standard_normal((n, 11, 14)).astype(np.float32)
    previous = x[:, :5]+.3*rng.standard_normal((n, 5, 14))
    actions = rng.standard_normal((n, 50, 2))*.01
    return dict(z=x, raw=actions, one_step=previous, context=rng.standard_normal((n, 5, 14)),
                starts=np.column_stack((ids, np.tile(np.arange(4), 80))))


class GoalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(311)
        self.world = ExampleWorld(14).eval().requires_grad_(False)
        self.stats = np.array([[.0001, -.0002], [.009, .014]])

    def test_explicit_kernel_derivative_with_clipping(self):
        support = torch.randn((16, 4), dtype=torch.float64)
        x = torch.randn((6, 4), dtype=torch.float64)
        x[0] *= 20.
        x.requires_grad_(True)
        transform = feedback.compact.history.Standardizer.fit(support)
        atoms = transform.apply(support)
        a = transform.apply(x)
        w = torch.randn((16, 8), dtype=x.dtype)
        y = torch.randn((6, 8), dtype=x.dtype)
        z = feedback.compact.history.kernel(a, atoms)@w
        g, = torch.autograd.grad(.5*(z-y).square().sum(), x)
        v, h = audit.response(a.detach().numpy(), atoms.numpy(), w.numpy(), np.zeros(8), y.numpy())
        np.testing.assert_allclose(z.detach().numpy(), v, atol=1.e-13)
        np.testing.assert_allclose(g.numpy(), audit.tangent(x.detach().numpy(), support.numpy(), h), atol=1.e-13)

    def test_same_commands_and_clocks_from_independent_replay(self):
        data = synthesize()
        with patch.object(run.old, "DEVICE", "cpu"):
            outputs, log = run.simulate(self.world, data, self.stats, True)
        log["stats"] = self.stats.tolist()
        errors = audit.check_cell(self.world, data, self.stats, log, outputs, True)
        self.assertLess(errors["base"], 1.e-12)
        np.testing.assert_array_equal(outputs["u_ring"][:16], outputs["u_base"][:16])
        np.testing.assert_array_equal(outputs["grad_ring"],
                                      outputs["grad_predictor_only"]+outputs["grad_commands_only"])
        self.assertGreater(np.linalg.norm(outputs["grad_predictor_only"]), 0.)
        self.assertGreater(np.linalg.norm(outputs["grad_commands_only"]), 0.)
        self.assertGreater(np.linalg.norm(outputs["u_quarter_ring"]-outputs["u_base"]), 0.)
        outputs["grad_ring"][0] += 1.e-9
        with self.assertRaisesRegex(ValueError, "derivative channels"):
            audit.check_cell(self.world, data, self.stats, log, outputs, True)
        outputs["grad_commands_only"][0] += 100000.
        outputs["grad_ring"] = outputs["grad_predictor_only"]+outputs["grad_commands_only"]
        with self.assertRaisesRegex(ValueError, "recomputation"):
            audit.check_cell(self.world, data, self.stats, log, outputs, True)

    def test_changing_unrevealed_commands_cannot_change_current_suggestion(self):
        first = synthesize()
        second = {k:v.copy() for k, v in first.items()}
        take = slice(288, 304)
        second["raw"][take, 25:] += 15.
        second["context"][take] *= -20.
        second["z"][take, 6:10] += 10.
        with patch.object(run.old, "DEVICE", "cpu"):
            before = run.simulate(self.world, first, self.stats, True)[0]
            after = run.simulate(self.world, second, self.stats, True)[0]
        for name, v in before.items():
            if not name.startswith("observed_"):
                np.testing.assert_array_equal(v[:16], after[name][:16])
        self.assertGreater(np.linalg.norm(before["u_base"][16:]-after["u_base"][16:]), 0.)

    def test_whole_rollout_derivative_and_later_batch_isolation(self):
        data = synthesize()
        support = np.arange(288)
        rows = np.arange(288, 304)
        with patch.object(run.old, "DEVICE", "cpu"):
            cap = run.old.threshold(run.old.tensor(data["raw"][support, 25:]))
            x, features = run.old.inputs(data, support, "policy")
            instance = feedback.Inverse(self.world, torch.tensor(self.stats), torch.arange(80),
                                        x, features[1], *run.packet(data, support, cap))
            visible, inputs = run.old.inputs(data, rows, "policy")
            output, _, gradients, _ = instance.issue(0, visible, inputs[1])
            u = output["base"].clone().requires_grad_(True)
            z = feedback.rollout(self.world, visible, u, instance.stats)
            f = instance.heads["ring"].forecast(visible, u, z)
            end_to_end, = torch.autograd.grad(.5*(f-inputs[1]).square().sum(), u)
            torch.testing.assert_close(gradients["ring"], end_to_end, rtol=1.e-10, atol=1.e-11)

            # Build a first batch with useful feedback to rule out a trivial zero-gain test.
            first, _ = run.simulate(self.world, data, self.stats, True)
            data["raw"][rows, 25:] = first["u_quarter_ring"][:16]
            second = {k:v.copy() for k,v in data.items()}
            second["raw"][304:, 25:] += 10.
            second["context"][304:] += 20.
            second["z"][304:, 6:10] -= 30.
            a, log = run.simulate(self.world, data, self.stats, True)
            b, changed = run.simulate(self.world, second, self.stats, True)
        self.assertGreater(log["logs"][1]["alpha"][0], 0.)
        self.assertEqual(log["logs"], changed["logs"])
        self.assertGreater(np.linalg.norm(a["u_ring"][16:]-a["u_base"][16:]), 0.)
        for name, values in a.items():
            if not name.startswith("observed_"):
                np.testing.assert_array_equal(values, b[name])

    def test_projection_and_delayed_scale(self):
        r = torch.tensor(.6, dtype=torch.double)
        g = torch.randn(12, 25, 2, dtype=torch.double)
        d = feedback.block_descent(g, r)
        self.assertTrue(((g*d).sum((1, 2)) < 0).all())
        torch.testing.assert_close(torch.zeros_like(g), feedback.block_descent(g*0, r))
        torch.testing.assert_close(d[:, 0], d[:, 4])
        torch.testing.assert_close(d.norm(dim=-1).amax(1), r.expand(len(g)))
        trust = feedback.Trust(r)
        directions = {k:d for k in feedback.DIRECTIONS}
        u = torch.zeros_like(g)
        with self.assertRaises(RuntimeError):
            trust.reveal(0, u)
        a, alpha = trust.issue(0, u, directions)
        self.assertTrue((alpha == 0.).all())
        self.assertTrue(torch.equal(a["ring"], u))
        with self.assertRaises(RuntimeError):
            trust.issue(0, u, directions)
        a["ring"].add_(1.)
        trust.reveal(0, 25*d)
        b, alpha = trust.issue(1, u, directions)
        self.assertTrue((alpha == .5).all())
        self.assertTrue(torch.equal(b["ring"], .5*d))
        trust.reveal(1, -50*d)
        self.assertTrue((trust.issue(2, u, directions)[1] == 0.).all())


if __name__ == "__main__":
    unittest.main()

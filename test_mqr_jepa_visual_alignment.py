"""Offline geometry and update chronology for the visual JEPA adapter."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from experiments.mqr_jepa_visual_alignment import geometry, matched_readout, predict
from mqr.jepa.alignment_objective import observe_control, training_loss
from mqr.jepa.visual_alignment import (
    FrameScale, VisualAlignment, adjacent, cayley, observe_alignment,
)


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_encoder = nn.Identity()
        self.anchor = nn.Parameter(torch.tensor(.9))

    def predict(self, z, action):
        return z * self.anchor + action

    def rollout_one_step(self, z, action, history, width):
        next_step = self.predict(z[:, -1], action)
        return torch.cat([z, next_step[:, None]], 1), torch.cat([history, action[:, None]], 1)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(305)
        self.z = torch.randn(16, 11, 8)
        self.u = torch.randn(16, 10, 8)
        self.scale = FrameScale.from_prefix(self.z[:, :6])
        self.model = _Predictor().eval().requires_grad_(False)

    def test_geometry_and_order_controls(self):
        adapter = VisualAlignment(self.scale, "rotation")
        expected = torch.eye(8, dtype=torch.float64)
        incs = []
        for i in range(25):
            g = torch.randn_like(expected)
            loc = expected.T @ g
            d = loc.T-loc
            d *= .2/d.norm()
            step = cayley(d)
            incs.append(step)
            expected = expected @ step
            adapter.apply_gradient(g)
        torch.testing.assert_close(adapter.matrix, expected, atol=1e-13, rtol=0)
        rev = torch.eye(8, dtype=torch.float64)
        for inc in reversed(incs):
            rev = rev @ inc
        controls = adapter.controls()
        torch.testing.assert_close(rev, controls["reversed"], atol=1e-13, rtol=0)
        self.assertGreater(float((expected-rev).norm()), .001)
        self.assertGreater(float((expected-controls["summed"]).norm()), .001)
        for w in [adapter.matrix, *controls.values()]:
            info = geometry(self.z[:, 5].numpy(), w.numpy())
            self.assertLess(info["gram_relative_error"], 1e-13)
            self.assertAlmostEqual(info["input_rank"], info["output_rank"], places=12)
            self.assertAlmostEqual(info["energy_ratio"], 1., places=12)
            q = self.scale.encode(self.z, w)
            torch.testing.assert_close(self.scale.decode(q, w), self.z.double(), atol=1e-12, rtol=0.)
            self.assertAlmostEqual(float(torch.linalg.det(w)), 1., places=12)

    def test_bounded_singular_values_and_zero_or_invalid_steps(self):
        eye = torch.eye(8, dtype=torch.float64)
        for mode in ("bounded", "free", "rotation"):
            a = VisualAlignment(self.scale, mode)
            a.apply_gradient(torch.zeros_like(eye))
            torch.testing.assert_close(a.matrix, eye, atol=0., rtol=0.)
            for _ in range(10):
                a.apply_gradient(eye)
            if mode == "bounded":
                torch.testing.assert_close(a.matrix, .8*eye)
            elif mode == "rotation":
                torch.testing.assert_close(a.matrix, eye)
            else:
                self.assertLess(float(a.matrix[0, 0]), .5)
            with self.assertRaises(ValueError):
                a.apply_gradient(eye*float("nan"))
        for x in (self.z, eye):
            with self.assertRaises(ValueError):
                cayley(x)
        with self.assertRaises(ValueError):
            FrameScale.from_prefix(self.z*0)

    def test_gradient_through_frozen_predictor_and_commit_barrier(self):
        adapter = VisualAlignment(self.scale, "rotation")
        before = adapter.matrix.clone()
        snap = {k:v.clone() for k, v in self.model.state_dict().items()}
        row = observe_alignment(self.model, adapter, self.z, self.u)
        self.assertEqual(adapter.updates, 1)
        self.assertGreater(row["gradient_norm"], 0.)
        self.assertGreater(float((adapter.matrix-before).norm()), .01)
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, snap[k], atol=0., rtol=0.)
        self.assertIsNone(self.model.anchor.grad)
        adapter.freeze()
        with self.assertRaises(RuntimeError):
            observe_alignment(self.model, adapter, self.z, self.u)
        with self.assertRaises(ValueError):
            observe_alignment(self.model.train(), VisualAlignment(self.scale, "free"), self.z, self.u)

    def test_future_actions_and_targets_cannot_affect_past(self):
        net = self.model
        changed = self.z.clone()
        changed[:, -1] += 9.
        torch.testing.assert_close(adjacent(net, self.z, self.u), adjacent(net, changed, self.u))
        original = self.u.clone()
        altered = original.clone()
        altered[:, 6:] *= -7.
        basis = VisualAlignment(self.scale, "rotation").controls()
        a = predict(net, self.scale, basis, self.z[:, :6], original)
        b = predict(net, self.scale, basis, self.z[:, :6], altered)
        for mode in a:
            np.testing.assert_array_equal(a[mode][:, 0], b[mode][:, 0])
            self.assertFalse(np.array_equal(a[mode][:, 1], b[mode][:, 1]))
        with self.assertRaises(ValueError):
            predict(net, self.scale, basis, self.z[:, :7], original)

    def test_readout_receives_no_future_query_target(self):
        support = dict(current=self.z[:, 5].numpy(), raw=torch.randn(16, 50, 2).numpy(),
                       target=self.z[:, [6, 8, 10]].numpy())
        pred = dict(transfer=self.z[:, :3].numpy())
        query = {k:v.copy() for k,v in support.items() if k != "target"}
        reference = matched_readout(support, query, pred, pred)["transfer"]
        query["raw"][:, 30:] *= 20.
        actual = matched_readout(support, query, pred, pred)["transfer"]
        np.testing.assert_array_equal(reference[:, 0], actual[:, 0])
        self.assertFalse(np.array_equal(reference[:, 2], actual[:, 2]))

    def test_fixed_and_moving_targets_agree_on_orthogonal_tangent(self):
        v = torch.randn(8, 8, dtype=torch.float64)
        w = cayley(v-v.T).requires_grad_(True)
        moving, fixed = (training_loss(self.model, self.z.double(), self.u, w, fixed)
                         for fixed in (False, True))
        self.assertAlmostEqual(float(moving.detach()), float(fixed.detach()), places=6)
        gradients = [torch.autograd.grad(loss, w)[0] for loss in (moving, fixed)]

        def tangent(g):
            return w.T @ g - g.T @ w

        self.assertGreater(float((gradients[0]-gradients[1]).norm()), .01)
        torch.testing.assert_close(tangent(gradients[0]), tangent(gradients[1]), rtol=1e-5, atol=1e-7)
        noniso = torch.eye(8, dtype=torch.float64) * .5
        self.assertGreater(float(training_loss(self.model, self.z.double(), self.u, noniso, True)),
                           float(training_loss(self.model, self.z.double(), self.u, noniso, False)))

    def test_fixed_target_exact_solve_and_no_implicit_regularization(self):
        adapter = VisualAlignment(self.scale, "free", step=.05)
        stat = observe_control(self.model, adapter, "fixed_free_small", self.z, self.u)
        self.assertGreater(stat["loss"], 0.)
        self.assertEqual(stat["regularizer"], 0.)
        self.assertAlmostEqual(float((adapter.matrix-torch.eye(8)).norm()), .05)
        with self.assertRaises(ValueError):
            observe_control(self.model, adapter, "fixed_rotation", self.z, self.u)
        with self.assertRaises(RuntimeError):
            training_loss(self.model, self.z.double(), self.u, torch.zeros(8, 8, dtype=torch.float64), True)


if __name__ == "__main__":
    unittest.main()

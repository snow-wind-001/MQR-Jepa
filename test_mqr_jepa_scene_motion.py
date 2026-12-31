"""Causal isolation, proper state rotations and one-step feedback for PushT."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_scene_motion as study
from mqr.jepa import scene_motion as sm


def batch() -> dict:
    g = torch.Generator().manual_seed(732)
    regions = torch.ones(3, 10, 2, 9, dtype=torch.float64)
    regions[:, :, :, :2] = torch.rand(3, 10, 2, 2, generator=g)*80.
    regions[:, :, :, 5] = 0.
    return dict(measured=regions, physical=torch.rand(3, 45, 2, generator=g),
                z=torch.randn(3, 10, 192, generator=g),
                prediction=torch.randn(3, 5, 5, 192, generator=g))


def active(variant: str = "ring") -> sm.ScenePredictor:
    torch.manual_seed(726)
    net = sm.ScenePredictor(variant, .5, torch.full((5,), .4))
    with torch.no_grad():
        net.repair[-1].weight.normal_(std=.04)
        net.core.output.weight.normal_(std=.04)
    return net.eval()


class SceneMotion(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = batch()
        self.motion = sm.Motion(11., 4.)
        self.x = study.inputs(self.raw, self.motion, 1)

    def test_executed_prefix_and_overlap(self) -> None:
        for t in range(5):
            altered = {k: v.clone() for k, v in self.raw.items()}
            for k in ("z", "measured", "prediction"):
                altered[k][:, :t] = torch.nan
                altered[k][:, t+1:] = torch.nan
            altered["physical"][:, :max(0, 5*t-1)] = torch.nan
            altered["physical"][:, 5*t+25:] = torch.nan
            original = study.inputs(self.raw, self.motion, t)
            after = study.inputs(altered, self.motion, t)
            for a, b in zip(original, after, strict=True):
                self.assertTrue(torch.equal(a, b))
        first = self.raw["measured"][:, 0].clone()
        z = study.inputs(self.raw, self.motion, 0, first)
        self.raw["measured"].fill_(torch.nan)
        after = study.inputs(self.raw, self.motion, 0, first)
        self.assertTrue(torch.equal(z.geometry, after.geometry))

    @torch.no_grad()
    def test_future_command_and_other_candidates_do_not_change_history(self) -> None:
        for variant in sm.VARIANTS:
            net = active(variant)
            for mode in ("keep", *sm.ABLATIONS) if variant == "ring" else ("keep",):
                out = net(self.x, mode)
                for prefix in range(1, 6):
                    alt = {k: v.clone() for k, v in self.raw.items()}
                    alt["physical"][:, 5+prefix*5:] = torch.nan
                    alt["prediction"][:, 1, prefix:] = torch.nan
                    for value in alt.values():
                        value[1:] = torch.nan
                    x = study.inputs(alt, self.motion, 1)
                    later = net(x, mode)
                    for a, b in zip(out, later, strict=True):
                        self.assertTrue(torch.equal(a[0, :prefix], b[0, :prefix]))
                    end = self.raw["z"][:, prefix+1]
                    a = sm.record(self.x.start, out, end, prefix)
                    b = sm.record(x.start, later, end, prefix)
                    for option in sm.ONLINE:
                        self.assertTrue(torch.equal(sm.apply(a, self.x.start, out, option)[0],
                                                    sm.apply(b, self.x.start, out, option)[0]))

    def test_identity_then_gradient_and_rotation(self) -> None:
        torch.manual_seed(83)
        model = sm.ScenePredictor("ring", .4, torch.ones(5))
        x = study.all_windows(self.raw, self.motion)
        y, _, _, _ = study.training(self.raw, x)
        out = model(x)
        self.assertTrue(torch.equal(out.codes, x.rollout))
        terms = sm.training_loss(model, x, y)
        terms[0].backward()
        self.assertGreater(float(model.repair[-1].weight.grad.norm()), 0.)
        net = active().double()
        inputs = sm.Inputs(*(v.double() for v in self.x))
        rec = net(inputs)
        h = rec.memory+net.core.initial
        torch.testing.assert_close(h.norm(dim=2), net.core.initial.norm().expand(3, 5), rtol=1.e-13, atol=1.e-13)
        ref = net.core(inputs.geometry, sm.od.increments(inputs.start, inputs.rollout))
        torch.testing.assert_close(ref.pose, rec.pose, rtol=1.e-12, atol=1.e-12)
        self.assertFalse(torch.equal(net(inputs, "swap").codes[:, -1], rec.codes[:, -1]))
        rec.codes.square().mean().backward()
        self.assertGreater(float(net.core.cell.weight_hh.grad.norm()), 0.)

    @torch.no_grad()
    def test_ridge_and_snapshot_ownership(self) -> None:
        net = active()
        result = net(self.x)
        new = result.codes[:, 2]+.5
        state = sm.record(self.x.start, result, new, 3)
        new.zero_()
        y = sm.apply(state, self.x.start, result, "joint")
        torch.testing.assert_close(y[:, 2], result.codes[:, 2]+.25)
        self.assertTrue(torch.equal(sm.apply(state, self.x.start, result, "none"), result.codes))
        self.assertLessEqual((y-result.codes).abs().max(), .250001)
        with self.assertRaises(ValueError):
            sm.record(self.x.start, result, new, 0)

    def test_structure_is_scale_sensitive(self) -> None:
        x = self.raw["z"][:, :5]
        self.assertEqual(float(sm.structure(x, x)), 0.)
        self.assertAlmostEqual(float(sm.structure(x*0., x)), 1.)
        self.assertAlmostEqual(float(sm.structure(x*2., x)), 9., places=5)
        self.assertLess(float(sm.structure(x+2., x)), 1.e-10)

    def test_response_and_balanced_sampler(self) -> None:
        u = self.raw["physical"].double()
        self.raw["measured"][:, 1:, 0, :2] = 13*u.cumsum(1)[:, 4::5] - 5*u[:, 4::5]
        m = sm.response_fit(self.raw["measured"], u)
        self.assertAlmostEqual(m.slope, 13.)
        self.assertAlmostEqual(m.boundary, 5.)
        with self.assertRaises(ValueError):
            sm.response_fit(self.raw["measured"], u*0.)
        good = np.ones(15, bool)
        good[0] = False
        rows = study.schedule(np.array([0, 0, 1]), good, 0, 100)
        self.assertFalse((rows == 0).any())
        self.assertLess(abs((rows % 3 == 2).mean()-.5), .02)


if __name__ == "__main__":
    unittest.main()

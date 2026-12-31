"""Learned visual memory tests using synthetic histories only."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_visual_port as study
from mqr.jepa import visual_port as vp
from mqr.jepa.coast import cancel_impulse


def history() -> vp.History:
    g = torch.Generator().manual_seed(27)
    return vp.History(*(torch.randn(*s, dtype=torch.float64, generator=g) for s in
                        ((7, 192), (7, 192), (7, 5, 192), (7, 25, 2))))


def dataset() -> dict:
    rng = np.random.default_rng(765)
    return dict(codes=rng.standard_normal((8, 51, 192)).astype("f"),
                commands=rng.uniform(-1., 1., (8, 50, 2)),
                predictions=rng.standard_normal((8, 6, 5, 192)).astype("f"))


class PortTests(unittest.TestCase):
    def test_equivalent_orthogonal_and_piecewise_forms(self) -> None:
        h = history()
        logits = h.forecast[..., :3]*3.
        d, r = vp.axes(logits)
        a, b = vp.port(d, r)
        q = torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2)
        torch.testing.assert_close(q @ q.mT, torch.eye(4).double().expand_as(q), rtol=0., atol=2.e-15)
        state = torch.zeros(7, 2, 1, dtype=torch.float64)
        for i, u in enumerate(h.issued.clamp(-1., 1.).unbind(1)):
            k = i//5
            incoming = torch.linalg.solve(b[:, k], a[:, k] @ (u[..., None]*.5))
            for _ in range(2):
                joint = torch.cat((state, incoming), 1)
                out = q[:, k] @ joint
                torch.testing.assert_close(joint.norm(dim=1), out.norm(dim=1), rtol=0., atol=1.e-14)
                state = out[:, :2]
        result = vp.propagate(logits, h.issued, "ring")
        torch.testing.assert_close(state[..., 0], result, rtol=0., atol=5.e-15)
        self.assertFalse(torch.allclose(result, vp.propagate(logits, h.issued.flip(1), "ring")))

    def test_prefix_displacements_and_future_isolation(self) -> None:
        h = history()
        x = vp.features(h)
        s, z = h.start[:, :2], h.measured[:, :3]
        plan = h.issued[:, :5].clone()
        v = vp.effective(s, z, plan, "ring")
        a, _ = vp.port(*vp.axes(z))
        state = s
        total = torch.zeros_like(s)
        for i, u in enumerate(plan.clamp(-1., 1.).unbind(1)):
            total += u
            for _ in range(2):
                state = (a @ (state+.5*u)[..., None]).squeeze(-1)
            if i+1 in vp.HORIZONS:
                torch.testing.assert_close(v[:, i//2], total+s-state, rtol=0., atol=1.e-14)
        torch.manual_seed(12)
        net = vp.Observer().double()
        m, forecast = net(x, plan)
        plan[:, 3:] = 1.
        n, after = net(x, plan)
        self.assertTrue(torch.equal(m.residual, n.residual))
        self.assertTrue(torch.equal(forecast[:, :2], after[:, :2]))
        self.assertFalse(torch.equal(forecast[:, 2], after[:, 2]))

    def test_interleaved_and_absent_feedback(self) -> None:
        h = history()
        a, b = vp.coefficients(h), vp.coefficients(h, "swap")
        # Online prefixes through block two are identical. The endpoint
        # queried at block five changes every retrospective coefficient.
        q = h.forecast[:, :, :8]
        original, swapped = vp.time.trace(q), vp.time.trace(q, "swap")
        self.assertTrue(torch.equal(original[:, :2], swapped[:, :2]))
        self.assertFalse(torch.equal(original[:, -1], swapped[:, -1]))
        self.assertFalse(torch.equal(a[:, :2], b[:, :2]))
        self.assertFalse(torch.equal(a[:, 2:], b[:, 2:]))
        self.assertTrue((a.abs() <= 1.).all())
        torch.manual_seed(1)
        net = vp.Observer().double()
        y = net.estimate(vp.features(h))
        n = net.estimate(vp.features(h, "offline"), "offline")
        self.assertTrue(torch.equal(y.path[:, -1], n.current))
        self.assertFalse(torch.equal(y.path, n.path))
        self.assertEqual(net.estimate(vp.features(h), "clear").residual.count_nonzero(), 0)
        no_error = h._replace(measured=h.forecast[:, -1].clone())
        state = net.estimate(vp.features(no_error))
        other = net.estimate(vp.features(no_error, "offline"), "offline")
        self.assertTrue(torch.equal(state.path, other.path))

    def test_deployment_input_never_contains_real_intermediate_or_future(self) -> None:
        data = dataset()
        h = study.observed(data, 0, "cpu")
        data["codes"][:, 1:25] = np.nan
        data["codes"][:, 26:] = np.nan
        data["commands"][:, 25:] = np.nan
        data["predictions"][:, 1:] = np.nan
        valid = study.observed(data, 0, "cpu")
        valid.validate()
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(h, valid, strict=True)))
        data["predictions"][0, 0, -1] = np.nan
        with self.assertRaises(ValueError):
            vp.features(study.observed(data, 0, "cpu"))

    def test_no_transfer_between_rows_and_actuator_limits(self) -> None:
        torch.manual_seed(21)
        h = history()
        net = vp.Observer().double()
        expected = net.estimate(vp.features(h)).residual
        bounded = h._replace(issued=h.issued.clamp(-1., 1.))
        self.assertTrue(torch.equal(expected, net.estimate(vp.features(bounded)).residual))
        for x in h:
            x[1:] += 77.
        actual = net.estimate(vp.features(h)).residual
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertFalse(torch.equal(expected[1], actual[1]))
        b = h.issued[:, :5].clone()
        for mode in ("last", "terminal"):
            result = net.estimate(vp.features(h), mode)
            self.assertTrue(torch.equal(result.path[:, 0], result.current))
        result = net.estimate(vp.features(h), "last")
        h.issued[:, :20] = -1.
        self.assertTrue(torch.equal(result.residual, net.estimate(vp.features(h), "last").residual))
        self.assertFalse(torch.equal(h.issued[:, :5], b))

    def test_signs_and_no_edit_after_first_five(self) -> None:
        data = dataset()
        s = torch.tensor(data["commands"][:, 0]).double()
        norm = np.array([[0., 0.], [1., 1.]])
        adjusted = study.conditions(data, norm, s).numpy().reshape(8, 25, 2)
        old = data["commands"][:, 25:].astype("f")
        np.testing.assert_array_equal(adjusted[:, 5:], old[:, 5:])
        target = cancel_impulse(old, s.numpy())
        np.testing.assert_allclose(adjusted-old, old-target, rtol=0., atol=1.3e-7)
        self.assertLessEqual(float(vp.offset(s).norm(dim=-1).max()), .1200001)
        np.testing.assert_array_equal(study.conditions(data, norm, s*0.).numpy().reshape(8, 25, 2), old)

    def test_all_fits_have_gradients_and_finite_forecasts(self) -> None:
        x, u, y = study.training(dataset(), "cpu")
        self.assertEqual(u.shape, (40, 5, 2))
        for kind in vp.VARIANTS:
            model = study.create(kind, 0, x, y)
            _, output = model(x, u)
            (output-y).square().mean().backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, kind+" "+name)
                self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(float(model.spectrum[-1].weight.grad.norm()), 0.)

    def test_dimensional_guards(self) -> None:
        with self.assertRaises(ValueError):
            vp.Observer("unseen")
        h = history()
        with self.assertRaises(ValueError):
            vp.features(h._replace(issued=h.issued[:, :20]))
        with self.assertRaises(ValueError):
            vp.offset(torch.full((3, 2), float("inf")))
        with self.assertRaises(ValueError):
            study.observed(dataset(), 5, "cpu")


if __name__ == "__main__":
    unittest.main()

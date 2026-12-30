"""Reproduce the two-direction calculation on a nonlinear separable predictor."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa import temporal_response as method


class ResponseTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(49039)
        self.sample = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
        self.mapping = self.sample(5, 10, 7)*.2
        self.weights = self.sample(7, 7)*.1
        self.x = self.sample(6, 7)
        self.goal = self.sample(6, 7)

    def proposal(self, n=6, dtype=torch.float64):
        x = self.x[:n].to(dtype)
        z = x
        leaves = [self.sample(n, 10).to(dtype).requires_grad_() for _ in range(5)]
        pred = []
        for a, m in zip(leaves, self.mapping.to(dtype)):
            z = (.5*z + z@self.weights.to(dtype) + a@m).tanh()
            pred.append(z)
        return method.Path(x, torch.stack(pred, 1), torch.stack(leaves, 1)), self.goal[:n].to(dtype), leaves

    def test_two_directions_and_pullbacks(self):
        path, goal, leaves = self.proposal()
        plan = method.decide(path, goal, leaves, method.VARIANTS["ring"])
        key = method.centered(path, "ring")
        self.assertTrue((key.norm(dim=(1, 2)) <= 1.+1.e-14).all())
        self.assertLess(key.sum(1).abs().max(), 2.e-14)
        d = method.directions(plan.gradient, "ring", key)
        self.assertLess((d[..., 0]*d[..., 1]).sum((1, 2)).abs().max(), 2.e-14)
        for index in range(6):
            def end(a):
                z = self.x[index]
                for u, matrix in zip(a, self.mapping):
                    z = (.5*z+z@self.weights+u@matrix).tanh()
                return z
            jac = torch.autograd.functional.jacobian(end, path.command[index]).reshape(7, 50)
            torch.testing.assert_close(jac.T@plan.error[index], plan.gradient[index].ravel())
            torch.testing.assert_close(jac@d[index].reshape(50, 2), plan.response[index])
        self.assertFalse(any(v.requires_grad for v in plan))
        self.assertTrue(all(v.grad is None for v in leaves))

    def test_cap_and_local_energy_all_methods(self):
        for dtype in (torch.float32, torch.float64):
            path, goal, leaves = self.proposal(dtype=dtype)
            for variant in method.VARIANTS.values():
                plan = method.decide(path, goal, leaves, variant, retain_graph=True)
                if variant.first == "direct":
                    self.assertIsNone(plan)
                    continue
                self.assertLessEqual(float(plan.step.reshape(6, 25, 2).norm(dim=2).max()), .2000001)
                if variant.first != "drop":
                    e = plan.error.double()
                    self.assertTrue(((e+plan.displacement).norm(dim=1) <= e.norm(dim=1)+1.e-12).all())
                self.assertTrue(torch.equal(path.command+plan.step, plan.actions))

    def test_drop_preserves_common_component_and_radius(self):
        args = self.proposal()
        full, drop = [method.decide(*args, method.VARIANTS[m], retain_graph=True) for m in ("ring", "drop")]
        self.assertTrue(torch.equal(full.shrink, drop.shrink))
        self.assertTrue(torch.equal(full.weights[:, 0], drop.weights[:, 0]))
        self.assertGreater(full.weights[:, 1].abs().min(), 0.)
        self.assertEqual(drop.weights[:, 1].abs().sum(), 0.)
        torch.testing.assert_close(drop.step, full.step.mean(1, keepdim=True).expand_as(full.step))
        torch.testing.assert_close(drop.displacement, full.response[:, :, 0]*full.weights[:, :1])

    def test_singular_and_zero_directions(self):
        gradient = torch.zeros(5, 5, 10)
        basis = method.directions(gradient, "plain", None)
        result = method.fit(torch.ones(5, 7), basis, torch.zeros(5, 7, 2))
        self.assertTrue(torch.equal(result.step, gradient))
        self.assertTrue(torch.equal(result.shrink, torch.ones_like(result.shrink)))
        direction = method.directions(torch.ones_like(gradient), "plain", None)
        self.assertTrue((direction[..., 1] == 0).all())
        response = torch.full((5, 7, 2), .01)
        result = method.fit(torch.full((5, 7), 5.), direction, response)
        self.assertTrue(torch.isfinite(result.weights).all())
        self.assertTrue((result.shrink < 1).all())

    def test_slot_isolation_and_no_first_plan_feedback(self):
        first = self.proposal()
        second = self.proposal(3)
        slots = [1, 3, 4]
        outputs = {}
        for name, v in method.VARIANTS.items():
            a = method.decide(*first, v, retain_graph=True)
            previous = None if v.feedback == "off" else method.Episode.store(first[0], a, v)
            b = method.decide(*second, v, previous=previous, slots=slots, retain_graph=True)
            outputs[name] = a, b
            if previous:
                self.assertLessEqual(b.beta.abs().max(), .50000001)
                self.assertFalse(previous.key.requires_grad)
                self.assertFalse(previous.endpoint.requires_grad)
                self.assertTrue(previous.nbytes > 0)
        base = outputs["ring"]
        for name, v in method.VARIANTS.items():
            if v.first == "ring":
                self.assertTrue(torch.equal(base[0].actions, outputs[name][0].actions))
        for name in ("ring_swapkey", "ring_lagkey", "ring_sumkey", "ring_nominal", "ring_off"):
            self.assertFalse(torch.equal(base[1].actions, outputs[name][1].actions))
        self.assertTrue(torch.equal(base[1].beta, -outputs["ring_negative"][1].beta))
        self.assertTrue(torch.equal(base[1].beta, outputs["ring_feedback"][1].beta))
        self.assertTrue(torch.equal(base[1].beta, outputs["ring_nominal"][1].beta))
        previous = method.Episode.store(first[0], base[0], method.VARIANTS["ring"])
        previous.endpoint[1] += 10.
        altered = method.decide(*second, method.VARIANTS["ring"], slots=slots, previous=previous)
        self.assertFalse(torch.equal(altered.actions[0], base[1].actions[0]))
        self.assertTrue(torch.equal(altered.actions[1:], base[1].actions[1:]))

    def test_invalid_feedback_and_inputs(self):
        v = method.VARIANTS["ring"]
        args = self.proposal()
        with self.assertRaises(ValueError):
            method.Variant("direct", "ring", "learn")
        with self.assertRaises(ValueError):
            method.decide(*args, v, slots=list(range(6)))
        with self.assertRaises(ValueError):
            method.decide(*args[:2], args[2][::-1], v)
        a = method.decide(*args, v)
        p = method.Episode.store(args[0], a, v)
        with self.assertRaises(ValueError):
            method.decide(*self.proposal(3), v, previous=p, slots=[2, 2, 3])
        with self.assertRaises(ValueError):
            method.decide(*self.proposal(3), method.VARIANTS["ring_swapkey"], previous=p, slots=[1, 2, 3])
        with self.assertRaises(ValueError):
            method.decide(*self.proposal(3), v, previous=p, slots=[1, 2, 6])


if __name__ == "__main__":
    unittest.main()

"""Test the visual contact schedule on synthetic observations and frozen model outputs."""
from dataclasses import replace
import unittest

import torch

from mqr.jepa import contact_schedule as scheduler
from mqr.jepa.contact_path import od


class ContactScheduleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23551)
        torch.set_num_threads(1)
        p = torch.randn(4, 2, 9, dtype=torch.double)
        p[..., 7:] = 1.
        p[:, 1, 4:6] = torch.tensor([1., 0.])
        target = p.clone()
        target[:, 0, :2] += 3.
        target[:, 1, :2] += 10.
        self.plan = scheduler.Plan(p, target, torch.randn(4, 5, 2), .1 * torch.randn(4, 25, 2),
                                   torch.randn(4, 192), torch.randn(4, 5, 192), .3)
        self.kinematics = od.Motion(12., 3.)
        self.nets = {k: od.ObjectDynamics(k).double().eval() for k in od.MODES}
        with torch.no_grad():
            for m in self.nets.values():
                m.output.weight.normal_(std=.1)
                m.requires_grad_(False)

    def test_first_correction_preserves_nominal_boundary(self):
        choices = ("direct", "actuator", *scheduler.MODES, "opposite", "reverse")
        before = self.plan.nominal.clone()
        results, _ = scheduler.decide(self.plan, self.kinematics, self.nets, choices)
        self.assertTrue(torch.equal(self.plan.nominal, before))
        self.assertTrue(torch.equal(results["direct"], results["dream"]))
        self.assertFalse(torch.equal(results["ring"], results["actuator"]))
        self.assertFalse(torch.equal(results["ring"], before))
        for k, v in results.items():
            if k != "actuator":
                self.assertTrue(torch.equal(v[:, 20:], before[:, 20:]))
                self.assertLess(float((v.double()-before).sum(1).abs().max()), 3.e-7)
                self.assertLessEqual(float((v-before).norm(dim=-1).max()), .15*self.plan.limit+1.e-7)

    def test_one_branch_cannot_depend_on_another(self):
        primary, log = scheduler.decide(self.plan, self.kinematics, self.nets, ("ring",))
        combined, second = scheduler.decide(self.plan, self.kinematics, self.nets,
                                            ("reverse", "ring_reset", "opposite", "ring", "actuator"))
        self.assertTrue(torch.equal(primary["ring"], combined["ring"]))
        self.assertTrue(torch.equal(log["ring_derivative"], second["ring_derivative"]))
        self.assertTrue(all(p.grad is None for m in self.nets.values() for p in m.parameters()))

    def test_actuator_uses_no_object_or_imagination(self):
        x = self.plan.image.clone()
        x[:, 1, 8] = 0.
        alt = replace(self.plan, image=x, path=-self.plan.path)
        outputs, _ = scheduler.decide(alt, self.kinematics, self.nets, ("ring", "actuator"))
        self.assertTrue(torch.equal(outputs["ring"], self.plan.nominal))
        self.assertTrue(torch.equal(outputs["actuator"], self.plan.actuator(self.kinematics)))
        self.assertFalse(torch.equal(outputs["actuator"], self.plan.nominal))

    def test_sign_and_time_controls_have_equal_energy(self):
        plans, _ = scheduler.decide(self.plan, self.kinematics, self.nets, ("ring", "opposite", "reverse"))
        correct = (plans["ring"]-self.plan.nominal)[:, :20]
        torch.testing.assert_close((plans["opposite"]-self.plan.nominal)[:, :20], -correct)
        torch.testing.assert_close((plans["reverse"]-self.plan.nominal)[:, :20], correct.flip(1))

    def test_reject_bad_schedule_or_view(self):
        for keys in (("ring", "ring"), ("bad",), ()):
            with self.assertRaises(ValueError):
                scheduler.decide(self.plan, self.kinematics, self.nets, keys)
        with self.assertRaises(ValueError):
            replace(self.plan, previous=self.plan.previous[:, :4])
        with self.assertRaises(ValueError):
            replace(self.plan, path=torch.full_like(self.plan.path, torch.nan))


if __name__ == "__main__":
    unittest.main()

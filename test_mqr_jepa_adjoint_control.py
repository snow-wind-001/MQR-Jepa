"""Reconstruct derivatives and the step independently, including the live inference boundary."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_adjoint_control as audit
from experiments import mqr_jepa_adjoint_control as study
from test_mqr_jepa_predictor_fusion import ToyModel

ctl, pf = study.ctl, study.fit.pf


class TestControl(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(147)
        self.model = ToyModel()
        self.model.intent_actor.law = nn.Linear(36,10)
        self.model.action_encoder = nn.Linear(10,12)
        self.model = self.model.double().eval().requires_grad_(False)
        self.x, self.y = (torch.randn(4,12,dtype=torch.double) for _ in range(2))
        self.previous = torch.randn(4,10,dtype=torch.double)
        self.net = pf.PredictorFusion("ring", width=12, action_dim=10, dim=8).double()
        torch.nn.init.normal_(self.net.head.feedback.weight, std=.02)
        self.net.requires_grad_(False).eval()

    def test_cut_only_the_indicated_gradient(self):
        for arm in (study.PRIMARY, "cut", "norm", "norm_cut", "adjoint_swap", "adjoint_reset"):
            key, rule = study.setting(arm, 0)
            self.assertEqual(key, "multi_ring")
            original = ctl.solve(self.model, self.net, self.x, self.y, self.previous, rule)
            with torch.inference_mode():
                replay, g = audit.derivative(self.model, self.net, self.x.clone(), self.y.clone(),
                                             original.proposed.clone(), rule)
            torch.testing.assert_close(g, original.gradient, rtol=1.e-11, atol=1.e-11)
            torch.testing.assert_close(replay, original.prediction, rtol=1.e-11, atol=1.e-11)

    def test_matching_plan_under_inference(self):
        for arm in ("multi_ring",study.PRIMARY,"opposite","cut","norm_cut","adjoint_swap"):
            key, rule = study.setting(arm,0)
            p = ctl.solve(self.model,self.net,self.x,self.y,self.previous,rule)
            log = study.values(p)
            entry = {"calls":[{"backward":int(p.gradient is not None)}]}
            submitted = {"first":p.actions.numpy(), **{"first_"+k:v for k,v in log.items()}}
            checker = audit.Checker(arm, {key:self.net}, submitted, entry)
            with torch.inference_mode():
                plan = checker.plan(self.model,self.x.clone(),self.y.clone(),self.previous.clone(),method=arm)
            self.assertTrue(torch.equal(p.actions,plan.actions))

    def test_never_relabel_a_later_stage_or_compare_across_slots(self):
        for i in range(2):
            k, r = study.setting("second" if not i else "first", i)
            self.assertEqual(k,"multi_ring")
            self.assertEqual(r.update,"none")
            self.assertEqual(study.setting("first" if not i else "second",i)[1].update,"blocks")
        for name in ("cut","norm_cut"):
            self.assertTrue(study.setting(name,1)[1].stop_history)
        with self.assertRaises(ValueError):
            study.setting("second",2)
        with self.assertRaises(ValueError):
            study.setting("held_out",0)

    def test_independent_projection_and_capping(self):
        rnd = np.random.default_rng(2913)
        for dtype in ("f4","f8"):
            b = rnd.normal(size=(60,5,10)).astype(dtype)
            b[0] = 0.
            f = np.geomspace(1.e-5, 100., 60).astype(dtype)
            for mode in ("blocks", "dense", "opposite", "last", "constant"):
                step = audit.adjustment(b,f,mode)
                own = ctl.correction(torch.from_numpy(b),torch.from_numpy(f),mode).numpy()
                np.testing.assert_allclose(step,own,atol=1.e-9,rtol=1.e-7)
                study.check_step(dict(loss=f,proposed=b,gradient=b,step=own), b+own, ctl.Rule(update=mode))

    def test_reject_mislabeled_intervention(self):
        p = ctl.solve(self.model,self.net,self.x,self.y,self.previous,ctl.Rule())
        log = study.values(p)
        with self.assertRaises(ValueError):
            study.check_step(log,p.actions.numpy(),ctl.Rule(update="last"))
        with self.assertRaises(ValueError):
            study.check_step(log,p.actions.numpy(),ctl.Rule(update="opposite"))
        with self.assertRaises(ValueError):
            study.check_step(log,p.proposed.numpy(),ctl.Rule())

    def test_small_absolute_gradient_error_can_reverse_direction_or_cross_dead_zone(self):
        b = np.full((1,5,10), 1.e-6)
        f = np.ones(1)
        submitted = audit.adjustment(b, f, "constant")
        for other in (-b, np.zeros_like(b)):
            self.assertTrue(np.allclose(b, other, atol=1.e-5))
            with self.assertRaises(ValueError):
                audit.independent_steps(other, f, "constant", submitted)
        empty = audit.independent_steps(0*b, f, "constant", 0*submitted)
        self.assertEqual(empty["zero_steps"], 1)
        self.assertEqual(empty["min_step_cosine"], 1.)

    def test_consistent_control_mapping(self):
        self.assertEqual(len(set(study.ARMS)),len(study.ARMS))
        for arm, ref in study.ADJOINTS.items():
            k, r = study.setting(arm, 0)
            q, t = study.setting(ref, 0)
            self.assertEqual((k, r.method),(q,t.method))
            self.assertEqual(r.update,"blocks")
            self.assertEqual(t.update,"none")


if __name__ == "__main__":
    unittest.main()

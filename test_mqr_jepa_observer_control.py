"""Tests for the physical-clock boundary, paired stops and independent reconstruction."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_observer_control as check
from experiments import mqr_jepa_observer_control as control

ao, obs = control.ao, control.obs


class ObserverControlTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49821)
        self.c = ao.Coordinates.fit(torch.randn(20, 11, 10), torch.randn(20, 11, 10),
                                    torch.randn(20, 10, 10), torch.tensor([-.5, .35]),
                                    torch.tensor([.67, 1.75])).float()
        self.nets = {}
        for m in ao.MODES:
            torch.manual_seed(4875)
            net = ao.ArrivalObserver(m, width=10, dim=12)
            for p in net.parameters():
                nn.init.normal_(p, std=.09)
            self.nets[m] = net.requires_grad_(False)
        self.z, self.cls = torch.randn(2, 7, 10)
        self.prefix = torch.randn(7, 5, 10)
        self.first = torch.randn(7, 25, 2)
        self.mem, self.history, self.cache = control.commit(
            self.c, self.nets, self.z, self.cls, self.prefix, self.first)
        self.ids = torch.tensor([0, 3, 4, 6], dtype=torch.long)
        self.view = torch.randn(4, 4, 10)
        self.plan = torch.randn(4, 25, 2)
        self.limit = .175

    def decide(self, ids, view):
        return control.arrive(self.c, self.nets, self.mem, self.history, ids, *view)

    def test_measured_actual_prefix_not_evaluation_coordinates(self):
        expect = (self.first[:, -5:]-self.c.mean)/self.c.std
        self.assertTrue(torch.equal(self.history, expect.reshape(7, 10)))
        torch.testing.assert_close(self.mem["ring"].executed, self.first.sum(1)/self.c.std,
                                   atol=2.e-6, rtol=1.e-6)
        self.assertFalse(torch.equal(self.history, self.first[:, -5:].reshape(7, 10)))

    def test_surviving_slots_are_local_and_preserve_forecasts(self):
        original = self.decide(self.ids, self.view)
        changed = self.view.clone()
        changed[:, 2] *= -1.
        new = self.decide(self.ids, changed)
        for m in obs.ARMS:
            torch.testing.assert_close(new[m][[0, 1, 3]], original[m][[0, 1, 3]], atol=0, rtol=0)
        self.assertFalse(torch.equal(original["ring"][2], new["ring"][2]))
        for j, key in enumerate(obs.BRANCHES):
            np.testing.assert_array_equal(self.cache["estimate"][:, j], self.mem[key].estimate.numpy())
        with self.assertRaises(ValueError):
            self.decide(torch.tensor([0, 3, 3, 6]), self.view)

    def test_direct_bypass_clips_and_independent_trigonometry(self):
        totals = self.decide(self.ids, self.view)
        plans = control.plans(self.plan, totals, self.c.std, self.limit)
        self.assertEqual(tuple(plans), control.ARMS)
        np.testing.assert_array_equal(plans["bypass"], plans["frozen"])
        extra = np.linalg.norm(plans["ring"]-self.plan.numpy(), axis=2)
        self.assertLessEqual(extra.max(), self.limit+2.e-7)
        self.assertGreater(extra.max(), .01)
        prior = dict(**self.cache, first_path=self.prefix.numpy(), first_start=self.z.numpy(),
                     first_cls=self.cls.numpy())
        after = dict(slots=self.ids.numpy(), totals=torch.stack(list(totals.values()), dim=1).numpy(),
                     **{k:v.numpy() for k,v in zip(control.IMAGES, self.view, strict=True)})
        actions = {k:dict(plan=v) for k,v in plans.items()}
        args = (prior, after, self.first.numpy(), self.plan.numpy(), self.limit,
                control.fit.state(self.c), {m:control.fit.state(n) for m,n in self.nets.items()}, actions)
        errors, metric = check.rederive(*args)
        self.assertLess(max(errors.values()), 1.e-4)
        self.assertEqual(set(metric["z_only"]), {"z"})
        prior["code"][0, 0] += .1
        with self.assertRaises(ValueError):
            check.rederive(*args)
        prior["code"][0, 0] -= .1
        plans["ring"][-1, 0, 0] += .05
        with self.assertRaises(ValueError):
            check.rederive(*args)

    def test_exposure_distinguishes_cap_from_stopping(self):
        nominal = np.zeros((2, 25, 2), dtype=np.float32)
        correction = nominal.copy()
        correction[:, :, 1] = 1.
        amount = check.exposure(nominal, correction, np.array([[0., 200.]]*2),
                                np.array([1., 2.]), 1., np.array([1, 25]))
        np.testing.assert_array_equal(amount["request"], [400., 400.])
        np.testing.assert_array_equal(amount["changed"], [25., 25.])
        np.testing.assert_array_equal(amount["sent_change"], [1., 25.])
        np.testing.assert_array_equal(amount["clipped_sent"], [1, 25])
        np.testing.assert_array_equal(amount["unreached"], [375., 375.])

    def test_replay_rejects_changes_at_unused_steps(self):
        first = self.first.numpy()
        measured = dict(slots=np.arange(7))
        trace = dict(stops=np.full(7, 30), success=np.ones(7, dtype=bool),
                     sent=np.concatenate([first, np.zeros_like(first)], axis=1), plan=np.zeros_like(first))
        trace["sent"][0, 40, 1] = .01
        with self.assertRaisesRegex(ValueError, "Issued command"):
            check.actual([None]*7, 10, None, first, measured, trace)

    def test_no_use_of_a_dead_slot(self):
        empty = np.zeros((27, 10))
        stage = [(23, True, empty, None), (25, False, empty, np.zeros(1))]
        with self.assertRaisesRegex(ValueError, "dead replan"):
            control.continue_from([None, None], 1, self.first[:2].numpy(), self.plan[:1].numpy(),
                                  stage, np.array([0]), None)


if __name__ == "__main__":
    unittest.main()

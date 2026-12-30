"""Causal intervention, cost and common-prefix checks for spatial control."""
import copy
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_spatial_control as audit

run = audit.run


def controls():
    x = {k: dict(first=np.zeros((2, 5, 10)), prefix=np.zeros((27, 2, 10)), slots=np.array([1]),
                 second=np.zeros((1, 5, 10))) for k in run.SPECS}
    reports = {k: dict(receipt=dict(calls=[
        dict(inputs="c", preceding="u", rgb="t", goal="g", calls={}), dict(inputs="z")])) for k in x}
    return x, reports


class TestSpatialControl(unittest.TestCase):
    def test_eight_models_three_references_and_six_controls(self):
        self.assertEqual(len(run.SPECS), 17)
        self.assertEqual(len({v.trained for v in run.SPECS.values()}), 11)
        self.assertEqual(len(run.MAIN), 4)
        self.assertEqual(len(run.HOLDS), 2)
        for k in run.SPECS:
            stats = audit.cost(k, 100, 27)
            self.assertEqual(stats["solves"], 127)
        self.assertEqual(audit.cost("spatial_ring_hold", 100, 0)["writes"], 0)
        self.assertEqual(audit.cost("spatial_ring", 100, 0)["writes"], 500)
        self.assertEqual(audit.cost("spatial", 100, 0)["spatial_basis_bytes"], 768)
        self.assertEqual(audit.cost("cls", 100, 0)["pooling_mac_per_image"], 0)

    def test_holds_protect_input_and_frozen_original(self):
        torch.manual_seed(579)
        m = nn.Module()
        m.predict_residual = True
        m.pred_proj = nn.Module()
        m.pred_proj.net = nn.Sequential(nn.Linear(192, 192))
        x = torch.randn(2, 192)
        with self.assertRaises(ValueError):
            run.preserve(m)
        m.eval().requires_grad_(False)
        other = copy.deepcopy(m)
        run.preserve(other)
        self.assertTrue(torch.equal(x + other.pred_proj.net(x), x))
        self.assertFalse(torch.equal(x + m.pred_proj.net(x), x))

    def test_timing_including_identical_replan(self):
        for k, n in (("spatial_ring_reset", 2), ("spatial_ring_swap", 3), ("spatial_hold", 1),
                     ("spatial_ring_hold", 1), ("spatial_ring_off", 1), ("spatial_ring_current", 1)):
            x, data = controls()
            x[k]["first"][:, n] = 2.
            x[k]["prefix"][2+5*n] = .11
            audit.causal(x, data)
            x[k]["second"][:, n-1] = .01
            with self.assertRaises(ValueError):
                audit.causal(x, data)
            data[k]["receipt"]["calls"][1]["inputs"] = "fresh observation"
            audit.causal(x, data)
            x[k]["first"][:, n-1] = .03
            with self.assertRaises(ValueError):
                audit.causal(x, data)

    def test_requires_matched_inputs_and_reused_baselines(self):
        _, data = controls()
        cell = dict(origins=[[234, 8], [172, 0]], weight=42, arms=data)
        prior = copy.deepcopy(cell)
        run.matched(cell, prior)
        data["spatial"]["receipt"]["calls"][0]["rgb"] = "other"
        with self.assertRaises(ValueError):
            run.matched(cell, prior)
        data["spatial"]["receipt"]["calls"][0]["rgb"] = "t"
        prior["arms"]["sadl"]["receipt"]["extra"] = True
        with self.assertRaises(ValueError):
            run.matched(cell, prior)

    def test_success_requires_a_real_action_difference(self):
        x = {k: dict(sent=np.zeros((2, 50, 2), np.float32), stops=np.array([2, 50]),
                     success=np.array([True, False])) for k in run.SPECS}
        x["spatial_ring_hold"]["sent"][:, 7] = .3
        x["spatial_ring_hold"]["success"][1] = True
        errors = {k: np.zeros((2, 2)) for k in x}
        before, after = audit.rows(0, 117, [[4, 7], [55, 3]], x, errors)
        self.assertEqual(before["arms"]["spatial_ring_hold"]["first"], 0)
        self.assertEqual(after["arms"]["spatial_ring_hold"]["first"], 8)
        x["spatial_ring_hold"]["sent"].fill(0)
        with self.assertRaises(ValueError):
            audit.rows(0, 117, [[4, 7], [55, 3]], x, errors)


if __name__ == "__main__":
    unittest.main()

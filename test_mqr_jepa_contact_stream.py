"""Shared-prefix calibration must preserve stream order and common evaluation support."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_online as check
from experiments import mqr_jepa_contact_online as study
from test_mqr_jepa_contact_online import sample


class StreamTests(unittest.TestCase):
    def test_batches_per_panel(self):
        table = {(w,v,k):dict(weight=w,panel=v,draw=k) for k in reversed(range(6))
                 for w in study.TRAIN for v in study.PANELS}
        result = study.schedule(table,table)
        self.assertEqual([key[-1] for key in result[0,study.PANELS[0]]],list(range(6)))
        table.pop(next(iter(table)))
        with self.assertRaises(ValueError):
            study.schedule(table,table)

    def test_retrieval(self):
        rng = np.random.default_rng(769)
        y = rng.normal(size=(20,4))
        x = rng.normal(size=(20,5,22))
        v = check.metrics(y,{"true":y,"constant":np.zeros_like(y)},x)
        self.assertEqual(v["true"]["top1"],1.)
        self.assertEqual(v["constant"]["next"],.5)
        self.assertEqual(v["constant"]["matched"],.5)
        self.assertEqual(v["constant"]["ratio"],0.)

    def test_deployment_interventions_keep_fit_identical(self):
        torch.manual_seed(773)
        arm = study.online.Stream("double","cpu")
        a = sample()
        arm.observe(arm.submit(a),a.pose+1.,torch.ones(len(a.pose),dtype=torch.bool))
        saved = arm.snapshot().weight.clone()
        _,info = study.commit({"double":arm},sample())
        self.assertTrue(torch.equal(arm.snapshot().weight,saved))
        self.assertFalse(np.array_equal(info["double_swapped"],info["double_forecast"]))
        self.assertFalse(np.array_equal(info["double_masked"],info["double_forecast"]))


if __name__ == "__main__":
    unittest.main()

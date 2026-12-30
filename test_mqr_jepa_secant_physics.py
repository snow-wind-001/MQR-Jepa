"""Offline first-hit, horizon, byte-integrity, and actuator checks."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from analysis import mqr_jepa_secant_physics as review
from experiments import mqr_jepa_secant_physics as collect


def batch() -> tuple[dict, np.ndarray]:
    planned = np.ones((1,5,25,2), np.float32)
    stop = np.array([[4,15,25,20,25]])
    live = np.arange(25) < stop[...,None]
    present = np.asarray(collect.HORIZONS) <= stop[...,None]
    frames = np.zeros((1,5,4,224,224,3), np.uint8)
    frames[present] = 7
    values = dict(stop=stop, success=stop<25, inner=live.astype(np.int8), present=present,
                  frames=frames, sent=live[...,None]*planned)
    for k in ("raw","effective","clipped","position"):
        values[k] = values["sent"].copy()
    return values, planned


class Interventions(unittest.TestCase):
    def test_keep_hit_at_horizon(self):
        values, planned = batch()
        review.layout(values, planned)
        self.assertEqual(values["present"][0,1].tolist(), [True, True, False, False])
        values["present"][0,1,1] = False
        with self.assertRaises(ValueError):
            review.layout(values, planned)

    def test_reject_padded_observation_or_command(self):
        for k in ("frames","sent","inner","position","raw"):
            values, planned = batch()
            values[k][0,0,-1] = 1
            with self.assertRaises(ValueError):
                review.layout(values, planned)

    def test_no_early_failure_or_prefix_difference(self):
        values, planned = batch()
        values["success"][0,1] = False
        with self.assertRaises(ValueError):
            review.layout(values, planned)
        values, planned = batch()
        values["frames"][0,1,0] = 3
        with self.assertRaises(ValueError):
            review.layout(values, planned)

    def test_actuator_limits_are_task_specific(self):
        u = np.array([2.,-3.])
        np.testing.assert_equal(collect.effective(None,"tworoom",u)[1], [1.,-1.])
        env = SimpleNamespace(relative=True, action_scale=100)
        np.testing.assert_equal(collect.effective(env,"pusht",u)[1], u)
        env = SimpleNamespace(_model=SimpleNamespace(actuator_ctrllimited=[True,False,True],
                              actuator_ctrlrange=np.array([[-.2,.2],[-1.,1.],[0.,255.]])),
                              _data=SimpleNamespace(ctrl=np.array([-2.,-4.,220.])))
        np.testing.assert_equal(collect.effective(env,"cube",u)[1], [-.2,-4.,220.])

    def test_frozen_arrays(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"data.npz"
            x = dict(a=np.array([[1.,2.]],np.float64))
            signed = collect.store(p,x,False)
            self.assertEqual(collect.store(p,x,True), signed)
            x["a"] = x["a"].astype(np.float32)
            with self.assertRaises(ValueError):
                collect.store(p,x,False)


if __name__ == "__main__":
    unittest.main()

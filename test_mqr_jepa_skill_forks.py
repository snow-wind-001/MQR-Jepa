"""Offline checks of the causal PushCube intervention."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_skill_forks as f


class TestForks(unittest.TestCase):
    def setUp(self):
        self.env = f.p1.PushCubeV4Env(f.p1.make_p1_env_config())
        self.ep = f.episode(self.env, 18101, "slippery_light", 0)

    def test_separate_data_and_identical_first_step(self):
        a, b = f.forks(self.env, self.ep, 2)
        control = np.array([.3, -.1])
        initial = b.data.qpos.copy()
        x = f.advance(a, control)
        np.testing.assert_array_equal(b.data.qpos, initial)
        y = f.advance(b, control)
        np.testing.assert_array_equal(x[0], y[0])
        self.assertEqual(x[1:], y[1:])

    def test_geometry_and_stage_isolation(self):
        seen = set()
        for name in ("support", "anchor", "validation", "test", "transfer"):
            ids = {f.start_id(f.episode(self.env, 18101, regime, 0, split=name))
                   for regime in f.p1.ALL_REGIMES}
            self.assertEqual(len(ids), 1)
            self.assertFalse(ids & seen)
            seen.update(ids)
        with self.assertRaises(ValueError):
            f.episode(self.env, 19101, "nominal", 0)

    def test_collision_precedes_success_and_speed_is_strict(self):
        for wall, speed, outcome in ((True, 0., (False, True)), (False, .4, (False, False)),
                                     (False, .39, (True, False))):
            data = dict(hit_wall=wall, reached=True, cube_speed=speed)
            with patch.object(self.env, "step_physics", return_value=(None, data)):
                self.assertEqual(f.advance(self.env, np.zeros(2))[1:], outcome)

    def test_only_observed_prefix_affects_forks(self):
        torch.manual_seed(73)
        model = f.p1.BidirectionalMQRJEPAWorldModel(f.p1.RouteAP1Config()).eval()
        ref = f.audit_start(model, self.env, self.ep)
        self.ep.nav_actions.fill(np.nan)
        self.ep.nav_obs.fill(np.nan)
        self.ep.first_action_target.fill(np.nan)
        self.assertEqual(ref, f.audit_start(model, self.env, self.ep))
        self.assertEqual(ref["mpc"], ref["first"]["chosen"])

    def test_missed_and_empty_are_distinct(self):
        w = np.arange(13) == 2
        self.assertEqual(f.coverage(w, 0)["missed"], 1)
        self.assertEqual(f.coverage(w, 2)["chosen"], 1)
        self.assertEqual(f.coverage(w & False, 1)["empty"], 1)
        with self.assertRaises(ValueError):
            f.coverage(w[:-1], 0)


if __name__ == "__main__":
    unittest.main()

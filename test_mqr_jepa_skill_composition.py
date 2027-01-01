"""Control for direction, the source of longitudinal keys and the matched guard."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_skill_composition as c
from mqr.jepa.action_skill import BASE, Head
from mqr.jepa.drive_frame import fallback_frame, lateral_response, majority_frame
from mqr.jepa.local_skill import LocalLibrary


class TestComposition(unittest.TestCase):
    def test_opposed_probe_and_abstention(self):
        x = np.zeros((4, 10, 16))
        u = np.zeros((4, 9, 2))
        u[:, 3:6, 1], u[:, 6:9, 1] = .72, -.44
        x[:, 3, 3] = .5
        x[:, 6, 3] = [1., 0., 1., .5]
        x[:, 9, 3] = [0., 1., 2., -.2]
        np.testing.assert_array_equal(lateral_response(x, u), [1, -1, 0, 0])
        u[0, 1, 1] = .5
        with self.assertRaises(ValueError):
            lateral_response(x, u)
        x[0, 6, 3] = np.nan
        with self.assertRaises(ValueError):
            lateral_response(x, np.zeros_like(u))

    def test_conservative_frame(self):
        self.assertEqual(majority_frame(np.array([1, 0, 1, 0])), 0)
        self.assertEqual(majority_frame(np.array([-1, -1, 1])), -1)
        np.testing.assert_array_equal(fallback_frame(np.array([0, 1, 0, 0]),
                                                    np.array([1, 1, 0, -1]), -1), [-1, 1, 1, 1])
        with self.assertRaises(ValueError):
            majority_frame(np.array([0, 2]))
        with self.assertRaises(ValueError):
            fallback_frame(np.array([0]), np.array([1]), 0)

    def test_matching_needs_no_future_or_simulator_metadata(self):
        env = c.p1.PushCubeV4Env(c.p1.make_p1_env_config())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20)
            model = c.p1.BidirectionalMQRJEPAWorldModel(c.p1.RouteAP1Config()).eval()
        eps = []
        for name in ("heavy_sticky", "heavy_sticky_reverse"):
            items = c.r.transfer_panel(env, 18107, name, 2, offset=200)
            eps.append([SimpleNamespace(obs_seq=ep.obs_seq[:11], hist_actions=ep.hist_actions[:10])
                        for ep in items])
        original, reverse = eps
        np.testing.assert_array_equal(c.direction(original), [1, 1])
        np.testing.assert_array_equal(c.direction(reverse), [-1, -1])
        q = c.prefix(model, original)
        truncated = [SimpleNamespace(obs_seq=e.obs_seq[:4], hist_actions=e.hist_actions[:3])
                     for e in reverse]
        for k, v in c.prefix(model, truncated).items():
            np.testing.assert_array_equal(q[k], v)
        src = LocalLibrary.from_reference(c.a.keys(model, original, "ring"))
        head = Head("decay", (.1, 1., .4, .2, 0., 0., 0., 0.))
        early = {k: LocalLibrary.from_reference(np.full_like(v, 2.)).extend(v, head)
                 for k, v in q.items()}
        # With a matching non-base response, the guarded switch is allowed.
        plans, _ = c.propose(model, reverse, {"selected": (src, 1, early)})
        self.assertEqual(plans["matched"][0], (head, head))
        np.testing.assert_array_equal(plans["matched"][1], [-1, -1])
        np.testing.assert_array_equal(plans["skill_only"][1], [1, 1])
        # No candidate means retaining the prior, despite a clear negative direction.
        empty = {k: LocalLibrary.from_reference(v) for k, v in q.items()}
        plans, _ = c.propose(model, reverse, {"selected": (src, 1, empty)})
        self.assertEqual(plans["matched"][0], (BASE, BASE))
        np.testing.assert_array_equal(plans["matched"][1], [1, 1])
        np.testing.assert_array_equal(plans["jepa"][1], [-1, -1])


if __name__ == "__main__":
    unittest.main()

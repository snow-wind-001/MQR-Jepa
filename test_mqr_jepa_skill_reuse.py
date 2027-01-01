"""Physics pairing and state-free ablations in the transfer panel."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_skill_reuse as r
from mqr.jepa.action_skill import BASE, Head
from mqr.jepa.local_skill import LocalLibrary


class TestReuse(unittest.TestCase):
    def test_only_y_drive_differs_in_each_combination(self):
        env = r.p1.PushCubeV4Env(r.p1.make_p1_env_config())
        ids = set()
        for name in r.PANELS:
            ep = r.transfer_panel(env, 18101, name, 1)[0]
            ids.add(r.f.start_id(ep))
            if name in r.COMBOS:
                src = r.transfer_panel(env, 18101, name.removesuffix("_reverse"), 1)[0]
                self.assertEqual(ep.env_params, dict(src.env_params, gear_ratio_y=-1.))
                self.assertEqual(src.env_params["gear_ratio_y"], 1.)
                np.testing.assert_array_equal(ep.obs_seq[:4], src.obs_seq[:4])
                np.testing.assert_array_equal(ep.hist_actions, src.hist_actions)
                self.assertFalse(np.array_equal(ep.obs_seq[4:11], src.obs_seq[4:11]))
        self.assertEqual(len(ids), 1)
        with self.assertRaises(ValueError):
            r.transfer_panel(env, 18101, "unknown", 1)

    def test_earlier_heads_are_masked_after_routing(self):
        lib = LocalLibrary.from_reference(np.array([[0.]]))
        first = Head("static", (0., 0., 1., 0.))
        second = Head("static", (1., 1., 0., 0.))
        earlier = lib.extend(np.array([[1.]]), first)
        final = earlier.extend(np.array([[2.]]), second)
        calls = []

        def rollout(model, eps, heads):
            calls.append(heads)
            success = np.array([h != BASE for h in heads])
            return dict(success=success, collision=~success, steps=np.ones(3, int),
                        commands=np.array([str(h) for h in heads]))

        with patch.object(r.a, "keys", return_value=np.arange(3.)[:, None]), \
                patch.object(r.a, "execute", rollout):
            policies = {"selected": final, "other": final}
            scored = r.evaluate(None, [1, 2, 3], policies, earlier)
        self.assertEqual(calls, [[BASE]*3, [BASE, first, second], [BASE, first, BASE],
                                 [BASE, BASE, second]])
        self.assertNotIn("at_stage_end", policies)
        self.assertEqual(scored["retention"]["saved"], 1)
        self.assertEqual(scored["retention"]["lost"], 0)
        self.assertEqual(scored["vs_latest"]["saved"], 1)
        self.assertEqual(scored["vs_latest"]["lost"], 0)

    def test_actual_panel_repeats_exactly_for_identical_heads(self):
        env = r.p1.PushCubeV4Env(r.p1.make_p1_env_config())
        eps = r.transfer_panel(env, 18107, r.COMBOS[0], 2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(47)
            model = r.p1.BidirectionalMQRJEPAWorldModel(r.p1.RouteAP1Config()).eval()
        lib = LocalLibrary.from_reference(r.a.keys(model, eps, "ring"))
        live = r.evaluate(model, eps, {"selected": lib}, None)
        self.assertNotIn("retention", live)
        self.assertEqual(live["methods"]["selected"], live["methods"]["base"])
        self.assertEqual(live["routes"]["selected"], [2])


if __name__ == "__main__":
    unittest.main()

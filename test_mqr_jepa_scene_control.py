"""Synthetic scoring and causal checks for the optional PushT LeWM adapter."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mqr.jepa import scene_control as sc

GATES = dict(reader=True, pose=True, code=True, online=True)


def observation(n=10):
    torch.manual_seed(831)
    m = sc.sm.ScenePredictor("ring", 1., torch.ones(5)).eval()
    with torch.no_grad():
        m.repair[-1].weight.normal_(std=.1)
        m.core.output.weight.normal_(std=.02)
    pose = torch.tensor([[110., 50., 110., 110., 1., 0.], [112., 47., 111., 106., .8, .6]],
                        dtype=torch.float64)
    frames = sc.sm.as_image(pose, torch.ones(2, dtype=torch.bool))
    h = sc.sm.Feedback(torch.randn(1, 192), torch.randn(1, 48), torch.randn(1, 192))
    v = sc.View(frames[:1], frames[1:], torch.zeros(1, 2, dtype=torch.float64), h)
    path, goal = torch.randn(n, 6, 192), torch.randn(1, 192)
    path[:, 0] = path[0, 0].clone()
    raw = (path[:, -1]-goal).square().sum(-1)
    commands = torch.randn(n, 25, 2, dtype=torch.float64)
    return m, v, sc.sm.Motion(.4, .15), commands, path, goal, raw


class Tests(unittest.TestCase):
    def test_foreground_controller_readout(self) -> None:
        from analysis import mqr_jepa_scene_control as audit
        from mqr.jepa import scene_reader as foreground
        torch.manual_seed(612)
        model = foreground.PatchReader(torch.zeros(192), torch.ones(192))
        head = sc.VisibleHead.load({k: v.numpy() for k, v in model.state_dict().items()})
        grids = np.random.default_rng(449).standard_normal((2, 256, 192)).astype(np.float16)
        pose = head.decode(grids)
        coords, valid = audit.read_patches(head, grids)
        np.testing.assert_allclose(pose.values, coords, atol=1.e-10)
        np.testing.assert_array_equal(pose.valid, valid)

    def test_gates(self) -> None:
        with self.assertRaises(ValueError):
            sc.recipes(dict(GATES, reader=False))
        with self.assertRaises(ValueError):
            sc.recipes(dict(GATES, code=False, pose=False))
        self.assertNotIn("offline", sc.recipes(dict(GATES, code=False)))
        self.assertFalse(sc.recipes(dict(GATES, code=False))["ring"].online)
        self.assertTrue(sc.recipes(GATES)["code_only"].online)

    def test_same_request_units(self) -> None:
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(312)
        m = StandardScaler().fit(rng.normal(.74, 5., (59, 2)))
        x = rng.standard_normal((11, 5, 10)).astype("f")
        t = sc.requests(torch.tensor(x), torch.tensor(np.array([m.mean_, m.scale_])))
        u = m.inverse_transform(x.reshape(-1, 2))
        np.testing.assert_array_equal(t.numpy().reshape(-1, 2), u)

    def test_only_own_commands_and_observation(self) -> None:
        net, view, motion, u, path, goal, raw = observation()
        rule = sc.recipes(GATES)["ring"]
        a = sc.score(net, view, rule, motion, u, path, goal, raw)
        u[1:] += 9.
        path[1:] *= 4.
        raw[1:] += 345.
        b = sc.score(net, view, rule, motion, u, path, goal, raw)
        self.assertTrue(torch.equal(a.scores[0], b.scores[0]))
        self.assertFalse(torch.equal(a.scores[1:], b.scores[1:]))
        c = sc.score(net, view, rule, motion, u, path, -goal, raw)
        self.assertTrue(torch.equal(b.output.memory, c.output.memory))
        self.assertTrue(torch.equal(b.output.codes, c.output.codes))
        self.assertFalse(torch.equal(b.revised, c.revised))

    def test_update_does_not_change_the_first_decision(self) -> None:
        net, view, motion, u, path, goal, raw = observation()
        rules = sc.recipes(GATES)
        def compare(v, k):
            return sc.score(net, v, rules[k], motion, u, path, goal, raw).scores
        new = view._replace(feedback=None)
        self.assertTrue(torch.equal(compare(new, "ring"), compare(new, "offline")))
        self.assertFalse(torch.equal(compare(view, "ring"), compare(view, "offline")))
        self.assertTrue(torch.equal(compare(new, "offline"), compare(view, "offline")))
        self.assertTrue(torch.equal(compare(new, "pose_only"), compare(view, "pose_only")))

    def test_position_unit_and_simple_control(self) -> None:
        _, view, motion, u, path, goal, raw = observation()
        r = sc.recipes(GATES)["pusher"]
        a = sc.score(None, view, r, motion, u, path, goal, raw)
        self.assertIsNone(a.output)
        u.zero_()
        target = view.current.clone()
        target[0, 0, 0] += 8.75
        v = view._replace(goal=target)
        x = sc.pose_error(v, u, motion, None)
        torch.testing.assert_close(x, torch.ones_like(x))
        b = sc.score(None, v, r, motion, u, path, goal, raw)
        torch.testing.assert_close(b.scores, raw*2.**.125)

    def test_active_slots_and_missing_camera(self) -> None:
        class Encoder(torch.nn.Module):
            def forward(self, x):
                from types import SimpleNamespace
                return SimpleNamespace(last_hidden_state=torch.zeros(1, 257, 192))

        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("p", torch.nn.Parameter(torch.tensor(0.)))
                self.encoder = Encoder()

            def get_cost(self, info, u):
                if "emb" not in info:
                    info["goal_emb"] = self.encoder(None).last_hidden_state[:, :1]
                    info["emb"] = self.encoder(None).last_hidden_state[:, :1]
                    info["predicted_emb"] = torch.zeros(1, 300, 6, 192)
                return u.sum((2, 3))

        predictor, v, motion, *_ = observation()
        ctl = sc.SceneCost(Fake().eval(), predictor, sc.recipes(GATES)["ring"],
                           None, motion, np.array([[.1, .2], [.5, .7]]))
        bad = sc.reader.Pose(np.zeros((2, 6)), np.zeros(2, bool))
        with self.assertRaises(ValueError):
            ctl.begin(np.array([1]), np.zeros((1, 2)))
        ctl.begin(np.arange(2), np.zeros((2, 2)))
        plan = torch.randn(1, 300, 5, 10)
        with patch.object(sc.reader, "decode", return_value=bad):
            for _ in range(2):
                info = {}
                for _ in range(30):
                    self.assertTrue(torch.equal(ctl.get_cost(info, plan), plan.sum((2, 3))))
            self.assertFalse(ctl.past)
            with self.assertRaises(ValueError):
                ctl.begin(np.array([2]), np.ones((1, 2)))
            ctl.begin(np.array([1]), np.ones((1, 2)))
            self.assertEqual(ctl.order, [1])
            self.assertFalse(ctl.world.encoder._forward_hooks)


if __name__ == "__main__":
    unittest.main()

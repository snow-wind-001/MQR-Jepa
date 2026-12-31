"""Offline checks for learned actuator sensitivities and developmental comparison rules."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_tangent_control as audit

run = audit.run


class PathControlTests(unittest.TestCase):
    def test_split_at_recording_level(self):
        support = [[1, 8], [5, 1]]
        pairs = {"diagnostic": {"origins": [[10, 22]]}}
        self.assertEqual(run.disjoint({"test": [[2, 1]]}, support, pairs), {2})
        for origin in (1, 10):
            with self.assertRaises(ValueError):
                run.disjoint({"test": [[origin, 0]]}, support, pairs)

    def test_only_the_requested_tensor_is_replaced(self):
        a = torch.zeros(5, 4)
        b = torch.ones(5, 4, 8)
        valid = torch.ones(5, dtype=torch.bool)
        left = run.cp.Linearization(a, b, a + 2., valid)
        right = run.cp.Linearization(a + 3., b * 4., a + 2., valid)
        result = run.cross(left, right)
        self.assertIs(result.derivative, right.derivative)
        self.assertIs(result.pose, left.pose)
        with self.assertRaises(ValueError):
            run.cross(left, right._replace(valid=~valid))
        with self.assertRaises(ValueError):
            run.cross(left, right._replace(desired=a))

    def test_all_eight_columns_and_visibility_at_decoded_start(self):
        torch.manual_seed(34671)
        rng = np.random.default_rng(6542)
        initial = np.zeros((3, 2, 9))
        initial[:, :, :2] = rng.normal(size=(3, 2, 2)) * 10.
        initial[:, 1, 4:6] = [.6, .8]
        initial[:, :, 7:] = 1.
        goal = initial.copy()
        goal[:, 1, :2] += 6.
        goal[1, 0, 7] = 0.
        initial[2, 1, 8] = 0.
        z = rng.normal(size=(3, 192)).astype("f")
        path = rng.normal(size=(3, 5, 192)).astype("f")
        previous = rng.normal(size=(3, 2)).astype("f")
        actions = (rng.normal(size=(3, 25, 2)) * .1).astype("f")
        b = dict(cls_late=initial, goal_cls_late=goal, plan_off=actions, path=path, start=z)
        response = [18., 5.]
        for mode, method in (("local_ring", "keep"), ("local_gru", "keep"), ("local_ring", "swap")):
            net = run.panel.train.state.build(0, mode, 1., "cpu").eval().requires_grad_(False)
            torch.nn.init.normal_(net.output.weight, std=.11)
            weights = {k: v.numpy() for k, v in net.state_dict().items()}
            expected = audit.columns(b, previous, .207, weights, mode, method, response)
            x = [torch.from_numpy(v) for v in (initial, goal, previous, actions, z)]
            dz = run.cp.od.increments(x[-1], torch.from_numpy(path))
            result = run.cp.linearize(net.double(), *x, dz, run.cp.od.Motion(*response), .207, method)
            actual = {k: v.numpy() for k, v in result._asdict().items()}
            audit.linear_error(actual, expected)
            self.assertEqual(actual["valid"].tolist(), [True, False, False])
            self.assertTrue(np.all(abs(actual["derivative"][0]).max(axis=0) > 1.e-7))
            self.assertFalse(actual["derivative"][1:].any())

    def test_source_clustering_and_fixed_family(self):
        a = np.ones((3, 6), dtype=np.uint8)
        b = np.zeros_like(a)
        x = audit.compare(b, a)
        self.assertEqual(x["net"], -18)
        self.assertEqual(x["signs"]["p"], .03125)
        self.assertEqual(x["contrast"]["p"], .25)
        self.assertEqual(len(run.ARMS), 20)
        self.assertEqual(len(run.PRIMARY), 6)
        for bad in (a[:2], a * 2):
            with self.assertRaises(ValueError):
                audit.compare(bad, bad)

    def test_no_promotion_on_replication_tie_or_failed_prediction(self):
        main = {p: {"contrasts": {k: {"net": 1} for k in run.PRIMARY}}
                for p in run.base.physical.PANELS}
        self.assertTrue(audit.eligible(True, main))
        self.assertFalse(audit.eligible(False, main))
        main["replication"]["contrasts"]["uniform"]["net"] = 0
        self.assertFalse(audit.eligible(True, main))


if __name__ == "__main__":
    unittest.main()

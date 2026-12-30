"""Paired plan consistency for the contact repeat driver."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_contact_repeat as run
from experiments.mqr_jepa_patch_control import Models
from mqr.jepa.object_dynamics import Motion, ObjectDynamics


class ContactRepeatTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24531)
        torch.set_num_threads(1)
        r = np.random.default_rng(5918)
        x = r.normal(size=(3, 2, 9))
        x[..., 7:] = 1.
        x[:, 1, 4:6] = [1., 0.]
        target = x.copy()
        target[:, 1, :2] += 20.
        target[:, 0, :2] += 8.
        self.views = dict(cls_late=x, goal_cls_late=target,
                          start=r.normal(size=(3, 192)).astype(np.float32),
                          path=r.normal(size=(3, 5, 192)).astype(np.float32))
        self.prev = r.normal(size=(3, 5, 2)).astype(np.float32)
        self.u = r.normal(size=(3, 25, 2)).astype(np.float32)*.12
        ring = ObjectDynamics("ring").double().eval()
        with torch.no_grad():
            ring.output.weight.normal_(std=.1)
        self.nets = run.previous.Networks(Models(Motion(12., 1.), None, None, None), {"ring": ring})

    def test_reference_and_new_b_have_identical_boundaries_and_values(self):
        alt, _ = run.plans(self.nets, self.views, self.prev, self.u, .35,
                           ("ring", "actuator", "direct"), "cpu")
        old, _ = run.previous.plans(self.nets, self.views, self.prev, self.u, .35, ("b", "a", "off"), "cpu")
        for k, previous in (("ring", "b"), ("actuator", "a"), ("direct", "off")):
            np.testing.assert_array_equal(alt[k], old[previous])

    def test_unobserved_fields_are_irrelevant(self):
        def solve(extra):
            return run.plans(self.nets, dict(self.views, **extra), self.prev, self.u,
                             .35, ("ring",), "cpu")[0]["ring"]
        np.testing.assert_array_equal(solve({}), solve(dict(success=True, state=np.nan, slots=[11])))

    def test_methods_only_share_identical_prefixes(self):
        self.assertEqual(len(run.ARMS), 21)
        self.assertEqual(run.ARMS[run.PRIMARY], ("ring", "actuator"))
        self.assertEqual(run.ARMS[run.LATE], ("direct", "actuator"))
        self.assertEqual(run.ARMS["ring_both"], ("ring", "ring"))
        self.assertEqual({k for k, v in run.ARMS.items() if v[0] == "ring"},
                         {"ring_first", "ring_both", run.PRIMARY})
        self.assertEqual(set(run.WORLD), {"frozen", run.PRIMARY, run.LATE, "ring_both"})


if __name__ == "__main__":
    unittest.main()

"""Check the signed latent correction without any data access."""
import unittest

import torch

from mqr.jepa.motion_channel import Channel, POLICIES, correct


class MotionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(203)
        self.x = torch.randn(25, 8, dtype=torch.float64)
        self.w = torch.randn(8, 2, dtype=torch.float64)
        self.z = torch.randn(11, 8, dtype=torch.float64)
        self.pred = torch.randn_like(self.z)
        self.target = torch.randn(11, 2, dtype=torch.float64)
        self.head = Channel.fit(self.w, self.x.T@self.x)

    def test_matches_independent_least_squares(self):
        lift = torch.linalg.lstsq(self.x@self.w, self.x).solution
        torch.testing.assert_close(lift, self.head.lift, atol=1.e-13, rtol=1.e-13)
        actual = self.head.revise(self.z, self.pred, self.target)
        torch.testing.assert_close((actual-self.z)@self.w, self.target, rtol=1.e-12, atol=1.e-12)
        torch.testing.assert_close(actual, self.head.revise(self.z, actual, self.target),
                                   rtol=1.e-12, atol=1.e-12)

    def test_non_motion_component_unchanged(self):
        x = self.pred-self.z
        y = self.head.revise(self.z, self.pred, self.target)-self.z
        torch.testing.assert_close(y-self.head.project(y), x-self.head.project(x), rtol=1.e-12, atol=1.e-12)
        self.assertFalse(torch.allclose(self.head.lift, Channel.fit(self.w).lift))
        torch.testing.assert_close(Channel.fit(self.w).lift, Channel.fit(self.w, torch.eye(8)).lift,
                                   rtol=1.e-12, atol=1.e-12)

    def test_preservation_reads_only_supplied_input(self):
        raw = self.z*self.pred
        out = []
        for data in (self.target, -self.target):
            out.append(correct(POLICIES["preserve"], {"covariance": self.head}, self.z, raw, self.pred, data))
        self.assertTrue(torch.equal(*out))
        torch.testing.assert_close(out[0]@self.w, raw@self.w, rtol=1.e-12, atol=1.e-12)
        self.assertTrue(torch.equal(self.pred, correct(POLICIES["frozen"], {}, self.z, raw, self.pred, data)))

    def test_rank_deficiency_and_zero_energy(self):
        w = self.w.clone()
        w[:, 1] = w[:, 0]
        head = Channel.fit(w, self.x.T@self.x)
        actual = head.revise(self.z, self.pred, self.target)
        torch.testing.assert_close((actual-self.z)@w, self.target.mean(1, keepdim=True).expand_as(self.target),
                                   rtol=1.e-12, atol=1.e-12)
        zero = Channel.fit(w, torch.zeros(8, 8))
        self.assertTrue(torch.equal(self.pred, zero.revise(self.z, self.pred, self.target)))

    def test_rejects_unusable_evidence(self):
        with self.assertRaises(ValueError):
            Channel.fit(self.w, -torch.eye(8))
        with self.assertRaises(ValueError):
            Channel.fit(self.w, self.x[:8])
        with self.assertRaises(ValueError):
            self.head.revise(self.z, self.pred, self.target, float("nan"))
        with self.assertRaises(ValueError):
            self.head.revise(self.z, self.pred, self.target[:, :1])


if __name__ == "__main__":
    unittest.main()

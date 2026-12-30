"""Numerical and causal contracts for safe updates on sparse observations."""
import unittest

import torch

from mqr.jepa import contact_reliability as m


def sample(n=24):
    h = torch.randn(n,48,dtype=torch.double)
    return m.online.Encoding(torch.randn(n,4,dtype=torch.double),torch.randn(n,5,48,dtype=torch.double),
                             torch.randn_like(h),h,torch.randn_like(h))


class RiskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4851)
        self.x = sample()
        self.ok = torch.ones(24,dtype=torch.bool)
        self.y = self.x.pose + .5*torch.randn_like(self.x.pose)

    def test_scalar_regularized_and_bounded(self):
        a,b = self.x.pose,self.y
        for grouped in (True,False):
            r = m.Reliability("cpu",grouped)
            self.assertFalse(r.gain().any())
            self.assertEqual(r.storage(),32 if grouped else 16)
            for i in range(3):
                r.add(a[8*i:8*(i+1)],b[8*i:8*(i+1)])
            for j in range(4):
                section = slice(2*(j//2),2*(j//2)+2) if grouped else slice(None)
                x,y = a[:,section],b[:,section]
                expected = ((x*y).sum()/(1.+x.square().sum())).clamp(0.,1.)
                torch.testing.assert_close(r.gain()[j],expected,atol=1.e-14,rtol=1.e-14)
            r.add(a,-a*25.)
            self.assertFalse(r.gain().any())
            r.add(a,a*100.)
            self.assertTrue((r.gain()==1.).all())

    def test_blend_never_reuses_own_target(self):
        a,b = self.x.pose,self.y
        for name in ("adaptive","reverse","once","grouped"):
            fit = m.Mixer(name,"cpu")
            start = fit.submit(a,b)
            self.assertTrue(torch.equal(start.value,b if name=="reverse" else a))
            with self.assertRaises(RuntimeError):
                fit.submit(a,b)
            fit.observe(start,a if name=="reverse" else b,self.ok)
            self.assertFalse(torch.equal(fit.submit(a,b).value,start.value))
            with self.assertRaises(RuntimeError):
                fit.observe(start,b,self.ok)

    def test_shadow_only_before_unseen_batch(self):
        fit = m.Reader("protected","cpu")
        for i in range(2):
            s = fit.submit(self.x)
            self.assertEqual(s.selected,"frozen")
            self.assertTrue(torch.equal(s.deployed,self.x.pose))
            row = fit.observe(s,self.y,self.ok)
            self.assertEqual(row["created"],i==0)
            self.assertEqual(row["streak"],0)
            self.assertFalse(row["permission"])
            self.assertEqual(row["bytes"],113968)
        for j in (1,2):
            s = fit.submit(sample())
            self.assertIsNotNone(s.challenger)
            self.assertEqual(fit.observe(s,s.challenger,self.ok)["streak"],j)
        s = fit.submit(sample())
        self.assertEqual(s.selected,"trial")
        torch.testing.assert_close(fit.snapshot()(s.code),s.deployed)
        row = fit.observe(s,s.code.pose,self.ok)
        self.assertEqual(row["following"],"frozen")
        self.assertFalse(fit.snapshot().weight.any())

    def test_discard_missing_and_disallow_repeated_observation(self):
        policy = m.Reader("gated_single","cpu")
        self.ok[1:] = False
        trial = policy.submit(self.x)
        before = policy.snapshot()
        self.y[1:] = float("nan")
        row = policy.observe(trial,self.y,self.ok)
        self.assertEqual(row["support"],1)
        self.assertFalse(row["permission"])
        self.assertFalse(before.weight.any())
        with self.assertRaises(RuntimeError):
            policy.observe(trial,self.y,self.ok)
        with self.assertRaises(ValueError):
            policy.observe(policy.submit(self.x),self.y,self.ok.float())

    def test_snapshot_and_eligibility(self):
        for name in m.ARMS:
            p = m.Reader(name,"cpu")
            for i in range(4):
                before = p.snapshot()
                s = p.submit(self.x)
                p.observe(s,self.y,self.ok)
                torch.testing.assert_close(before(self.x),s.deployed,atol=1.e-12,rtol=1.e-12)
            self.assertEqual(p.first.count,0 if name=="frozen" else 96)

    def test_mismatch_keeps_batch_mean(self):
        self.ok[2::3] = False
        a,b = [m.measured_error(self.y,self.x.pose,self.ok,wrong) for wrong in (False,True)]
        torch.testing.assert_close(a.mean(0),b.mean(0))
        self.assertFalse(torch.equal(a,b))


if __name__=="__main__":
    unittest.main()

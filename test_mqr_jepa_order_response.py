"""Check order identities, prefix safety, budgets and plane rotations on synthetic inputs."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_order_response as audit
from experiments import mqr_jepa_order_response as run

order = run.order


class OrderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(501734)
        self.v = torch.randn(12,5,2,3,dtype=torch.float64).tanh()*.35
        self.b = torch.randn(12,50,dtype=torch.float64)
        self.s = torch.tensor(.75,dtype=torch.float64)
        self.ids = torch.arange(4).repeat_interleave(3)

    def test_five_events_leave_only_degree_two_and_four(self):
        for v in (self.v, self.v*3., torch.randn(3,5,192,3).double()):
            a,h = audit.polynomial(v.numpy())
            np.testing.assert_allclose(order.read_order(v,"order").numpy(),a+h,rtol=0,atol=1.e-14)
            np.testing.assert_allclose(order.read_order(v,"area").numpy(),a,rtol=0,atol=1.e-14)
            self.assertGreater(float(np.linalg.norm(h)),.001)

    def test_collinear_events_give_no_order_response(self):
        v = self.v[:,:1]*torch.arange(5,dtype=self.v.dtype)[None,:,None,None]
        self.assertLess(order.read_order(v,"order").abs().max(),1.e-14)
        self.assertLess(order.read_order(v,"area").abs().max(),1.e-14)

    def test_reversal_changes_the_sign_not_the_information(self):
        for mode in ("order","area","time"):
            torch.testing.assert_close(order.read_order(self.v,mode),-order.read_order(self.v.flip(1),mode))
        v = self.v.clone()
        v[...,2] = .2
        torch.testing.assert_close(order.read_order(v,"area"),order.read_order(v,"time"))

    def test_pure_perturbation_cannot_change_amplitude_or_total_action(self):
        orbit = order.Orbit.create("policy",self.b,self.s)
        x = self.b.reshape(-1,25,2)
        for size in (.01,1.,1.e4):
            y = orbit.rotate(torch.randn_like(self.b)*size).reshape_as(x)
            torch.testing.assert_close(y.sum(1),x.sum(1),rtol=0,atol=2.e-12)
            torch.testing.assert_close(y.norm(dim=(1,2)),x.norm(dim=(1,2)),rtol=0,atol=2.e-12)
            self.assertGreater((x-y).abs().max(),1.e-4)

    def test_visual_displacements_nonexpansion_and_zero_radius(self):
        z = torch.randn(12,192,dtype=torch.float64)
        b = torch.randn_like(z)
        b[0] = z[0]
        orbit = order.Orbit.create("f25",b,self.s,z)
        y = orbit.rotate(torch.randn_like(b)*1.e5)
        self.assertTrue(torch.equal(y[0],b[0]))
        torch.testing.assert_close((y-z).norm(dim=1),(b-z).norm(dim=1),rtol=0,atol=1.e-12)
        self.assertTrue(((y-b).norm(dim=1)<=.35*(b-z).norm(dim=1)).all())

    def test_same_aggregate_and_direct_inputs_across_all_controls(self):
        data = order.shadow.Inputs(torch.randn(12,50,4).double(),self.b,self.v)
        perm = torch.stack([torch.randperm(5) for _ in self.b])
        codes = {k:order.features("policy",data,k,perm) for k in order.MODELS}
        for k,z in codes.items():
            if k!="calibration":
                self.assertTrue(torch.equal(codes["sum"],z[...,:7]))
        with self.assertRaisesRegex(ValueError,"permutation"):
            order.features("policy",data,"permuted",torch.zeros_like(perm))

    def test_learner_retains_no_target_until_prediction(self):
        learner = order.Learner(4,self.s)
        orbit = order.Orbit.create("policy",self.b,self.s)
        features = torch.randn(12,50,4).double()
        with self.assertRaisesRegex(ValueError,"prediction"):
            learner.reveal(0,self.b)
        out = learner.submit(0,orbit,features,self.ids)
        self.assertTrue(torch.equal(out["main"],self.b))
        with self.assertRaisesRegex(ValueError,"unscored"):
            learner.submit(1,orbit,features,self.ids)
        learner.reveal(0,self.b+features[...,1])
        self.assertIsNone(learner.pending)
        next_out = learner.submit(1,orbit,features,self.ids)
        self.assertGreater((self.b-next_out["main"]).norm(),.1)

    def test_declared_caps_include_pending_rows(self):
        self.assertEqual(run.costs("policy",11)["total_limit"],4831024)
        self.assertEqual(run.costs("f25",6)["total_limit"],5563584)
        for name in run.prior.CAP:
            n,m = run.widths(name)
            self.assertLessEqual(run.costs(name,n+2*m)["total_limit"],run.prior.CAP[name])


if __name__=="__main__":
    unittest.main()

"""Contact derivative supervision, matched interventions and orthogonal state invariants."""
import unittest

import numpy as np
import torch
from experiments import mqr_jepa_tangent_fit as run

model = run.model


class PairedPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90846)
        n = 4
        self.x = model.Samples(torch.randn(n,3,5,22),torch.randn(n,5,192),
                               torch.randn(n,3,5,4),torch.ones(n,3,5,dtype=torch.bool))
        self.x.valid[:,:,1] = False

    def test_identical_world_and_centered_derivative_queries(self):
        for e in (1., .0625):
            q,z = model.path_inputs(self.x,e)
            x,a,b,p,m = q.chunk(5)
            self.assertTrue(all(torch.equal(v,self.x.world) for v in z.chunk(5)))
            torch.testing.assert_close((p+m)*.5,x)
            torch.testing.assert_close((p-m)/e,a-b,atol=5.e-6,rtol=1.e-5)
        with self.assertRaises(ValueError):
            model.path_inputs(self.x,0.)

    def test_separate_horizon_masks(self):
        self.x.valid[1:,1,4] = False
        self.x.pose[~self.x.valid] = torch.nan
        truth = torch.nan_to_num(self.x.pose)
        f = torch.stack((truth[:,1],truth[:,2]))
        self.assertEqual(float(model.deviation(f,self.x,1.)),0.)
        f[0,0,4] += 2.
        self.assertAlmostEqual(float(model.deviation(f,self.x,1.)),.975/4.,places=6)
        self.x.valid[:,1,4] = False
        self.assertEqual(float(model.deviation(f,self.x,1.)),0.)
        f[0,1,3] += 2.
        self.assertAlmostEqual(float(model.deviation(f,self.x,1.)),.975/16.,places=6)

    def test_training_forward_matches_deployment_and_derivative(self):
        for mode in sorted(set(run.VARIANTS.values())):
            net = run.state.build(0,mode,.25,"cpu").double()
            torch.nn.init.normal_(net.output.weight,std=.03)
            geometry = self.x.path[:,0].double().requires_grad_(True)
            latent = self.x.world.double()
            p = model.training_pose(net,geometry,latent,geometry.new_tensor([1.,0.]),
                                    geometry.new_tensor([1.,-1.]))
            out = net(geometry,latent)
            self.assertTrue(torch.equal(p,out.pose),mode)
            g1,g2 = [torch.autograd.grad(q.square().sum(),geometry)[0] for q in (p,out.pose)]
            torch.testing.assert_close(g1,g2,rtol=1.e-12,atol=1.e-12)
            if net.orthogonal:
                radius2 = net.initial.square().sum()
                self.assertLess(float(abs(out.state.detach().square().sum(-1)-radius2).max()),1.e-12)
            if mode.startswith("local"):
                d = out.pose.detach()[...,2:]+p.new_tensor([1.,0.])
                self.assertLess(float(abs(d.square().sum(-1)-1.).max()),1.e-12)

    def test_missing_image_and_nominal_inputs(self):
        initial = torch.zeros(4,2,9)
        initial[:,:,7:] = 1.
        initial[:,1,4] = 1.
        obs = initial[:,None,None].repeat(1,3,4,1,1)
        seen = torch.ones(4,3,4,dtype=torch.bool)
        obs[0,2,-1] = torch.nan
        seen[0,2,-1] = False
        start = torch.randn(4,192)
        packed = model.observed_pairs(initial,torch.zeros(4,2),torch.randn(4,3,25,2),start,
                                      self.x.world,obs,seen,run.pm.Motion(18.,5.))
        self.assertFalse(packed.valid[:,:,1].any())
        self.assertFalse(packed.valid[0,2,4])
        self.assertTrue(packed.valid[0,2,3])
        self.assertFalse(packed.pose.any())
        torch.testing.assert_close(packed.world[:,0],self.x.world[:,0]-start)

    def test_reproducible_shared_schedule(self):
        p = run.schedule(42,1000,320,4)
        q = run.schedule(42,1000,320,4)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(p,q)))
        self.assertEqual(run.config("uniform"),(.0625,0.))
        self.assertFalse(np.any(p[1]>=320))


if __name__=="__main__":
    unittest.main()

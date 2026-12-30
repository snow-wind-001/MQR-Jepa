"""Causal, parameter, geometric and derivative invariants for state-conditioned rotations."""
import unittest

import torch

from mqr.jepa import state_rotation as sr


class StateRotationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2309)
        self.x = torch.randn(3,5,22,dtype=torch.float64)
        self.z = torch.randn(3,5,192,dtype=torch.float64)

    def net(self, variant="local_ring"):
        model = sr.StateRotation(variant).double()
        with torch.no_grad():
            model.output.weight.normal_(std=.08)
        return model

    def test_matched_initialization(self):
        torch.manual_seed(923)
        old = sr.od.ObjectDynamics("gru").double()
        for mode in sr.MODES:
            torch.manual_seed(923)
            new = sr.StateRotation(mode).double()
            self.assertEqual(sum(x.numel() for x in new.parameters()),35300)
            for left,right in zip(old.parameters(),new.parameters(),strict=True):
                self.assertTrue(torch.equal(left,right))
            self.assertFalse(new(self.x,self.z).pose.any())

    def test_identical_gru(self):
        a = self.net("global_gru")
        b = sr.od.ObjectDynamics("gru").double()
        b.load_state_dict(a.state_dict())
        for x,y in zip(a(self.x,self.z),b(self.x,self.z),strict=True):
            self.assertTrue(torch.equal(x,y))

    def test_orthogonal_and_direction(self):
        for mode in sr.MODES:
            net = self.net(mode)
            poses,states,_ = net(self.x,self.z)
            if net.orthogonal:
                torch.testing.assert_close(states.norm(dim=-1),net.initial.norm().expand(3,5),atol=1.e-13,rtol=0.)
            if net.scope!="global":
                axis = poses[...,2:]+poses.new_tensor([1.,0.])
                torch.testing.assert_close(axis.norm(dim=-1),torch.ones_like(axis[...,0]),atol=1.e-14,rtol=0.)

    def test_rotation_operator_depends_on_stored_content(self):
        net = self.net()
        state = net.initial.clone().requires_grad_()
        q = torch.randn(1,48,dtype=state.dtype)
        jac = torch.autograd.functional.jacobian(lambda h:net.write(h[None],q)[0],state)
        self.assertGreater(float((jac.T@jac-torch.eye(48)).abs().max()),.01)
        net = self.net("local_open")
        jac = torch.autograd.functional.jacobian(lambda h:net.write(h[None],q)[0],state)
        torch.testing.assert_close(jac.T@jac,torch.eye(48,dtype=state.dtype),atol=1.e-14,rtol=0.)

    def test_tangent_angle(self):
        x = torch.tensor([[4.,0.]],dtype=torch.float64)
        v = torch.tensor([[2.,8.]],dtype=torch.float64)
        torch.testing.assert_close(sr.tangent_rotation(x,v),torch.tensor([[0.,4.]],dtype=x.dtype))
        torch.testing.assert_close(sr.tangent_rotation(x,-x),x)
        z = torch.zeros_like(x)
        torch.testing.assert_close(sr.tangent_rotation(z,v),z)

    def test_body_units_and_composition(self):
        pose = torch.tensor([[2.,4.,-1.,1.]],dtype=torch.float64)
        geometry = torch.tensor([[2.,2.]*6+[0.,1.]*5],dtype=torch.float64)
        expected = torch.tensor([[0.,-1.]*6+[1.,0.]*5],dtype=geometry.dtype)
        torch.testing.assert_close(sr.in_body(geometry,pose),expected)
        step = torch.tensor([[1.,0.,-1.,1.]],dtype=geometry.dtype)
        result = torch.tensor([[2.,5.,-2.,0.]],dtype=geometry.dtype)
        torch.testing.assert_close(sr.compose(pose,step),result)
        step.zero_()
        step[:,2] = -1.
        torch.testing.assert_close(sr.compose(pose,step),pose)

    def test_interventions_cannot_rewrite_first_two(self):
        for kind in ("local_ring","global_ring"):
            model = self.net(kind)
            baseline = model(self.x,self.z)
            swap = model(self.x,self.z,"swap")
            self.assertTrue(torch.equal(baseline.pose[:,:2],swap.pose[:,:2]))
            self.assertTrue(torch.equal(baseline.q[:,:3],swap.q[:,:3]))
            self.assertFalse(torch.equal(baseline.state[:,2],swap.state[:,2]))
            changed = self.x.clone()
            changed[:,3:] = -10.
            self.assertTrue(torch.equal(model(changed,self.z).pose[:,:3],baseline.pose[:,:3]))
        net = self.net("path_ring")
        self.assertTrue(torch.equal(net(self.x,self.z).pose,net(self.x,-self.z).pose))

    def test_pose_gradients(self):
        for variant in ("local_ring","local_tangent","local_gru"):
            net = self.net(variant)
            x = self.x.clone().requires_grad_()
            grad = torch.autograd.grad(net(x,self.z).pose[:,-1].sum(),x)[0]
            self.assertGreater(float(grad[:,0].norm()),1.e-6)
            perturb = torch.randn_like(x)
            hi = net(x+perturb*1.e-5,self.z).pose[:,-1].sum()
            lo = net(x-perturb*1.e-5,self.z).pose[:,-1].sum()
            torch.testing.assert_close((hi-lo)/2.e-5,(grad*perturb).sum(),rtol=1.e-6,atol=1.e-8)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            sr.StateRotation("foo")
        with self.assertRaises(ValueError):
            self.net()(self.x,self.z[:,:4])
        with self.assertRaises(ValueError):
            self.net()(self.x,self.z,"future")


if __name__=="__main__":
    unittest.main()

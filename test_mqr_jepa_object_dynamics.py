import unittest
import math

import torch

from mqr.jepa import object_dynamics as od


class TestObjectDynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(335)
        self.image = torch.randn(6,2,9,dtype=torch.float64)
        phi = torch.arange(6,dtype=torch.float64)
        self.image[:,1,4:6] = torch.stack([phi.cos(),phi.sin()],1)
        self.image[...,7:] = 1.
        self.u = torch.randn(6,25,2,dtype=torch.float64)
        self.last = torch.randn(6,2,dtype=torch.float64)
        self.lag = od.Motion(2.,.4)
        self.x = od.geometry(od.trajectory(self.image,self.last,self.u,self.lag))
        self.z = torch.randn(6,5,192,dtype=torch.float64)

    def net(self,mode="ring"):
        torch.manual_seed(81)
        model = od.ObjectDynamics(mode).double()
        with torch.no_grad():
            model.output.weight.normal_(std=.1)
        return model

    def test_plan_end_and_prefix_geometry(self):
        points = od.trajectory(self.image,self.last,self.u,self.lag)
        d = od.local(self.lag.predict(self.last,self.u),self.image[:,1,4:6])
        torch.testing.assert_close(points[:,-1]-points[:,0],d)
        torch.testing.assert_close(self.x[:,1:,:2],self.x[:,:-1,10:12])
        path = self.x[:,:,:12].reshape(6,5,6,2)*32.
        torch.testing.assert_close(torch.diff(path,dim=2),self.x[:,:,12:].reshape(6,5,5,2)*5.)
        with self.assertRaises(ValueError):
            od.geometry(points[:,:25])

    def test_relative_pose_and_geometry_ignore_global_rigid_motion(self):
        r = torch.tensor([[.8,.6],[-.6,.8]],dtype=torch.double)
        x = self.image.clone()
        y = self.image[:,None].expand(-1,5,-1,-1).clone()
        y[...,:2] += .25
        y[:,:,1,4:6] = y[:,:,1,4:6]@r
        expected = od.target(x,y)
        for v in (x,y):
            v[...,:2] = v[...,:2]@r+9.
            v[...,4:6] = v[...,4:6]@r
        altered = od.geometry(od.trajectory(x,self.last@r,self.u@r,self.lag))
        torch.testing.assert_close(self.x,altered)
        torch.testing.assert_close(od.target(x,y),expected)
        torch.testing.assert_close(expected[0][:,:,3],torch.full((6,5),.6,dtype=torch.double))

    def test_initial_predicts_stationary_and_missing_is_not_target(self):
        y = self.image[:,None].expand(-1,5,-1,-1).clone()
        y[3,2,1,8] = 0.
        y[2,:,0] = torch.nan
        truth,valid = od.target(self.image,y)
        self.assertEqual(valid.sum().item(),29)
        for mode in od.MODES:
            model = od.ObjectDynamics(mode).double()
            state = model(self.x,self.z,start=self.z[:,0])
            self.assertFalse(state.pose.any())
            altered = truth.clone()
            altered[~valid] = torch.nan
            self.assertLess(float(od.objective(state.pose,altered,valid).detach()),1.e-18)
        with self.assertRaises(ValueError):
            od.objective(state.pose,truth,~valid & valid)

    def test_noncommutativity_matches_mathematical_subgroup(self):
        for name in ("ring","path_ring","commuting","sum"):
            model = self.net(name)
            a = model(self.x,self.z)
            b = model(self.x,self.z,"swap")
            torch.testing.assert_close(a.pose[:,:2],b.pose[:,:2])
            if name in ("ring","path_ring"):
                self.assertGreater(float((a.state[:,-1]-b.state[:,-1]).abs().max().detach()),1.e-5)
            else:
                torch.testing.assert_close(a.state,b.state,rtol=0.,atol=1.e-13)
            if name!="sum":
                torch.testing.assert_close(a.state.norm(dim=2),model.initial.norm().expand(6,5),
                                           atol=1.e-13,rtol=0.)

    def test_ordered_memory_carries_earlier_inputs_while_reset_does_not(self):
        altered = self.z.clone()
        altered[:,0] *= -1.
        m = self.net()
        self.assertFalse(torch.equal(m(self.x,altered).pose[:,-1],m(self.x,self.z).pose[:,-1]))
        for intervention in ("reset","current"):
            torch.testing.assert_close(m(self.x,altered,intervention).pose[:,1:],
                                       m(self.x,self.z,intervention).pose[:,1:])
        late = self.z.clone()
        late[:,-1] += .75
        for method in od.METHODS:
            torch.testing.assert_close(m(self.x,late,method).pose[:,:4],m(self.x,self.z,method).pose[:,:4])

    def test_disjoint_paths_and_norm_invariant(self):
        path_only = self.net("path_ring")
        dream = self.net("dream")
        torch.testing.assert_close(path_only(self.x,self.z).pose,path_only(self.x,self.z*0.).pose)
        torch.testing.assert_close(dream(self.x,self.z).pose,dream(self.x*0.,self.z).pose)
        m = self.net()
        a,b = self.x.clone().requires_grad_(),self.z.clone().requires_grad_()
        m(a,b).pose[:,-1].square().sum().backward()
        self.assertGreater(float(a.grad[:,0].abs().sum()),1.e-6)
        self.assertGreater(float(b.grad[:,0].abs().sum()),1.e-6)
        with self.assertRaises(ValueError):
            od.ObjectDynamics(rms=math.nan)

    def test_start_increments_reconstruct_each_step(self):
        start = torch.randn(6,192,dtype=torch.float64)
        actual = start[:,None]+od.increments(start,self.z).cumsum(1)
        torch.testing.assert_close(self.z,actual)
        with self.assertRaises(ValueError):
            od.increments(self.z[:,0],self.z[:,:4])

    def test_fifo_contains_full_ordered_prefix(self):
        m = self.net("fifo")
        a = m(self.x,self.z)
        weights = self.x.new_tensor([1.,2.,3.,4.,5.])
        torch.testing.assert_close(a.state[:,-1],torch.einsum("btd,t->bd",a.q,weights)/weights.norm())
        x = self.x.clone()
        x[:,0] += 1.
        self.assertFalse(torch.equal(m(x,self.z).pose[:,-1],a.pose[:,-1]))


if __name__=="__main__":
    unittest.main()

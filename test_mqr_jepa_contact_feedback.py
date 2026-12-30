"""Check single-row learning, counterfactual substitutions and a protected physical endpoint."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_joint_failures as failures
from mqr.jepa import contact_feedback as fb


class TestFeedback(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9726)
        self.n = 5
        shape = (self.n,2,9)
        self.image = torch.zeros(shape,dtype=torch.float64)
        self.image[:,:,7:] = 1.
        self.image[:,1,4] = 1.
        self.image[:,:,:2] = torch.randn(self.n,2,2)*10+32.
        self.goal = self.image.clone()
        self.goal[:,1,0] += 8.
        self.seen = self.image.clone()
        self.seen[:,1,1] += 2.
        self.response = fb.od.Motion(17.8,4.83)
        self.scale = .208
        self.delta = torch.randn(self.n,5,192,dtype=torch.float64)
        self.last = torch.randn(self.n,2,dtype=torch.float64)*.1
        self.plan = torch.randn(self.n,25,2)*.2
        self.late = self.plan+.03
        self.net = fb.StateRotation("local_ring").double().eval()
        torch.nn.init.normal_(self.net.output.weight,std=.05)
        self.net.requires_grad_(False)
        self.method = fb.Method()
        self.basic = self.first(self.method)
        self.memory = fb.identify(self.basic,self.image,self.seen,self.goal)

    def first(self, spec):
        return fb.anticipate(self.net,self.image,self.last,self.plan.double(),self.delta,self.response,spec)

    def update(self, memory, spec=None):
        return fb.revise(self.net,memory,self.seen,self.goal,self.last,self.plan,self.late,
                         self.delta,self.response,self.scale,spec or self.method)

    def test_independent_row_ridge(self):
        q = fb.estimate(self.net,self.seen,self.last,self.late.double(),self.delta,
                        self.response,"keep","history")
        corrected,weights = self.memory.predict(q)
        for i,x in enumerate(self.basic.key):
            answer = torch.linalg.solve(torch.eye(48,dtype=x.dtype)+torch.outer(x,x),
                                        torch.outer(x,self.memory.error[i]))
            torch.testing.assert_close(q.pose[i]+q.feature[i]@answer,corrected[i],rtol=0,atol=1.e-12)
        self.assertLessEqual(weights.abs().max(),.5)
        self.assertLessEqual((corrected-q.pose).norm(dim=2).max(),.25+1.e-12)

    def test_only_self_response_can_change_action(self):
        revised = self.update(self.memory)
        other = self.seen.clone()
        other[1,1,0] += 14.
        b = fb.identify(self.basic,self.image,other,self.goal)
        changed = self.update(b)
        for i in range(self.n):
            self.assertEqual(torch.equal(revised.issue[i],changed.issue[i]),i!=1)
        self.assertTrue(torch.equal(self.memory.key,b.key))
        self.assertFalse(any(t.requires_grad for t in revised))

    def test_unavailable_image_and_direction_fall_back_to_l(self):
        broken = self.seen.clone()
        broken[0,0,7] = 0.
        broken[1,1,8] = 0.
        broken[2,1,4] = 0.
        m = fb.identify(self.basic,self.image,broken,self.goal)
        amended = self.update(m)
        self.assertEqual(amended.available.tolist(),[False,False,False,True,True])
        self.assertTrue(torch.equal(amended.issue[:3],self.late[:3]))
        self.assertFalse(m.error[:3].any())

    def test_simultaneous_switch_and_memorized_target(self):
        expected = fb.od.target(self.image,self.goal[:,None])[0][:,0]
        false = self.basic._replace(forecast=expected)
        a = fb.identify(false,self.image,self.seen,self.goal)
        b = fb.identify(self.basic,self.image,self.seen,self.goal,"target")
        self.assertTrue(torch.equal(a.error,b.error))
        swapped = fb.identify(self.basic,self.image,self.seen,self.goal,"mismatch")
        torch.testing.assert_close(swapped.error,self.memory.error.roll(1,0))
        self.assertTrue(torch.equal(swapped.key,self.memory.key))
        self.assertFalse(fb.identify(self.basic,self.image,self.seen,self.goal,"zero").error.any())

    def test_query_is_causal_for_each_encoding(self):
        command = self.plan.double()
        other = command.clone()
        other[:,15:] += 1.
        for key in fb.QUERY:
            x,y = [fb.estimate(self.net,self.image,self.last,u,self.delta,self.response,
                               "keep",key) for u in (command,other)]
            self.assertTrue(torch.equal(x.feature[:,:3],y.feature[:,:3]))
            self.assertTrue(torch.equal(x.pose[:,:3],y.pose[:,:3]))
            self.assertLessEqual(x.feature.norm(dim=2).max(),1.+1.e-14)
            self.assertTrue(torch.equal(x.feature,y.feature)==(key=="constant"))

    def test_autograd_includes_adaptive_readout(self):
        with torch.inference_mode():
            value = self.update(self.memory)
        def predict(x):
            u = self.late.double()+fb.cp.project(x)*self.scale
            q = fb.estimate(self.net,self.seen,self.last,u,self.delta,self.response,"keep","history")
            return self.memory.predict(q)[0][:,-1]
        eps = 1.e-5
        for k in range(8):
            d = torch.zeros(self.n,8,dtype=torch.float64)
            d[:,k] = eps
            fd = (predict(d)-predict(-d))/(2*eps)
            torch.testing.assert_close(value.derivative[:,:,k],fd,rtol=0.,atol=1.e-8)

    def test_common_radius_and_fixed_endpoint(self):
        value = self.update(self.memory)
        reverse = self.update(self.memory,fb.METHODS["reverse"])
        self.assertTrue(torch.equal(value.shift,-reverse.shift))
        self.assertFalse(value.shift[:,20:].any())
        self.assertLessEqual(value.shift.sum(1).abs().max(),1.e-14)
        self.assertLessEqual(value.shift.norm(dim=2).max(),.5*self.scale+1.e-12)
        for arm in (value,reverse):
            x = arm.issue.double()
            self.assertLessEqual((x-self.plan).norm(dim=2).max(),self.scale+1.e-6)
            self.assertTrue(torch.equal(self.late[:,20:],arm.issue[:,20:]))
            a,b = [self.response.predict(self.last,u) for u in (x,self.late.double())]
            self.assertLessEqual((a-b).abs().max(),5.e-6)

    def test_active_ball_boundary_and_invalid_radius(self):
        x = torch.zeros(self.n,25,2,dtype=torch.float64)
        d = x.clone()
        x[:,0,0] = 1.
        d[1,0,1] = 1.
        d[2,0,0] = -1.
        d[3,1,0] = 2.
        x[4,1,0] = .9
        d[4,1,0] = 1.
        np.testing.assert_allclose(fb.symmetric_limit(x,d).numpy(),[1.,0.,0.,.25,.1],atol=1.e-14)
        x[0,1,0] = 1.1
        with self.assertRaises(ValueError):
            fb.symmetric_limit(x,d)

    def test_key_and_pose_swaps_share_only_the_prescribed_part(self):
        full = self.first(fb.METHODS["first_swap"])
        key = self.first(fb.METHODS["key_swap"])
        pose = self.first(fb.METHODS["pose_swap"])
        self.assertTrue(torch.equal(self.basic.key,pose.key))
        self.assertTrue(torch.equal(self.basic.forecast,key.forecast))
        self.assertTrue(torch.equal(full.key,key.key))
        self.assertTrue(torch.equal(full.forecast,pose.forecast))
        self.assertFalse(torch.equal(full.key,self.basic.key))
        a,b = [self.update(self.memory,fb.METHODS[k]) for k in ("feedback","detach_query")]
        self.assertTrue(torch.equal(a.predicted,b.predicted))
        self.assertFalse(torch.equal(a.derivative,b.derivative))

    def test_combined_position_not_separate_limits(self):
        error = np.array([[15.,15.,0.],[10.,0.,np.pi/9],[20.,0.,1.],[0.,0.,0.]])
        seen = np.array([False,False,False,True])
        result = failures.split(error,seen,np.array([50,50,50,25]))
        self.assertEqual(result["failures"],dict(position_only=1,angle_only=1,both=1))
        self.assertEqual(result["early"],1)
        with self.assertRaises(ValueError):
            failures.split(error,np.ones(4,dtype=bool),np.full(4,50))


if __name__=="__main__":
    unittest.main()

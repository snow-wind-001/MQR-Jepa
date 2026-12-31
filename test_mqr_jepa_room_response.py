"""Isolation, bounded actuator projection and image-innovation checks for TwoRoom."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_room_response as audit

exp = audit.exp
net = exp.net


class RoomResponseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12481)
        n = 7
        def random(*shape):
            return rng.normal(size=(n,*shape)).astype(np.float32)
        x = np.broadcast_to([64.,60.,34.,210.,6.,36.,45.,255.],(n,8)).copy()
        y,g = x.copy(),x.copy()
        y[:,:2] += [9.,12.]
        g[:,:2] += [25.,-13.]
        history = random(5,2)
        a = abs(random(25,2))*.15
        b = random(25,2)*.7
        self.x = dict(initial=random(7,192), query=random(7,192), history=history,
                      nominal=a.reshape(n,5,10),first=a,proposal=b.reshape(n,5,10),queue=b,
                      start_rgb=x,goal_rgb=g,measured=y)
        self.scale = np.array([[0.,0.],[1.,1.]])

    def test_box_projection_is_optimal(self):
        rng = np.random.default_rng(745)
        for scale in (0.,.1,1.,10.):
            a = rng.normal(size=(47,25,2))*scale
            totals = rng.normal(size=(47,2))*16.
            weights = np.exp(rng.normal(size=(47,25)))
            out = net.allocate(*map(torch.from_numpy,(a,totals,weights))).numpy()
            np.testing.assert_allclose(out,audit.project(a,totals,weights),rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(out.sum(1),totals.clip(-25,25),atol=1.e-11)
        with self.assertRaises(ValueError):
            net.allocate(torch.zeros(1,25,2),torch.ones(1,2),torch.zeros(1,25))

    def test_both_implementations_and_real_interventions(self):
        y = exp.choose(self.x,self.scale,4.)
        audit.validate(self.x,self.scale,4.,y)
        idx = exp.NAMES.index
        self.assertTrue(np.any(y["transfer"][:,idx("ring")]!=y["transfer"][:,idx("swap")]))
        self.assertTrue(np.any(y["queue"][:,idx("ring")]!=y["queue"][:,idx("sum")]))
        self.assertGreater(np.abs(y["queue"][:,idx("ring")]-y["queue"][:,idx("online_shape")]).max(),1.e-5)
        np.testing.assert_array_equal(y["queue"][:,idx("direct")],self.x["queue"])
        y["queue"][0,idx("ring"),2,0] += .005
        with self.assertRaises(ValueError):
            audit.validate(self.x,self.scale,4.,y)

    def test_measurement_does_not_change_the_first_command(self):
        initial = {k:v.copy() for k,v in self.x.items()}
        a = exp.choose(self.x,self.scale,3.)
        b = exp.choose(self.x,self.scale,9.)
        np.testing.assert_array_equal(a["queue"][:,audit.MAIN],b["queue"][:,audit.MAIN])
        for k,v in self.x.items():
            np.testing.assert_array_equal(initial[k],v)
        self.x["measured"][2,:2] = self.x["start_rgb"][2,:2]
        self.x["measured"][1,2] = 4000
        c = exp.choose(self.x,self.scale,3.)
        np.testing.assert_array_equal(c["queue"][1:3,audit.MAIN],self.x["queue"][1:3])
        np.testing.assert_array_equal(c["queue"][3:],a["queue"][3:])

    def test_slot_isolation_and_no_trajectory_labels(self):
        full = exp.choose(self.x,self.scale,3.)
        sub = {k:v[[-1,2]] for k,v in self.x.items()}
        partial = exp.choose(sub,self.scale,3.)
        np.testing.assert_array_equal(full["queue"][[-1,2]],partial["queue"])
        with self.assertRaises(ValueError):
            exp.visible(dict(self.x,slots=np.arange(7),hit=np.ones(7)))
        empty = exp.visible(dict(self.x,slots=np.array([],int),query=self.x["query"][:0],
            proposal=self.x["proposal"][:0],queue=self.x["queue"][:0],measured=self.x["measured"][:0]))
        self.assertEqual(audit.validate(empty,self.scale,3.,exp.choose(empty,self.scale,3.))["n"],0)

    def test_motion_and_protection_of_the_last_five(self):
        u = torch.linspace(-1.8,1.8,250).reshape(5,25,2)
        a,b = net.order_pair(u)
        self.assertTrue(torch.equal(a[:,:10],b[:,10:20]))
        for x in (a,b):
            self.assertTrue(torch.equal(x[:,20:],u[:,20:]))
            torch.testing.assert_close(x.double().clamp(-1,1).sum(1),u.double().clamp(-1,1).sum(1),
                                       atol=2.e-6,rtol=0.)

    def test_exact_signed_source_flip(self):
        y = np.array([[1,1],[1,-1]]*6,dtype=np.int8)
        p,interval = audit.inference(y,np.repeat(exp.plans.TRAIN,4),83,800)
        self.assertEqual(p,[2/4096,1.])
        np.testing.assert_array_equal(interval[0],[1.,1.])


if __name__=="__main__":
    unittest.main()

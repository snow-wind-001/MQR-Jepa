"""Invariants for the exact plan check using action-only archived history."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_tangent as a


class AgreementTests(unittest.TestCase):
    def test_exact_including_sign(self):
        u = np.zeros((3,25,2),np.float32)
        v = u.copy()
        v[0,1] = -0.
        v[2,2,1] = .25
        d = a.compare(u,v)
        self.assertEqual((d["different"],d["scalars"],d["maximum"]),(2,3,.25))
        self.assertNotEqual(d["actual"],d["expected"])
        with self.assertRaises(ValueError):
            a.compare(u,v.astype(float))

    def test_past_no_overlap(self):
        data = np.arange(40,dtype=np.float32).reshape(20,2)
        ref = np.zeros((3,5,2),np.float32)
        ref[1,-2:] = data[10:12]
        ref[2] = data[12:17]
        archive = dict(action=data,ep_offset=np.array([[0],[10]]))
        origins = [[1,0],[1,2],[1,7]]
        np.testing.assert_array_equal(a.past(archive,origins,a.digest(ref)),ref)
        archive["action"][17:] = np.nan
        np.testing.assert_array_equal(a.past(archive,origins,a.digest(ref)),ref)
        archive["action"][13:] = 0.
        with self.assertRaises(ValueError):
            a.past(archive,origins,a.digest(ref))

    def test_all_fields_and_mask(self):
        torch.manual_seed(4601)
        net = a.cp.od.ObjectDynamics("ring").double().requires_grad_(False).eval()
        net.output.weight.normal_(std=.06)
        motion = a.cp.od.Motion(17.8,4.8)
        solver = a.tangent.TangentPath(net,motion)
        image = torch.zeros(6,2,9,dtype=torch.float64)
        image[:,:,:2] = torch.randn(6,2,2,dtype=torch.double)
        image[:,1,4] = 1.
        image[:,:,7:] = 1.
        image[1,1,8] = 0.
        goal = image.roll(1,0)
        history = torch.rand(6,5,2)
        p = a.tangent.Plan(image,goal,history,torch.randn(6,25,2),torch.randn(6,192),
                           torch.randn(6,5,192),.2)
        info = a.cp.linearize(net,image,goal,history[:,-1],p.nominal,p.initial,
                              a.cp.od.increments(p.initial,p.path),motion,p.limit)
        act = p.actuator(motion)
        step = a.cp.adjust(info,p.nominal,act,p.limit)
        values = dict(cls_late=image.numpy(),goal_cls_late=goal.numpy(),adjusted=act.numpy(),
                      start=p.initial.numpy(),path=p.path.numpy(),nominal=p.nominal.numpy(),
                      plan_b=a.cp.combine(p.nominal,step.command).numpy())
        for row in (info,step):
            values.update({"ring_"+k:v.numpy() for k,v in row._asdict().items()})
        r = a.validate(solver,values,history.numpy(),p.limit)
        self.assertEqual(r["visible"],4)
        self.assertEqual(r["plan"]["different"],0)
        self.assertEqual(a.summarize([r,r])["plan"]["rows"],12)
        values["ring_derivative"][0,2,1] += .01
        with self.assertRaises(ValueError):
            a.validate(solver,values,history.numpy(),p.limit)


if __name__ == "__main__":
    unittest.main()

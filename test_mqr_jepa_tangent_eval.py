"""Check actuator direction units, deployment JVP, observability and paired rankings."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_tangent_eval as audit

run = audit.run


class TangentEvalTests(unittest.TestCase):
    def test_deployed_sensitivity_uses_physical_block_units(self):
        torch.manual_seed(5174)
        x = torch.randn(7,8,dtype=torch.float64)*.04
        u = run.cp.project(x)
        nominal = torch.randn_like(u)*.1
        commands = torch.stack((nominal,nominal+u,nominal-u),1)
        blocks,delta = run.direction(commands)
        torch.testing.assert_close(u,delta)
        np.testing.assert_allclose(delta.numpy(),audit.project(u.numpy()),atol=1.e-15)
        commands[:,1,23,1] += .01
        with self.assertRaises(ValueError):
            run.direction(commands)
        q = torch.randn(7,5,22,dtype=torch.float64)
        net = run.train.state.build(0,"local_ring",1.,"cpu").double().eval().requires_grad_(False)
        torch.nn.init.normal_(net.output.weight,std=.12)
        initial = q.new_zeros(7,2,9)
        initial[:,1,4] = 1.
        initial[:,:,7:9] = 1.
        z = q.new_zeros(7,192)
        dz = torch.randn_like(z[:,None].expand(-1,5,-1))
        vel = q.new_zeros(7,2)
        motion = run.cp.od.Motion(18.,5.)
        features = torch.stack([run.cp.od.geometry(run.cp.od.trajectory(initial,vel,v,motion))
                                 for v in (nominal,nominal+u,nominal-u)],1)
        d = dict(p=features,dp=(features[:,1]-features[:,2])*.5,z=z,dz=dz,block=blocks,before=vel,
                 actions=commands,initial=initial,valid=torch.ones(7,dtype=torch.bool))
        probe = run.propose(net,"keep",d,motion,.207)
        self.assertGreater(float(abs(probe["control"]).max()),1.e-7)
        np.testing.assert_allclose(probe["velocity"][:,-1],probe["control"],atol=1.e-10)

    def test_zero_response_cases_are_retained(self):
        p = np.eye(4)
        y = p.copy()
        y[1:3] = 0.
        report = audit.metrics(p,y)
        self.assertEqual(report["mobility"],2)
        self.assertEqual(report["mse"],.125)
        self.assertEqual(report["cosine"],.5)
        self.assertEqual(report["active_cosine"],1.)

    def test_exact_hits_require_no_tie(self):
        y = np.zeros((3,5,4))
        y[:,0,0] = [1.,2.,3.]
        ok = np.ones((3,5),bool)
        hits = audit.rank_hits(y,y,ok)
        self.assertTrue(hits[:,0].all())
        self.assertFalse(hits[:,1:].any())

    def test_weight_means_are_equal_weighted(self):
        out = audit.contrast([np.zeros(10),np.ones(25)])
        self.assertEqual(out["mean"],.5)
        self.assertEqual(out["interval"],[.5,.5])


if __name__=="__main__":
    unittest.main()

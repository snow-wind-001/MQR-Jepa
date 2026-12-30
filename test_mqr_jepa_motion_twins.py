"""A correct interaction diagnostic must reject several plausible shortcuts."""
import unittest

import numpy as np

from analysis import mqr_jepa_twins_scores as score
from analysis.mqr_jepa_predictor_content import StateProbe
from experiments import mqr_jepa_motion_twins as run


class TwinResponses(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 8
        self.z = rng.standard_normal((n,192)).astype(np.float32)
        self.u = rng.standard_normal((n,5,10)).astype(np.float32)
        self.z4,self.u4 = run.inputs(self.z,self.u)
        self.y = rng.standard_normal((n,4,5,192)).astype(np.float32)
        self.y[:,1::2,0] = self.y[:,::2,0]

    def test_partner_and_blocks(self):
        z,u = self.z4,self.u4
        self.assertTrue(np.array_equal(z[3,2],self.z[2]) and np.array_equal(z[2,0],z[3,3]))
        np.testing.assert_array_equal(u[:,1,2],self.u[:,1])
        np.testing.assert_array_equal(u[:,0],u[:,2])
        np.testing.assert_array_equal(u[:,0,3:],u[:,1,3:])
        with self.assertRaises(ValueError):
            run.inputs(self.z[:-1],self.u[:-1])

    def test_additive_model_and_shared_offset(self):
        reg = self.z4[:,:,None,:10].astype(float)+np.cumsum(self.u4.astype(float),2)
        fx = score.effects(reg)
        np.testing.assert_allclose(fx["interaction"],0.,atol=1.e-14)
        self.assertTrue(fx["own"].any())
        y = self.y[...,:10].astype(float)
        np.testing.assert_allclose(score.effects(y-reg)["interaction"],score.effects(y)["interaction"],
                                   atol=2.e-14)

    def test_non_linear_pixel_response_can_fake_contact(self):
        # Two initial pusher positions and two common translations, all additive.
        v = np.broadcast_to(np.array([1.,2.,4.,5.])[None,:,None,None],(2,4,5,1))
        self.assertFalse(score.effects(v)["interaction"].any())
        np.testing.assert_array_equal(score.effects(v*v)["interaction"],6.)

    def test_zero_and_tie(self):
        x = np.ones((6,2,2))
        x[:,0] = 0
        m = score.rows(x,x)
        self.assertTrue(np.array_equal(m["direction"][0],[.5,1.]))
        self.assertEqual(score.summary(m)["ratio"],[None,0.])
        self.assertIsNone(score.summary(m)["cosine"][0])
        self.assertAlmostEqual(score.summary(m)["cosine"][1],1.)
        t = score.rows(np.zeros_like(x),x)
        self.assertEqual(score.summary(t)["ratio"],[None,1.])
        self.assertEqual(score.summary(t)["direction"],[.5,.5])

    def test_prefix(self):
        data = {k:self.y.copy() for k in run.run.MATCHED}
        run.validate(data,8)
        data["ring_swap"][0,0,1,0] += .5
        with self.assertRaises(ValueError):
            run.validate(data,8)
        data["ring_swap"] = data["ring"]
        data["sum"][1,1,0,0] += .5
        with self.assertRaises(ValueError):
            run.validate(data,8)

    def test_ratio_is_not_mean_of_individual_ratios(self):
        power = np.array([[0.,1.,0.,5.],[0.,2.,0.,1.],[0.,3.,0.,9.]])
        d = np.ones_like(power)
        ids = np.array([[0,0],[0,1],[1,1]])
        metrics = score.paired(d,power,ids)
        self.assertEqual(metrics["pairs"],2)
        self.assertEqual(metrics["p"],.25)
        np.testing.assert_allclose(metrics["ratio"]["weights"],[4./6,4./3,4./12])
        self.assertEqual(score.paired(d,power*0.,ids)["ratio"],None)
        self.assertEqual(metrics["interval"],[1.,1.])
        # Both commands in every pair cancel for each weight.
        d[:,1::2] *= -1
        self.assertEqual(score.paired(d,power,ids)["interval"],[0.,0.])

    def test_probe_units_and_labels(self):
        p = StateProbe(np.zeros(192),np.ones(192),np.zeros(8),np.ones(8),np.eye(192,8))
        s = np.zeros((8,4,5,7))
        s[:,0,4,2] = 2.
        target = score.state_target(s,p)
        report,detail = score.panel(self.y,self.y,target,p)
        self.assertTrue(not detail["latent"]["mse"].any())
        self.assertEqual(report["object"]["interaction"]["energy"][-1],2.)
        self.assertEqual(report["yaw"]["interaction"]["energy"][-1],0.)
        s[0,1,0,3] = 1.
        with self.assertRaises(ValueError):
            score.panel(self.y,self.y,score.state_target(s,p),p)


if __name__ == "__main__":
    unittest.main()

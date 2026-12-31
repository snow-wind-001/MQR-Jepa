import unittest

import numpy as np

from analysis import mqr_jepa_transport_effect as study


class TransportEffectTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20317)
        self.z = rng.normal(size=(7,20))
        self.u = rng.normal(size=(7,50))
        self.x = rng.normal(size=(7,70))
        self.w = rng.normal(size=(50,20))
        self.span = np.linalg.qr(rng.normal(size=(7,20,10)))[0]
        self.r = np.linalg.qr(rng.normal(size=(7,10,10)))[0]

    def test_against_full_coordinates(self):
        du,dv,m = study.effect(self.span,self.r,self.w,self.x,self.u,self.z)
        for i in range(7):
            delta = self.span[i]@(self.r[i]-np.eye(10))@self.span[i].T
            p = self.z[i]@delta@self.w.T
            f = delta@((self.u[i]-self.x[i,:50])@self.w+self.x[i,50:])
            np.testing.assert_allclose(du[i],p,atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(dv[i],f,atol=1.e-12,rtol=0.)
            self.assertLessEqual(m["rank"][i],10)
        np.testing.assert_allclose(m["p2"],m["p_constant"]+m["p_time"])

    def test_same_total_has_no_weighted_time_response_for_repeated_rows(self):
        w = np.tile(self.w[:2],(25,1))
        _,_,m = study.effect(self.span,self.r,w,self.x,self.u,self.z)
        self.assertLess(m["f_time"].max(),1.e-22)
        self.assertEqual(m["time_rank"].max(),0)

    def test_zero_rotation_with_nontrivial_temporal_coefficients(self):
        identity = np.broadcast_to(np.eye(10),self.r.shape)
        a,b,m = study.effect(self.span,identity,self.w,self.x,self.u,self.z)
        self.assertEqual(np.abs(a).max()+np.abs(b).max(),0.)
        self.assertGreater(m["wt2"].min(),0.)
        self.assertIsNone(study.fractions({k:v.mean() for k,v in m.items()})["h_time"])


if __name__ == "__main__":
    unittest.main()

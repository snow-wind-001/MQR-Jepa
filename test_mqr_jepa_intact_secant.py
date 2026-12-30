"""Algebraic and timing invariants of bounded two-view response correction."""
import unittest

import torch

from mqr.jepa.intact_secant import BoundedSecant, SECANTS, two_view_update


class SecantTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(7383)
        self.sample = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)

    def test_operator_bound_inverse_and_secant(self):
        d = self.sample(10,12)
        e = .001*self.sample(10,12)
        features = self.sample(10,12,3)
        s = BoundedSecant.fit(d,e,features)
        torch.testing.assert_close(s.apply(d), d+.5*e, atol=1e-12, rtol=1e-12)
        for gain in (.5,-.5):
            s = BoundedSecant.fit(d, e*100000., features, gain)
            mat = torch.eye(12)+s.residual[:,:,None]*s.key[:,None,:]
            sv = torch.linalg.svdvals(mat)
            self.assertTrue(torch.all((sv >= .65-1e-12) & (sv <= 1.35+1e-12)))
            self.assertTrue(torch.all(s.magnitude() <= .35+1e-12))
            v = self.sample(*d.shape)
            torch.testing.assert_close(s.apply(s.apply(v), True), v, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close((mat@v.unsqueeze(-1)).squeeze(-1), s.apply(v))

    def test_weak_excitation_and_zero_innovation(self):
        e = self.sample(10,9)
        for s in (BoundedSecant.fit(e*0.,e), BoundedSecant.fit(e,e*0.), BoundedSecant.fit(e,e,gain=0.)):
            self.assertTrue(torch.equal(s.apply(e), e))
            self.assertTrue(torch.equal(s.apply(e, inverse=True), e))
        for k in (1.,1.1,0.,float("nan")):
            with self.assertRaises(ValueError):
                BoundedSecant.fit(e,e,limit=k)

    def test_only_two_real_views_and_independent_slots(self):
        z, p, u, y = self.sample(4,8), self.sample(4,5,8), self.sample(4,5,2), self.sample(4,8)
        models = {m:two_view_update(z,p,u,y,m) for m in SECANTS}
        self.assertGreater(float((models["ring"].key-models["swap"].key).abs().max()),1e-6)
        self.assertTrue(torch.equal(models["opposite"].residual,-models["ring"].residual))
        p[1:] *= -1.
        u[1:] *= 2.
        y[1:] *= 5.
        s = two_view_update(z,p,u,y,"ring")
        self.assertTrue(torch.equal(s.key[0],models["ring"].key[0]))
        self.assertTrue(torch.equal(s.residual[0],models["ring"].residual[0]))
        with self.assertRaises(ValueError):
            two_view_update(z,p,u,y[:,None],"ring")


if __name__ == "__main__":
    unittest.main()

"""Check rotation covariance, memory bounds, feature isolation, and independent reconstruction."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_shape_lift as audit
from experiments import mqr_jepa_shape_lift as run
from mqr.jepa import shape_lift as shape


class TestShapeLift(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(518)
        self.device = torch.device("cpu")
        self.chart = shape.Charts.build(self.device)
        self.centers = torch.tensor([[250,250,250],[0,0,255],[255,0,0],[0,255,0],[70,97,132]],
                                    dtype=torch.double)
        self.appearance = shape.Appearance(self.centers,torch.ones((56,56),dtype=torch.bool))
        self.center = torch.zeros(192,dtype=torch.double)
        self.center[::64] = 6.
        self.scale = torch.ones_like(self.center)*.4
        self.stat = shape.Normalization(torch.zeros(4,16,dtype=torch.double),
                                        torch.ones(4,16,dtype=torch.double))
        self.model = shape.ShapeCode(self.chart,self.appearance,self.center,self.scale,self.stat,self.stat)

    def sample(self,*shape):
        return torch.randn(*shape,generator=self.g,dtype=torch.double)

    def test_area_rounding_and_split_counts(self):
        movie = torch.randint(256,(4,3,224,224,3),generator=self.g,dtype=torch.uint8)
        movie[0,0,:4,:4] = 0
        movie[0,0,:2,:4] = 1
        small = shape.shrink(movie)
        self.assertTrue((small[0,0,0,0]==1).all())
        counts = shape.Counts.empty(self.device)
        counts.add(small[:1])
        counts.add(small[1:])
        stats = audit.calibration(small.numpy())
        for key in counts._fields:
            np.testing.assert_array_equal(stats[key],getattr(counts,key))
        np.testing.assert_array_equal(stats["centers"],counts.appearance().centers)

    def test_deterministic_empty_and_stationary(self):
        counts = shape.Counts.empty(self.device)
        counts.add(torch.zeros((2,5,56,56,3),dtype=torch.uint8))
        self.assertFalse(counts.active.any())
        with self.assertRaises(ValueError):
            counts.appearance()
        w = torch.zeros(2,4,56,56,dtype=torch.double)
        w[1,0,7,8] = 1.
        w[1,1,7,8] = 1.e-15
        m = self.chart.moments(w)
        self.assertEqual(m[0].abs().max(),0.)
        self.assertEqual(m[1,1:].abs().max(),0.)
        self.assertEqual(m[1,0,3:].abs().max(),0.)
        mask = torch.zeros_like(self.appearance.active)
        inactive = shape.Appearance(self.centers,mask)
        self.assertFalse(inactive.weights(torch.zeros(1,56,56,3)).any())

    def test_rotation_laws_and_complex_oracle(self):
        w = torch.zeros(2,1,56,56,dtype=torch.double)
        w[:,:,13:29,19:22] = 1.
        w[:,:,12:15,15:26] = 1.
        w[1,0,17:25,17:23] = .25
        v = self.chart.moments(w)[:,0]
        np.testing.assert_allclose(v,audit.moments(w[:,0].numpy()),rtol=0.,atol=1.e-12)
        rotated = self.chart.moments(w.rot90(-1,(2,3)))[:,0]
        for i,harmonic in ((1,1),(4,2),(6,3),(8,4),(10,1),(12,1),(14,1)):
            x = v[:,i]+1j*v[:,i+1]
            y = rotated[:,i]+1j*rotated[:,i+1]
            torch.testing.assert_close(x*(1j**harmonic),y,atol=3.e-13,rtol=0.)
        self.assertGreater(v[:,12:14].norm(dim=1).min(),.1)
        translated = self.chart.moments(w.roll((4,1),dims=(2,3)))[:,0]
        torch.testing.assert_close(translated[:,3:],v[:,3:],atol=1.e-12,rtol=0.)

    def test_orthogonal_coordinates_and_conditional_inverse(self):
        x = self.sample(9,192)
        base = self.chart.rotate(x)
        torch.testing.assert_close(x@x.T,base@base.T,rtol=1.e-14,atol=2.e-13)
        z = self.model.encode(x)
        self.assertTrue(torch.equal(z[:,:128],base[:,:128]))
        torch.testing.assert_close(self.model.decode_low(z),x,rtol=0.,atol=3.e-14)
        other = base.clone()
        other[:,128:] += self.sample(9,64)
        self.assertTrue(torch.equal(self.model.features(base[:,:128]),self.model.features(other[:,:128])))
        self.assertGreater((z-base).norm(),.01)
        with self.assertRaises(ValueError):
            shape.lift(z,self.model.features(base[:,:128]),"replace",inverse=True)

    def test_independent_pixel_and_moment_path(self):
        x = self.sample(5,128)
        image = self.chart.reconstruct(x,self.center,self.scale)
        reference = audit.reconstruct(x.numpy(),self.center.numpy(),self.scale.numpy())
        np.testing.assert_allclose(image,reference,atol=1.e-12)
        a = self.chart.moments(self.appearance.weights(image)).numpy()
        b = audit.descriptors(reference,{"centers":self.centers.numpy(),"active":self.appearance.active.numpy()})
        np.testing.assert_allclose(a,b,atol=1.e-10)

    def test_control_coordinates(self):
        x = self.sample(4,192)
        v = self.sample(4,4,16)
        add = shape.lift(x,v)
        u = shape.lift(x,v,"no_heading")
        w = shape.lift(x,v,"heading")
        torch.testing.assert_close(u+w-x,add)
        for key in shape.MODES:
            self.assertTrue(torch.equal(shape.lift(x,v,key)[:,:128],x[:,:128]))
        with self.assertRaises(ValueError):
            self.chart.reconstruct(x,self.center,self.scale)
        with self.assertRaises(ValueError):
            self.model.encode(x.float())

    def test_conjugation_of_shape_is_not_an_isometry_of_the_sum(self):
        a,b = torch.tensor(1.+2.j),torch.tensor(2.+1.j)
        self.assertEqual(b*a.conj(),(a*b.conj()).conj())
        self.assertAlmostEqual(torch.linalg.det(self.chart.rotation).item(),-1.)
        x = torch.zeros(1,192,dtype=torch.double)
        f = torch.zeros(1,4,16,dtype=torch.double)
        x[0,141] = 1.
        f[0,0,13] = 1.
        before = shape.lift(x,f)
        f[0,0,13] *= -1.
        after = shape.lift(x,f)
        self.assertNotEqual(after.norm(),before.norm())

    def test_full_map_is_distinct_from_the_two_channel_anchor(self):
        x = self.sample(5,192)
        raw = self.chart.render(x,self.center,self.scale)
        low = self.chart.reconstruct(self.chart.rotate(x)[:,:128],self.center,self.scale)
        self.assertGreater((raw-low).norm(),1.)
        ref = audit.reconstruct(x.numpy(),self.center.numpy(),self.scale.numpy())
        np.testing.assert_allclose(raw,ref,atol=1.e-11)

    def test_independent_standardized_probe(self):
        a,b,q = self.sample(17,8,192),self.sample(17,8,8),self.sample(5,8,192)
        a[:,:,3] = 1.
        got,mu,scale = run.ridge(a,b,q)
        expected,norm = audit.probe(a.numpy(),b.numpy(),q.numpy())
        np.testing.assert_allclose(got,expected,atol=1.e-9)
        np.testing.assert_allclose(norm,torch.stack((mu,scale)),atol=1.e-12)
        with self.assertRaises(ValueError):
            run.ridge(a,b[:3],q)


if __name__=="__main__":
    unittest.main()

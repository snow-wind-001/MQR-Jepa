"""Spectral bounds, numerical inverse and counterexamples for the protected JEPA projection."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_protected_content as audit
from mqr.jepa import protected_content as content


class ProtectedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73739)

    def test_neutral_and_free_gain_can_cancel(self):
        x = torch.tensor([[-1.,-1.],[1.,1.]],dtype=torch.double)
        bounded = content.ProtectedContent(2).double()
        free = content.ProtectedContent(2,bounded=False).double()
        self.assertTrue(torch.equal(bounded(x),x))
        with torch.no_grad():
            free.gain.fill_(-1/(free.rho*np.tanh(1.)))
            bounded.load_state_dict(free.state_dict())
        torch.testing.assert_close(free(x),torch.zeros_like(x),atol=1.e-14,rtol=0.)
        self.assertGreaterEqual(float(bounded(x).detach().abs().min()),.75)
        with self.assertRaises(ValueError):
            free.inverse(x)

    def test_gradient_singular_values_and_inverse(self):
        model = content.ProtectedContent(16,rho=.34).double()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(std=2.)
        x = torch.randn(16,dtype=torch.double)
        y = model(x)
        s = torch.linalg.svdvals(torch.autograd.functional.jacobian(model,x))
        self.assertTrue(torch.all((s>=.66-1.e-13)&(s<=1.34+1.e-13)))
        torch.testing.assert_close(model.inverse(y,32),x,atol=1.e-13,rtol=0.)
        y.square().sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.norm()>0 for p in model.parameters()))
        self.assertTrue(torch.equal(model(torch.zeros_like(x)),torch.zeros_like(x)))
        self.assertEqual(model(torch.empty(0,16,dtype=x.dtype)).shape,(0,16))

    def test_known_operator_and_saturated_angles(self):
        x = torch.randn(30,8,16,dtype=torch.double)
        model = content.ProtectedContent(16).double()
        for limit in (.2,1.,50.):
            with torch.no_grad():
                for p in model.parameters():
                    p.normal_(std=limit)
                z = model(x).numpy()
            expected,orth = audit.reconstruct(x.numpy(),audit.rgb.storage.state(model),True,.25)
            np.testing.assert_allclose(z,expected,rtol=0.,atol=1.e-13)
            self.assertLess(orth,1.e-14)
            report = audit.assess(x.numpy(),z,.25)
            self.assertTrue(all(q["relative"]<=.25 for q in report.values()))
        with self.assertRaises(ValueError):
            audit.assess(x.numpy(),.4*x.numpy(),.25)

    def test_angle_bound_is_sharp_under_frobenius_budget(self):
        theta,rho = .7,.25
        phi = np.arcsin(rho)
        x = np.diag([np.cos(theta),np.sin(theta)])
        y = np.cos(phi)*np.diag([np.cos(theta-phi),np.sin(theta-phi)])
        self.assertAlmostEqual(np.linalg.norm(y-x),rho*np.linalg.norm(x),places=14)
        upper,rank = content.envelope(content.spectrum(x),rho)
        self.assertAlmostEqual(upper[0],content.spectrum(y)[0],places=14)
        self.assertAlmostEqual(rank,content.entropy_rank(content.spectrum(y)),places=14)

    def test_rank_deficiency_and_random_graph_differences(self):
        x = torch.randn(18,16,dtype=torch.double)
        model = content.ProtectedContent(16).double()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_()
            z = model(x).numpy()
        rng = np.random.default_rng(144)
        graph = np.diff(np.eye(18)[rng.integers(18,size=(80,2))],axis=1)[:,0]*rng.random((80,1))
        a,b = graph@x.numpy(),graph@z
        u,h = content.envelope(content.spectrum(a),.25)
        self.assertTrue((np.cumsum(content.spectrum(b))<=u+1.e-12).all())
        self.assertGreaterEqual(content.entropy_rank(content.spectrum(b)),h)
        v = content.spectrum(np.ones((9,2)))
        self.assertAlmostEqual(content.envelope(v,.25)[1],1.)
        unit = np.ones(6)/6
        self.assertAlmostEqual(content.envelope(unit,0.)[1],6.)

    def test_domain_guards(self):
        with self.assertRaises(ValueError):
            content.ProtectedContent(3)
        with self.assertRaises(ValueError):
            content.ProtectedContent(rho=1.)
        with self.assertRaises(ValueError):
            content.spectrum(np.zeros((5,16)))
        for case in ([.1,.9],[1.,-1.],[float("nan")],[.51,.5]):
            with self.assertRaises(ValueError):
                content.envelope(np.array(case),.25)


if __name__=="__main__":
    unittest.main()

"""Causality, geometry and independent regression checks for the UR5 response."""
import unittest

import numpy as np
from scipy.linalg import solve_sylvester
import torch

from mqr.jepa import transport as tr


class TestTransport(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(230711)

    def x(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=torch.float64)

    def data(self, n=71, d=12):
        return tr.Prefix(self.x(n,6,d),self.x(n,25,2),self.x(n,5,d)),self.x(n,25,2),self.x(n,d)

    def test_exact_rotation_and_order(self):
        p,v = self.x(4,5,14), self.x(4,5,14)
        e = tr.Events(p,v)
        x = torch.eye(14,dtype=p.dtype).expand(4,14,14)
        for name in (*tr.FITS,"reverse"):
            q = e.apply(x,name)
            torch.testing.assert_close(e.apply(q,name,inverse=True),x,atol=3.e-13,rtol=0.)
            torch.testing.assert_close(torch.linalg.det(q),torch.ones(4,dtype=p.dtype),atol=3.e-13,rtol=0.)
        self.assertGreater(float((e.apply(x)-e.apply(x,"swap")).norm()),.01)
        self.assertFalse(torch.allclose(e.apply(x),e.apply(x,"sum")))
        swapped = tr.Events(p.flip(1),v.flip(1))
        torch.testing.assert_close(e.apply(x,"sum"),swapped.apply(x,"sum"),atol=3.e-13,rtol=0.)
        torch.testing.assert_close(e.apply(x,"reverse"),swapped.apply(x))

    def test_common_plane_and_collinear(self):
        p,v = self.x(3,5,2),self.x(3,5,2)
        e = tr.Events(p,v)
        x = self.x(3,2)
        torch.testing.assert_close(e.apply(x),e.apply(x,"swap"),atol=1.e-13,rtol=0.)
        torch.testing.assert_close(e.apply(x),e.apply(x,"sum"),atol=1.e-13,rtol=0.)
        torch.testing.assert_close(tr.Events(p,-2.*p).apply(x),x,atol=1.e-13,rtol=0.)
        z = torch.zeros_like(p)
        torch.testing.assert_close(tr.Events(z,v).apply(x),x,atol=0.,rtol=0.)

    def test_sylvester_and_zero_sum_restriction(self):
        x = self.x(102,7)
        u = self.x(102,50)
        y = u[:,:4]-u[:,-4:]+.04*self.x(102,4)
        data = torch.cat([x,u,y],1)
        h = tr.regress(data.T@data,7)
        self.assertEqual(h.forward.data_ptr(), h.backward.data_ptr())
        self.assertLess(float(h.forward.norm(2,dim=0).max()),1.)
        self.assertLess(float(torch.linalg.matrix_norm(h.forward,ord=2)),1.)
        reg = np.linalg.lstsq(np.vstack((x,np.eye(7))),
                              np.vstack((data[:,7:],np.zeros((7,54)))),rcond=None)[0]
        err = data[:,7:].numpy()-x.numpy()@reg
        a,b = err[:,:50],err[:,50:]
        w = solve_sylvester(a.T@a+np.eye(50),b.T@b+np.eye(4),2.*a.T@b)
        np.testing.assert_allclose(h.forward.numpy(),w,atol=1.e-12,rtol=0.)
        seq = torch.zeros(50,dtype=torch.float64)
        seq[0],seq[-4] = 1.,-1.
        self.assertGreater(float((seq@h.forward).norm()),.5)

    def test_transpose_is_not_inverse(self):
        a = torch.tensor([[1.]],dtype=torch.float64)
        w = tr.response(a,a*9.,a*3.)
        self.assertAlmostEqual(w.item(),.6)
        self.assertLess(w.item()**2,1.)
        with self.assertRaises(ValueError):
            tr.response(a*0.,a,a)

    def test_temporal_boundary_and_frozen_parameters(self):
        train,u,goal = self.data()
        p,actions,z = self.data(8)
        first = tr.Transport(train,u,goal)
        second = tr.Transport(train,u,goal)
        frozen = first.heads["frozen"]
        with self.assertRaises(ValueError):
            first.predict(0,actions)
        out = first.plan(0,p,z)
        alternate = second.plan(0,p,z+1.)
        self.assertFalse(torch.equal(out["ring"],alternate["ring"]))
        torch.testing.assert_close(out["prior"],alternate["prior"])
        self.assertEqual(set(out),set(tr.MODES))
        with self.assertRaises(ValueError):
            first.plan(1,p,z)
        with self.assertRaises(ValueError):
            first.update(0,z)
        a,b = first.predict(0,actions),second.predict(0,actions)
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
        self.assertTrue(all(torch.equal(first.grams[k],second.grams[k]) for k in tr.FITS))
        first.update(0,z)
        second.update(0,z+1.)
        self.assertIs(first.heads["frozen"],frozen)
        self.assertFalse(torch.allclose(first.grams["ring"],second.grams["ring"]))
        self.assertEqual(first.rows,79)
        self.assertIsNone(first.pending)
        self.assertIsNone(first.executed)
        with self.assertRaises(ValueError):
            first.update(0,z)

    def test_prefix_statistics_match_batch_fit(self):
        train,u,goal = self.data()
        p,actions,z = self.data(8)
        learner = tr.Transport(train,u,goal)
        learner.plan(0,p,z)
        learner.predict(0,actions)
        learner.update(0,z)
        stacked = tr.Prefix(*(torch.cat((getattr(train,k),getattr(p,k))) for k in ("frames","past","forecasts")))
        for mode in tr.FITS:
            ref = tr.statistic(learner.units.encode(stacked),torch.cat((u,actions)),torch.cat((goal,z)),
                               learner.units,mode)
            torch.testing.assert_close(learner.grams[mode],ref,rtol=1.e-12,atol=1.e-12)
        self.assertEqual(learner.nbytes["event_bytes_per_row"],960)
        self.assertEqual(learner.grams["ring"].shape,(99,99))

    def test_no_observation_after_the_cutoff(self):
        p,u,z = self.data()
        bank = tr.Transport(p,u,z)
        video, commands = self.x(3,11,12),self.x(3,50,2)
        prediction = self.x(3,5,12)
        a = bank.units.encode(tr.Prefix(video[:,:6],commands[:,:25],prediction))
        video[:,6:] = self.x(3,5,12)
        commands[:,25:] = self.x(3,25,2)
        b = bank.units.encode(tr.Prefix(video[:,:6],commands[:,:25],prediction))
        torch.testing.assert_close(a.x,b.x,atol=0.,rtol=0.)
        torch.testing.assert_close(a.events.apply(a.current),b.events.apply(b.current),atol=0.,rtol=0.)
        with self.assertRaises(ValueError):
            bank.plan(0,p,z[:2])


if __name__ == "__main__":
    unittest.main()

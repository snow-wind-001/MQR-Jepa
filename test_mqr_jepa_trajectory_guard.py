"""Geometry, causality and numerical counterexamples for the trajectory guard."""
import unittest

import torch

from mqr.jepa import trajectory_guard as tg


class TestTrajectoryGuard(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(43899)
        self.x = torch.randn(13,5,23,generator=self.g,dtype=torch.double)
        self.y = torch.randn(13,5,23,generator=self.g,dtype=torch.double)

    def test_spectrum_all_combinations(self):
        for rho in (.25,.5,.75):
            op = tg.TrajectoryGuard(rho)
            output = torch.stack([op.step(a,b)[0] for a,b in zip(self.x.unbind(1),self.y.unbind(1))],1)
            u = torch.stack(op.axes,1)
            c = torch.stack(op.columns,1)
            expected = torch.eye(5,dtype=u.dtype).expand(len(u),-1,-1)
            torch.testing.assert_close(u@u.transpose(1,2),expected,rtol=0.,atol=5.e-15)
            self.assertLess(float(torch.linalg.svdvals(c).max()),rho+1.e-13)
            latest = torch.stack([op.apply(t) for t in self.x.unbind(1)],1)
            torch.testing.assert_close(latest,output,atol=1.e-14,rtol=0.)
            raw,adj = (t@t.transpose(1,2) for t in (self.x,output))
            self.assertGreater(float(torch.linalg.eigvalsh(adj-(1-rho)**2*raw).min()),-1.e-10)
            self.assertGreater(float(torch.linalg.eigvalsh((1+rho)**2*raw-adj).min()),-1.e-10)
            self.assertEqual(op.nbytes,2*self.x.numel()*self.x.element_size())

    def test_tiny_skipped_axis_must_not_be_reintroduced(self):
        memory = tg.TrajectoryGuard()
        axis = torch.tensor([[1.,0.]],dtype=torch.double)
        first,later = 9.e-11*axis,1.1e-10*axis
        a = memory.step(first,first)[0]
        b = memory.step(later,first)[0]
        self.assertTrue(torch.equal(a,first) and torch.equal(b,later))
        self.assertTrue(torch.equal(a,memory.apply(first)))
        self.assertGreater(float((a-b).norm()),0.)

    def test_degenerate_rows_freeze_independently(self):
        x = self.x.clone()
        x[0,1] = 2*x[0,0]
        op = tg.TrajectoryGuard()
        collected = []
        for i,(s,t) in enumerate(zip(x.unbind(1),self.y.unbind(1))):
            value,stats = op.step(s,t)
            self.assertTrue(stats["degenerate"][0].item()==(i>0))
            self.assertFalse(stats["degenerate"][1:].any())
            collected.append(value)
        torch.testing.assert_close(collected[1][0],2*collected[0][0],atol=1.e-14,rtol=1.e-14)
        self.assertTrue(all(torch.equal(v[0],op.apply(a)[0]) for v,a in zip(collected,x.unbind(1))))
        with self.assertRaises(ValueError):
            op.step(x[:,0],x[:,0])

    def test_woodbury_matches_dense_ellipsoid(self):
        op = tg.TrajectoryGuard(.5)
        for x,y in zip(self.x.unbind(1),self.y.unbind(1)):
            H = torch.eye(23,dtype=x.dtype).unsqueeze(0)*.25
            for col in op.columns:
                H = H-col[:,:,None]*col[:,None,:]
            direction = y[:,:,None]
            ratio = (y*torch.linalg.solve(H,direction)[:,:,0]).sum(1).sqrt()
            target = y*(.98/ratio[:,None]).clamp_max(1.)
            chosen,_ = op._bound(y)
            torch.testing.assert_close(target,chosen,atol=2.e-12,rtol=1.e-10)
            op.step(x,y)

    def test_unchanged_and_no_future_information(self):
        names = tuple(sorted(set(tg.REFERENCES)|{s for s,_,_ in tg.VARIANTS.values()}))
        p = self.x[:,:,None].expand(-1,-1,len(names),-1).clone()
        z = torch.zeros_like(self.x[:,0])
        same = tg.sequence(z,p,names)[0]
        self.assertTrue(torch.equal(same,self.x[:,:,None].expand_as(same)))
        p[:,3:] += 8.
        new = tg.sequence(z,p,names)[0]
        self.assertTrue(torch.equal(same[:,:3],new[:,:3]))

    def test_stable_backprop(self):
        x = self.x.requires_grad_()
        y = self.y.requires_grad_()
        op = tg.TrajectoryGuard(.4)
        loss = sum(op.step(a,b)[0].square().mean() for a,b in zip(x.unbind(1),y.unbind(1)))
        loss.backward()
        for d in (x.grad,y.grad):
            self.assertTrue(torch.isfinite(d).all())
            self.assertGreater(float(d.norm()),0.)

    def test_limits(self):
        for value in (0.,1.,float("nan")):
            with self.assertRaises(ValueError):
                tg.TrajectoryGuard(value)
        for steps in (0,1,2):
            m = tg.TrajectoryGuard(limit=steps)
            for a,b in zip(self.x.unbind(1),self.y.unbind(1)):
                m.step(a,b)
            self.assertEqual(len(m.columns),steps)
            self.assertEqual(len(m.axes),steps)


if __name__ == "__main__":
    unittest.main()

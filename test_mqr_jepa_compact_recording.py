"""Bounded memory and causal prediction invariants on offline synthetic data."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_compact_recording as audit
from experiments import mqr_jepa_compact_recording as run
from mqr.jepa import compact_recording as unit


def toy():
    rng = np.random.default_rng(3417)
    ids = np.arange(40).repeat(8)
    return dict(starts=np.column_stack((ids,np.tile(np.arange(8),40))),
                z=rng.normal(size=(len(ids),11,4)), one_step=rng.normal(size=(len(ids),5,4)),
                context=rng.normal(size=(len(ids),5,4)), raw=rng.normal(size=(len(ids),50,2))*.01)


class TestBounded(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(8234)

    def normal(self,*shape):
        return torch.randn(shape,generator=self.rng,dtype=torch.float64)

    def test_weighted_orthogonal_writes_isolate_noncommutativity(self):
        x = self.normal(4,5,9,3)
        h = unit.write(x,"ring").reshape(4,9,4)
        torch.testing.assert_close(h.norm(dim=-1),torch.ones_like(h[...,0]),atol=1.e-14,rtol=0.)
        self.assertGreater((unit.write(x,"ring","swap")-h.flatten(1)).abs().max().item(),1.e-5)
        x[...,1:] = 0.
        torch.testing.assert_close(unit.write(x,"ring","swap"),unit.write(x,"ring"),atol=1.e-14,rtol=0.)
        self.assertFalse(torch.allclose(unit.write(x,"ring","reschedule"),unit.write(x,"ring")))
        torch.testing.assert_close(unit.write(x,"ring","reset"),unit.write(x,"last"))

    def test_resident_bound_and_staged_fit(self):
        x,y = self.normal(32,7),self.normal(32,5)
        core = unit.BoundedRidge(x,y)
        limit = core.nbytes
        for j in range(9):
            new,values = self.normal(6,7),self.normal(6,5)
            pred = core.submit(j,new)["online"]
            baseline = torch.linalg.solve(x.T@x+.05*torch.eye(7,dtype=x.dtype),x.T@(y-y[:32].mean(0)))
            torch.testing.assert_close(pred,new@baseline+y[:32].mean(0),rtol=1.e-12,atol=1.e-12)
            x,y = torch.cat((x,new)),torch.cat((y,values))
            new.zero_()
            core.reveal(j,values)
            self.assertEqual(core.pending_bytes,0)
            self.assertEqual(limit,core.nbytes)
        self.assertEqual(core.rows,86)

    def test_clock_stale_and_corrupt(self):
        x,y = self.normal(10,5),self.normal(10,2)
        fit = unit.BoundedRidge(x,y)
        with self.assertRaises(ValueError):
            fit.reveal(0,y)
        with self.assertRaises(ValueError):
            fit.submit(0,self.normal(unit.MAX_PENDING+1,5))
        fit.submit(0,x)
        with self.assertRaises(ValueError):
            fit.submit(0,x)
        with self.assertRaises(ValueError):
            fit.reveal(0,torch.full_like(y,float("nan")))
        self.assertEqual(fit.rows,10)
        fit.reveal(0,y)
        with self.assertRaises(ValueError):
            fit.submit(0,x)

    def test_fixed_landmark_rejection_and_symmetry(self):
        x = self.normal(13,6)
        with self.assertRaises(ValueError):
            unit.Dictionary.fit(x,torch.tensor([1,1,3]))
        with self.assertRaises(ValueError):
            unit.Dictionary.fit(x,torch.tensor([-1,0,2]))
        landmarks = unit.Dictionary.fit(x,torch.tensor([1,3,5]))
        old = landmarks.features(x)
        torch.testing.assert_close(old[:2],landmarks.features(x[:2]),rtol=1.e-12,atol=1.e-12)
        self.assertEqual(landmarks.nbytes,(3*6+3*3)*8)

    def test_no_future_operator_action_in_policy_and_no_goal_in_f5(self):
        x = toy()
        ids = np.arange(3)
        # Unit-test the arithmetic on arrays. The study binds its own physical GPU.
        with patch.object(run.old,"DEVICE","cpu"):
            _,p = run.old.inputs(x,ids,"policy")
            _,v = run.old.inputs(x,ids,"f5")
            x["raw"][:,25:] += 37.
            x["context"][:] += 88.
            _,q = run.old.inputs(x,ids,"policy")
            for a,b in zip(p,q,strict=True):
                torch.testing.assert_close(a,b)
            x = toy()
            x["z"][:,6:] -= 3.
            x["raw"][:,30:] += 22.
            x["context"][:,1:] += 15.
            _,w = run.old.inputs(x,ids,"f5")
            for a,b in zip(v,w,strict=True):
                torch.testing.assert_close(a,b)

    def test_numpy_reference_all_controls_and_mutated_record(self):
        data = toy()
        for key in ("f25","policy"):
            with patch.object(run.old,"DEVICE","cpu"):
                values,summary,coords = run.simulate(data,key,32,40)
            errors = audit.verify(data,key,summary,values,coords,32)
            self.assertLess(max(errors["outputs"].values()),1.e-8)
            summary["logs"]["ring"]["bytes"]["resident"] += 8
            with self.assertRaises(ValueError):
                audit.verify(data,key,summary,values,coords,32)


if __name__=="__main__":
    unittest.main()

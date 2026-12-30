"""Packed histories must match their independent per-episode development formulas."""
import unittest

import torch

from mqr.jepa import local_live as memory
from mqr.jepa import local_response as reference
from mqr.jepa import temporal_planes
from experiments import mqr_jepa_local_sources as origins


class TestPacked(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(73416)
        def normal(*shape):
            return torch.randn(*shape,generator=g)
        self.first = memory.Solve(normal(16,14),normal(16,5,14),normal(16,25,2))
        self.slots = [1,3,8,9,11]
        self.second = memory.Solve(normal(5,14),normal(5,5,14),normal(5,25,2))
        self.goal = normal(5,14)
        def stack(name):
            return torch.stack((getattr(self.first,name)[self.slots],getattr(self.second,name)),1)
        self.ref = reference.Episode(stack("start"),self.goal,stack("predictions"),stack("commands"),.8)

    def test_actions_match_unpacked(self):
        mapping = {"adaptive":"both","feedback":"both_feedback"}
        x, a = self.ref.data()
        selection = temporal_planes.directions(x.flatten(0,1),a.flatten(0,1),.8)["adaptive"]
        u = selection.q*selection.active()[:,:,None]
        rows = (u@x.flatten(0,1)).reshape(len(a),6,-1)
        labels = (u@a.flip(2).flatten(0,1)).reshape(len(a),6,2)
        lam = .01*x.square().sum(3).mean((1,2))
        gram = rows.transpose(1,2)@rows
        raw = torch.linalg.solve(gram+lam[:,None,None]*torch.eye(14), rows.transpose(1,2)@labels)
        target = (self.goal.double()-self.second.start.double())[:,None]@raw
        total = self.second.commands.double().sum(1)
        for name,cfg in memory.CONTROLS.items():
            label = name.removeprefix("local_")
            store = memory.remember(self.first,cfg,.8)
            result,log = memory.revise(self.second,self.goal,cfg,.8,store,self.slots)
            if label=="dampen":
                q = -.5*total
            elif label=="unpaired":
                q = target[:,0]-total
            elif label == "opposite":
                q = -reference.revision(self.ref,reference.CONFIG["both"])[0]
            else:
                q = reference.revision(self.ref,reference.CONFIG[mapping.get(label,label)])[0]
            torch.testing.assert_close(log["requested"],q,rtol=1.e-9,atol=1.e-9)
            torch.testing.assert_close(result,reference.distribute(self.second.commands,q,.8,15))

    def test_no_slot_exchange(self):
        cfg = memory.CONTROLS["local_adaptive"]
        def take(s,idx):
            return memory.Solve(s.start[idx],s.predictions[idx],s.commands[idx])
        def run(x,y,g,indices):
            past = memory.remember(x,cfg,.8)
            return memory.revise(y,g,cfg,.8,past,indices)[1]["requested"]
        orig = run(self.first,self.second,self.goal,self.slots)
        for i,j in enumerate(self.slots):
            out = run(take(self.first,[j]),take(self.second,[i]),self.goal[[i]],[0])
            torch.testing.assert_close(out[0],orig[i])
        order = [4,1,3,0,2]
        new = run(take(self.first,[self.slots[i] for i in order]),take(self.second,order),
                  self.goal[order],list(range(5)))
        torch.testing.assert_close(new,orig[order])

    def test_packed_counts_and_unused_feedback(self):
        cfg = memory.CONTROLS["local_adaptive"]
        a = memory.remember(self.first,cfg,.8)
        other = memory.remember(self.first,memory.CONTROLS["local_feedback"],.8)
        self.assertIsNone(a.feedback)
        self.assertTrue(len(a.values)==int(a.count.sum()))
        self.assertEqual(a.nbytes,16*16+int(a.count.sum())*16*8)
        self.assertEqual(other.nbytes-a.nbytes,16*16*8)
        self.assertIsNone(memory.remember(self.first,memory.CONTROLS["local_second"],.8))
        with self.assertRaises(ValueError):
            memory.revise(self.second,self.goal,cfg,.8,other,self.slots)
        with self.assertRaises(ValueError):
            memory.revise(self.second,self.goal,cfg,.8,a,[1,2,3,4,16])

    def test_uneven_zero_and_rank_deficient(self):
        first = self.first
        first.commands[0] = 0.
        first.commands[1,:,1] = 0.
        cfg = memory.CONTROLS["local_adaptive"]
        packed = memory.remember(first,cfg,.8)
        self.assertEqual(1,int(packed.count[0]))
        self.assertGreater(int(packed.count.max()),1)
        h,u,rank,e,fb = packed.unpack([0,1,2],3)
        self.assertTrue((h[0,1:]==0).all() and (u[0,1:]==0).all())
        self.assertEqual(fb,None)

    def test_split_source(self):
        import numpy as np
        p = np.arange(5003)
        n = np.full(len(p),100)
        n[-3:] = 20
        train,groups = origins.allocate(p,n)
        self.assertEqual(groups.shape,(48,100))
        self.assertTrue(len(np.unique(groups))==4800 and np.max(groups)<5000)
        self.assertFalse(set(train).intersection(groups.ravel()))
        with self.assertRaises(ValueError):
            origins.allocate(np.r_[p,0],n)


if __name__=="__main__":
    unittest.main()

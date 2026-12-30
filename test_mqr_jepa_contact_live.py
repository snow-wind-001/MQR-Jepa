"""Causal submissions and equal-action branch sharing, without external weights."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_contact_live as m


def example():
    torch.manual_seed(48324)
    n = 5
    x = torch.ones(n,2,9,dtype=torch.double)
    x[:,1,4:6] = torch.tensor([.6,.8],dtype=torch.double)
    y = x.clone()
    y[:,1,0] += 4.
    y[0,0,7] = 0.
    p = m.online.Plan(x,y,torch.randn(n,5,2)*.1,torch.randn(n,25,2)*.1,torch.randn(n,192),
                      torch.randn(n,5,192),.23)
    models = {k:m.cp.od.ObjectDynamics(k) for k in ("ring","gru")}
    models.update({k:m.state.sr.StateRotation(k) for k in m.WEIGHTS})
    for net in models.values():
        net.double().eval().requires_grad_(False)
        net.output.weight.normal_(std=.06)
    return p,models,m.cp.od.Motion(17.,4.)


class ContactTests(unittest.TestCase):
    def test_only_identical_prefixes_share(self):
        nominal = np.ones((2,25,2),np.float32)
        methods = {k:dict(issued=nominal.copy()) for k in m.NAMES[2:]}
        before = m.groups(nominal,methods)
        self.assertEqual(before["direct"][1],list(m.NAMES))
        methods["grow"]["issued"][1,0,0] = np.nextafter(np.float32(1),np.float32(2))
        self.assertEqual(m.groups(nominal,methods)["grow"][1],["grow"])
        del methods["frozen"]
        with self.assertRaises(ValueError):
            m.groups(nominal,methods)

    def test_forks_cannot_change_support(self):
        s = m.online.Stream("double","cpu")
        old = s.snapshot()
        old.weight.normal_()
        duplicate = old.weight.clone()
        self.assertTrue(torch.equal(m.fork(old,"masked").weight,duplicate[:53]))
        swapped = m.fork(old,"swapped")
        self.assertTrue(torch.equal(swapped.weight,duplicate))
        self.assertEqual((swapped.kind,s.base.count),("swap",0))
        self.assertTrue(torch.equal(s.snapshot().weight,duplicate))
        single = m.streams("cpu")["grow"].snapshot()
        self.assertIs(m.fork(single,"masked"),single)
        with self.assertRaises(ValueError):
            m.fork(old,"fit")

    def test_live_feedback_excludes_dead_or_missing(self):
        p,_,_ = example()
        indices = np.array([1,2,4])
        image = p.goal[indices].numpy().copy()
        image[1,1,8] = 0.
        y,valid = m.delivery(p,indices,image)
        self.assertEqual(valid.tolist(),[False,True,False,False,True])
        self.assertFalse(y[~valid].any())
        self.assertFalse(m.delivery(p,indices[:0],image[:0])[1].any())

    def test_all_forks_before_feedback(self):
        p,nets,motion = example()
        states = m.streams("cpu")
        self.assertEqual((len(states),len(set(m.NAMES))),(22,43))
        states["double"].base.weight[53:].normal_()
        pending,submitted = m.incoming(p,motion,nets,states)
        self.assertEqual(set(pending),set(states))
        self.assertEqual(set(submitted),set(m.NAMES[2:]))
        self.assertTrue(all(s.batches==0 and s.base.count==0 for s in states.values()))
        for k,data in submitted.items():
            np.testing.assert_array_equal(data["issued"][:,20:],p.nominal.numpy()[:,20:])
            np.testing.assert_array_equal(data["issued"][0],p.nominal.numpy()[0])
        self.assertFalse(np.array_equal(submitted["double"]["issued"],submitted["double_masked"]["issued"]))
        self.assertFalse(np.array_equal(submitted["double"]["masked"],submitted["double_masked"]["forecast"]))
        y,ok = m.delivery(p,np.array([1,2]),p.goal[1:3].numpy())
        states["grow"].observe(pending["grow"],y,ok)
        self.assertEqual(states["grow"].base.count,2)
        self.assertEqual(states["double"].base.count,0)
        self.assertFalse(submitted["grow"]["base"].any())


if __name__=="__main__":
    unittest.main()

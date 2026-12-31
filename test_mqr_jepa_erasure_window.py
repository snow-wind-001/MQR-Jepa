"""Short-window and open-loop controls, independent of release downloads."""
import unittest

import torch
from torch import nn

from analysis.mqr_jepa_erasure_window import independent
from mqr.jepa import erasure_window as short
from mqr.jepa.erasure_memory import Prefix


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_encoder = nn.Linear(10, 192)
        self.pred_proj = nn.Linear(192, 192)
        self.steps = []

    def predictor(self, x, u):
        self.steps.append(x.size(1))
        return (x+u).cumsum(1)/4.

    def predict(self, x, u):
        return self.pred_proj(self.predictor(x, u).flatten(0, 1)).view_as(x)


class TestWindow(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(26)
        self.z = torch.randn(5,11,192)
        self.u = torch.randn(5,10,5,2)
        self.net = Dummy().eval()

    def test_erased_inputs_and_only_clean_targets(self):
        full = torch.tensor([True,False,True,False,True])
        blank = torch.randn(1,192)
        inp, act, target = short.batches(self.z, self.u, full, blank)
        self.assertEqual(inp.shape, (40,3,192))
        for j in range(5):
            for t in range(8):
                expected = self.z[j,t:t+3].clone()
                if not full[j]:
                    expected[max(2-t,0):] = blank
                self.assertTrue(torch.equal(inp[8*j+t], expected))
                self.assertTrue(torch.equal(act[8*j+t], self.u[j,t:t+3].flatten(1)))
                self.assertTrue(torch.equal(target[8*j+t], self.z[j,t+1:t+4]))

    def test_rollout_consumes_all_blocks_without_anchor_leakage(self):
        for n in (3,7,10):
            view = Prefix(self.z[:,:n+1],self.u[:,:n])
            self.net.steps.clear()
            y = short.estimate(self.net, view, rollout=True)
            self.assertEqual(self.net.steps,[2]+[3]*(n-2))
            changed = view.images.clone()
            changed[:,2:] = torch.nan
            self.assertTrue(torch.equal(y, short.estimate(self.net, Prefix(changed,view.blocks),rollout=True)))
            self.assertTrue(torch.equal(y,independent(self.net,view,True)))
            u = view.blocks.clone()
            u[:,0] += 1.
            self.assertFalse(torch.equal(y, short.estimate(self.net, Prefix(view.images,u),rollout=True)))

    def test_short_context_has_no_memory_and_no_access_to_the_answer(self):
        view = Prefix(self.z,self.u)
        y = short.estimate(self.net, view, rollout=False)
        self.assertTrue(torch.equal(y, independent(self.net,view,False)))
        self.z[:,:7] = torch.nan
        self.z[:,-1] = torch.nan
        self.u[:,:7] = torch.nan
        self.assertTrue(torch.equal(y,short.estimate(self.net,view,rollout=False)))
        with self.assertRaises(ValueError):
            short.estimate(self.net.train(),view,rollout=True)


if __name__=="__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_spatial_input as audit
from experiments import mqr_jepa_spatial_input as run


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = nn.Sequential(
            nn.Conv2d(3,192,14,stride=14),nn.Flatten(2))
        self.embeddings.patch_embeddings.register_forward_hook(lambda _,a,v:v.transpose(1,2))

    def forward(self,x):
        features = self.embeddings.patch_embeddings(x)
        cls = features.mean(1,keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.cat([cls,features+cls],1))


class TestSpatialInput(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(231)
        self.x = torch.randn(1,3,224,224)
        self.encoder = Encoder().eval()

    def test_two_calls_preserve_original_rows_and_random_control(self):
        expected = self.encoder(self.x).last_hidden_state
        random = run.rp.projection(9,"cpu")
        with run.capture(self.encoder) as captured:
            a = self.encoder(self.x).last_hidden_state
            self.encoder(self.x+1.)
        self.assertTrue(torch.equal(expected,a))
        cls = a[:,0].detach().numpy()
        terms = run.split(captured,0,cls,random,run.rp.STAGES)
        torch.testing.assert_close(terms["late"],expected[:,1:])
        torch.testing.assert_close(terms["random"],run.rp.patchify(self.x)@random)
        with self.assertRaises(ValueError):
            run.split(captured,1,cls,random,run.rp.STAGES)
        self.assertFalse(self.encoder._forward_pre_hooks)
        self.assertFalse(self.encoder._forward_hooks)

    def test_early_exit_removes_hooks(self):
        with self.assertRaises(RuntimeError):
            with run.capture(self.encoder):
                self.encoder(self.x)
                raise RuntimeError("interrupt")
        self.assertFalse(self.encoder._forward_hooks)
        self.assertFalse(self.encoder._forward_pre_hooks)
        self.assertEqual(len(self.encoder.embeddings.patch_embeddings._forward_hooks),1)

    def test_decode_and_reference_agree(self):
        net = run.rp.RegionDecoder().eval()
        x = torch.randn(2,256,192)
        q,key = run.decode(net,x)
        bits = audit.decode(net,x)
        self.assertEqual(key,run.digest(bits))
        self.assertLess(audit.verify_moments(bits,q),1.e-9)
        q[0,1,0] += .25
        with self.assertRaises(ValueError):
            audit.verify_moments(bits,q)

    def test_no_mask_is_not_a_position(self):
        q = run.extract(np.zeros((2,224,224),bool))
        self.assertTrue((q==0.).all())


if __name__=="__main__":
    unittest.main()

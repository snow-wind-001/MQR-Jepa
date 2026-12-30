"""Independent spatial coefficients, constant-state gradients and exact cached encoder gradients."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.fft import dctn
import torch
from torch import nn

from mqr.jepa import visual_content as c


class VisualToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(),nn.Linear(12,28),nn.GELU(),nn.Linear(28,9),nn.LayerNorm(9))

    def forward(self,pixels,interpolate_pos_encoding=True):
        return SimpleNamespace(last_hidden_state=self.net(pixels)[:,None])


class VisualContentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(617)
        self.rng = np.random.default_rng(77)

    def test_colour_signed_coefficients_match_independent_dct(self):
        data = self.rng.integers(0,256,size=(2,4,224,224,3),dtype=np.uint8)
        unit = data.reshape(2,4,16,14,16,14,3).sum((3,5))/(255.*196.)
        reference = dctn(unit,axes=(2,3),norm="ortho")[:,:,:8,:8]
        target = reference.transpose(0,1,4,2,3).reshape(2,4,192)
        actual = c.image_code(data)
        np.testing.assert_allclose(actual,target,atol=1.e-12)
        with self.assertRaises(ValueError):
            c.image_code(data.astype(float))

    def test_standardize_on_support_only(self):
        data = self.rng.normal(size=(6,5,192))
        data[:,:,-10:] = 0.
        scale = c.ImageScale.fit(data[:5])
        train = scale.transform(data[:5])
        self.assertAlmostEqual(float((train**2).mean()),1.,places=6)
        np.testing.assert_allclose(train.mean((0,1)),0.,atol=1.e-6)
        first = scale.transform(data[5])
        data[5,0] += 3.
        np.testing.assert_array_equal(first[1:],scale.transform(data[5])[1:])
        with self.assertRaises(ValueError):
            c.ImageScale.fit(data*0.)

    def test_constant_cls_has_sample_specific_gradient(self):
        h = torch.zeros(3,8,11,requires_grad=True)
        z = torch.zeros_like(h,requires_grad=True)
        p = torch.zeros_like(h[:,1:],requires_grad=True)
        target = torch.randn_like(z,requires_grad=True)
        terms = c.image_losses(h,z,p,target)
        sum(terms.values()).backward()
        self.assertIsNone(target.grad)
        torch.testing.assert_close(h.grad,-2.*target.detach()/target.numel())
        self.assertGreater(float((h.grad[0]-h.grad[1]).norm()),0.)
        self.assertGreater(float(p.grad.norm()),0.)
        self.assertTrue(all(float(x.detach())<1.e-12 for x in
                            c.image_losses(target,target,target[:,1:],target).values()))

    def test_cached_encoder_gradient_equals_whole_batch_even_for_coupled_loss(self):
        full = VisualToy().double()
        sliced = copy.deepcopy(full)
        x = torch.randn(5,8,3,2,2,dtype=torch.double)
        def dependent(h):
            scale = nn.functional.batch_norm(h.flatten(0,1),None,None,training=True)
            return scale.sin().sum()+torch.cdist(h[:,1],h[:,4]).mean()
        dependent(c.extract(full,x.flatten(0,1)).reshape(5,8,-1)).backward()
        h = c.encode_detached(sliced,x,7)
        dependent(h).backward()
        self.assertTrue(all(v.grad is None for v in sliced.parameters()))
        c.replay_encoder(sliced,x,h,7)
        for v,w in zip(full.parameters(),sliced.parameters(),strict=True):
            torch.testing.assert_close(v.grad,w.grad,atol=1.e-11,rtol=1.e-11)

    def test_replay_fails_on_mutations_and_batch_dependent_encoder(self):
        model = VisualToy()
        x = torch.randn(4,3,3,2,2)
        h = c.encode_detached(model,x,4)
        with self.assertRaises(ValueError):
            c.replay_encoder(model,x,h,4)
        h.sin().sum().backward()
        with self.assertRaisesRegex(ValueError,"changed"):
            c.replay_encoder(model,x+1.,h,4)
        for module in (nn.BatchNorm1d(12),nn.Dropout(.01)):
            with self.assertRaises(ValueError):
                c.encoder_guard(module)

    def test_recurrent_predictor_has_no_future_input(self):
        z,u,p = torch.randn(4,8,12),torch.randn(4,8,4),torch.randn(4,7,12)
        net = c.MotionMemory("ring",width=12,action_dim=4,memory=8)
        self.assertTrue(torch.equal(c.adjacent(net,z,u,p),p))
        torch.nn.init.normal_(net.recurrent.output.weight,std=.04)
        y = c.adjacent(net,z,u,p)
        z[:,4:] = 10.
        u[:,4:] = -10.
        p[:,4:] = 0.
        other = c.adjacent(net,z,u,p)
        self.assertTrue(torch.equal(y[:,:4],other[:,:4]))
        self.assertFalse(torch.equal(y[:,4:],other[:,4:]))
        self.assertTrue(torch.equal(c.adjacent(net,z,u,p,"off"),p))


if __name__=="__main__":
    unittest.main()

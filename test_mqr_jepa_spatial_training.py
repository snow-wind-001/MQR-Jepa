"""Public-window recurrence, spatial pooling and isolation of short RGB experiments."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_spatial_training as audit
from mqr.jepa import spatial_training as st
from test_mqr_jepa_predictor_fusion import ToyModel


class ContextModel(ToyModel):
    """The outgoing action replaces the placeholder at the end of a public context."""

    def rollout_one_step(self, z, outgoing, commands, size):
        real = torch.cat((commands[:, :-1], outgoing[:, None]), 1)
        prediction = self.predict(z[:, -size:], real[:, -size:].contiguous())
        return torch.cat((z, prediction[:, -1:]), 1), torch.cat((real, outgoing[:, None]), 1)


class SpatialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20123)
        self.tokens = torch.randn(4, 257, 192)

    def test_independent_cosine_reference_and_precision(self):
        basis = st.cosine_rows()
        torch.testing.assert_close(basis @ basis.T, torch.eye(8), rtol=1.e-6, atol=2.e-7)
        for spatial in (False, True):
            pool = st.Pool(spatial)
            self.assertEqual(sum(p.numel() for p in pool.parameters()), 0)
            for dtype in (torch.float32, torch.bfloat16):
                x = self.tokens.to(dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    result = pool(x)
                self.assertEqual(result.dtype, torch.float32)
                np.testing.assert_allclose(result.numpy(), audit.pooled(x.float().numpy(), spatial),
                                           atol=2.e-6, rtol=1.e-6)

    def test_unavailable_geometry_and_image_order(self):
        x = self.tokens
        reordered = torch.cat((x[:, :1], x[:, 1:].flip(1)), 1)
        self.assertTrue(torch.equal(st.Pool(False)(x), st.Pool(False)(reordered)))
        grid = st.Pool(True)
        self.assertGreater((grid(x) - grid(reordered)).square().mean().item(), .5)
        constant = grid(torch.ones_like(x))
        self.assertTrue(torch.equal(constant, torch.zeros_like(constant)))
        for bad in (x[:, :-1], x[:, :, :191], x[0], x[:0], x.int()):
            with self.assertRaises(ValueError):
                grid(bad)

    def test_projector_neutral_insert_and_gradient(self):
        def head():
            m = nn.Module()
            m.net = nn.Sequential(nn.Linear(192, 2048), nn.BatchNorm1d(2048),
                                  nn.GELU(), nn.Linear(2048, 192))
            return m

        class ViT(nn.Module):
            def forward(self, pixels, **kwargs):
                return SimpleNamespace(last_hidden_state=pixels)

        model = nn.Module()
        model.encoder, model.projector, model.pred_proj = ViT(), head(), head()
        model.predict_residual = False
        before = sum(p.numel() for p in model.parameters())
        st.configure(model, st.RECIPES[st.PRIMARY])
        self.assertTrue(model.predict_residual)
        self.assertEqual(before, sum(p.numel() for p in model.parameters()))
        self.assertFalse(any(isinstance(m, nn.BatchNorm1d) for m in model.modules()))
        tokens = self.tokens.requires_grad_()
        h = model.encoder(tokens, interpolate_pos_encoding=True).last_hidden_state
        self.assertEqual(h.shape, (4, 1, 192))
        z = model.projector(h[:, 0])
        self.assertTrue(torch.equal(z, h[:, 0]))
        self.assertTrue(torch.equal(model.pred_proj(z), torch.zeros_like(z)))
        (z - torch.randn_like(z)).square().mean().backward()
        self.assertGreater(tokens.grad[:, 1:].norm().item(), 0)
        self.assertGreater(tokens.grad[:, :1].norm().item(), 0)
        self.assertGreater(model.projector.net[-1].weight.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            st.configure(model, st.Recipe())

    def test_zero_skip_gradient_and_detached_targets(self):
        h = torch.randn(7, 8, 12, requires_grad=True)
        u = torch.zeros_like(h[:, 1:], requires_grad=True)
        v = torch.zeros_like(h[:, 1:6], requires_grad=True)
        one, five = st.displacement(h, h[:, :-1] + u, h[:, :1] + v)
        torch.testing.assert_close(one, h.diff(dim=1).square().mean())
        torch.testing.assert_close(five, (h[:, 1:6] - h[:, :1]).square().mean())
        for term in (one, five):
            grad, = torch.autograd.grad(term, h, retain_graph=True)
            self.assertTrue(torch.equal(grad, torch.zeros_like(h)))
        (one + five).backward()
        # The two losses have overlapping slices. Summing paths in FP32
        # can leave round-off even when both direct gradients vanish exactly.
        bound = torch.finfo(h.dtype).eps * (u.grad.abs().max() + v.grad.abs().sum(1).max())
        self.assertLessEqual(h.grad.abs().max(), bound)
        torch.testing.assert_close(u.grad, -2*h.diff(dim=1)/u.numel())
        torch.testing.assert_close(v.grad, -2*(h[:, 1:6] - h[:, :1])/v.numel())
        with self.assertRaises(ValueError):
            st.displacement(h, h[:, :-1], v[:, :4])

    def test_all_cells_equal_to_deployment_with_no_future_inputs(self):
        model = ContextModel().eval().requires_grad_(False)
        model.predict_residual = True
        z = torch.randn(4, 12, requires_grad=True)
        a = torch.randn(4, 5, 4, requires_grad=True)
        for kind in ("frozen", "instant", "gru", "ring"):
            with self.subTest(kind=kind):
                net = st.MotionMemory(kind, width=12, action_dim=4, memory=8)
                if net.recurrent is not None:
                    nn.init.normal_(net.recurrent.output.weight, std=.1)
                pred = st.rollout(model, net, z, a)
                self.assertTrue(torch.equal(net.imagine(model, z, a), pred))
                varied = a.detach().clone()
                varied[:, 2:] *= -11
                changed = st.rollout(model, net, z, varied)
                self.assertTrue(torch.equal(changed[:, :2], pred[:, :2]))
                self.assertFalse(torch.equal(changed[:, 2:], pred[:, 2:]))
                grad, = torch.autograd.grad(pred[:, 1].sum(), a, retain_graph=True)
                self.assertEqual(grad[:, 2:].count_nonzero().item(), 0)
                self.assertGreater(grad[:, 0].norm().item(), 0)
                last, = torch.autograd.grad(pred[:, -1].square().sum(), a)
                self.assertGreater(last[:, 0].norm().item(), 0)
        for bad in (a[:, :-1], a[..., :3], a.double()):
            with self.assertRaises(ValueError):
                st.rollout(model, net, z, bad)

    def test_recipes_conserve_capacity(self):
        self.assertEqual(st.PRIMARY, "spatial_ring")
        self.assertEqual(len(st.RECIPES), 8)
        for spec in st.RECIPES.values():
            count = sum(p.numel() for p in st.MotionMemory(spec.memory).parameters())
            self.assertEqual(count, 0 if spec.memory == "frozen" else 31264)
        self.assertEqual({n for n, v in st.RECIPES.items() if not v.anchor}, {"spatial_free", "spatial_free_ring"})

    def test_last_loss_reaches_first_write_through_the_ring_only_when_enabled(self):
        z = torch.randn(4, 12)
        a = torch.randn(4, 5, 4)
        for kind in ("ring", "gru", "instant"):
            net = st.MotionMemory(kind, width=12, action_dim=4, memory=8)
            nn.init.normal_(net.recurrent.output.weight, std=.12)
            memory = net.initial_state(len(z))
            for i in range(5):
                # No alternative path through the predicted z is available here.
                q, memory = net.correct(z, a[:, i], z, memory)
                if i == 0:
                    early = memory.h
            grad, = torch.autograd.grad(q.square().sum(), early, allow_unused=True)
            if kind == "instant":
                self.assertIsNone(grad)
            else:
                self.assertGreater(grad.norm().item(), 0)

    def test_trace_admits_only_the_original_objective_order_and_active_modules(self):
        w = 42
        rows = []
        keys = dict(st.MotionMemory("ring").named_parameters()).keys()
        order = torch.randperm(4096, generator=torch.Generator().manual_seed(117043+w)).reshape(128, 32)
        for i, ids in enumerate(order):
            stats = dict(local=5., goal=10., intent=1., encoder=3., projector=2., single=1.,
                         roll=3., sigreg=50., loss=9.)
            groups = dict(encoder=1., projection=2., predictor=1., output=1., actor=1., action=1., memory=1.)
            rows.append(dict(step=i, index=audit.digest(ids.numpy()), seed=93001+1024*w+i,
                             values=stats, gradients=groups, norm=10.**.5,
                             memory=dict.fromkeys(keys, 1./len(keys)**.5), clip=1./(10.**.5+1.e-6),
                             shared={} if i else dict(before="c"*64, after="d"*64),
                             signatures=dict.fromkeys(("h", "z", "adjacent", "roll", "grad"), "e"*64)))
        data = dict(seed=w, name=st.PRIMARY, base=20947778, memory=31264, trace=rows,
                    snapshots=dict.fromkeys(("0", "32", "64", "128")))
        self.assertEqual(audit.check_trace(data, st.PRIMARY, w)["objective"], 0.)
        for change in ("sequence", "anchor", "memory", "truncated"):
            broken = copy.deepcopy(data)
            trace = broken["trace"]
            if change == "sequence":
                trace[1], trace[2] = trace[2], trace[1]
            elif change == "anchor":
                trace[-1]["values"]["loss"] -= 5.
            elif change == "memory":
                for row in trace:
                    row["gradients"]["memory"] = 0.
                    row["norm"] = 3.
            else:
                trace.pop()
            with self.assertRaises(ValueError):
                audit.check_trace(broken, st.PRIMARY, w)


if __name__ == "__main__":
    unittest.main()

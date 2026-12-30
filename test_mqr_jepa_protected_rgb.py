"""Byte-exact image coding, projection controls and limits of motion preservation."""
import copy
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_protected_training as audit
from mqr.jepa import protected_rgb as rgb


class ProtectedRGBTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(79037)
        rng = np.random.default_rng(91783)
        self.center = rng.normal(size=192)
        self.scale = rng.uniform(.01, 1., size=192)
        self.mean = (.485, .456, .406)
        self.std = (.229, .224, .225)
        self.encoder = rgb.CosineEncoder(self.center, self.scale, self.mean, self.std)
        self.pixels = rng.integers(0, 256, size=(4, 224, 224, 3), dtype=np.uint8)
        self.pixels[0] = 0
        self.pixels[1] = 255

    def normalize(self, pixels):
        source = torch.from_numpy(pixels).permute(0, 3, 1, 2).float()
        return (source.mul_(1./255.) - self.encoder.mean) / self.encoder.std

    def test_causal_observation_matches_independent_integer_sums_and_scipy(self):
        expected = audit.run.inputs.reference(self.pixels[:, None])
        x = self.normalize(self.pixels)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = self.encoder(x, interpolate_pos_encoding=True).last_hidden_state
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(y.shape, (4, 1, 192))
        np.testing.assert_allclose(y.numpy(), (expected-self.center)/self.scale, atol=1.e-6, rtol=1.e-7)
        self.assertTrue(torch.equal(self.encoder(x[2:3]).last_hidden_state, y[2:3]))
        self.assertEqual(len(list(self.encoder.parameters())), 0)

    def test_information_not_in_block_sums_is_lost(self):
        pixels = self.pixels[2:].copy()
        pixels[:, 0, 0], pixels[:, 0, 1] = self.pixels[2:, 0, 1], self.pixels[2:, 0, 0]
        self.assertFalse(np.array_equal(pixels, self.pixels[2:]))
        a = self.encoder(self.normalize(pixels)).last_hidden_state
        b = self.encoder(self.normalize(self.pixels[2:])).last_hidden_state
        self.assertTrue(torch.equal(a, b))

    def test_invalid_input_rejected(self):
        x = self.normalize(self.pixels)
        for bad in (x[:0], x[:, :, :-1], x.half(), x + .0005, x * torch.nan, x + 50.):
            with self.assertRaises(ValueError):
                self.encoder(bad)
        with self.assertRaises(ValueError):
            rgb.CosineEncoder(self.center, self.scale*0, self.mean, self.std)
        with self.assertRaises(ValueError):
            self.encoder.float()(x)

    @staticmethod
    def toy():
        model = nn.Module()
        model.encoder = nn.Linear(192, 192)
        model.pred_proj = nn.Module()
        model.pred_proj.net = nn.Sequential(nn.Linear(192, 2048), nn.BatchNorm1d(2048),
                                             nn.GELU(), nn.Linear(2048, 192))
        model.predict_residual = False
        return model

    def test_all_recipes_start_at_identity_with_the_same_gain_gradient(self):
        self.assertEqual(rgb.PRIMARY, "bounded_ring")
        self.assertEqual(len(rgb.RECIPES), 8)
        c = torch.randn(8, 192)
        gradients = []
        for spec in rgb.RECIPES.values():
            model = self.toy()
            rgb.configure(model, spec, self.encoder)
            self.assertTrue(model.predict_residual)
            self.assertTrue(torch.equal(model.pred_proj(c), torch.zeros_like(c)))
            y = model.projector(c)
            self.assertTrue(torch.equal(y, c))
            self.assertEqual(rgb.bound_at_snapshot(model.projector)["radius"], 0.)
            with self.assertRaises(ValueError):
                rgb.configure(model, spec, self.encoder)
            if spec.image == "fixed":
                self.assertFalse(y.requires_grad)
                continue
            y.square().sum().backward()
            head = model.projector
            self.assertEqual(head.angle.requires_grad, spec.image != "diagonal")
            self.assertEqual(torch.count_nonzero(head.bias.grad), 0)
            if head.angle.requires_grad:
                self.assertEqual(torch.count_nonzero(head.angle.grad), 0)
            gradients.append(head.gain.grad)
        self.assertGreater(gradients[0].norm(), 0.)
        self.assertTrue(all(torch.equal(g, gradients[0]) for g in gradients))

    def test_scale_and_projection_with_and_without_rotation(self):
        x = torch.randn(17, 8, 192, dtype=torch.float64)
        for name in ("free_ring", "diagonal_ring", rgb.PRIMARY):
            head = rgb.ProtectedContent(bounded=name != "free_ring").double()
            with torch.no_grad():
                for k, p in head.named_parameters():
                    if k != "angle" or name != "diagonal_ring":
                        p.normal_(std=2.)
                state = audit.storage.state(head)
                y = head(x).numpy()
            expected, proof = audit.projection(x.numpy(), name, state)
            np.testing.assert_allclose(y, expected, atol=1.e-13, rtol=0.)
            bound = rgb.bound_at_snapshot(head)
            for k in ("radius", "slope"):
                self.assertAlmostEqual(proof[k], bound[k], places=14)
            if name == "free_ring":
                self.assertIsNone(bound["theoretical"])
                self.assertGreater(bound["radius"], 1.)
            else:
                self.assertLessEqual(bound["radius"], rgb.RHO)
            if name == "diagonal_ring":
                state["angle"][0, 1] = .01
                with self.assertRaises(ValueError):
                    audit.projection(x.numpy(), name, state)

    def test_centered_motion_has_no_such_relative_guarantee(self):
        # The two motions have nearly equal lengths at very different baselines.
        x = torch.tensor([[[0., 0.], [1., 0.]], [[12., 0.], [13.001, 0.]]], dtype=torch.double)
        model = rgb.ProtectedContent(2).double()
        with torch.no_grad():
            model.gain.fill_(10.)
            residual = (model(x)-x).diff(dim=1)
        motion = x.diff(dim=1)
        self.assertLess(residual.norm(), rgb.RHO*motion.norm())
        self.assertGreater((residual-residual.mean(0)).norm(), 100.*(motion-motion.mean(0)).norm())

    def test_zero_outputs_cannot_hide_a_different_actor_or_gradient(self):
        common = dict.fromkeys([k+".weight" for k in ("action_encoder", "predictor", "pred_proj",
                                                     "intent_actor")], "a"*64)
        world = dict(common, **{"encoder.basis": "b"*64})
        entry = dict(name="fixed", initial=[world, {}], trainable=[10, 0],
                     history=[dict(common=common, outputs=dict(z="c"*64), stats=dict(loss=1.))])
        paired = {}
        audit.run.paired_start(entry, paired)
        for field in ("initial", "gradient"):
            other = copy.deepcopy(entry)
            values = other["initial"][0] if field == "initial" else other["history"][0]["common"]
            values["intent_actor.weight"] = "e"*64
            with self.assertRaises(ValueError):
                audit.run.paired_start(other, paired)
        for kind, label in (("ring", rgb.PRIMARY), ("gru", "bounded_gru"), ("instant", "bounded_instant")):
            torch.manual_seed(71693)
            model = audit.run.old.visual.MotionMemory(kind)
            other = dict(entry, name=label, initial=[world, audit.storage.hashes(model)],
                         trainable=[10, 31264])
            audit.run.paired_start(other, paired)


if __name__ == "__main__":
    unittest.main()

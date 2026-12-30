"""Spatial content checks on offline synthetic data."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_spatial_content as audit
from experiments import mqr_jepa_spatial_content as study
from mqr.jepa import spatial_training as spatial


class TokenGenerator(nn.Module):
    def forward(self, x, **kwargs):
        g = x.new_ones((len(x), 257, 192))
        g[:, 1:, :] *= torch.arange(256, dtype=x.dtype)[None, :, None]/100.
        g[:, :, ::2] *= x[:, 0, :1, :1]
        return SimpleNamespace(last_hidden_state=g)


class TestSpatialContent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(74789)
        cls.rng = np.random.default_rng(432)
        cls.rgb = cls.rng.integers(256, size=(2, 8, 224, 224, 3), dtype=np.uint8)

    def generate(self, name):
        model = nn.Module()
        model.encoder = spatial.Encoder(TokenGenerator(), spatial.RECIPES[name].spatial)
        model.projector = nn.Identity()
        model.eval()
        def pixels(x):
            return torch.from_numpy(x).permute(0, 1, 4, 2, 3).float() / 255.

        # The offline unit test isolates the token capture, without a dependency
        # on the optional INTACT image preprocessing package.
        with patch.object(study.rgb.inputs, "normalize", pixels):
            result, tokens = study.capture(model, self.rgb, "cpu")
            base = study.rgb.image_features(model, self.rgb, "cpu")
        self.assertTrue(np.array_equal(base["z"], result["z"]))
        self.assertFalse(model.encoder.vit._forward_hooks)
        x = dict(tokens=tokens)
        x.update({p+"_"+k: v for p in study.PARTS for k, v in result.items()})
        for k in (*study.rgb.ARMS, *(study.rgb.MEMORY if name == spatial.PRIMARY else ())):
            x[k] = np.repeat(result["z"][:, :1], 7, axis=1)
        return x

    def test_horizontal_flip_preserves_class_and_row(self):
        x = torch.arange(257)[None, :, None].expand(1, -1, 192)
        y = study.reversed_tokens(x)
        self.assertTrue(torch.equal(x, study.reversed_tokens(y)))
        self.assertEqual(y[0, :2, 0].tolist(), [0, 16])
        self.assertEqual(y[0, 16:18, 0].tolist(), [1, 32])
        with self.assertRaises(ValueError):
            study.reversed_tokens(x[:, :-1])

    def test_frozen_collection_does_not_change_inputs(self):
        for name in ("cls", "spatial_ring"):
            values = self.generate(name)
            self.assertLess(audit.validate(values, name, (2, 2)), 1.e-4)
            self.assertEqual(name == "cls", np.array_equal(values["evaluation_mirror"], values["evaluation_z"]))
            study.initial(values, spatial.RECIPES[name].spatial, {})
            values["tokens"][0, 0, -1] += 1.
            with self.assertRaises(ValueError):
                audit.validate(values, name, (2, 2))

    def test_neutrality_is_per_pooling_and_per_forecast(self):
        groups = {}
        for name in ("cls", "spatial", "spatial_ring"):
            data = self.generate(name)
            study.initial(data, spatial.RECIPES[name].spatial, groups)
        data["swap"][1, 6, 81] *= -10.
        data["swap"][1, 6, 81] += 200.
        with self.assertRaises(ValueError):
            study.initial(data, True, groups)

    def test_original_reader_follows_mirror_without_refit(self):
        rng = np.random.default_rng(523)
        ch = ("h", "z", "cls", "mean", "mirror")
        data = {f"{s}_{k}": rng.normal(size=(5, 8, 192)).astype(np.float32) for s in study.PARTS for k in ch}
        for arm in study.rgb.ARMS:
            data[arm] = data["evaluation_z"][:, 1:]
        y, true = [data[k+"_z"][:, :, :8].astype(float) for k in study.PARTS]
        _, a, ends = audit.measure(data, y, true, "cls")
        data["probe_mirror"] += 1.
        _, b, _ = audit.measure(data, y, true, "cls")
        self.assertTrue(np.array_equal(a["mirror_geometry"], b["mirror_geometry"]))
        self.assertTrue(np.array_equal(ends["forecast"], a["z_geometry"][:, 5]))

    def test_scale_uses_real_probe_only(self):
        probe = np.tile([-2., 4.], 4)[None, :, None]*np.ones((5, 8, 192))
        x = dict(probe_z=probe, evaluation_z=probe+3., keep=np.full((5, 7, 192), 7.))
        v = audit.standardized(x)
        self.assertAlmostEqual(v["actual"], np.sqrt(2.))
        self.assertAlmostEqual(v["p25"], 2.)
        self.assertEqual(v["scale_median"], 3.)


if __name__ == "__main__":
    unittest.main()

"""Spatial index and visibility guarantees independent of the public checkpoints."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments import mqr_jepa_patch_tokens as tokens
from mqr.jepa import region_patches as rp


class PatchMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3,192,14,stride=14)

    def forward(self, x):
        return self.projection(x).flatten(2).transpose(1,2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = PatchMap()

    def forward(self, x):
        patches = self.embeddings.patch_embeddings(x)
        final = torch.cat([patches.mean(1,keepdim=True),torch.tanh(patches)],1)
        return SimpleNamespace(last_hidden_state=final)


class TestPatches(unittest.TestCase):
    def test_global_offsets_do_not_remove_scoring_sources(self):
        self.assertEqual([len(tokens.keys(k)) for k in tokens.SETTINGS],[4,6,6])
        self.assertEqual(tokens.keys("fit")[-1], "fit-003")
        self.assertEqual(tokens.keys("evaluation")[-1], "evaluation-005")

    def test_layout_is_channel_major_inside_patches(self):
        image = torch.arange(2*3*224**2).reshape(2,3,224,224)
        pieces = rp.patchify(image)
        self.assertTrue(torch.equal(image, rp.fold(pieces)))
        self.assertEqual(pieces[0,35,14**2+14*7+2],image[0,1,35,44])
        with self.assertRaises(ValueError):
            rp.patchify(image[:,:,:200])

    def test_capture_never_changes_outputs_and_cleans_up(self):
        torch.manual_seed(3454)
        encoder = Encoder().eval()
        x = torch.randn(3,3,224,224)
        expected = encoder(x).last_hidden_state
        with rp.capture(encoder) as record:
            observed = encoder(x).last_hidden_state
        a,b,c = rp.strip(record,0,len(x))
        self.assertTrue(torch.equal(expected,observed))
        self.assertTrue(torch.equal(torch.tanh(a),b))
        self.assertTrue(torch.equal(c,expected[:,0]))
        self.assertFalse(a.requires_grad)
        self.assertEqual(tokens.geometry(encoder,x,a)["observed"],[131])
        self.assertEqual(len(record["early"]),1)
        with self.assertRaises(ValueError):
            rp.strip(record,1,len(x))
        record["late"][0] = observed[:, 1:]
        with self.assertRaises(ValueError):
            rp.strip(record,0,len(x))

    def test_balanced_draws_and_empty_masks(self):
        keep = torch.zeros((24,2), dtype=torch.bool)
        keep[4,0] = keep[18,1] = True
        selected = rp.sample(keep, 100, 12)
        self.assertEqual(tuple(selected.shape),(12,512))
        self.assertTrue((selected[:, :128] == 4).all())
        self.assertTrue((selected[:,128:256] == 18).all())
        self.assertTrue(torch.equal(selected,rp.sample(keep,100,12)))
        with self.assertRaises(ValueError):
            rp.sample(keep & False, 100, 12)

    def test_fixed_random_and_layout_controls(self):
        torch.manual_seed(402)
        matrix = rp.projection(13, "cpu")
        self.assertTrue(torch.equal(matrix,rp.projection(13,"cpu")))
        self.assertFalse(torch.equal(matrix,rp.projection(0,"cpu")))
        tokens = torch.randn(2,256,192)
        self.assertTrue(torch.equal(rp.layout(tokens, "reverse")[:, -1], tokens[:, 0]))
        broadcast = rp.layout(tokens, "average")
        self.assertTrue(torch.equal(broadcast[:, 0],broadcast[:, -1]))
        head = rp.RegionDecoder()
        predicted = head.masks(tokens)
        self.assertEqual(tuple(predicted.shape),(2,2,224,224))
        self.assertTrue(torch.equal(predicted,head.masks(tokens.half())))


if __name__ == "__main__":
    unittest.main()

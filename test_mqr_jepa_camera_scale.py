"""Anti-leakage, normalization and paired-reading tests on deterministic synthetic panels."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_camera_scale as check
from experiments import mqr_jepa_camera_scale as run
from mqr.jepa import camera_scale as camera
from mqr.jepa.visual_content import ImageScale


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(124)
        self.x = self.rng.standard_normal((143,192)) * np.linspace(.01,1.,192)

    def test_composition_matches_full_prefix(self):
        code = torch.from_numpy(self.x)
        a = camera.CameraMoments.start(code[:50])
        keep = run.snapshot(a)
        b = a.include(code[50:127]).include(code[127:])
        check.calibrate(self.x, run.snapshot(b))
        self.assertEqual(a.count,50)
        self.assertEqual(b.count,143)
        self.assertTrue(all(np.array_equal(v,run.snapshot(a)[k]) for k,v in keep.items()))
        self.assertTrue(np.allclose(b.scale().numpy(), ImageScale.fit(self.x).denominator))
        with self.assertRaisesRegex(ValueError,"completed prefix"):
            check.calibrate(self.x,keep)

    def test_dc_invariance_and_contrast_control(self):
        x = torch.from_numpy(self.x)
        y = 2.5*x.clone()
        y[:,::64] += torch.tensor([.1,.5,.7])
        self.assertTrue(torch.allclose(camera.contrast(x),camera.contrast(y),rtol=1e-13,atol=1e-14))
        dc,ac = camera.dc_parts(y)
        self.assertTrue(torch.equal(dc+ac,y))
        self.assertEqual(camera.contrast(dc).abs().sum(),0.)
        self.assertTrue(torch.equal(camera.dc_parts(ac)[1], ac))
        x[0,2] = float("nan")
        with self.assertRaises(ValueError):
            camera.dc_parts(x)

    def test_equal_support_energy_and_constant_input(self):
        x = torch.from_numpy(self.x)
        for block in (x, 300.*x+3.):
            norm = camera.CameraMoments.start(block).energy()
            self.assertAlmostEqual(float((block/norm).var(dim=0,unbiased=False).sum()),1.,places=12)
        fixed = camera.CameraMoments.start(torch.ones_like(x))
        for function in (fixed.energy, fixed.scale):
            with self.assertRaises(ValueError):
                function()

    def test_overlaps_count_once(self):
        index = np.array([[0,1,2],[2,3,4]])
        x = self.x[index]
        self.assertTrue(np.array_equal(run.unique(x,index),self.x[:5]))
        x[1,0,1] += 1
        with self.assertRaises(ValueError):
            run.unique(x,index)

    def test_production_reads_only_selected_visual_arrays(self):
        with TemporaryDirectory() as root:
            file = Path(root)/"input.npz"
            sample = {"frames":np.arange(2), "starts":np.arange(2), "z":self.x}
            signs = {k:run.digest(v) for k,v in sample.items()}
            # Loading either unused entry with allow_pickle=False raises.
            np.savez(file, **sample, raw=np.array([object()]), mask=np.array([object()]))
            data = run.selected(file, signs, ("starts","frames","z"))
            self.assertEqual(set(data),set(sample))
            with self.assertRaises(ValueError):
                run.selected(file, signs, ("starts","frames","z","raw"))
            signs["z"] = "stale"
            with self.assertRaises(ValueError):
                run.selected(file, signs, ("starts","frames","z"))

    def test_durable_before_merge(self):
        episodes = np.r_[np.arange(558)%80, np.arange(80,136)]
        table = dict(raw=np.tile(self.x[:1],(len(episodes),11,1)),
                     starts=np.column_stack((episodes,episodes*0)),
                     frames=np.arange(len(episodes)*11).reshape(-1,11))
        table["raw"][:558,0] += 1.
        saved = {}
        def commit(e, r):
            self.assertNotIn(e,saved)
            saved[e] = r
            if e==80:
                table["raw"][r["ids"]] *= 17.
        with patch.object(run,"retrieve",return_value=np.zeros((4,3,5),int)):
            first,last = run.stream(table, "cpu", commit)
        self.assertEqual(len(saved),14)
        self.assertTrue(np.array_equal(saved[80]["center"],first["center"]))
        self.assertFalse(np.array_equal(saved[84]["center"],first["center"]))
        self.assertEqual(int(last["n"][0]),len(episodes)*11)
        self.assertEqual(int(saved[132]["n"][0]),(len(episodes)-4)*11)

    def test_nearest_ties_and_translation(self):
        support = self.rng.normal(size=(558,11,8))
        query = self.rng.normal(size=(5,11,8))
        a = run.retrieve(support,query)
        self.assertTrue(np.array_equal(a,run.retrieve(support*2-3.,query*2-3.)))
        self.assertTrue(np.array_equal(a,check.camera.matches(np.concatenate([support,query]))))
        self.assertTrue((run.retrieve(support*0,query)==np.arange(5)).all())

    def test_distinguish_variance_and_axis_loadings(self):
        x = np.zeros((40,192))
        x[:10,64],x[10:20,64] = 3.,-3.
        x[20:30,1],x[30:,1] = 1.,-1.
        data = check.loadings(x)
        self.assertAlmostEqual(data["total"]["dc"][1],.9,places=13)
        self.assertAlmostEqual(data["leading"]["dc"][1],1.,places=13)

    def test_online_no_independent_episode_ci(self):
        v = np.ones((56,3))
        rows = {k:{run.PRIMARY:v} for pair in check.PAIRS for k in pair}
        summary = check.paired(rows,np.arange(14))
        self.assertEqual(summary["online_minus_support"]["batch_delta"], [0.]*14)
        self.assertNotIn("conditional_interval",summary["online_minus_support"])
        self.assertEqual(summary["support_z_minus_z"]["conditional_interval"],[0.,0.])


if __name__=="__main__":
    unittest.main()

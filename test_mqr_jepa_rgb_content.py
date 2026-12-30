"""Matched RGB probes, energy, action controls and prediction timing without external data."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_rgb_content as score

run = score.run


class RGBContentTests(unittest.TestCase):
    def test_second_pass_must_match_before_reading_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"receipts.json"
            first = {"record":[1,2]}
            run.seal(path,first,False)
            with self.assertRaisesRegex(ValueError,"second pass"):
                run.verified(path)
            with self.assertRaisesRegex(ValueError,"Changed record"):
                run.seal(path,{"record":[1,3]},True)
            self.assertFalse(path.with_suffix(".verified.json").exists())
            run.seal(path,first,True)
            self.assertEqual(run.verified(path),first)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError,"second pass"):
                run.verified(path)

    def setUp(self):
        self.rng = np.random.default_rng(57643)
        self.action = self.rng.normal(size=(10,8,10)).astype(np.float32)
        self.scaler = dict(mean=[1.,-3.],std=[2.,1.5])

    def test_matching_uses_the_entire_source_axis(self):
        values = run.commands(self.action,self.scaler)
        np.testing.assert_array_equal(values["keep"],self.action[:,:7])
        np.testing.assert_array_equal(values["mismatch"][0],self.action[-1,:7])
        np.testing.assert_array_equal(values["mismatch"][1:],self.action[:-1,:7])
        np.testing.assert_array_equal(values["neutral"],np.tile([-.5,2.],(10,7,5)))
        with self.assertRaisesRegex(ValueError,"action"):
            run.commands(self.action[:1],self.scaler)

    def test_holding_and_measurement_on_constant_signal(self):
        x = np.ones((3,7,192))
        s = score.health(x)
        self.assertEqual(s["full"]["raw_rms"],1.)
        self.assertEqual(s["full"]["centered_rms"],0.)
        self.assertEqual(s["motion"]["rank"],0.)
        self.assertFalse(any(v.any() for v in score.metric.retrieval(x,x)))

    def test_energy_ratio_and_rank_are_separate(self):
        x = self.rng.normal(size=(15,8,12))
        a,b,c = [score.scale(v) for v in (x,x*1.e-4,x+20.)]
        self.assertAlmostEqual(a["rank"],b["rank"])
        self.assertAlmostEqual(a["rank"],c["rank"])
        self.assertAlmostEqual(a["centered_rms"]*1.e-4,b["centered_rms"])
        self.assertLess(c["centered_fraction"],a["centered_fraction"]*.01)

    def test_physical_coordinates_use_one_common_normalization(self):
        x = self.rng.normal(size=(12,8,8))
        y = self.rng.normal(size=(10,8,8))
        a = dict(probe=self.rng.normal(size=(12,8,10)),evaluation=self.action.copy())
        before = score.controls(x,y,a)
        a["evaluation"][:,3:] += 1.
        after = score.controls(x,y,a)
        mu,std = x.mean((0,1)),x.std((0,1))
        expected = np.square((y-mu)/std)
        np.testing.assert_allclose(score.combined(before["mean"]),expected[:,:,2:6].mean(2))
        for k in score.FIELDS:
            np.testing.assert_array_equal(before["command"][k][:,:3],after["command"][k][:,:3])
            self.assertFalse(np.array_equal(before["command"][k][:,3:],after["command"][k][:,3:]))

    def test_temporal_interventions_preserve_their_prefix(self):
        z = self.rng.normal(size=(10,7,192)).astype(np.float32)
        d = {k:z.copy() for k in (*run.ARMS,*run.MEMORY)}
        d["reset"][:,1:]+=1.
        d["swap"][:,2:]+=1.
        run.behavior(d,10,True)
        d["swap"][0,1,10] += .02
        with self.assertRaisesRegex(ValueError,"earlier"):
            run.behavior(d,10,True)

    def test_labels_do_not_refit_or_move_the_z_readout(self):
        x = self.rng.normal(size=(24,8,192))
        z = self.rng.normal(size=(10,8,192))
        probe = self.rng.normal(size=(24,8,8))
        y = self.rng.normal(size=(10,8,8))
        a = score.observed(x,z,probe,y)
        b = score.observed(x,z,probe,y+1.)
        self.assertEqual(a[-1]["probe"],b[-1]["probe"])
        same = score.predicted(z,z[:,1:],a[0],y,np.ones((10,7)))[0]
        np.testing.assert_allclose(same["geometry"],a[1]["geometry"][:,1:])
        self.assertEqual(float(same["mse"].mean()),0.)
        self.assertTrue(same["temporal"].all() and same["across"].all())

    def test_forecast_uses_fifth_block_and_all_sources(self):
        a = lambda n:self.rng.normal(size=(n,8,192)).astype(np.float32)
        data = {s+"_"+k:a(n) for s,n in zip(run.PARTS,[21,10]) for k in ("h","z")}
        for k in (*run.ARMS,*run.MEMORY):
            data[k] = data["evaluation_z"][:,1:].copy()
        data["neutral"][:,4] += 20.
        probe = self.rng.normal(size=(21,8,8))
        y = self.rng.normal(size=(10,8,8))
        _,rows,ends = score.evaluate(data,probe,y,True)
        np.testing.assert_array_equal(ends["forecast"],rows["keep_geometry"][:,4])
        np.testing.assert_array_equal(ends["image"],rows["z_geometry"].mean(1))
        self.assertGreater(ends["neutral"].mean(),ends["forecast"].mean())

    def test_causal_forecast_rejects_future_commands(self):
        class Synthetic:
            @staticmethod
            def rollout_one_step(z,a,history,n):
                advance = z[:,-1]+a[:,:1]
                return torch.cat((z,advance[:,None]),1),torch.cat((history[:,:-1],a[:,None],a[:,None]),1)
        class Leaky:
            @staticmethod
            def imagine(model,x,u,method="keep"):
                y = run.reference(model,x,u)
                if method=="keep":
                    y[:,0] += u[:,-1,:1]
                return y
        with self.assertRaisesRegex(ValueError,"Future command"):
            run.predict(Synthetic(),Leaky(),np.ones((10,192),np.float32),
                        run.commands(self.action,self.scaler),True,"cpu")


if __name__=="__main__":
    unittest.main()

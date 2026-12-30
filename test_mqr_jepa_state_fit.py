"""Data-free checks for the paired state-rotation experiment."""
import unittest
from unittest.mock import patch

import torch

from experiments import mqr_jepa_state_fit as run


class MatchedFitTests(unittest.TestCase):
    def test_all_parameters_paired(self):
        with torch.random.fork_rng(devices=[]):
            anchor = run.fit.hashes(run.old.create(0,"gru",.2,"cpu"))
            for name in run.sr.MODES:
                net = run.build(0,name,.2,"cpu")
                run.common(run.fit.hashes(net),anchor)

    def test_missing_or_mismatched_weight(self):
        anchor = dict(initial="0",input="1",rms="2")
        run.common(anchor,{**anchor,"initial":"new"})
        for change in (dict(initial="0",input="1"),{**anchor,"rms":"wrong"},{**anchor,"input":"2"}):
            with self.assertRaises(ValueError):
                run.common(change,anchor)

    def test_cpu_synthetic_updates(self):
        torch.manual_seed(24)
        n = 8
        data = run.old.Samples(torch.randn(n,5,22),torch.randn(n,5,192),torch.randn(n,5,4),
                               torch.ones(n,5,dtype=torch.bool),torch.ones(n,dtype=torch.bool),torch.randn(n,192))
        anchor = dict(initial=run.fit.hashes(run.old.create(42,"gru",1.,"cpu")))
        for mode in ("global_gru","local_ring","local_tangent","path_gru"):
            with patch.object(run.fit,"DEVICE","cpu"):
                record = run.train(42,mode,data,[torch.arange(4),torch.arange(4,8)],1.,anchor,False,True)
                self.assertEqual(len(record["trace"]),2)
                self.assertEqual(record["parameters"],35300)

    def test_no_unknown_models(self):
        with self.assertRaises(ValueError):
            run.build(777,"local_ring",1.,"cpu")
        with self.assertRaises(ValueError):
            run.build(0,"target",1.,"cpu")


if __name__=="__main__":
    unittest.main()

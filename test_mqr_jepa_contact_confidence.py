"""Independent scalar ridge fits and comparison of roll-forward schedules."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_confidence as replay
from mqr.jepa import contact_reliability as p
from test_mqr_jepa_contact_reliability import sample


class ConfidenceTests(unittest.TestCase):
    def test_refit_from_previous_rows(self):
        rng = np.random.default_rng(1842)
        for separate in (False,True):
            old,new = replay.Pairs(separate),p.Reliability("cpu",separate)
            for n in (1,9,0,4,15,7):
                x,y = rng.normal(size=(2,n,4))
                old.add(x,y)
                new.add(torch.from_numpy(x),torch.from_numpy(y))
                np.testing.assert_allclose(old.gain(),new.gain().numpy(),atol=1.e-14)

    def test_all_risk_paths_with_censored_batches(self):
        torch.manual_seed(2876)
        agents = [(p.Reader(k,"cpu"),replay.Audit(k)) for k in p.ARMS]
        for i in (0,24,22,17,24,1):
            batch = sample()
            a = {k:t.numpy() for k,t in batch._asdict().items()}
            observed = torch.arange(24)<i
            y = batch.pose+torch.randn_like(batch.pose)
            for live,test in agents:
                pending = live.submit(batch)
                log = live.observe(pending,y,observed)
                fields = {k:v.numpy() for k,v in vars(pending).items()
                          if v is not None and k in ("raw","trial","primary","challenger","deployed")}
                error = test.step(a,y.numpy(),observed.numpy(),log,fields)
                self.assertLess(error,1.e-11)

    def test_all_blends_include_early_outcomes(self):
        torch.manual_seed(186)
        for mode in p.MIXES:
            old,other = replay.Blend(mode),p.Mixer(mode,"cpu")
            for n in (4,0,1,14,24):
                x,y,t = torch.randn(3,24,4,dtype=torch.double)
                ok = torch.arange(24)<n
                blend = other.submit(x,y)
                row = other.observe(blend,t,ok)
                gap = old.step(x.numpy(),y.numpy(),t.numpy(),ok.numpy(),row,blend.value.numpy())
                self.assertLess(gap,1.e-12)

    def test_forged_votes_fail(self):
        with self.assertRaises(ValueError):
            replay.check_log(dict(following="trial"),dict(following="frozen"))
        with self.assertRaises(ValueError):
            replay.check_log(dict(gain=[.5]),dict(gain=np.full(4,.5)))


if __name__=="__main__":
    unittest.main()

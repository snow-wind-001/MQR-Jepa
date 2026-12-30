"""Offline reconstruction of every return arm, update, score and stopping condition."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_return_memory as audit
from experiments import mqr_jepa_return_memory as run


class EvaluationTest(unittest.TestCase):
    def test_empty_fit_reverts_despite_a_validation_survivor(self):
        import argparse
        from unittest.mock import patch
        from pathlib import Path

        def part(data,pilot,tag):
            n = int(tag=="validation")
            return run.Block(*([torch.ones(2)]*2),torch.ones(n),*([torch.ones(2)]*4)),run.Targets(
                torch.ones(2),torch.ones(n))
        with patch.object(run,"dataset",part),patch.object(run.direction,"move",lambda x:x), \
                patch.object(run.net,"KINDS",()):
            report = run.train_all(None,Path("."),argparse.Namespace(pilot=1))
        self.assertTrue(report["fallback"])

    def test_counterfactual_change_requires_a_different_command(self):
        y = np.zeros((3,len(audit.INDEX)),bool)
        a,b = map(audit.INDEX.index,("ring","frozen"))
        y[0,a] = y[1,b] = True
        action = np.full_like(y,5,dtype=int)
        action[:,a] = [6,7,8]
        data = dict(success=y,action=action,live=np.ones(len(y),bool),
                    from_ring=np.zeros_like(y),from_ring_effective=np.zeros_like(y))
        with self.assertRaises(ValueError):
            audit.changed_pairs(data,b)
        data["from_ring"][:2,b] = True
        data["from_ring_effective"][0,b] = True
        self.assertEqual(audit.changed_pairs(data,b),
                         dict(choice=3,sent=2,effective=1,saved=1,lost=1,net_per_change=0.))
        data["live"][2] = False
        action[2,a],action[2,b] = 5,0
        self.assertEqual(audit.changed_pairs(data,b)["choice"],2)

    def test_independent_recurrence_and_selection(self):
        torch.manual_seed(592)
        for n,d in ((1,2),(4,5),(0,2)):
            f = 4*d+12
            x = run.net.Events(torch.randn(n,5,f,dtype=torch.double),
                               torch.randn(n,5,5,5*d,dtype=torch.double))
            y = run.net.Support(torch.randn(n,5,f,dtype=torch.double),
                                torch.randn(n,7,dtype=torch.double))
            for name in run.METHODS:
                mode = name if name in run.net.KINDS else "ring"
                m = run.net.ReturnMemory(mode,d).double()
                m.standardize(torch.randn(7,5,f,dtype=torch.double))
                proposal = m(x,y,"keep" if name==mode else name)
                values = audit.infer(name,run.fit.state(m),x.base.numpy(),x.delta.numpy(),
                                     (y.issued.numpy(),y.evidence.numpy()))
                for key,v in proposal._asdict().items():
                    np.testing.assert_allclose(run.array(v),values[key],rtol=1.e-12,atol=1.e-12)
                p = torch.stack((proposal.probability,proposal.initial,proposal.probability))
                action,scores = run.net.select(p)
                index,rank = audit.decision(run.array(p))
                np.testing.assert_array_equal(run.array(action),index)
                np.testing.assert_allclose(run.array(scores),rank,atol=1.e-13)

    def test_only_common_executed_suffix_counts(self):
        cmd = np.zeros((4,10,25,2),"f")
        cmd[:,7,4,1] = 3.
        stop = np.full((4,10),50)
        stop[0,7] = 29
        stop[1,5] = 29
        stop[2,7] = 30
        stop[3,:] = 25
        x = audit.changed(dict(stop=stop,sent=cmd),np.full((4,1),7),"sent",5)
        self.assertEqual(x[:,0].tolist(),[False,False,True,False])

    def test_label_free_entry_and_history_alignment(self):
        rng = np.random.default_rng(702)
        def draw(*s):
            return rng.normal(size=s).astype("f")
        old = dict(history=draw(4,5,2),requests=draw(4,5,5,10),start=draw(4,192),goal=draw(4,192),
                   paths=draw(4,5,5,192),axis=draw(4,2),pattern=draw(4,5))
        scale = np.asarray([[1.25,.5],[.44,1.34]])
        old["commands"] = run.src.inverse_transform(old["requests"],scale)
        slots = [0,2]
        new = dict(start=draw(4,6,192),target=draw(4,6,192),paths=draw(4,10,5,192),
                   active=np.zeros((4,10),bool),requests=draw(4,10,5,10))
        new["active"][slots] = True
        signatures = tuple(run.digest(run.standard(u,scale).reshape(len(u),1,-1))
                           for u in (old["history"],old["commands"][slots,0,-5:]))
        block = run.descriptors(old,new,scale,slots,signatures)
        expected = audit.descriptors(old,new,scale)
        self.assertLess(max(audit.gap(x.numpy(),v,1.e-11,"different inputs")
                            for x,v in zip(block,expected)),1.e-12)
        # Tamper with the four hypothetical JEPA response forecasts, never the nominal ones.
        new["paths"][:,6:] = np.nan
        old["paths"][:,1:] = np.nan
        new["target"][:,:5] = np.nan
        blocked = run.descriptors(old,new,scale,slots,signatures)
        self.assertEqual(run.fingerprints(block),run.fingerprints(blocked))
        old["commands"][0,0,-1] += 1.
        with self.assertRaisesRegex(ValueError,"action history"):
            run.descriptors(old,new,scale,slots,signatures)

    def test_verified_brier(self):
        torch.manual_seed(933)
        p = torch.rand(12,5,dtype=torch.double)
        target = torch.rand(12,5)<.5
        self.assertAlmostEqual(float(run.net.loss(p,target)),audit.loss(p.numpy(),target.numpy()),places=14)

    def test_source_statistics_use_complete_denominator(self):
        y = np.zeros((12,len(audit.INDEX)),bool)
        y[:8,:] = True
        y[8:10,audit.INDEX.index("ring")] = True
        y[10,audit.INDEX.index("local")] = True
        rows = dict(success=y,weight=np.repeat(audit.TRAIN,4))
        values = audit.contrasts(*audit.effects(rows,"pusht",100))
        self.assertEqual(values["direct"]["saved"],2)
        self.assertEqual(values["direct"]["lost"],0)
        self.assertEqual(values["direct"]["p"],.5)
        self.assertAlmostEqual(values["local"]["delta"],1./12.)
        self.assertAlmostEqual(values["local_minus_direct"]["delta"],1./12.)
        rows["weight"][:] = 0
        with self.assertRaises(ValueError):
            audit.effects(rows,"pusht",100)


if __name__=="__main__":
    unittest.main()

"""Synthetic cross-panel checks. No experiment data is required."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_common_control as cc


def panel(seed: int = 915087) -> dict:
    """Each family has its own column numbers. Exactly one common native prefix is permitted."""
    rng = np.random.default_rng(seed)
    n = 9
    live = np.arange(n)>1
    prior = rng.random((n,5))>.6
    prior[:,0] = ~live
    early = np.where(prior, 9, 25).astype(np.int16)
    early[1,0] = 25
    actual = np.column_stack((prior,np.tile(~live[:,None],(1,5))))
    stop = np.where(actual,np.column_stack((early,np.repeat(early[:,:1],5,1))),50).astype(np.int16)
    actual |= rng.random((n,10))>.55
    raw = rng.random((n,5))>.5
    raw[:,0] = actual[:,0]
    raw[~live] = True
    suffix = np.where(live[:,None], np.full_like(early,50), early[:,:1])
    branches = np.stack((raw,actual[:,5:]),1)
    def choose(cols):
        choice = rng.integers(5,size=(n,cols))
        choice[:,0] = 0
        return choice
    first = choose(14)
    value = choose(len(cc.VALUE))+5
    value[:,1] = 5
    value[~live] = 5
    value[:,0] = 0
    bank = choose(len(cc.GROWTH))+5
    bank[:,:3] = value[:,[0,1,3]]
    bank[~live,1:] = 5
    depth = 1+np.arange(n)%3
    primary = bank[:,cc.GROWTH.index("grow")]
    masked = bank[:,cc.GROWTH.index("mask")]
    masked[depth==1] = primary[depth==1]
    bank[depth<=2,cc.GROWTH.index("previous")] = masked[depth<=2]
    changed = live[:,None] & (bank != primary[:,None])
    sent = np.broadcast_to(np.arange(10,dtype=np.float32)[None,:,None,None],(n,10,25,2)).copy()
    effective = np.repeat(sent.astype(np.float64),2,-1)
    content = np.stack((choose(14),choose(14)),1)
    content[~live] = 0
    camera = np.stack((choose(len(cc.CAMERA)),value[:,[1,*range(3,len(cc.VALUE))]]-5),1)
    camera[~live] = 0
    early_success = cc.selected(prior,first)
    return dict(
        finish=dict(success=actual,stop=stop,sent=sent,effective=effective),
        raw_camera=dict(success=raw,stop=suffix),
        directional=dict(available=prior,stop=early,action=first,success=early_success),
        continuation=dict(before=early_success.copy(),available=actual[:,:5],choices=first.copy(),
                          stops=cc.selected(stop[:,:5],first),success=cc.selected(actual[:,:5],first)),
        returns=dict(live=live,action=value,all_hits=actual,stops=cc.selected(stop,value),
                     success=cc.selected(actual,value)),
        raw_feedback=dict(live=live,action=camera,success=cc.selected(branches,camera)),
        content_update=dict(live=live,action=content,success=cc.selected(branches,content),oracle=branches.any(-1)),
        marker_control=dict(live=live,stop=suffix.copy(),success=raw.copy()),
        frame_growth=dict(live=live,actions=bank,success=cc.selected(actual,bank),depth=depth,
                          sent=changed.copy(),effective=changed.copy()))


class CommonTests(unittest.TestCase):
    def test_wait_for_all_before_access(self):
        with TemporaryDirectory() as tmp:
            with patch.object(cc, "read", side_effect=AssertionError("Premature read")), self.assertRaises(ValueError):
                cc.manifest(Path(tmp))

    def test_match_episode_time_and_weight(self):
        x = np.array([[3,8],[1,1],[8,9]])
        w = np.array(cc.TRAIN)
        data = dict(source=x[::-1],weight=w[::-1], label=np.array([2,1,0]))
        np.testing.assert_array_equal(cc.aligned(data,x,w)["label"],np.arange(3))
        with self.assertRaises(ValueError):
            cc.aligned(data,x,w[::-1])
        with self.assertRaises(ValueError):
            cc.aligned(data,x+1,w)
        wrong = x.copy()
        wrong[1,0] = wrong[0,0]
        with self.assertRaises(ValueError):
            cc.aligned(data,wrong,w)

    def test_agreement_at_time_limit_and_camera_attribution(self):
        data = cc.reconcile(panel())
        summary = cc.summarize(data)
        self.assertEqual(summary["live"],7)
        self.assertEqual(summary["raw"]["direct"],summary["first"]["direct"])
        self.assertEqual(summary["net"][2],sum(summary["local"]["value_net_parts"]))
        self.assertEqual(summary["net"][3],sum(summary["raw"]["content_net_parts"]))
        self.assertEqual(summary["net"][1],sum(summary["raw"]["value_net_parts"]))
        self.assertEqual(summary["steps25"][0],2)
        self.assertEqual(sum(k["n"] for k in summary["levels"].values()),7)

    def test_corrupt_each_alignment(self):
        for label in cc.TABLES:
            x = panel()
            # Only the Direct column of the independently generated marker menu is shared.
            x[label]["success"][3,0 if label=="marker_control" else 1] ^= True
            with self.assertRaises(ValueError, msg=label):
                cc.reconcile(x)
        x = panel()
        x["raw_camera"]["stop"][1,1] = 26
        with self.assertRaises(ValueError):
            cc.reconcile(x)
        x = panel()
        x["returns"]["action"][3,1] = -1
        with self.assertRaises(ValueError):
            cc.reconcile(x)

    def test_separate_selection_from_request_and_effective_change(self):
        x = panel()
        g = x["frame_growth"]
        # Retain distinct requests but make the entire effective input identical.
        x["finish"]["effective"].fill(0)
        g["effective"].fill(False)
        data = cc.reconcile(x)
        stats = cc.summarize(data)
        self.assertEqual(stats["levels"]["1"]["grow_vs"]["mask"]["chosen"],0)
        self.assertGreater(sum(k["grow_vs"]["one"]["sent"] for k in stats["levels"].values()),0)
        self.assertFalse(any(k["grow_vs"]["one"]["effective"] for k in stats["levels"].values()))
        for field in ("sent","effective"):
            x = panel()
            x["frame_growth"][field][0,0] ^= True
            with self.assertRaises(ValueError):
                cc.reconcile(x)
        x = panel()
        x["frame_growth"]["actions"][0,cc.GROWTH.index("mask")] = 6
        with self.assertRaises(ValueError):
            cc.reconcile(x)

    def test_only_jointly_issued_suffix_counts(self):
        x = panel()
        y,g = x["finish"],x["frame_growth"]
        live = g["live"]
        y["stop"][live] = 26
        g["success"][live] = True
        y["sent"][:,:,0] = 0
        y["effective"][:,:,0] = 0
        for field in ("sent","effective"):
            g[field].fill(False)
        log = cc.issued(y,g,live)
        self.assertTrue(log["chosen"].any())
        self.assertFalse(log["sent"].any())
        self.assertFalse(log["effective"].any())
        g["success"][2,0] = False
        with self.assertRaises(ValueError):
            cc.issued(y,g,live)

    def test_record_linkage_in_both_camera_modes(self):
        records = dict(continuation=dict(spec=dict(first="a",finish="b")),
                       raw_feedback=dict(reference="c",raw="d"),
                       content_update=dict(physical=dict(local="b",raw="d")))
        cc.bind_endpoints(records,"a","c","b","d")
        for i in range(4):
            wrong = list("acbd")
            wrong[i] = "x"
            with self.assertRaises(ValueError):
                cc.bind_endpoints(records,*wrong)

    def test_ceiling_is_an_action_opportunity_not_a_policy(self):
        x = np.array([[0,1,0,0,0],[0,0,0,0,0],[1,1,1,1,1],[1,0,1,0,0]],bool)
        r = cc.reachability(x,dict(model=x[:,1]))
        self.assertEqual((r["direct"],r["attainable"],r["at_risk"],r["rescuable"]), (2,3,1,1))
        self.assertEqual(r["policies"]["model"]["net"],0)
        self.assertEqual(r["policies"]["model"]["missed"],0)
        with self.assertRaises(ValueError):
            cc.reachability(x,dict(model=np.ones(4,bool)))

    def test_exact_flips_and_correction(self):
        row = cc.reconcile(panel())
        weights = np.repeat(cc.TRAIN,3)
        groups = {k:(row,weights) for k in cc.TASKS}
        table = cc.inference(groups,256)
        net = cc.effects(row)
        for j,name in enumerate(cc.CONTRASTS):
            r = table[name]
            self.assertEqual(r["net"],len(cc.TASKS)*int(net[:,j].sum()))
            self.assertEqual(sum(r["tasks"]),r["net"])
            self.assertEqual(sum(r["weights"]),r["net"])
            self.assertLessEqual(r["p"],r["holm"])
            self.assertLessEqual(r["holm"],1.)
            n = r["saved"]+r["lost"]
            if n<=12:
                total = sum(abs(sum(z))>=abs(r["net"]) for z in product((-1,1),repeat=n))
                self.assertEqual(total/(1<<n),r["p"])
        self.assertEqual(table,cc.inference(groups,256))

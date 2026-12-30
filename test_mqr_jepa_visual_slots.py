"""Causal, replay, geometry and admission checks without downloaded artifacts."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.mqr_jepa_real_stream_features import prefix_stats
from mqr.jepa.intact_ring import PathMemory
from mqr.jepa.visual_routing import ScaledBank, next_distance
from mqr.jepa.visual_reuse import ReuseBank
from mqr.jepa.visual_slots import ReadoutSlot, VisualBank, WindowFeatures, history, unit


class VisualSlotTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(73)
        self.a, self.b = np.eye(6)[:2]

    def obs(self, x, n=3):
        past = np.broadcast_to(x, (n,6,len(x))).copy()
        return WindowFeatures.from_history(past, past[:,1:]*0, past[:,1:]*.8)

    def test_history_and_swapped_memory_match_the_actual_ring(self):
        x = self.rng.standard_normal((5,4,6))
        scale = np.sqrt((x*x).sum(-1).mean(1,keepdims=True))
        outcome = history(x)
        for i, mode in enumerate(("path_ring","path_swap","path_sum","path_last")):
            path = PathMemory.start(torch.zeros(5,6,dtype=torch.float64),
                                    torch.from_numpy(2*scale*self.a),4)
            for j in range(4):
                path.write_block(torch.from_numpy(x[:,j]),mode,j,4)
            np.testing.assert_allclose(outcome[i], scale*unit(path.h.numpy()), atol=1e-12)
        self.assertGreater(np.linalg.norm(outcome[0]-outcome[1]),1e-3)
        for a in history(np.zeros_like(x)):
            self.assertFalse(a.any())

    def test_warm_action_normalization_deduplicates_and_excludes_later_episodes(self):
        ids = np.array([[i,0] for i in range(9)] + [[0,25]])
        starts = ids[:,0]*100+ids[:,1]
        rows = starts[:,None]+np.arange(0,51,5)
        actions = self.rng.standard_normal((950,2))
        raw = actions[starts[:,None]+np.arange(50)]
        stats,n = prefix_stats(ids,rows,raw)
        self.assertEqual(n,8*50+25)
        raw[8] = 1000
        np.testing.assert_array_equal(prefix_stats(ids,rows,raw)[0],stats)
        raw[-1,0] += 1
        with self.assertRaises(ValueError):
            prefix_stats(ids,rows,raw)

    def test_wake_uses_unmodified_readout_before_receiving_current_target(self):
        for cls in (VisualBank,ScaledBank,ReuseBank):
            with self.subTest(bank=cls.__name__):
                bank = cls(6)
                fixed = cls(6,reserve=True)
                original = None
                for i,x in enumerate([self.a]*8+[self.b]*6+[self.a]):
                    obs = self.obs(x)
                    p,t = bank.submit(obs)
                    r,u = fixed.submit(obs)
                    for k in p:
                        np.testing.assert_array_equal(p[k],r[k])
                    self.assertEqual(t["index"],u["index"])
                    if i==8:
                        original = t["before"]
                    if i==14:
                        self.assertEqual(t["index"],0)
                        self.assertEqual(t["previous_index"],1)
                        self.assertEqual(t["before"],original)
                        np.testing.assert_array_equal(p["selected"], np.broadcast_to(2*x,(3,3,6)))
                        self.assertGreater(np.linalg.norm(p["carry"]-p["selected"]),1.)
                    y = np.broadcast_to(2*x,(3,3,6))
                    a,b = bank.observe(y),fixed.observe(y)
                    self.assertEqual(a["states"],b["states"])
                    if i==11:
                        self.assertTrue(a["admission"]["accepted"])
                        self.assertEqual(len(a["states"]),2)
                    self.assertLess(a["bytes_after"],b["bytes_after"])

    def test_novelty_without_predicted_gain_is_rejected(self):
        bank = VisualBank(6, reserve=True)
        for x in [self.a]*8+[self.b]*4:
            bank.submit(self.obs(x))
            result = bank.observe(np.zeros((3,3,6)))
        self.assertFalse(result["admission"]["accepted"])
        self.assertEqual(len(bank.slots),1)
        self.assertEqual(len(bank.spare),3)
        self.assertEqual(bank.slots[0].count,8)
        self.assertTrue(all(slot.count==0 for slot in bank.spare))

    def test_returning_readout_uses_no_other_window_or_target(self):
        a = self.rng.standard_normal((4,6,6))
        b,c = (self.rng.standard_normal((4,5,6)) for _ in range(2))
        o = WindowFeatures.from_history(a,b,c)
        one = WindowFeatures.from_history(a[:1],b[:1],c[:1])
        bank = ReuseBank(6)
        x,_ = bank.submit(o)
        with self.assertRaises(RuntimeError):
            bank.submit(o)
        with self.assertRaises(ValueError):
            bank.observe(np.zeros((1,3,6)))
        with self.assertRaises(ValueError):
            WindowFeatures.from_history(np.zeros((4,7,6)),b,c)
        x["ring"][:] = -20
        bank.observe(self.rng.standard_normal((4,3,6)))
        with self.assertRaises(RuntimeError):
            bank.observe(np.zeros((4,3,6)))
        slot = bank.slots[0]
        full = slot.predict(o)
        before = slot.fingerprint()
        for k,v in slot.predict(one).items():
            np.testing.assert_allclose(v, full[k][:1], atol=1e-10)
        self.assertEqual(before,slot.fingerprint())

    def test_variance_radius_and_order_gate_need_sufficient_history(self):
        self.assertAlmostEqual(next_distance(self.a,np.zeros_like(self.a),4),.6)
        with self.assertRaises(ValueError):
            next_distance(self.a,self.b,1)
        slot = ReadoutSlot(6,6)
        for _ in range(7):
            slot.losses.append(np.stack([np.ones(3),np.full(3,.8)]))
        self.assertFalse(slot.enabled)
        slot.losses.append(np.stack([np.ones(3),np.full(3,.8)]))
        self.assertTrue(slot.enabled)
        slot.losses.append(np.stack([np.ones(3),np.array([.8,.8,4.])]))
        self.assertFalse(slot.enabled)

    def test_uncovered_inference_can_change_while_known_readouts_stay_frozen(self):
        bank = ReuseBank(6)
        for x in [self.a]*8+[self.b]*5:
            bank.submit(self.obs(x))
            bank.observe(np.broadcast_to(x,(3,3,6)))
        self.assertEqual(bank.active,1)
        snap = [k.fingerprint() for k in bank.slots]
        changed = unit(self.a+np.eye(6)[2])
        _,t = bank.submit(self.obs(changed))
        self.assertTrue(t["novel"])
        self.assertEqual(t["rule"],"uncovered_nearest")
        self.assertEqual(t["index"],0)
        self.assertEqual(bank.observe(np.zeros((3,3,6)))["states"],snap)


if __name__=="__main__":
    unittest.main()

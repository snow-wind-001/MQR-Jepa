"""No simulator or data required for the developmental screening checks."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_intact_appearance as app
from analysis import mqr_jepa_intact_recovery as rec
from analysis import mqr_jepa_intact_timing as timing
from analysis.mqr_jepa_intact_opportunity import unique_actions
from analysis.mqr_jepa_intact_screen_audit import consumed, fresh


class ScreenTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(30675)
        first = rng.normal(size=(7,6))
        first[0] = 0.
        first[1] = 1.
        second = np.zeros_like(first)
        second[1] = 1.
        self.x = rec.Inputs(first,second,rng.normal(size=(25,2)),rng.normal(size=(25,2)))
        rgb = np.zeros((3,20,20,3),np.uint8)
        for i,x in enumerate((1,6,11)):
            rgb[i,3:6,x:x+3,1] = 200
        self.views = tuple(rgb)
        self.info = app.measured_direction(tuple(map(app.moments,self.views)),self.x.a)
        self.info["local_fraction"] = timing.region_energy(self.views,self.info["channel"])

    def test_gates_and_no_forecast_stall(self):
        self.assertEqual(rec.progress(self.x),(True,True))
        a,log = rec.recover(self.x,"ring",.5)
        self.assertTrue(log["active"])
        self.assertFalse(np.array_equal(a,self.x.b))
        self.x.second[-1] = self.x.second[1]
        self.assertEqual(rec.progress(self.x),(True,False))
        a,log = rec.recover(self.x,"ring",.5)
        self.assertFalse(log["active"])
        self.assertTrue(np.array_equal(a,self.x.b))
        self.assertTrue(rec.recover(self.x,"no_forecast_gate",.5)[1]["active"])
        self.assertFalse(app.control(self.x,self.info,"ring",1.)[1]["active"])
        self.assertTrue(timing.exposure(self.x,self.info,"image")[0])

    def test_no_displacement_or_excitation(self):
        flat = np.ones((8,8,3),np.uint8)*33
        empty = app.measured_direction(tuple(map(app.moments,[flat]*3)),self.x.a)
        self.assertFalse(empty["reliable"])
        for mode in ("ring","image","observed","endpoint"):
            cmd,facts = timing.corrected(self.x,empty,0,mode)
            self.assertTrue(np.array_equal(cmd,self.x.b))
            self.assertFalse(facts["active"])
        self.x.a[:] = 0.
        for mode in rec.MODES:
            cmd,facts = rec.recover(self.x,mode,.5)
            self.assertFalse(facts["active"])
            self.assertTrue(np.array_equal(cmd,self.x.b))

    def test_color_permutation_and_prefix(self):
        self.assertEqual(self.info["channel"],1)
        self.assertTrue(self.info["reliable"])
        color = app.measured_direction(tuple(app.moments(x[:,:,[1,0,2]]) for x in self.views),self.x.a)
        self.assertEqual(color["channel"],0)
        np.testing.assert_allclose(color["target"],self.info["target"])
        for n in (0,5,10):
            candidate,opts = timing.corrected(self.x,self.info,n,"image")
            self.assertTrue(opts["active"])
            np.testing.assert_array_equal(candidate[:n],self.x.b[:n])
            self.assertTrue(consumed(self.x.b,candidate,True,50,50))
            if n:
                self.assertFalse(consumed(self.x.b,candidate,True,25+n,50))
        with self.assertRaises(ValueError):
            timing.corrected(self.x,self.info,3,"image")

    def test_count_only_delivered_single_precision_actions(self):
        a = np.full((25,2),.125,np.float32)
        b = a.astype(float)+1e-12
        b[8:] += 1e-4
        self.assertFalse(consumed(a,b,True,33,50))
        self.assertFalse(consumed(a,b,True,50,33))
        self.assertFalse(consumed(a,b,False,50,50))
        self.assertTrue(consumed(a,b,True,34,34))
        with self.assertRaises(ValueError):
            consumed(a,b,True,25,50)

    def test_deduplicate_before_expanding_weights(self):
        seen = set()
        self.assertEqual(fresh([[1,2],[2,3],[3,9]],seen),[0,1,2])
        self.assertEqual(fresh([[3,0],[6,0],[1,12]],seen),[1])
        self.assertEqual(seen,{1,2,3,6})
        with self.assertRaises(ValueError):
            fresh([[4,0],[4,10]],seen)
        plans = np.ones((5,25,2),dtype=np.float32)
        plans[1::2,-1,0] = 0.
        self.assertEqual(unique_actions(plans),([0,1],[0,1,0,1,0]))


if __name__ == "__main__":
    unittest.main()

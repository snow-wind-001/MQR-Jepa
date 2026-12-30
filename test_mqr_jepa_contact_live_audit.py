"""Censoring, policy grouping and dependence-aware outcome accounting."""
import unittest

import numpy as np

from analysis import mqr_jepa_contact_live as m


class Accounting(unittest.TestCase):
    def test_physical_group_has_one_identity(self):
        u = np.zeros((3,25,2),np.float32)
        plans = {k:dict(issued=u.copy()) for k in m.run.NAMES[2:]}
        entries = {"direct":dict(members=list(m.run.NAMES))}
        m.partition(u,plans,entries)
        plans["grow"]["issued"][2,0,1] = -0.
        with self.assertRaises(ValueError):
            m.partition(u,plans,entries)
        entries["direct"]["members"].remove("grow")
        entries["grow"] = dict(members=["grow"])
        m.partition(u,plans,entries)

    def test_only_live_differences(self):
        before = dict(stops=np.array([12,50]),sent=np.zeros((2,50,2)),success=np.array([1,0]))
        after = dict(stops=np.array([12,31]),sent=before["sent"].copy(),success=np.array([1,1]))
        after["sent"][0,12] = 2.
        after["sent"][1,25] = 1.
        arms = dict(direct=before,grow=after,local_ring=before)
        rows = m.episode_rows(dict(weight=0,draw=7),[(1,2),(3,4)],arms)
        self.assertEqual(rows[0]["arms"]["grow"]["first"]["direct"],0)
        self.assertEqual(rows[1]["arms"]["grow"]["first"]["direct"],26)
        after["sent"][1,25] = 0.
        with self.assertRaises(ValueError):
            m.episode_rows(dict(weight=0,draw=7),[(1,2),(3,4)],arms)

    def test_no_independent_intervals_for_streams(self):
        x = np.array([[1,0],[1,1],[0,1]])
        y = np.array([[0,1],[1,0],[0,1]])
        first = (x!=y).astype(int)
        pair = m.compare(x,y,first,False)
        self.assertEqual([pair[k] for k in ("saved","lost","net","changed")],[2,1,1,3])
        self.assertNotIn("fixed_weight_contrast",pair)
        self.assertEqual(m.compare(x,y,first,True)["fixed_weight_contrast"]["n"],2)
        with self.assertRaises(ValueError):
            m.compare(x,y,first*0,False)

    def test_no_fabricated_activation_or_missing_batch(self):
        rows = [dict(stats={k:dict(batch=i,valid=2,created=i==1,active=i>=4,bytes=42)
                          for k in m.run.online.ARMS},
                     diagnostics={k:dict(n=2,sse=.2) for k in m.run.online.ARMS}) for i in range(1,7)]
        score = m.growth(rows)["grow"]
        self.assertEqual((score["active"],score["created"],score["valid"]),([4,5,6],[1],12))
        self.assertAlmostEqual(score["survivor_mse"],.025)
        for wrong in (rows[:-1],rows[::-1]):
            with self.assertRaises(ValueError):
                m.growth(wrong)


if __name__=="__main__":
    unittest.main()

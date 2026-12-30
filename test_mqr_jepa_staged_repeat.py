"""No control or source substitutions in the paired staged replication."""
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import mqr_jepa_staged_repeat as r


class RepeatTests(unittest.TestCase):
    def test_all_pairs(self):
        found = {}
        for prefix in r.stage.PREFIXES:
            for name,enabled in r.branch_names(prefix).items():
                self.assertNotIn(name,found)
                found[name] = prefix,enabled
        self.assertEqual(found,r.ARMS)
        self.assertEqual(len(found),13)
        self.assertEqual({k for k,(name,x) in found.items() if not x},{"frozen",r.FIRST})
        self.assertEqual(r.ARMS[r.NO_RING],("adjoint_frozen",True))
        self.assertEqual(r.ARMS[r.PRIMARY],(r.FIRST,True))
        self.assertEqual(len(r.WORLD),4)
        with self.assertRaises(ValueError):
            r.branch_names("unknown")

    def test_separate_control_sources(self):
        for group in ("novel","published","pilot"):
            b = r.Batch(None,(),None,dict(group=group),{},42,32501)
            self.assertEqual(b.folder,r.CACHE/group/"s42-e32501")
            self.assertEqual(b.record,(r.CACHE if group=="pilot" else r.OUT)/group/"s42-e32501.json")
        self.assertFalse(r.OUT.is_relative_to(r.old.OUT))

    def test_changed_membership_is_rejected(self):
        scale = np.asarray([[0.,0.],[.2,.2]])
        b = SimpleNamespace(fact=dict(action_statistics_sha256=r.digest(scale),starts=[[1,2]]),weight=0,draw=42)
        case = dict(draw=42,weight=0,scale=scale.tolist(),limit=.1,origins=[[1,2]],
                    arms=dict.fromkeys(r.ARMS),prefixes=dict.fromkeys(r.stage.PREFIXES))
        with self.assertRaises(ValueError):
            r.matching(case,b,{})
        case["limit"] = .2
        del case["arms"]["cut_late"]
        with self.assertRaises(ValueError):
            r.matching(case,b,{})


if __name__ == "__main__":
    unittest.main()

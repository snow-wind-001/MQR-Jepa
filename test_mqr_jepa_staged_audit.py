"""Do not confuse motion changes, first hits, and a positive interaction."""
import unittest

import numpy as np

from analysis import mqr_jepa_staged_control as audit


class StagedAuditTests(unittest.TestCase):
    def test_net_sign(self):
        a = np.array([[1,0],[1,0],[1,0]],bool)
        b = np.array([[0,0],[0,1],[1,0]],bool)
        result = audit.paired(a,b)
        self.assertEqual([result[k] for k in ("saved","lost","net")],[2,1,1])
        self.assertAlmostEqual(result["effect"]["mean"],1/6)

    def test_reject_fake_success(self):
        a = np.zeros((3,10))
        a[2,0] = .75
        with self.assertRaises(ValueError):
            audit.paired(a,a)

    def test_gate_conditions(self):
        scores = {p:dict(primary_minus={k:dict(net=1) for k in audit.run.METHODS})
                  for p in audit.run.physical.PANELS}
        self.assertTrue(all(audit.goals(scores).values()))
        scores["replication"]["primary_minus"]["adjoint_reset_late"]["net"] = 0
        self.assertEqual(audit.goals(scores),dict(combined=True,ordered=False,alternatives=True))
        scores["validation"]["primary_minus"]["frozen_late"]["net"] = -2
        self.assertFalse(audit.goals(scores)["combined"])

    def test_prior_signatures_must_match(self):
        head = {k:"nominal" for k in audit.run.METHODS}
        data = dict(origins=[],scale=[],limit=.2,initial={"x":"a"},arms=head,
                    prefixes={k:dict(after={"slots":"b"}) for k in audit.run.PREFIXES})
        old = dict(origins=[],scale=[],limit=.2,first={"x":"a"},groups={"off":dict(arrays={"slots":"b"})},
                   arms=dict(frozen="nominal",late_second="nominal"))
        audit.cross_check(data,old)
        old["arms"]["late_second"] = "different"
        with self.assertRaises(ValueError):
            audit.cross_check(data,old)


if __name__=="__main__":
    unittest.main()

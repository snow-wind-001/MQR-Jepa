"""Separate submitted outputs, actual changes and last-batch decisions."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_reliability as audit
from test_mqr_jepa_contact_reliability import sample


class ReportingTests(unittest.TestCase):
    def test_final_admission_is_not_deployment(self):
        logs = [dict(test=dict(batch=i,selected="frozen",gain=[0.]*4,following="trial" if i==6 else "frozen",
                              created=i==1,bytes=8)) for i in range(1,7)]
        outputs = [dict(test=np.ones((2,4)),frozen=np.ones((2,4))) for _ in logs]
        data = audit.exposure(logs,outputs,"test")
        self.assertEqual((data["next"],data["trial"],data["created"]),("trial",[],[1]))
        self.assertFalse(any(data["changed"]))
        outputs[4]["test"][0,1] += .2
        self.assertEqual(audit.exposure(logs,outputs,"test")["changed"],[0,0,0,0,1,0])
        with self.assertRaises(ValueError):
            audit.exposure(logs[::-1],outputs,"test")

    def test_all_policies_one_batch_with_no_future_labels(self):
        torch.manual_seed(409)
        fit = audit.run.create("cpu")
        checkers = {k:audit.replay.Audit(k) for k in audit.run.policy.ARMS}
        checkers.update({k:audit.replay.Blend(kind) for k,(_,kind) in audit.run.BLENDS.items()})
        for i in range(3):
            x = sample(7)
            other = {k:torch.randn_like(x.pose) for k in audit.run.STUDIES}
            targets = torch.randn_like(x.pose)
            flags = torch.ones(len(targets),dtype=torch.bool)
            proposals,records = audit.run.submit(fit,x,other)
            log = {k:v.observe(proposals[k],targets,flags) for k,v in fit.items()}
            err = audit.check_batch(checkers,records,log,{k:t.numpy() for k,t in x._asdict().items()},
                                    {k:v.numpy() for k,v in other.items()},targets.numpy(),flags.numpy())
            self.assertLess(err,1.e-11)

    def test_wrong_recipient_rejected(self):
        with self.assertRaises(ValueError):
            audit.check_batch({}, {}, {}, {}, {}, np.zeros((0,4)), np.zeros(0,bool))


if __name__=="__main__":
    unittest.main()

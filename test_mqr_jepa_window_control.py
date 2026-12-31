"""Causal boundaries and deployment criteria of the residual controller."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_window_control as audit
from experiments import mqr_jepa_window_control as run


class ClosedLoopTests(unittest.TestCase):
    def test_only_own_cost_for_declared_control(self):
        self.assertEqual(len(set(run.NAMES)),14)
        for k in run.NAMES:
            name, cost = run.lineage(k)
            self.assertIn(name,run.dev.MODES)
            self.assertEqual(cost=="window",k=="window_native")
        with self.assertRaises(ValueError):
            run.lineage("visible")

    def test_visible_in_replan_rejected(self):
        past = run.mem.Prefix(torch.ones(4,12,192),torch.ones(4,11,5,2))
        rows = np.array([0,2],np.int64)
        u = np.zeros((2,5,5,2),np.float32)
        blank = torch.full((1,192),3.)
        sensor = blank.repeat(2,5,1)
        valid = run.extend(past,rows,u,sensor,blank)
        self.assertEqual(valid.blocks.shape,(2,16,5,2))
        self.assertTrue(torch.equal(valid.blocks[:,:11],past.blocks[rows]))
        self.assertFalse(valid.blocks[:,11:].any())
        sensor[-1,1,3] = 2.
        with self.assertRaises(ValueError):
            run.extend(past,rows,u,sensor,blank)
        with self.assertRaises(ValueError):
            run.extend(past,rows[::-1],u,blank.repeat(2,5,1),blank)

    def test_gate_requires_every_seed_and_comparison(self):
        c = {k:dict(weights=[1,2,3],holm=.01) for k in run.PRIMARY}
        self.assertTrue(audit.qualify(200,c))
        self.assertFalse(audit.qualify(40,c))
        c["base"]["weights"][0] = 0
        self.assertFalse(audit.qualify(200,c))
        c["base"]["weights"][0] = 1
        c["window_native"]["holm"] = .05
        self.assertFalse(audit.qualify(200,c))


if __name__=="__main__":
    unittest.main()

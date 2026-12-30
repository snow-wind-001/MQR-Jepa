"""Independent recovery, causal interventions and source pairing for state rotations."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_state_predictions as audit
from experiments import mqr_jepa_state_predictions as exp


class StatePredictionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(185)
        self.models = {m:exp.sr.StateRotation(m,.7).double().eval() for m in exp.sr.MODES}
        with torch.no_grad():
            for model in self.models.values():
                model.output.weight.normal_(std=.07)
        self.params = {m:exp.fit.state(v) for m,v in self.models.items()}
        self.p = torch.randn(10,5,22,dtype=torch.float64)
        self.d = torch.randn(10,5,192,dtype=torch.float64)
        self.ok = torch.ones(10,dtype=torch.bool)
        self.initial = np.zeros((10,2,9))
        self.initial[:,:,7:] = 1.
        self.initial[:,1,4] = 1.
        self.x = dict(geometry=self.p.numpy(),increments=self.d.numpy(),initial=self.initial)

    def test_numpy_all_methods(self):
        values = exp.propose(self.models,self.p,self.d,self.ok)
        estimates,errors = audit.verify_submission(values,self.x,self.params)
        self.assertEqual(len(estimates),len(exp.MODES)+1)
        self.assertLess(max(e["pose"] for e in errors.values()),1.e-12)
        self.assertLess(max(e["states"] for e in errors.values()),1.e-12)

    def test_future_history_is_invisible(self):
        a = exp.propose(self.models,self.p,self.d,self.ok)
        d = self.d.clone()
        d[:,3:] = -2.
        b = exp.propose(self.models,self.p,d,self.ok)
        for k in exp.MODES:
            self.assertTrue(np.array_equal(a[k+"_pose"][:,:3],b[k+"_pose"][:,:3]))
        self.assertFalse(np.array_equal(a["local_ring_pose"],b["local_ring_pose"]))

    def test_measurement_drift_rejected(self):
        values = exp.propose(self.models,self.p,self.d,self.ok)
        values["local_tangent_states"][0,1,2] += .01
        with self.assertRaises(ValueError):
            audit.verify_submission(values,self.x,self.params)

    def test_unrecognized_visibility(self):
        values = exp.propose(self.models,self.p,self.d,self.ok)
        values["valid"][1] = False
        with self.assertRaises(ValueError):
            audit.verify_submission(values,self.x,self.params)

    def test_independent_starts_only(self):
        with self.assertRaises(ValueError):
            exp.path(0,"future")
        with self.assertRaises(ValueError):
            exp.propose({},self.p,self.d,self.ok)


if __name__ == "__main__":
    unittest.main()

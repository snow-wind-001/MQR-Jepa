import unittest

import numpy as np
import torch

from analysis import mqr_jepa_object_fit as audit


class TestTrainingAudit(unittest.TestCase):
    def test_training_shuffle_and_tail(self):
        mask = np.ones(522,dtype=bool)
        mask[::109] = False
        plan = audit.expected_order(mask,42)
        actual = audit.study.batches(torch.as_tensor(mask),torch.ones(522,5,dtype=torch.bool),42,False)
        self.assertEqual(plan.shape,(12,int(mask.sum())))
        np.testing.assert_array_equal(plan.ravel(),torch.cat(actual).numpy())
        self.assertFalse(np.array_equal(plan[0],plan[1]))
        self.assertEqual(len(actual),36)

    def test_independent_objective_and_validity(self):
        rng = np.random.default_rng(711)
        truth = rng.standard_normal((19,5,4)).astype(np.float32)
        mask = rng.random((19,5))>.15
        expected = audit.study.od.objective(torch.zeros_like(torch.from_numpy(truth)),
                                            torch.from_numpy(truth),torch.from_numpy(mask))
        truth[~mask] = 1234.
        self.assertAlmostEqual(audit.first_loss(truth,mask),float(expected),places=6)
        with self.assertRaises(ValueError):
            audit.first_loss(truth,mask&False)

    def test_misaligned_readings_cannot_pass(self):
        x = np.arange(64).reshape(8,8)
        with self.assertRaises(ValueError):
            audit.compare(x,np.roll(x,1,axis=1))
        self.assertEqual(audit.compare(x,x.astype(float)),0.)

    def test_seeded_parameters(self):
        for w in (0,42,3072):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(232049+w)
                a = audit.study.od.ObjectDynamics("gru",.873)
            b = audit.study.create(w,"gru",.873,"cpu")
            self.assertEqual(audit.study.fit.hashes(a),audit.study.fit.hashes(b))


if __name__=="__main__":
    unittest.main()

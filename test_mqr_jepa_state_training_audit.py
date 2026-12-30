"""Adversarial checks against unequal training conditions."""
from copy import deepcopy
import unittest

import numpy as np

from analysis import mqr_jepa_state_fit as audit


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.init = dict.fromkeys(("rms","initial","output.weight","cell.weight_ih","input.weight"),"initial")
        final = {k:v if k in ("rms","initial") else "trained" for k,v in self.init.items()}
        sample = dict(submitted=audit.digest(np.zeros((256,5,4),np.float32)),loss=.125,norm=.3)
        self.ref = dict(initial=self.init,final=final,trace=[sample],rms=.1,mode="gru",parameters=35300)
        self.inputs = dict(updates=1,loss0=.125)

    def test_exact_gru(self):
        candidate = {**deepcopy(self.ref),"mode":"global_gru"}
        audit.verify_record(candidate,self.ref,self.inputs,"global_gru")
        candidate["trace"][0]["norm"] += 1.e-7
        with self.assertRaises(ValueError):
            audit.verify_record(candidate,self.ref,self.inputs,"global_gru")

    def test_different_starting_weights(self):
        candidate = {**deepcopy(self.ref),"mode":"local_ring"}
        candidate["initial"]["input.weight"] = "wrong"
        with self.assertRaises(ValueError):
            audit.verify_record(candidate,self.ref,self.inputs,"local_ring")

    def test_untrained_gate(self):
        candidate = {**deepcopy(self.ref),"mode":"local_ring"}
        candidate["final"]["cell.weight_ih"] = "initial"
        with self.assertRaises(ValueError):
            audit.verify_record(candidate,self.ref,self.inputs,"local_ring")


if __name__=="__main__":
    unittest.main()

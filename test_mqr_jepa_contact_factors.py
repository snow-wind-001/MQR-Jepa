"""Same-parameter checks for the contact memory × JEPA-increment factorial design."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_factors as m
from test_mqr_jepa_contact_live import example

run = m.run


class ContactFactorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p,nets,motion = example()
        cls.data = p,nets,motion
        _,cls.values = run.incoming(p,motion,nets,{})
        first = run.live.cpu(dict(nominal=p.nominal,adjusted=p.actuator(motion),cls_late=p.image,
                                  goal_cls_late=p.goal,start=p.initial,path=p.path))
        params = {name:run.fit.state(net) for name,net in nets.items()}
        cls.op = m.Independent(first,p.previous.numpy(),[17.,4.],params,{})

    def test_unmodified_cells_match_old_physical_controllers(self):
        p,nets,motion = self.data
        for cell,key in [("K","local_ring"),("R","local_ring_reset"),("N","local_ring_no_dream")]:
            old = run.live.cpu(run.live.state_plan(p,motion,nets,key))
            current = self.values["local_ring_"+cell]
            for k in old:
                np.testing.assert_array_equal(old[k],current[k])

    def test_no_dream_blocks_input_at_contact_network_only(self):
        p,nets,motion = self.data
        altered = replace(p,path=p.path.flip(1))
        _,other = run.incoming(altered,motion,nets,{})
        for k in run.MODELS:
            for cell in run.CELLS:
                name = k+"_"+cell
                equal = np.array_equal(other[name]["forecast"],self.values[name]["forecast"])
                self.assertEqual(equal,cell in ("X","N"))
                if equal:
                    np.testing.assert_array_equal(other[name]["issued"],self.values[name]["issued"])

    def test_reset_is_independent_of_early_images_in_fixed_coordinates(self):
        p,nets,motion = self.data
        alt = replace(p,path=torch.cat((p.path[:,:2]*5.,p.path[:,2:]),1))
        for arch in ("ring","gru"):
            v = run.branch(alt,motion,nets[arch],"R")
            np.testing.assert_array_equal(v["issued"],self.values[arch+"_R"]["issued"])
            v = run.branch(alt,motion,nets[arch],"K")
            self.assertFalse(np.array_equal(v["issued"],self.values[arch+"_K"]["issued"]))

    def test_independent_columns_cover_both_zero_interventions(self):
        err = m.verify(self.op,self.values,self.data[0].limit)
        self.assertLess(err["arrival"],1.e-10)
        self.assertLess(err["derivative"],1.e-7)
        with self.assertRaisesRegex(ValueError,"Missing"):
            m.verify(self.op,dict(list(self.values.items())[1:]),self.data[0].limit)

    def test_factors_cannot_update_or_ignore_unrecognized_cell(self):
        p,nets,motion = self.data
        with self.assertRaises(ValueError):
            run.incoming(p,motion,nets,{"grow":object()})
        with self.assertRaises(ValueError):
            run.branch(p,motion,nets["ring"],"other")

    def test_redundancy_has_negative_interaction_and_positive_joint(self):
        x = np.zeros((3,4),dtype=bool)
        y = np.ones_like(x)
        g = m.factorial(dict(K=y,R=y,N=y,X=x))
        self.assertEqual(g["joint"]["net"],12)
        self.assertEqual(g["interaction"]["net"],-12)
        self.assertEqual(g["patterns"]["1110"],[4,4,4])
        self.assertEqual(sum(sum(v) for v in g["patterns"].values()),12)
        only = m.factorial(dict(K=y,R=x,N=x,X=x))
        self.assertEqual(only["patterns"]["1000"],[4,4,4])
        self.assertEqual(only["interaction"]["net"],12)
        self.assertEqual(g["joint"]["signs"]["p"],.125)
        self.assertEqual(g["interaction"]["contrast"]["p"],.25)
        with self.assertRaises(ValueError):
            m.factorial(dict(K=y,R=y,N=y,X=x[:,:2]))


if __name__=="__main__":
    unittest.main()

"""Counterfactual command alignment and independent reconstruction on synthetic windows."""
import unittest

import numpy as np

from analysis import mqr_jepa_protected_forecasts as audit

run = audit.run


class ProtectedForecastTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(408181)
        self.codes = {k:self.rng.standard_normal((16,8,192)).astype("f") for k in run.rgb.PARTS}
        self.params = dict(angle=self.rng.normal(size=(2,192)),bias=self.rng.normal(size=192),
                           gain=self.rng.normal(size=192))

    def sample(self, name):
        p = {} if name=="fixed" else self.params
        data = {k+"_h":x for k,x in self.codes.items()}
        data.update({k+"_z":audit.training.projection(x,name,p)[0].astype("f") for k,x in self.codes.items()})
        arms = run.rgb.ARMS+(run.rgb.MEMORY if name==run.PRIMARY else ())
        data.update({k:data["evaluation_z"][:,1:].copy() for k in arms})
        return data

    def test_recovery_with_explicit_matrix_and_free_slopes(self):
        c = self.codes["evaluation"].astype(float)
        for name in ("bounded_ring","free_ring","fixed"):
            p = self.params if name!="fixed" else {}
            z,info = audit.training.projection(c,name,p)
            self.assertLess(info["radius"],1.)
            x,detail = audit.recover(z,name,p)
            self.assertLessEqual(detail["bound"],1.e-8)
            self.assertLessEqual(np.linalg.norm(c-x)/np.linalg.norm(z),detail["bound"]+1.e-13)
        self.params["gain"].fill(5.)
        self.assertIsNone(audit.recover(c,"free_ring",self.params)[0])
        self.params["gain"].fill(-3.999)
        self.assertEqual(audit.recover(c,"free_ring",self.params)[1].get("reason"),"nonconverged")

    def test_wrong_image_or_actor_prefix_rejected(self):
        for key,idx in (("probe_h",0),("evaluation_z",1),("reset",0),("swap",1)):
            data = self.sample(run.PRIMARY)
            data[key] = data[key].copy()
            data[key][0,idx,12] += .01
            with self.assertRaises(ValueError):
                audit.representations(data,self.codes,run.PRIMARY,self.params)

    def test_actual_spectrum_and_uncentered_differences(self):
        data = self.sample(run.PRIMARY)
        section = audit.representations(data,self.codes,run.PRIMARY,self.params)
        self.assertEqual(set(section["real"]),{"first","all","within","adjacent","endpoint"})
        for field,description in section["measured"].items():
            self.assertGreaterEqual(description["rank"],section["limits"][field]["min_entropy_rank"]-1.e-9)
        self.assertEqual(section["limits"]["adjacent"]["n"],16*7)
        smaller = {k:v[:15] for k,v in self.codes.items()}
        with self.assertRaises(ValueError):
            audit.representations({k:v[:15] for k,v in data.items()},smaller,run.PRIMARY,self.params)

    def test_inverse_scoring_uses_the_fifth_step(self):
        data = self.sample(run.PRIMARY)
        before = audit.restored_metrics(data,run.PRIMARY,self.params)[1]
        data["keep"][:,3] += 10.
        contaminated = audit.restored_metrics(data,run.PRIMARY,self.params)[1]
        np.testing.assert_array_equal(before["code_mse"],contaminated["code_mse"])
        data["keep"][:,4] += 2.
        after = audit.restored_metrics(data,run.PRIMARY,self.params)[1]
        self.assertLess(before["code_mse"].max(),1.e-12)
        self.assertGreater(after["code_mse"].min(),1.)
        np.testing.assert_array_equal(before["code_hold"],after["code_hold"])

    def test_command_shift_does_not_restart_at_batch_boundary(self):
        actions = self.rng.normal(size=(372,8,10)).astype("f")
        stats = dict(mean=[.31,-.9],std=[.2,.9])
        plans = audit.audit_actions(actions,stats)
        gold = run.rgb.commands(actions,stats)
        for k,v in plans.items():
            np.testing.assert_array_equal(v,gold[k])
        np.testing.assert_array_equal(plans["mismatch"][16],actions[15,:7])

    def test_hold_initialization_guards(self):
        data = self.sample("fixed")
        for k in run.rgb.ARMS:
            data[k][:] = data["evaluation_z"][:,:1]
        run.initial(data,{})
        data["keep"][0,1,2] += .1
        with self.assertRaisesRegex(ValueError,"prediction"):
            run.initial(data,{})


if __name__=="__main__":
    unittest.main()

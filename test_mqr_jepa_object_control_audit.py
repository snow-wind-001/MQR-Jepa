from copy import deepcopy
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_object_control as audit
import test_mqr_jepa_object_control as fixture


class TestContactAudit(unittest.TestCase):
    def setUp(self):
        self.ctx = c = fixture.TestObjectControl()
        c.setUp()
        self.pars = {k:audit.fit.state(m) for k,m in c.nets.readers.items()}
        self.settings = dict(boundary=[17.,4.])
        self.plans,values = c.plan()
        self.data = {**c.fields,**values}

    def replay(self,choices):
        c = self.ctx
        return audit.verify_plans(self.data,c.past,c.u,c.scale,choices,self.settings,self.pars)

    def test_numerical_reconstruction_in_all_arms(self):
        records,errors = self.replay(audit.run.PREFIXES)
        self.assertLess(max(v["derivative"] for k,v in errors.items() if k!="actuator"),1.e-8)
        for k in ("off","a"):
            self.assertIsNone(audit.measured(records[k],1,12))
        self.assertTrue(audit.measured(records["ring"],2,3)["sent"])
        self.assertFalse(audit.measured(records["dream"],0,25)["sent"])

    def test_missing_directions_are_not_scored_as_decisions(self):
        c = self.ctx
        c.current[1,1,8] = 0.
        _,values = c.plan(("ring",))
        self.data.update(values)
        scored = self.replay(("ring",))[0]["ring"]
        report = audit.funnel([audit.measured(scored,i,11) for i in range(6)])
        self.assertEqual(report["n"],6)
        self.assertEqual(report["visible"],5)
        self.assertEqual(report["enabled"],5)

    def test_saturated_budget_without_issued_path_is_reported(self):
        c = self.ctx
        c.goal[:,0,0] += 3000.
        _,values = c.plan(("ring",))
        self.data.update(values)
        scored = self.replay(("ring",))[0]["ring"]
        for i in range(6):
            item = audit.measured(scored,i,25)
            self.assertTrue(item["enabled"])
            self.assertTrue(item["clipped"])
            self.assertFalse(item["sent"])
        self.assertEqual(audit.funnel([]),{})

    def test_wrong_execution_or_tampered_jacobian_is_detected(self):
        before = deepcopy(self.data)
        for k in ("ring_derivative","ring_desired","ring_pose","ring_command",
                  "ring_proposal","ring_singular","plan_ring","adjusted","nominal"):
            self.data = deepcopy(before)
            self.data[k].flat[0] += .01
            with self.assertRaises(ValueError,msg=k):
                self.replay(("ring",))

    def test_actuator_first_hits_are_excluded_only_before_t25(self):
        prefix = {k:np.zeros((27,5,10)) for k in ("ring","a")}
        prefix["ring"][-1,:,6] = 2.*np.pi-.01
        prefix["ring"][-1,:,4:6] = [3.,4.]
        v = dict(ring=dict(stops=np.array([6,25,25,45,50])),
                 actuator=dict(stops=np.array([26,24,25,39,38])))
        distances = audit.distances(prefix,v,"ring","actuator")
        self.assertEqual(distances["block"],[5.]*3)
        np.testing.assert_allclose(distances["degrees"],np.rad2deg(.01))
        report = audit.displacement([dict(pair=distances)])
        self.assertEqual(report["pair"]["degrees"]["n"],3)

    def test_matches_direct_solve_under_ill_conditioned_derivatives(self):
        rng = np.random.default_rng(772)
        jac = rng.normal(size=(17,4,8))
        jac[:,3] = jac[:,1]
        err = rng.normal(size=(17,4))
        u = np.zeros((17,25,2),dtype=np.float32)
        a = rng.uniform(-.15,.15,u.shape).astype(np.float32)
        active = np.ones(17,dtype=bool)
        active[2:5] = False
        jac[~active] = 0.
        values = audit.independent_step(jac,err,active,u,a,.2)
        inputs = audit.run.cp.Linearization(*(torch.from_numpy(v) for v in (err*0.,jac,err,active)))
        actual = audit.run.cp.adjust(inputs,torch.from_numpy(u),torch.from_numpy(a),.2)
        np.testing.assert_allclose(values["command"],actual.command.numpy(),atol=1.e-10)
        np.testing.assert_allclose(values["factor"],actual.factor.numpy(),atol=1.e-10)


if __name__=="__main__":
    unittest.main()

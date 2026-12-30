"""Full RGB control comparisons, per-model effect times, learned scales and cost accounting."""
import unittest

import numpy as np

from analysis import mqr_jepa_rgb_control as a

m = a.run


def sample():
    traces,reports = {},{}
    for name in m.SPECS:
        traces[name] = dict(first=np.zeros((2,5,10)),prefix=np.zeros((27,2,10)),slots=[])
        reports[name] = dict(receipt=dict(calls=[dict(inputs="xs",preceding="prev",rgb="a",goal="b",calls={})]))
    return traces,reports


class RGBControlTests(unittest.TestCase):
    def test_conditions_use_exactly_eight_fits(self):
        self.assertEqual(set(v.trained for v in m.SPECS.values()),set(m.fit.RECIPES))
        self.assertEqual(len(m.SPECS),13)
        self.assertEqual(len(a.MAIN),6)
        self.assertNotIn(m.PRIMARY,a.MAIN)

    def test_train_scale_checks_sample_convention(self):
        d = dict(mean=[1.,0.],std=[.5,.25],ddof=1,finite=603421)
        np.testing.assert_array_equal(m.scale_stats(d),[[1.,0.],[.5,.25]])
        for bad in (dict(ddof=0),dict(std=[.2,0.]),dict(mean=[.1,.1])):
            with self.assertRaises(ValueError):
                m.scale_stats({**d,**bad})

    def test_first_forecast_cannot_change_earlier_actions(self):
        traces,reports = sample()
        for name,t in (("ring_off",1),("content_ring_swap",3),("content_ring_reset",2)):
            x = traces[name]["first"]
            x[0,t,0] = .5
            a.temporal(traces,reports)
            x[0,t-1,0] = .5
            with self.assertRaisesRegex(ValueError,"Premature"):
                a.temporal(traces,reports)
            x.fill(0.)

    def test_different_weights_can_change_first_act_but_not_initial_observation(self):
        traces,reports = sample()
        traces["sadl"]["first"][:,0] = .25
        a.temporal(traces,reports)
        reports["sadl"]["receipt"]["calls"][0]["goal"] = "changed"
        with self.assertRaisesRegex(ValueError,"inputs"):
            a.temporal(traces,reports)

    def test_paired_signs_group_training_seeds(self):
        d = np.array([[1,0,1],[1,0,-1],[1,-1,0]])
        result = a.compare(d,np.abs(d),np.abs(d).astype(float))
        self.assertEqual(result["signs"]["origins"],3)
        self.assertEqual(result["changed"],6)
        self.assertEqual(result["net"],2)
        with self.assertRaises(ValueError):
            a.compare(d,d*0,d*0.)

    def test_deactivated_ring_remains_loaded(self):
        base = a.budget("intact",500,400)
        gated = a.budget("ring_off",500,400)
        primary = a.budget("content_ring",500,400)
        self.assertEqual(base["extra_mac"],gated["extra_mac"])
        self.assertEqual(primary["parameter_bytes"],gated["parameter_bytes"])
        self.assertEqual(primary["writes"],4500)
        self.assertEqual(primary["per_solve_mac"],155200)
        self.assertGreater(a.budget("content_ring_swap",500,400)["writes"],4500)
        self.assertEqual(primary["per_solve_mac"],a.budget("content_gru",500,400)["per_solve_mac"])


if __name__=="__main__":
    unittest.main()

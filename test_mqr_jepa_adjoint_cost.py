"""Timing controls must agree in order, direction, count and allocation arithmetic."""
import unittest

from analysis import mqr_jepa_adjoint_cost as cost


class TestCost(unittest.TestCase):
    def samples(self, trial):
        return [dict(block=j, name=k, ns=123, before=500, peak=509, extra=9)
                for j in range(cost.REPEAT) for k in cost.rotation((1+j)*(1 if trial == "a" else -1))]

    def test_balanced_order_and_paired_control(self):
        for trial in cost.TRIALS:
            rows = self.samples(trial)
            by_name = cost.validate(rows, trial)
            self.assertEqual(set(by_name), set(cost.ARMS))
            for v in cost.ARMS:
                self.assertEqual(len(by_name[v]), cost.REPEAT)
                ref = cost.study.ADJOINTS.get(v, v)
                self.assertIn(ref, by_name)
                self.assertEqual(cost.study.setting(v,0)[0], cost.study.setting(ref,0)[0])
                for i in range(len(cost.ARMS)):
                    self.assertEqual(sum(x["name"] == v for x in rows[i::4]), cost.REPEAT//4)
        self.assertNotEqual(self.samples("a"), self.samples("b"))

    def test_inconsistent_records_are_invalid(self):
        for field, value in (("ns",0), ("peak",499), ("before",501), ("name","other"), ("block",1)):
            x = self.samples("a")
            x[0][field] = value
            with self.assertRaises(ValueError):
                cost.validate(x, "a")
        with self.assertRaises(ValueError):
            cost.validate(self.samples("a")[:-1], "a")
        with self.assertRaises(ValueError):
            cost.validate(self.samples("a"), "b")


if __name__ == "__main__":
    unittest.main()

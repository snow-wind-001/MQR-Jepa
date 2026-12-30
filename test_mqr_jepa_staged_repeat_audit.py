"""Published and auxiliary evidence must not substitute for one another."""
import unittest

from analysis import mqr_jepa_staged_repeat as m


def fixture():
    return {g:dict(primary_minus={k:dict(effects=dict(net=[3,4,2],interval=[.01,.04]),
                 signs=dict(p=.002),net=9,halves=[4,5]) for k in m.run.ARMS})
            for g in ("published","novel")}


class RepeatAuditTests(unittest.TestCase):
    def test_complete_family(self):
        scores = fixture()
        decision = m.decision(scores)
        self.assertEqual(len(decision["holm"]),8)
        self.assertTrue(decision["structure"])
        self.assertAlmostEqual(max(decision["holm"].values()),.016)
        scores["novel"]["primary_minus"]["cut_late"]["halves"] = [9,0]
        result = m.decision(scores)
        self.assertTrue(result["combined"])
        self.assertFalse(result["history"])
        self.assertFalse(result["structure"])

    def test_no_backfilling_missing_arm(self):
        results = fixture()
        results["published"]["primary_minus"]["frozen"]["net"] = 0
        self.assertFalse(m.decision(results)["combined"])
        with self.assertRaises(ValueError):
            m.decision(dict(novel=results["novel"]))

    def test_replan_only_after_25(self):
        a = dict(stop=39,issued="changed",success=1,first=dict(frozen=26))
        b = dict(stop=50,issued="old",success=0)
        example = [dict(arms={"frozen":b,m.run.LATE:a})]
        self.assertEqual(m.changes(example,m.run.LATE,"frozen"),{"26":1})
        for n in (0,25,40):
            a["first"]["frozen"] = n
            with self.assertRaises(ValueError):
                m.changes(example,m.run.LATE,"frozen")


if __name__ == "__main__":
    unittest.main()

"""No-network tests for public trajectory pairing and admission in the joint repeat."""
import copy
import unittest

from analysis import mqr_jepa_joint_repeat as analysis
from experiments import mqr_jepa_joint_repeat as run
from experiments import mqr_jepa_joint_world as live


def flags():
    good = dict(net=5, halves=[2,3], effects=dict(net=[1,2,2], interval=[.001, .02]), signs=dict(p=.01))
    return {group: dict(comparisons={k:copy.deepcopy(good) for k in analysis.ARMS})
            for group in ("published", "novel")}


class RepeatTests(unittest.TestCase):
    def test_published_world_has_known_comparisons(self):
        self.assertEqual(len(run.WORLD), 7)
        self.assertEqual(len(run.dev.ARMS), 23)
        for arm, model in {"joint":"ring", "free":"ring", "gru":"gru",
                           "swap":"ring_swap", "reset":"ring_reset"}.items():
            self.assertEqual(live.estimator(arm), model)
        for arm in ["frozen", "backward", "other"]:
            with self.assertRaises(ValueError):
                live.estimator(arm)

    def test_distinguish_structure_from_frozen(self):
        s = flags()
        s["novel"]["comparisons"]["gru"]["halves"] = [5,0]
        v = analysis.decision(s)
        self.assertEqual(len(v["holm"]), 16)
        self.assertEqual(len(v["extended"]), 30)
        self.assertTrue(v["ordered"] and v["combined"])
        self.assertFalse(v["structure"])
        s["published"]["comparisons"]["swap"]["net"] = 0
        self.assertFalse(analysis.decision(s)["ordered"])

    def test_joint_requires_both_strong_single_controls(self):
        for key in ("backward", "contact", "joint_only", "frozen"):
            for field, value in (("net", [-1,2,4]), ("interval", [0.,.02])):
                s = flags()
                s["novel"]["comparisons"][key]["effects"][field] = value
                self.assertFalse(analysis.decision(s)["combined"])

    def test_no_duplicated_slots(self):
        spec = dict(draws=[1], inputs={"1":dict(starts=[[7,8]])}, origins=1)
        bad = [dict(weight=0, draw=1, slot=0, source=7, start=8, arms={})]*3
        with self.assertRaises(ValueError):
            analysis.score(bad, spec)


if __name__ == "__main__":
    unittest.main()

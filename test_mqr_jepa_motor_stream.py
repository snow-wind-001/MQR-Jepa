"""Cross-implementation checks of the score-blind stream, with synthetic observations."""
import unittest

import numpy as np

from analysis import mqr_jepa_motor_memory as audit
from experiments import mqr_jepa_motor_memory as submit
from mqr.jepa import motor_online as mo


def fake(seed: int, survivors: int, pole: float, unit: float = .73) -> dict:
    rng = np.random.default_rng(seed)
    slots = np.sort(rng.choice(100, survivors, replace=False))
    prior = rng.normal(size=(100, 2)).astype(np.float32)
    x = rng.normal(size=(100, 25, 2)).astype(np.float32)
    valid = rng.random(survivors) > .12
    M = np.array([[.6, -.4], [.25, .9]]) if pole > 0 else np.eye(2)
    v = np.zeros((100, 2))
    result = 4.830052334753007 * prior.astype(float)
    for col in range(25):
        v = pole*v + (1-pole) * x[:, col] @ M
        result += 17.79997728263376*v
    delta = (result - 4.830052334753007*v)[slots]
    delta[~valid] = 0.
    plans = rng.normal(scale=unit, size=(2, survivors, 25, 2)).astype(np.float32)
    return dict(first=x, prior=prior, slots=slots, delta=delta, valid=valid, direct=plans[0], late=plans[1])


def banks():
    return {n: mo.MotorBank(n, "cpu", controls=n == "dynamic") for n in mo.METHODS}


class StreamTests(unittest.TestCase):
    def test_joint_implementation(self):
        online, oracle = banks(), audit.banks()
        for j, a in enumerate((0., .375, .825, .375, 0., .825)):
            evidence = fake(j, 73, a)
            plans, events = submit.submit(online, evidence, .73, "cpu")
            metrics = audit.rebuild(oracle, evidence, .73, plans, events)
            self.assertLess(max(metrics.values()), 1e-6)
            if j == 0:
                self.assertTrue(np.array_equal(plans["late"], plans["dynamic"]))
                self.assertTrue(all("expanded" not in e for e in events["dynamic"]))
                np.testing.assert_allclose(plans["pred_dynamic"][evidence["slots"]][evidence["valid"]],
                                           evidence["delta"][evidence["valid"]], atol=1e-10, rtol=0.)
        self.assertLessEqual(len(online["dynamic"].slots), 3)
        self.assertEqual(len(online["one_slot"].slots), 1)

    def test_empty_support_no_ghost_rows(self):
        evidence = fake(203, 0, .4)
        plans, events = submit.submit(banks(), evidence, .73, "cpu")
        audit.rebuild(audit.banks(), evidence, .73, plans, events)
        self.assertEqual(plans["dynamic"].shape, (0, 25, 2))
        self.assertTrue(all(k["active"] == 0 and k["next"] == 0 for k in events["dynamic"]))

    def test_visible_rows_are_all_that_can_be_learned(self):
        evidence = fake(212, 90, .7)
        other = {k: v.copy() for k, v in evidence.items()}
        other["delta"][~evidence["valid"]] += 3000.
        a, aa = submit.submit(banks(), evidence, .73, "cpu")
        b, bb = submit.submit(banks(), other, .73, "cpu")
        self.assertEqual(aa, bb)
        for k in a:
            self.assertTrue(np.array_equal(a[k], b[k]), k)

    def test_forged_commitment_fails(self):
        evidence = fake(7, 91, .55)
        p, e = submit.submit(banks(), evidence, .73, "cpu")
        p["route_dynamic"][0] += 1
        with self.assertRaises(ValueError):
            audit.rebuild(audit.banks(), evidence, .73, p, e)
        p["route_dynamic"][0] -= 1
        e["dynamic"][0]["support"] += 1
        with self.assertRaises(ValueError):
            audit.rebuild(audit.banks(), evidence, .73, p, e)


if __name__ == "__main__":
    unittest.main()

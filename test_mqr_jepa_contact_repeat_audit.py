"""Check repeat pairing, the two primary comparisons and source-level signs."""
import unittest

import numpy as np

from analysis import mqr_jepa_contact_repeat as audit


class ContactRepeatAuditTests(unittest.TestCase):
    def test_source_repetitions_count_once_in_exact_signs(self):
        values = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 1]])
        baseline = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 0]])
        out = audit.comparison(values, baseline, np.array([5, 5, 6]), 3)
        self.assertEqual((out["net"], out["saved"], out["lost"]), (2, 4, 2))
        self.assertEqual(out["signs"]["origins"], 2)
        self.assertEqual(out["signs"]["ties"], 1)
        self.assertEqual(out["signs"]["p"], 1.)

    def test_different_references_are_kept_separate(self):
        def panel():
            comparison = {k: dict(net=4, signs=dict(p=.01), effects=dict(net=[1, 1, 2], interval=[.01, .04]),
                                  halves=[1, 3]) for k in audit.run.ARMS}
            return dict(versus={audit.PRIMARY: comparison})
        data = dict(published=panel(), novel=panel())
        data["novel"]["versus"][audit.PRIMARY][audit.LATE]["halves"] = [4, 0]
        data["published"]["versus"][audit.PRIMARY]["ring_swap_late"]["net"] = 0
        report = audit.decision(data)
        self.assertTrue(report["comparisons"]["frozen"]["repeat"])
        self.assertFalse(report["comparisons"][audit.LATE]["repeat"])
        self.assertFalse(report["history_signs"])
        self.assertEqual(set(report["holm"].values()), {.04})

    def test_reject_unpaired_grid(self):
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            audit.score([], dict(weights=list(audit.TRAIN), draws=[1], n=1, inputs={"1": dict(starts=[[2, 3]])}))

    def test_source_ids_must_align_with_every_weight(self):
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            audit.comparison(np.zeros((3, 4)), np.zeros((3, 4)), np.array([1, 3, 4]), 2)

    def test_complete_grid_includes_unchanged_failures(self):
        import json
        spec = dict(weights=list(audit.TRAIN), draws=[7], n=2, origins=2, inputs={"7": dict(starts=[[1, 5], [2, 0]])})
        rows = []
        for w in audit.TRAIN:
            for i, (source, time) in enumerate(spec["inputs"]["7"]["starts"]):
                arms = {}
                for name in audit.run.ARMS:
                    hit = int(name == audit.PRIMARY and not i)
                    pairs = {ref: int((hit != int(ref == audit.PRIMARY and not i))) * 27 for ref in audit.REFS}
                    arms[name] = dict(success=hit, stop=43 if hit else 50, issued=str(hit), first=pairs)
                rows.append(dict(weight=w, draw=7, slot=i, source=source, start=time, arms=arms))
        result = json.loads(json.dumps(audit.score(rows[::-1], spec), allow_nan=False))
        self.assertEqual(result["methods"][audit.PRIMARY]["steps"], 279)
        self.assertEqual(result["versus"][audit.PRIMARY]["frozen"]["net"], 3)
        self.assertEqual(result["versus"][audit.PRIMARY][audit.LATE]["effects"]["mean"], .5)


if __name__ == "__main__":
    unittest.main()

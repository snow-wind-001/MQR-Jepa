"""No-network checks for source provenance and isolated motor-history interventions."""
import unittest

import numpy as np

from experiments import mqr_jepa_coast_confirmation as run


class ConfirmationTests(unittest.TestCase):
    def test_assignment_order_and_episode_isolation(self):
        groups = {}
        n = 0
        for key, size in run.src.COUNT.items():
            groups[key] = np.column_stack((np.arange(n, n+size), np.ones(size, np.int64)))
            n += size
        stamp = {k: run.digest(x) for k, x in groups.items()}
        starts, models = run.holdout.assignments(groups, stamp, False)
        self.assertEqual(len(starts), 96)
        self.assertEqual(list(models.values()), [0, 42, 3072]*32)
        np.testing.assert_array_equal(np.vstack(list(starts.values())), groups["confirm"])
        groups["confirm"] = groups["confirm"][::-1].copy()
        with self.assertRaises(ValueError):
            run.holdout.assignments(groups, stamp, False)
        groups["confirm"][0] = [groups["fit"][0, 0], 5]
        with self.assertRaises(ValueError):
            run.holdout.assignments(groups, {k: run.digest(x) for k, x in groups.items()}, False)

    def test_reversed_motor_and_interpolated_forecast(self):
        rng = np.random.default_rng(3894)

        def random(*shape):
            return rng.normal(size=shape).astype(np.float32)

        rgb = np.zeros((4, 224, 224, 3), np.uint8)
        rgb[:, 130:150, 106:120, 0] = 200
        image = np.zeros_like(rgb[:3])
        image[:2, 138:158, 112:125, 0] = 215
        data = dict(initial=random(4, 7, 192), current=random(3, 7, 192), command=random(4, 25, 2),
                    history=random(4, 5, 2), slots=np.array([0, 2, 3]), nominal=random(4, 5, 10),
                    queue=random(3, 25, 2), observed=image)
        x = run.observer.visible_inputs(data, rgb)
        fields = {k: run.digest(v) for k, v in x.items()}
        out = run.predict(x, "cpu")
        item = run.audit.verify_estimate(data, rgb, out, fields)
        self.assertEqual(item["n"], 3)
        a, b = run.audit.METHODS.index("reverse"), run.audit.METHODS.index("linear")
        np.testing.assert_array_equal(out["knots"][:, a], out["knots"][:, 0])
        np.testing.assert_array_equal(out["recent"][:, a], out["recent"][:, 0])
        self.assertGreater(np.abs(out["full"][:, a]-out["full"][:, 0]).max(), .01)
        self.assertGreater(np.abs(out["knots"][:, b]-out["knots"][:, 0]).max(), .001)
        self.assertTrue((out["plans"][2] == x["queue"][2]).all())
        altered = run.predict(dict(x, pred=-x["pred"]), "cpu")
        np.testing.assert_array_equal(out["plans"][:, :, b], altered["plans"][:, :, b])
        self.assertFalse(np.array_equal(out["plans"][:, :, 0], altered["plans"][:, :, 0]))
        self.assertEqual({k: run.digest(v) for k, v in x.items()}, fields)
        out["plans"][0, 0, b, 0, 0] += .001
        with self.assertRaises(ValueError):
            run.audit.verify_estimate(data, rgb, out, fields)

    def test_preserve_early_success_and_pair_family(self):
        origins = {str(w): [[i, 11]] for i, w in enumerate((0, 42, 3072))}
        spec = dict(origins=origins, weights={k: int(k) for k in origins})
        cells = {v+"-"+key: dict(rows=[dict(slot=j, weight=int(key), origin=value[0], early=25, ticks=49)],
                                 replays=0)
                 for v in ("e1", "e5") for j, (key, value) in enumerate(sorted(origins.items()))}
        result = run.audit.score(cells, spec)
        self.assertFalse(result["both_improved"])
        self.assertFalse(result["mechanism_supported"])
        for summary in result["versions"].values():
            self.assertEqual(summary["arms"]["ring"]["success"], 3)
            self.assertEqual(summary["comparisons"]["direct"]["holm"], 1.)
        cells["e1-0"]["rows"][0]["weight"] = 42
        with self.assertRaises(ValueError):
            run.audit.score(cells, spec)


if __name__ == "__main__":
    unittest.main()

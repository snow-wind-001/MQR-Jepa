"""No-download numerical and provenance checks for the Guarded A extension."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_intact_guarded as audit
from experiments import mqr_jepa_intact_guarded as runner
from mqr.jepa.intact_guarded import MODES, choose, direction, scores


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(10973)
        self.first = self.rng.normal(size=(6, 13))
        self.goal = self.rng.normal(size=13)
        self.future = self.rng.normal(size=(86, 6, 13))
        self.future[:,0] = self.future[0,0]
        self.cost = ((self.future[:,-1] - self.goal)**2).sum(1).astype("f4")
        self.args = self.first, self.goal, self.future, self.cost

    def test_independent_rotations_and_costs(self):
        copies = [a.copy() for a in self.args]
        for mode in MODES:
            got = scores(*self.args, mode)
            original = audit.independent(*self.args, mode)
            np.testing.assert_allclose(got, original, atol=2e-12, rtol=1e-13)
            self.assertEqual(choose(*self.args, mode), int(original.argmin()))
            self.assertTrue(np.array_equal(scores(*self.args, mode, 0.), self.cost))
        for a,b in zip(self.args, copies):
            self.assertTrue(np.array_equal(a, b))

    def test_no_prediction_error_and_unobservable_direction(self):
        self.future[:,0] = self.first[-1]
        for mode in ("ring","sum","swap","last","endpoint","observed","constant","reverse"):
            self.assertTrue(np.array_equal(scores(*self.args, mode), self.cost))
        self.first[:] = self.goal
        for mode in ("ring","sum","swap","last","endpoint","observed","reverse"):
            self.assertTrue(np.array_equal(scores(*self.args, mode), self.cost))

    def test_order_information_is_in_the_recurrence(self):
        inc = np.diff(self.first, axis=0)[[0,2,1,3,4]]
        alt = self.first[0] + np.vstack((np.zeros(13), inc.cumsum(axis=0)))
        for m in ("sum", "endpoint", "last", "observed"):
            np.testing.assert_allclose(scores(alt, *self.args[1:], m), scores(*self.args, m), atol=1e-12)
        np.testing.assert_allclose(scores(alt,*self.args[1:],"ring"),scores(*self.args,"swap"))
        self.assertGreater(np.linalg.norm(scores(*self.args,"ring") - scores(*self.args,"swap")), .1)
        for m in ("ring","swap","sum"):
            self.assertAlmostEqual(np.linalg.norm(direction(self.first, self.goal, self.future[0,0], m)), 1.)

    def test_candidate_independence_and_tie_break(self):
        for m in MODES:
            one = scores(self.first, self.goal, self.future[6:7], self.cost[6:7], m)
            self.assertAlmostEqual(one[0],scores(*self.args,m)[6],places=10)
        self.future[:] = self.future[0]
        self.cost[:] = self.cost[0]
        for m in MODES:
            self.assertEqual(choose(*self.args, m), 0)

    def test_invalid_inputs(self):
        for m,g in [("unknown",0.),("ring", -1.), ("ring", np.nan),("mixed", 2.)]:
            with self.assertRaises(ValueError):
                scores(*self.args, m, g)
        self.future[1,0] += 1.
        with self.assertRaisesRegex(ValueError, "share"):
            scores(*self.args,"baseline")
        self.future[:] = np.nan
        with self.assertRaises(ValueError):
            scores(*self.args,"ring")


class CollectorTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(911)
        self.actions = r.normal(size=(385,5,10)).astype("f4")
        self.future = r.normal(size=(385,6,192)).astype("f4")
        self.goal = r.normal(size=192).astype("f4")
        self.future[:,0] = self.future[0,0]
        self.cost = np.square(self.future[:,-1]-self.goal).sum(1)
        for j in (128,256):
            k = int(self.cost[:j].argmin())
            for x in (self.actions,self.future,self.cost):
                x[j:j+2] = x[[0,k]]
        self.entries = [(torch.from_numpy(self.actions[a:b]), torch.from_numpy(self.cost[a:b]),
                         torch.from_numpy(self.future[a:b]), torch.from_numpy(self.goal)) for a,b in
                        [(0,128),(128,256),(256,384),(384,385)]]

    def test_collector_observes_unchanged_budget(self):
        class Model:
            def criterion(inner, info):
                return info["cost"]

        class Solver:
            batch_size = 1
            model = Model()

            def _score(inner, info, proposals):
                return inner.model.criterion(info)

        solver = Solver()
        trace = []

        def solve():
            for a,c,z,g in self.entries:
                trace.append(len(a))
                v = solver._score(dict(cost=c[None], predicted_emb=z[None], goal_emb=g[None]), a[None])
                self.assertTrue(torch.equal(v[0],c))
            k = self.cost.argmin()
            return {"actions":torch.from_numpy(self.actions[k:k+1]),"costs":[float(self.cost[k])]}
        collector = runner.Collector("baseline")
        for _ in range(2):
            result = collector.solve(solver,solve,[0])
            self.assertTrue(np.array_equal(result["actions"][0].numpy(), self.actions[self.cost.argmin()]))
        self.assertEqual(trace,[128,128,128,1]*2)
        self.assertFalse("_score" in vars(solver) or "criterion" in vars(solver.model))
        with self.assertRaises(ValueError):
            collector.solve(solver,solve,[0])
        audit.pool_check(collector.arrays, 0, collector.steps[-1]["decisions"][0])
        collector.arrays["0_actions"][15,0,0] += .01
        with self.assertRaisesRegex(ValueError,"digest"):
            audit.pool_check(collector.arrays, 0, collector.steps[-1]["decisions"][0])

    def test_broken_collector_restores_calls(self):
        solver = SimpleNamespace(batch_size=1, model=SimpleNamespace(criterion=lambda i:i))
        fn = solver._score = lambda *args: None
        c = solver.model.criterion
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            runner.Collector("ring").solve(solver,lambda:None,[0])
        self.assertIs(fn,solver._score)
        self.assertIs(c,solver.model.criterion)
        solver.batch_size = 2
        with self.assertRaises(ValueError):
            runner.Collector("ring").solve(solver,lambda:None,[0])

    def test_incomplete_panel_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"guarded-pusht-check3"
            root.mkdir()
            (root/"dev-pusht-s0-e32223-baseline.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                audit.report(root,root)

    def test_float32_two_roundings(self):
        stats = np.array([[.042, -.008], [.03,.17]])
        x = self.actions[2]
        y = (x.reshape(25,2)*stats[1]).astype("f4")
        y = (y+stats[0]).astype("f4")
        self.assertEqual(audit.inverse_transform(x,stats).tobytes(),y.tobytes())
        self.assertFalse(np.array_equal(y,(x.reshape(25,2)*stats[1]+stats[0]).astype("f4")))


if __name__ == "__main__":
    unittest.main()

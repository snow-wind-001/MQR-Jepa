"""Offline tests for delivery, projection, history and original-episode statistics."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_coast_public as audit
from mqr.jepa.coast_runtime import CoastRuntime, Path

run = audit.run


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(38125)
        def random(*shape):
            return rng.normal(size=shape).astype(np.float32)
        self.scale = np.asarray([[.043, -.132], [.371, .835]])
        self.start = random(4, 7, 192)
        self.end = random(3, 7, 192)
        self.history = random(4, 5, 2)
        self.a, self.b = random(4, 5, 10), random(3, 5, 10)
        self.slots = [0, 2, 3]
        self.initial = np.zeros((4, 224, 224, 3), np.uint8)
        self.initial[:, 100:115, 140:154, 0] = 200
        self.goal = self.initial.copy()
        self.final = np.zeros_like(self.initial[:3])
        self.final[:2, 88:105, 130:154, 0] = 200
        self.first, self.second = (run.inverse_transform(x, self.scale) for x in (self.a, self.b))
        self.queue = CoastRuntime(self.scale, 4)

    def path(self, second):
        z, u = (self.end, self.b) if second else (self.start, self.a)
        return Path(*(torch.from_numpy(x) for x in (z[:, 0], z[:, 2:], u)))

    def issue(self):
        q = self.queue
        self.assertIsNone(q.plan(list(range(4)), self.path(False), self.history, self.initial, self.goal))
        self.assertEqual(q.storage()["first_path"], 4*4*(5*192+50))
        for i in range(25):
            alive = list(range(4)) if i < 15 else self.slots
            actual = q.send(self.first[:, i], alive)
            np.testing.assert_array_equal(actual, self.first[:, i])

    def update(self):
        return self.queue.plan(self.slots, self.path(True), self.first[self.slots, -5:],
                               self.final, self.goal[self.slots])

    def test_exact_primary_in_real_fifo_and_visibility(self):
        self.issue()
        index = np.array(self.slots)
        obs = dict(initial=self.start, current=self.end, history=self.history, command=self.first,
                   nominal=self.a, slots=index, queue=self.second, observed=self.final)
        result = run.confirmation.predict(run.confirmation.observer.visible_inputs(obs, self.initial), "cpu")
        expected = result["plans"][:, 0, 0].copy()
        self.assertTrue(np.any(self.second[:2] != expected[:2]))
        data = self.update()
        self.assertEqual(self.queue.storage()["first_path"], 0)
        self.assertEqual(data.valid.tolist(), [True, True, False])
        np.testing.assert_array_equal(self.second[2], data.command[2])
        np.testing.assert_array_equal(self.second[:, 5:], data.command[:, 5:])
        data.command.zero_()
        for i in range(25):
            u = np.zeros((4, 2), np.float32)
            u[index] = self.second[:, i]
            actual = self.queue.send(u, self.slots)
            np.testing.assert_array_equal(actual[index], expected[:, i])
            self.assertFalse(actual[1].any())
        with self.assertRaises(ValueError):
            self.queue.send(u, self.slots)

    def test_slots_history_and_goal_fail_closed(self):
        self.issue()
        with self.assertRaises(ValueError):
            self.queue.send(np.zeros((4,2), np.float32), [0, 1, 2, 3])
        self.goal[0, 0, 0, 1] = 5
        with self.assertRaises(ValueError):
            self.update()
        self.goal[0, 0, 0, 1] = 0
        self.first[2,-1,1] += .1
        with self.assertRaises(ValueError):
            self.update()

    def test_unobserved_future_not_used(self):
        self.issue()
        original = self.update()
        self.start[:, 6] *= 100
        self.end[:, 1:] *= 100
        self.queue = CoastRuntime(self.scale, 4)
        self.issue()
        again = self.update()
        for a,b in zip(original, again, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_bad_plan_and_repeated_solve(self):
        with self.assertRaises(ValueError):
            CoastRuntime(np.ones((2,5)), 1)
        self.issue()
        self.update()
        with self.assertRaises(ValueError):
            self.update()

    def test_early_internal_hit(self):
        path = dict(position=[[.01,.02]], inner=[1])
        record = dict(slot=3, target=[0.,0.], after=path["position"],
                      internal=[[dict(q=[.01,.02], last=True)]])
        audit.match_world(record,3,np.ones((25,2)),np.zeros(2),1,True,path)
        record["internal"][0][0]["last"] = False
        with self.assertRaises(ValueError):
            audit.match_world(record,3,np.ones((25,2)),np.zeros(2),1,True,path)

    def test_three_weights_one_source_one_flip(self):
        episodes = np.tile([0, 1, 1, 2], 3)
        hit = np.zeros((12, len(run.NAMES)), bool)
        hit[:, 1] = True
        different = ~hit
        weights = np.repeat([0,42,3072], 4)
        c = audit.contrast(episodes, hit, weights, different, different)["direct"]
        self.assertEqual((c["changed_sources"], c["p"], c["weights"]), (3,.25,[4,4,4]))
        with self.assertRaises(ValueError):
            audit.contrast(episodes, hit, weights, different, np.zeros_like(hit))


if __name__ == "__main__":
    unittest.main()

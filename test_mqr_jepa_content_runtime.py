"""Verify one-sample updates and physical command timing without model or environment files."""
from dataclasses import replace
import unittest

import numpy as np

from analysis import mqr_jepa_content_runtime as replay
from experiments import mqr_jepa_content_update as study
from mqr.jepa.content_runtime import ContentRuntime, DirectPlan, alternatives, image_code, update


def sample(d: int = 2, mode: str = "ring") -> tuple:
    rng = np.random.default_rng(8231)
    scale = np.array([rng.normal(size=d), rng.uniform(.07, 4., size=d)])
    q = ContentRuntime(scale, 4, mode=mode, device="cpu")
    def plan(n):
        def draw(*dims):
            return rng.normal(size=(n, *dims)).astype(np.float32)
        return DirectPlan(draw(192), draw(192), draw(5,192), draw(5,5*d), draw(5,d))
    a, b = plan(4), plan(2)
    pix = rng.integers(256, size=(4,3,224,224,3), dtype=np.uint8)
    ids = np.array([1, 3], np.int64)
    prefix = study.src.inverse_transform(a.blocks, scale)
    final = study.src.inverse_transform(b.blocks, scale)
    b = replace(b, history=prefix[ids, -5:].copy())
    init = (np.arange(4, dtype=np.int64), a, pix[:,0], pix[:,1])
    next_plan = (ids, b, pix[ids,2], pix[ids,1])
    x = study.Inputs(*(np.stack([getattr(a, k)[ids], getattr(b, k)], 1)
                       for k in ("start", "goal", "path", "blocks")), pix[ids])
    return q, init, next_plan, x, scale, prefix, final


def prefix(q, init, u):
    assert q.plan(*init) is None
    for i in range(25):
        slots = init[0] if i < 8 else np.array([1, 2, 3], np.int64)
        np.testing.assert_array_equal(q.send(u[:, i], slots), u[:, i])


class RuntimeTests(unittest.TestCase):
    def test_original_all_modes_with_noncontiguous_survivors(self):
        for d in (2, 5):
            x = sample(d)[3]
            codes = image_code(x.pixels)
            requests = study.plan.variants(x.actions[:,1])
            expected = study.record(x, codes, requests, "cpu")
            self.assertTrue((expected["choice"] != 0).any())
            for j, mode in enumerate(update.METHODS):
                q, init, late, _, scale, u, remaining = sample(d,mode)
                prefix(q, init, u)
                self.assertGreater(q.storage["memory"], 0)
                np.testing.assert_array_equal(q._first.contents[late[0]], codes[:, :2])
                np.testing.assert_array_equal(alternatives(late[1].blocks), requests)
                result = q.plan(*late)
                self.assertEqual(q.storage["memory"], 0)
                for name, field in result._asdict().items():
                    np.testing.assert_array_equal(field.numpy(), expected[name][:,j])
                chosen = requests[np.arange(2), expected["choice"][:, j]]
                actual = study.src.inverse_transform(chosen, scale)
                result.choice.zero_()
                for t in range(25):
                    ix = late[0] if t < 9 else late[0][:1]
                    live = np.full((4,d), np.nan, np.float32)
                    live[ix] = remaining[:len(ix),t]
                    buf = live.copy()
                    issued = q.send(live, ix)
                    np.testing.assert_array_equal(issued[ix], actual[:len(ix),t])
                    np.testing.assert_array_equal(buf, live)
                    self.assertEqual(np.isnan(issued).sum(), (4-len(ix))*d)
                    issued.fill(np.nan)
                self.assertEqual(q.time, 50)
                self.assertEqual(q.storage["selected"], 0)

    def test_retire_on_step_25_and_ignore_late_observations(self):
        q, init, late, _, _, u, _ = sample()
        prefix(q, init, u)
        missing = np.full_like(u[:,0], np.nan)
        for _ in range(25):
            q.send(missing, np.empty(0, np.int64))
        self.assertEqual(q.storage["memory"], 0)
        with self.assertRaises(ValueError):
            q.plan(*late)
        with self.assertRaises(ValueError):
            q.send(missing, np.empty(0, np.int64))

    def test_reject_early_or_stale_fifos(self):
        q, first, late, _, _, u, rest = sample()
        with self.assertRaises(ValueError):
            q.send(u[:,0], first[0])
        q.plan(*first)
        with self.assertRaises(ValueError):
            q.send(u[:,0], late[0])
        with self.assertRaises(ValueError):
            q.send(u[:,1], first[0])
        with self.assertRaises(ValueError):
            q.plan(*late)
        for i in range(25):
            q.send(u[:,i], first[0] if i < 5 else late[0])
        s, b, y, g = late
        with self.assertRaises(ValueError):
            q.send(u[:,0], s)
        for incorrect in (np.array([0,1]), s[::-1], np.array([3,3]), np.array([-1,3])):
            with self.assertRaises(ValueError):
                q.plan(incorrect, b, y, g)
        with self.assertRaises(ValueError):
            q.plan(s, b, y, g[::-1])
        with self.assertRaises(ValueError):
            q.plan(s, replace(b, history=b.history[::-1]), y, g)
        self.assertEqual(q.time, 25)
        q.plan(*late)
        with self.assertRaises(ValueError):
            q.plan(*late)
        live = np.zeros_like(u[:,0])
        live[s] = rest[:,0]
        q.send(live, s)
        with self.assertRaises(ValueError):
            q.send(live, s)

    def test_input_copies_and_motionless_target(self):
        q, init, late, _, _, u, _ = sample()
        slots, a, x, g = init
        q.plan(slots, a, x, x)
        raw_goal = x[late[0]].copy()
        for v in vars(a).values():
            v.fill(np.nan)
        x.fill(0)
        for i in range(25):
            q.send(u[:,i], slots)
        z = q.plan(*late[:-1], raw_goal)
        self.assertTrue(np.isfinite(z.risk.numpy()).all())
        self.assertFalse(z.confidence.any())
        self.assertFalse(z.correction.any())

    def test_invalid_scale_or_rgb(self):
        for bad in (np.ones((2,3)), np.zeros((2,5)), np.full((2,2), np.nan)):
            with self.assertRaises(ValueError):
                ContentRuntime(bad, 3)
        q, first, *_ = sample()
        with self.assertRaises(ValueError):
            q.plan(*first[:-1], first[-1].astype(float))

    def test_replay_audits_actual_partial_suffix(self):
        for wrong in (False, True):
            q, initial, late, _, scale, u, nominal = sample()
            slots = late[0]
            stop = np.array([7, 25, 25, 25])
            record = dict(stop=stop, sent=u.copy(), success=np.array([True,False,True,False]))
            record["sent"][0,7:] = 0.
            replay.first(q, initial[1], initial[2:], record)
            v = q.plan(*late)
            selected = v.choice.numpy()
            requests = alternatives(late[1].blocks)[np.arange(2), selected]
            issued = study.src.inverse_transform(requests, scale)
            stops = np.full((4,5),50,np.int16)
            stops[1,selected[0]] = 26
            sent = np.zeros((4,5,25,2), np.float32)
            sent[slots,selected] = issued
            sent[1,selected[0],1:] = 0.
            direct = np.zeros((4,25,2),np.float32)
            direct[slots] = nominal
            observed = dict(stop=stops,sent=sent,success=stops<50)
            if wrong:
                sent[1,selected[0],0] += 1.
                with self.assertRaises(ValueError):
                    replay.issued(q, slots, selected, direct, observed)
            else:
                self.assertEqual(replay.issued(q, slots, selected, direct, observed)[1], 26)

    def test_reject_nonempty_padding_and_premature_stop(self):
        q, initial, _, _, _, u, _ = sample()
        record = dict(stop=np.array([7, 25, 25, 25]), sent=u.copy(),
                      success=np.array([True,False,False,False]))
        with self.assertRaisesRegex(ValueError, "padding"):
            replay.first(q, initial[1], initial[2:], record)
        bad = dict(stop=np.array([[45]]), success=np.zeros((1,1), bool),
                   sent=np.zeros((1,1,25,2), np.float32))
        with self.assertRaisesRegex(ValueError, "stop"):
            replay.issued(q, np.array([0]), np.array([0]), u, bad)

    def test_all_stopped_including_exactly_at_25(self):
        for t in (11, 25):
            q, init, _, _, scale, u, _ = sample()
            record = dict(stop=np.full(4, t), sent=u.copy(), success=np.ones(4,bool))
            record["sent"][:,t:] = 0.
            replay.first(q, init[1], init[2:], record)
            empty = np.empty(0, np.int64)
            self.assertIsNone(replay.second(q, None, empty, {}, scale, record, None)[0])
            done = dict(stop=np.full((4,5), t), success=np.ones((4,5),bool),
                        sent=np.zeros((4,5,25,2), np.float32))
            self.assertEqual(replay.issued(q, empty, empty, u, done)[1], 0)
            self.assertEqual(q.storage["memory"], 0)

    def test_detached_nominal_fields_and_unselected_corruption(self):
        q, init, late, _, scale, u, final = sample()
        nominal = np.repeat(final[:,None], 5, 1)
        detached = replay.isolated({"command":nominal}, ("command",))["command"]
        nominal[:] = np.nan
        self.assertFalse(np.shares_memory(detached, nominal))
        np.testing.assert_array_equal(detached, final)
        prefix(q, init, u)
        chosen = q.plan(*late).choice.numpy()
        requests = alternatives(late[1].blocks)[np.arange(2),chosen]
        actual = study.src.inverse_transform(requests, scale)
        data = dict(sent=np.full((4,5,25,2),np.nan,np.float32), success=np.ones((4,5),bool),
                    stop=np.full((4,5),-1,np.int64))
        data["stop"][late[0],chosen] = 50
        data["sent"][late[0],chosen] = actual
        original = np.zeros((4,25,2),np.float32)
        original[late[0]] = final
        self.assertEqual(replay.issued(q, late[0], chosen, original, data), (study.digest(actual),50))

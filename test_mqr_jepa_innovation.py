"""Local, source-free invariants for the P0 address memory."""
from itertools import product
import unittest

import numpy as np

from mqr.jepa.innovation_memory import AddressMemory, InnovationBasis, Reader, write
from mqr.jepa.innovation_reference import ConfirmedMemory, ResidualReference


def stream(q, values=(), key=None):
    """One quiet frame, signed events, and a final address-only query."""
    return np.array([[0., 0., 0.], *[[v, *(q if key is None else key)] for v in values],
                     [0., *q]], dtype=np.float64)


class InnovationTests(unittest.TestCase):
    def test_frozen_reference_independent_source_fit_and_prefix(self):
        rng = np.random.default_rng(523)
        x = rng.normal(size=(160, 12))
        y = x @ rng.normal(size=(12, 6)) + rng.normal(scale=.1, size=(160, 6))
        y[::17] += 10.
        model = ResidualReference.fit(x, y, device="cpu")
        a, b = x - x.mean(0), y - y.mean(0)
        scale = np.ones(len(a))
        for i in range(7):
            matrix = np.linalg.solve(a.T @ (scale[:, None] * a) + .05 * np.eye(12),
                                     a.T @ (scale[:, None] * b))
            scale = .05 / (.05 + ((b - a @ matrix) ** 2).sum(1))
            if not i:
                np.testing.assert_allclose(matrix, model.linear, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrix, model.robust, rtol=1e-12, atol=1e-12)
        for key in ("raw", "ols", "distilled", "tracking", "clip", "highpass", "switch", "instant"):
            prefix = model.apply(x[:13], y[:13], key)
            np.testing.assert_allclose(prefix, model.apply(x, y, key)[:13], atol=1e-12)
            if key in ("distilled", "ols"):
                np.testing.assert_allclose(prefix, model.apply(x[:13], None, key), atol=1e-12)
        with self.assertRaises(ValueError):
            model.apply(x, None, "tracking")

    def test_query_confirmation_is_causal_and_expires(self):
        a, b = (1., 0.), (0., 1.)
        bank = ConfirmedMemory()
        for q in (a, b, a):
            bank.observe(bank.decide(stream(q)), success=True, delivered=True)
        self.assertFalse(bank.slots)
        old = bank.fingerprint()
        for _ in range(100):
            self.assertEqual(bank.decide(stream(a)).uid, -1)
        self.assertEqual(old, bank.fingerprint())
        bank.observe(bank.decide(stream(a)), success=True, delivered=True)
        self.assertEqual(bank.created, 1)
        for _ in range(32):
            bank.observe(bank.decide(stream(a)), success=True, delivered=True)
        for _ in range(2):
            bank.observe(bank.decide(stream(b)), success=True, delivered=True)
        self.assertEqual(len(bank.pending), 2)
        self.assertEqual(bank.created, 1)
        bank.observe(bank.decide(stream(b)), success=False, delivered=False)
        self.assertEqual(bank.created, 2)
        self.assertFalse(bank.pending)

    def test_selected_branch_only_and_no_feedback_between_pairs(self):
        from experiments.mqr_jepa_innovation_memory import train, evaluate
        query = (1., 0.)
        data = [stream(query, s) for s in product((-1, 1), repeat=4)]
        table = np.zeros((len(data), 2, 2), dtype=bool)
        table[:, :, 1] = True
        for i, sequence in enumerate(data):
            table[i, int(sequence[-3, 0] > 0), 0] = True
        a, b = AddressMemory(), AddressMemory()
        old = train(a, data, table)
        changed = table.copy()
        for i, side in enumerate(old["positive"]):
            changed[i, int(side == "0")] = ~changed[i, int(side == "0")]
        self.assertEqual(old, train(b, data, changed))
        self.assertEqual(a.fingerprint(), b.fingerprint())
        frozen = a.fingerprint()
        pairs = np.arange(len(data)) // 2
        first = evaluate(a, data, table, pairs, seed=821)
        second = evaluate(a, data, ~table, pairs[::-1], seed=951)
        self.assertEqual(first["commit_sha256"], second["commit_sha256"])
        self.assertEqual(first["hits"] + second["hits"], len(data))
        self.assertEqual(a.fingerprint(), frozen)
        with self.assertRaises(ValueError):
            evaluate(a, data, table, np.arange(len(data)), seed=12)

    def test_noncommuting_orientation_preserving_and_zero_drift(self):
        vectors = np.eye(6).reshape(6, 3, 2)
        a, b = [np.stack([write(v, sign).ravel() for v in vectors]) for sign in (1, -1)]
        for matrix in (a, b):
            np.testing.assert_array_equal(matrix.T @ matrix, np.eye(6))
            self.assertEqual(np.linalg.det(matrix), 1.)
        self.assertGreater(np.linalg.norm(a @ b - b @ a), 1.)
        q = (1., 0.)
        bank = AddressMemory()
        bank.observe(bank.decide(stream(q)), success=False, delivered=False)
        x = stream(q, (1, 1, -1, -1))
        padded = np.vstack([x[:-1], np.zeros((256, 3)), x[-1:]])
        self.assertEqual(bank.decide(x), bank.decide(padded))
        self.assertAlmostEqual(np.linalg.norm(bank.decide(x).state) ** 2, 3., places=13)

    def test_linear_source_mixing_and_causality(self):
        rng = np.random.default_rng(251)
        mixing = rng.normal(size=(4, 6))
        source = []
        for _ in range(96):
            theta = rng.uniform(0., 2*np.pi, 16)
            v = rng.choice([-1., 1.], 16)
            a = np.column_stack((v, np.cos(theta), np.sin(theta), np.zeros(16)))
            flag = rng.choice([-1., 1.])
            source.append(np.vstack([np.zeros(4), a, np.zeros((12, 4)), [0, 0, 0, flag],
                                     [0, np.cos(theta[0]), np.sin(theta[0]), flag]]) @ mixing)
        basis = InnovationBasis.fit(source, idle=.0001)
        first = basis.encode(source[1])
        altered = source[1].copy()
        altered[-1] = source[5][-1]
        np.testing.assert_array_equal(first[:-1], basis.encode(altered)[:-1])
        self.assertAlmostEqual(basis.spectrum[0], 0., places=12)
        self.assertTrue((first[17:29] == 0).all())
        with self.assertRaises(ValueError):
            InnovationBasis.fit([np.zeros((20, 6))] * 16, idle=0.)

    def test_no_cold_history_or_unexecuted_feedback(self):
        q = (1., 0.)
        bank = AddressMemory()
        x = stream(q, (-1, 1, -1, 1))
        new = bank.decide(x)
        self.assertEqual((new.writes, new.uid, new.state), (0, -1, ()))
        self.assertEqual(len(bank.slots), 0)
        bank.observe(new, success=True, delivered=True)
        self.assertEqual(bank.slots[0].reader.updates, 0)
        choice = bank.decide(x)
        self.assertEqual(choice.writes, 4)
        bank.observe(choice, success=False, delivered=False)
        self.assertEqual(bank.slots[0].reader.digest(), choice.reader_digest)
        with self.assertRaises(ValueError):
            bank.observe(choice, success=True, delivered=True)
        bank.observe(bank.decide(x), success=False, delivered=True)
        self.assertEqual(bank.decide(x).side, -1)
        self.assertEqual(bank.slots[0].reader.updates, 1)

    def test_equivalent_rls_without_replay(self):
        rng = np.random.default_rng(929)
        x = rng.normal(size=(200, 6))
        y = rng.choice([-1, 1], len(x))
        read = Reader(6)
        for i, (h, target) in enumerate(zip(x, y), 1):
            read.fit_one(h, target)
            w = np.linalg.solve(np.eye(6) + x[:i].T @ x[:i], x[:i].T @ y[:i])
            np.testing.assert_allclose(read.weights, w, rtol=1e-12, atol=1e-13)

    def test_frozen_snapshot_and_true_dormancy(self):
        a, b = (1., 0.), (0., 1.)
        x = stream(a, (-1, 1, -1, 1))
        y = stream(b, (1, 1, -1, -1))
        for reset in (False, True):
            bank = AddressMemory(clear_after=128 if reset else None)
            for _ in range(2):
                bank.observe(bank.decide(x), success=False, delivered=True)
            previous = bank.decide(x)
            for _ in range(128):
                bank.observe(bank.decide(y), success=True, delivered=True)
            old = bank.fingerprint()
            now = bank.decide(x)
            self.assertEqual(now.uid, previous.uid)
            self.assertEqual(now.gap, 128)
            self.assertEqual(now.reader_digest != previous.reader_digest, reset)
            self.assertEqual(now.side, 1 if reset else -1)
            self.assertEqual(old, bank.fingerprint())
            self.assertEqual(bank.decide(stream(a, (-1, 1), key=b)).writes, 0)

    def test_fixed_storage_and_matched_fifo(self):
        rng = np.random.default_rng(1819)
        dynamic, fixed, fifo = AddressMemory(), AddressMemory(reserve=True), AddressMemory(method="fifo")
        self.assertLess(dynamic.payload, fixed.payload)
        initial = fixed.payload
        for _ in range(128):
            center = rng.choice([(1., 0.), (0., 1.), (-1., 0.), (0., -1.)])
            values = rng.choice([-1., 1.], 4)
            x = stream(center, values)
            ds = [m.decide(x) for m in (dynamic, fixed, fifo)]
            self.assertEqual(ds[0], ds[1])
            self.assertEqual(ds[0].writes, ds[2].writes)
            for m, d in zip((dynamic, fixed, fifo), ds):
                m.observe(d, success=d.side == int(values[-2]), delivered=True)
            self.assertEqual(dynamic.payload, fifo.payload)
            self.assertEqual(dynamic.event_bytes, fifo.event_bytes)
            self.assertEqual(fixed.payload, initial)
        self.assertEqual(dynamic.payload, initial)

    def test_order_is_decodable_without_coding_the_target_into_the_reader(self):
        q = (1., 0.)
        x, y = stream(q, (1, -1, 1, -1)), stream(q, (1, 1, -1, -1))
        for mode in ("sum", "fifo", "ring"):
            bank = AddressMemory(method=mode)
            bank.observe(bank.decide(x), success=False, delivered=False)
            for _ in range(8):
                for rows, target in ((x, 1), (y, -1)):
                    d = bank.decide(rows)
                    bank.observe(d, success=d.side == target, delivered=True)
            if mode == "sum":
                self.assertEqual(bank.decide(x), bank.decide(y))
            else:
                self.assertEqual((bank.decide(x).side, bank.decide(y).side), (1, -1))

    def test_all_four_write_sequences_and_capacity_limit(self):
        q = (1., 0.)
        for method in ("ring", "fifo"):
            bank = AddressMemory(method=method)
            bank.observe(bank.decide(stream(q)), success=False, delivered=False)
            for signs in product((-1, 1), repeat=4):
                d = bank.decide(stream(q, signs))
                if method == "ring":
                    a, b, c, e = signs
                    self.assertEqual(d.state, (-a * e, 0, 0, c, 0, b))
                bank.observe(d, success=d.side == signs[-2], delivered=True)
            for length in (2, 3, 4, 5, 6):
                count = sum(bank.decide(stream(q, signs)).side == signs[-2]
                            for signs in product((-1, 1), repeat=length))
                # A full cycle aliases the old penultimate sign with a new one.
                expected = 2**length if method == "fifo" or length <= 4 else 2**(length-1)
                self.assertEqual(count, expected)


if __name__ == "__main__":
    unittest.main()

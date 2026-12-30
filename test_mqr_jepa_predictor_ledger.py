"""Verify sign orientation and reject mislabeled training weights."""
import unittest

from analysis import mqr_jepa_predictor_ledger as ledger


class TestAuxiliaryBinding(unittest.TestCase):
    def test_integer_enumeration_ties_and_multiplicity(self):
        for x in ([0], [3, -2, 1, 2], [-1]*5, [0, 2, 0, -2], [1]*75+[3, -2]):
            y = ledger.signs.flips(x)
            self.assertEqual(ledger.coefficients(x), (int(y["numerator"]), int(y["denominator"])))

    def test_aggregate_preserving_weight_swap_rejected(self):
        rows = [dict(source=8, weight=w, arms={"multi_ring":dict(success=int(x > 0)),
                                                "frozen":dict(success=int(x < 0))})
                for w, x in zip(sorted(ledger.study.TRAIN), [1, -1, 0])]
        ref = dict(contrast=dict(net=[-1, 1, 0], origins=1, source_mean=0.), rescued=1, harmed=1)
        aux = ledger.signs.effects(rows, "frozen", ref)
        ledger.contrast(rows, ref, aux, "frozen")
        ref["contrast"]["net"] = [1, -1, 0]
        with self.assertRaises(ValueError):
            ledger.contrast(rows, ref, aux, "frozen")


if __name__ == "__main__":
    unittest.main()

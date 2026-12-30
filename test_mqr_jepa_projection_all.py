"""Numerical audit coverage tests with the original 16+4 micro-batch layout."""
import unittest
from unittest.mock import patch

from analysis import mqr_jepa_projection_all as full


class FullPrecisionTests(unittest.TestCase):
    def test_incomplete_tail_is_required(self):
        batch = dict(total=16*7*192, exceeded=3, correction=1.e-7)
        tail = dict(total=4*7*192, exceeded=1, correction=2.e-7)
        out = full.merge([batch]*23+[tail],372)
        self.assertEqual(out,dict(total=372*7*192, exceeded=70, correction=2.e-7))
        for wrong in ([batch]*23, [batch]*24, [tail]+[batch]*23):
            with self.assertRaises(ValueError):
                full.merge(wrong,372)

    def test_patch_is_local_to_selected_audit(self):
        module = full.control.motion.forecast.checked
        self.assertIs(module,full.precision.audit)
        before = module.correction
        with patch.object(module,"correction",full.precision.correction):
            self.assertIs(module.correction,full.precision.correction)
        self.assertIs(module.correction,before)

    def test_reject_invalid_exceedance(self):
        with self.assertRaises(ValueError):
            full.merge([dict(total=7*192,exceeded=7*192+1)],1)


if __name__ == "__main__":
    unittest.main()

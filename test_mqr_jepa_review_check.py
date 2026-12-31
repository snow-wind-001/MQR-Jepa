"""Small offline integrity tests for the dated independent-review checks."""
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis import mqr_jepa_review_check as review


class ReviewCheckTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "Interval reconstruction requires NumPy")
    def test_whole_batch_weights_preserve_time_and_camera_pairing(self) -> None:
        import numpy as np

        draws = np.array([list(range(14)), [1]*14, [9, 10]*7])
        runs = np.arange(6*56, dtype=float).reshape(6, 56)**2
        weights = review.episode_weights(draws)
        np.testing.assert_allclose(weights.sum(1), 1.)
        expected = runs.reshape(6, 14, 4)[:, draws].mean((2, 3))
        np.testing.assert_allclose(weights @ runs.T, expected.T)
        for wrong in ([[-1]*14], [[14]*14], [[0]*13], [[1.5]*14]):
            with self.assertRaises(ValueError):
                review.episode_weights(wrong)

    def test_symmetric_sign_flips_match_enumeration(self) -> None:
        for sample in ([], [0, 0], [1, 1, 1], [-2, 3, 0, 3], [5, -1, 2, 1]):
            extreme = sum(abs(sum(a*s for a, s in zip(sample, sign, strict=True))) >= abs(sum(sample))
                          for sign in product((-1, 1), repeat=len(sample)))
            self.assertEqual(review.exact_p(sample), extreme/(2**len(sample)))

    def test_holm_never_improves_after_a_tie(self) -> None:
        data = {"a": .02, "b": .02, "c": .01, "d": 1.}
        self.assertEqual(review.holm(data), {"c": .04, "a": .06, "b": .06, "d": 1.})
        with self.assertRaises(ValueError):
            review.holm({"nan": float("nan")})

    def test_parent_and_sidecar_are_both_required(self) -> None:
        with TemporaryDirectory() as temporary:
            p = Path(temporary)/"entry.json"
            sidecar = p.with_suffix(".verified.json")
            p.write_text('{"x": 1}')
            stamp = sha256(p.read_bytes()).hexdigest()
            sidecar.write_text(json.dumps(dict(record=stamp)))
            self.assertEqual(review.linked(p, stamp), {"x": 1})
            p.write_text('{"x": 2}')
            with self.assertRaises(ValueError):
                review.linked(p, stamp)
            later = sha256(p.read_bytes()).hexdigest()
            sidecar.write_text(json.dumps(dict(record=later)))
            self.assertEqual(review.read(p), {"x": 2})
            with self.assertRaises(ValueError):
                review.linked(p, stamp)


if __name__ == "__main__":
    unittest.main()

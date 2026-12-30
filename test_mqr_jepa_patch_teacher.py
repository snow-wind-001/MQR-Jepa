import unittest

import numpy as np

from analysis import mqr_jepa_patch_teacher as manual
from experiments import mqr_jepa_patch_teacher as labels


class TeacherTest(unittest.TestCase):
    def test_byte_and_patch_indices(self):
        x = np.zeros((3,2,224,224),dtype=bool)
        x[1,1,28,70] = True
        p = labels.pack(x)
        self.assertEqual(p[1,2*16+5,24],16)
        self.assertEqual(labels.unpack(p)[1,37,196],1)
        np.testing.assert_array_equal(x,manual.decode(p))

    def test_independent_bit_layout(self):
        x = np.random.default_rng(9876).random((17,2,224,224)) < .018
        p = labels.pack(x)
        np.testing.assert_array_equal(x,manual.decode(p))
        expected = x.reshape(17,2,16,14,16,14).transpose(0,2,4,1,3,5).reshape(17,256,392)
        np.testing.assert_array_equal(labels.unpack(p),expected)

    def test_continuous_or_additional_labels_prohibited(self):
        with self.assertRaises(ValueError):
            labels.pack(np.zeros((2,2,224,224), np.float32))
        with self.assertRaises(ValueError):
            labels.pack(np.zeros((2,3,224,224),bool))
        with self.assertRaises(ValueError):
            labels.unpack(np.zeros((2,50),np.uint8))


if __name__ == "__main__":
    unittest.main()

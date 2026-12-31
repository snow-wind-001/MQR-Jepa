"""Causal prefixes and paired counts for a context intervention at step 31."""
import unittest

from analysis.mqr_jepa_context_table import contrast


def records():
    a = dict(stops=[23,31,50]+[50]*97,hits=[1,1,0]+[0]*97,count=2)
    b = dict(stops=[23,50,50]+[50]*97,hits=[1,0,1]+[0]*97,count=2)
    c = dict(first=[0,31,34]+[0]*97,peak=[0.,.03,.00009]+[0.]*97,
             net=0,rescued=1,lost=1,issued=2,above=1,post_clamp=2)
    return a,b,c


class TestContextTable(unittest.TestCase):
    def test_steps_at_limit_and_early_stop(self):
        result = contrast(*records())
        self.assertEqual(result["alive"],99)
        self.assertEqual(result["different_stop"],1)
        self.assertEqual((result["rescued"],result["lost"]),(1,1))

    def test_cannot_credit_changes_before_prediction(self):
        for i,j in ((1,30),(1,32),(2,0)):
            a,b,c = records()
            c["first"][i] = j
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                contrast(a,b,c)

    def test_reject_corrupt_contrasts(self):
        for key in ("rescued","lost","net","above","post_clamp","issued"):
            a,b,c = records()
            c[key] -= 1
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                contrast(a,b,c)

    def test_no_hidden_change_on_clamped_actions(self):
        a,b,c = records()
        a["stops"][0] = 18
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            contrast(a,b,c)


if __name__=="__main__":
    unittest.main()

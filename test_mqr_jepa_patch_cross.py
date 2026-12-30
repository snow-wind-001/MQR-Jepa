from copy import deepcopy
import unittest

from analysis import mqr_jepa_patch_cross as audit


class TestCrossControl(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(weight=0,draw=42,slot=i,source=i+70,start=71,
                          arms={k:dict(success=i,stop=50-i,issued="a",final_error=[.1]) for k in audit.ARMS})
                     for i in range(2)]

    def test_match_by_origin_and_slot(self):
        self.assertEqual(audit.compare(self.rows,self.rows[::-1]),2)
        with self.assertRaises(ValueError):
            audit.compare(self.rows,self.rows[:1]*2)

    def test_preserved_success_but_wrong_plan_is_rejected(self):
        other = deepcopy(self.rows)
        other[0]["arms"]["fixed_joint"]["issued"] = "b"
        with self.assertRaises(ValueError):
            audit.compare(self.rows,other)

    def test_stop_and_final_error_checked(self):
        for k,v in (("final_error",[.2]),("stop",20)):
            other = deepcopy(self.rows)
            other[0]["arms"]["bypass"][k] = v
            with self.assertRaises(ValueError):
                audit.compare(self.rows,other)


if __name__=="__main__":
    unittest.main()

"""Control changes through the earlier hit and t25/t50 transition accounting."""
import unittest

import numpy as np

from analysis import mqr_jepa_directional_finish as evaluation


class FollowupTest(unittest.TestCase):
    def setUp(self):
        # Rows cover an early rescue, a later rescue, a tie through recovery and a loss.
        n = 4
        b = np.zeros((n,5),bool)
        b[0,1] = b[2,0] = b[3,0] = True
        a = np.pad(b,((0,0),(0,5)))
        c = a.copy()
        c[1,1] = c[2,1] = True
        self.initial = dict(success=b,stop=np.full_like(b,25,dtype=int),
                            sent=np.zeros((n,5,25,2)),effective=np.zeros((n,5,25,2)))
        self.tail = dict(success=c,active=~a,stop=np.where(a,25,50),
                         sent=np.zeros((n,10,25,2)),effective=np.zeros((n,10,25,2)))
        self.action = np.ones((n,len(evaluation.INDEX)),int)
        self.action[:,0] = 0

    def test_horizon_and_recovery(self):
        x = evaluation.join(self.initial,self.tail,self.action)
        self.assertEqual(x["success"][:,1].tolist(),[True,True,True,False])
        self.assertEqual(x["before"][:,1].tolist(),[True,False,False,False])
        x["weight"] = np.zeros(4)
        stats = evaluation.accounting(x)["controls"]["ring"]
        self.assertEqual(stats["first"],1)
        self.assertEqual(stats["final"],3)
        self.assertEqual(stats["transition"],[[1,1,0],[0,0,1],[0,0,1]])

    def test_issued_before_stop(self):
        self.initial["sent"][0,1,24,0] = .1
        self.tail["sent"][1,1,24,0] = .1
        self.tail["sent"][2,1,0,0] = .1
        x = evaluation.join(self.initial,self.tail,self.action)
        self.assertEqual(x["first_sent"][:,1].tolist(),[True,False,False,False])
        self.assertEqual(x["last_sent"][:,1].tolist(),[False,True,False,False])

    def test_t25_hit_cannot_be_unwon_and_local_arm_not_eligible(self):
        self.tail["success"][0,1] = False
        with self.assertRaises(ValueError):
            evaluation.join(self.initial,self.tail,self.action)
        self.tail["success"][0,1] = True
        self.action[0,1] = 5
        with self.assertRaises(ValueError):
            evaluation.join(self.initial,self.tail,self.action)


if __name__=="__main__":
    unittest.main()

"""Unit checks for real issued suffix accounting and the planned paired tests."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_marker_control as audit
from experiments import mqr_jepa_marker_control as run


class MarkerControlTests(unittest.TestCase):
    def controls(self):
        u = np.zeros((3,len(run.NAMES),25,2),np.float32)
        u[0,1:,3] = 1.
        u[0,4,4] = -1.
        return u,np.array([True,True,False])

    def test_equivalence_within_slot_only(self):
        u,live = self.controls()
        ids = run.mapping(u,live)
        self.assertTrue(np.all(ids[0,:5]==[0,1,1,1,4]))
        self.assertTrue(np.all(ids[1]==0))
        self.assertTrue(np.all(ids[2]==-1))
        u[1,1,10,1] = -0.
        self.assertEqual(run.mapping(u,live)[1,1],1)
        u[2,1,0] = 1.
        with self.assertRaises(ValueError):
            run.mapping(u,live)

    def test_changed_only_after_success_is_ignored(self):
        u,live = self.controls()
        n = len(run.NAMES)
        stop = np.broadcast_to(np.array([29,50,25])[:,None],(3,n)).copy().astype(np.int16)
        y = stop<50
        data = dict(stop=stop,success=y,sent=u.copy(),effective=u.copy(),mapping=run.mapping(u,live))
        data["sent"][0,:,4:] = 0.
        data["effective"][0,:,4:] = 0.
        record = dict(live=live,eligible=np.zeros((2,n-1),bool),uncapped=np.zeros((2,n-1,25,2)))
        record["eligible"][0,:] = True
        base = dict(stop=np.array([29,29,25]),frames=np.zeros((3,3,224,224,3),np.uint8))
        data.update(raw=data["effective"].copy(),clipped=np.zeros_like(u,dtype=bool))
        result = audit.rows(record,u,data,base,1.)
        self.assertTrue(result["ring_plan"][0,4])
        self.assertFalse(result["ring_sent"][0,4])
        self.assertTrue(result["direct_sent"][0,4])
        self.assertFalse(result["ring_effective"][0,4])
        self.assertFalse(result["measured"].any())
        y[0,4] = False
        with self.assertRaises(ValueError):
            audit.rows(record,u,data,base,1.)

    def test_limit_changes_applied_total_even_for_same_requested_shift(self):
        u,live = self.controls()
        uncapped = np.zeros((2,len(run.NAMES)-1,25,2))
        uncapped[0,0,3] = [4.,0.]
        u[0,1,3] = [1.,0.]
        result = audit.dose(u,live,uncapped,1.)
        self.assertTrue(result["capped"][0,1])
        self.assertFalse(result["capped"][0,2])
        self.assertEqual(result["dose_before"][0,1,0],4.)
        self.assertEqual(result["dose_after"][0,1,0],1.)

    def test_raw_marker_rejects_other_backend(self):
        import argparse
        with self.assertRaises(ValueError):
            run.roots(argparse.Namespace(task="reacher",pilot=0,nvidia=True))

    def test_layout_rejects_invalid_fifty_step_success(self):
        u,live = self.controls()
        shape = u.shape[:2]
        t = np.full(shape,50,np.int16)
        t[2] = 25
        y = t<50
        data = dict(stop=t,success=y,mapping=run.mapping(u,live))
        for k in run.finish.FIELDS:
            data[k] = u.copy()
        data["inner"] = np.broadcast_to(live[:,None,None],(*shape,25)).astype(np.int8)
        first = {k:v[:,:1].copy() for k,v in data.items()}
        first["stop"][:] = 25
        base = {k:v[:,0].copy() for k,v in data.items() if k in run.FIELDS}
        self.assertEqual(int(audit.layout(first,u,data,base).sum()),2)
        y[1,0] = True
        with self.assertRaises(ValueError):
            audit.layout(first,u,data,base)

    def test_all_families(self):
        y = np.zeros((768,len(run.NAMES)),bool)
        y[:28,1] = True
        y[:27,2] = True
        group = dict(success=y,weight=np.repeat(audit.TRAIN,256))
        table = audit.statistics([group]*4,draws=31)
        self.assertEqual(len(table),12)
        self.assertEqual(table["uniform"]["net"],4)
        self.assertEqual(table["direct"]["weights"],[112,0,0])
        self.assertEqual(table["uniform"]["p"],.125)
        self.assertGreaterEqual(table["uniform"]["holm"],table["uniform"]["p"])

    def test_no_prediction_after_early_stop(self):
        live = np.array([True,False])
        record = dict(live=live,eligible=np.ones((1,len(run.NAMES)-1),bool))
        record["tracks"] = np.array([[[25,25,100,150,16,10,20,160]]*3])
        record["predicted"] = np.full((1,len(run.NAMES)-1,3,2),25.)
        base = dict(stop=np.array([30,24]),frames=np.zeros((2,3,224,224,3),np.uint8))
        base["frames"][0,0,20:30,20:30] = [10,20,160]
        result = audit.observed(record,base)
        self.assertEqual(int(result["measured"].sum()),1)
        self.assertAlmostEqual(result["errors"][0,0,0],np.sqrt(.5))
        record["eligible"][0,run.NAMES.index("plain")-1] = False
        result = audit.observed(record,base)
        self.assertEqual(result["measured"].sum(),1)
        self.assertFalse(result["full_overlap"].any())
        base["frames"][1,0,0] = 1
        with self.assertRaises(ValueError):
            audit.observed(record,base)


if __name__=="__main__":
    unittest.main()

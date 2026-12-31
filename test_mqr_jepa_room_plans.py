"""Deterministic checks of recording isolation, private observations and stop boundaries."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_room_plans as audit

run = audit.run


class RoomTests(unittest.TestCase):
    def test_single_row_preserves_last_action_layout(self):
        for n in (1, 3):
            history = torch.arange(n*10).view(n, 1, 10)
            plans = []
            for j in range(5):
                last = audit.last_action(history[:, :1], plans)
                self.assertTrue(torch.equal(last, history[:, -1:]))
                self.assertEqual(last.storage_offset(), 10*j)
                self.assertEqual(last.stride(), history[:, -1:].stride())
                command = last[:, 0]+1
                plans.append(command)
                history[:, -1] = command
                history = torch.cat([history, command[:, None]], 1)

    def test_unique_balanced_origins(self):
        n = run.inputs.POOL[run.TASK]
        data = np.column_stack((np.arange(n), -np.ones(n,int)))
        lengths = np.arange(n)%100+26
        excluded = set(range(1936))
        groups = run.split(data,lengths,excluded)
        full = np.vstack(list(groups.values()))
        self.assertEqual(len(full),sum(run.SIZES.values()))
        self.assertEqual(len(set(full[:,0])),len(full))
        self.assertTrue(excluded.isdisjoint(full[:,0]))
        self.assertTrue((full[:,1]+25<lengths[full[:,0]]).all())
        for k,x in groups.items():
            jobs = run.batches(x,k)
            self.assertEqual({w:len(jobs)//3 for w in run.TRAIN},
                {w:sum(item["weight"]==w for item in jobs.values()) for w in run.TRAIN})
        data[1] = data[0]
        with self.assertRaises(ValueError):
            run.split(data,lengths,excluded)

    def test_first_hit_masks(self):
        masks = np.array([True,True,True,False])
        stop = np.array([1,25,50,50])
        np.testing.assert_array_equal(audit.active_rows(masks,stop),[2,3])
        with self.assertRaises(ValueError):
            audit.active_rows(masks,stop-1)
        np.testing.assert_array_equal(audit.active_rows(masks[:2],stop[:2]),[])

    def test_measured_rgb_reconstruction(self):
        rgb = np.zeros((2,224,224,3),np.uint8)
        rgb[0,31:42,13:27,1] = 200
        rgb[1,189:202,2:13,0] = 215
        coords = run.marker.detect(rgb)
        self.assertLess(audit.visual(rgb,coords),1.e-11)
        coords[1,0] += .1
        with self.assertRaises(ValueError):
            audit.visual(rgb,coords)


if __name__=="__main__":
    unittest.main()

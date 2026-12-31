"""Compact history equivalence on changing slots, chroma thresholds, and actual issued actions."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa import marker_state as state
from test_mqr_jepa_marker_runtime import prepared, prefix


class MarkerStateTests(unittest.TestCase):
    def test_chroma_full_range_and_boundary(self):
        rng = np.random.default_rng(6219)
        frames = rng.integers(0,256,size=(7,224,224,3),dtype=np.uint8)
        frames[:3] = 10
        frames[1,0,:2,0] = [250,226]
        frames[2,0,:2,2] = [255,230]
        for x in (frames,frames[:,::-1,::-1,::-1]):
            np.testing.assert_array_equal(state.measure(x),state.response.detect(x))
        with self.assertRaises(ValueError):
            state.measure(frames.astype(np.float32))

    def test_profiles_and_all_live_commands_match(self):
        for d in (2,5):
            for mode in state.MarkerState.MODES:
                ref, first, second, commands, (_,_,scale) = prepared(d,mode)
                app = state.MarkerState(scale,3,mode)
                prefix(ref,first,commands)
                prefix(app,first,commands)
                self.assertIsNone(app._first)
                self.assertEqual(app.storage()["first_path"],0)
                if mode=="ring":
                    self.assertEqual(app.storage()["key"],3*8*(192+d+1))
                    self.assertLess(sum(app.storage().values()),sum(ref.storage().values())/2)
                if mode=="uniform":
                    self.assertEqual(app.storage()["key"],0)
                actual, baseline = app.plan(*second),ref.plan(*second)
                self.assertEqual(app.storage()["key"],0)
                for x,y in zip(actual,baseline,strict=True):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                for t in range(25):
                    live = [0,2] if t<8 else [2] if t<19 else []
                    p = commands[:,1,t]
                    np.testing.assert_array_equal(app.send(p,live),ref.send(p,live))

    def test_owned_key_survives_mutation(self):
        ref, first, second, cmd, (_,_,scale) = prepared()
        app = state.MarkerState(scale,3)
        prefix(app,first,cmd)
        prefix(ref,first,cmd)
        first[1].prediction.fill_(30.)
        first[1].command.fill_(1.)
        first[2].fill(10.)
        first[3].fill(5)
        torch.testing.assert_close(app.plan(*second).command,ref.plan(*second).command,rtol=0,atol=0)

    def test_reject_changed_inputs(self):
        _,first,second,u,(_,_,scale) = prepared()
        app = state.MarkerState(scale,3)
        prefix(app,first,u)
        slots,path,h,x,g = second
        for fields in ((slots,path,h+1,x,g),(slots,path,h,x,g^1),([1,2],path,h,x,g)):
            with self.assertRaises(ValueError):
                app.plan(*fields)
        app.plan(*second)
        with self.assertRaises(ValueError):
            app.plan(*second)
        with self.assertRaises(ValueError):
            state.MarkerState(scale,3,"reverse")

    def test_first_memory_key_deterministic_under_selection(self):
        for width in (2,5):
            _,first,_,_,_ = prepared(width)
            key = state.last_key(first[1],"ring")
            self.assertFalse(key.requires_grad)
            self.assertEqual(key.untyped_storage().nbytes(),key.element_size()*key.numel())
            np.testing.assert_allclose(key.norm(dim=1).numpy(),1.,atol=1.e-13,rtol=0.)
            row = state.Path(*(v[[1]] for v in (first[1].start,first[1].prediction,first[1].command)))
            torch.testing.assert_close(state.last_key(row,"ring"),key[[1]],atol=0.,rtol=0.)

    def test_timing_masks_and_bytes(self):
        from analysis import mqr_jepa_marker_state as verify
        samples = np.ones((2,24,3),np.int64)*200000
        np.testing.assert_allclose(verify.timing(samples)[:,3],.6)
        with self.assertRaises(ValueError):
            verify.timing(samples[:,1:])
        for mode in state.MarkerState.MODES:
            _,first,second,u,(_,_,scale) = prepared(mode=mode)
            a,b = verify.bytes_used("compact",mode,3,2,scale)
            app = state.MarkerState(scale,3,mode)
            prefix(app,first,u)
            self.assertEqual(sum(app.storage().values()),a)
            app.plan(*second)
            self.assertEqual(sum(app.storage().values()),b)

    def test_empty_second_proposal(self):
        from experiments import mqr_jepa_marker_state as experiment
        _,first,_,u,(_,_,scale) = prepared()
        _,path,history,x,g = first
        old = dict(start=path.start.numpy(),paths=path.prediction.numpy()[:,None],
                   requests=path.command.numpy()[:,None],commands=u,history=history)
        record = experiment.compare
        from unittest.mock import patch
        def cpu(z,y,u):
            return state.Path(*(torch.from_numpy(t) for t in (z,y,u)))
        with patch.object(experiment,"trajectory",cpu):
            actual = record(old,x,g,np.array([1,15,25]),dict(live=np.zeros(3,bool)),None,scale)
        self.assertEqual(actual["slots"],[])
        for row in actual["outputs"].values():
            self.assertEqual(set(row),{"bytes","first"})


if __name__=="__main__":
    unittest.main()

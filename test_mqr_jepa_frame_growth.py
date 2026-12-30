"""Conservation, distinct histories, delayed growth and no post-update leakage."""
from dataclasses import asdict
import unittest

import torch

from mqr.jepa import frame_growth as frame


def batch(bank, n=4):
    count = bank.rule.allocated
    x = torch.randn(n,count,16,dtype=torch.double)
    forecast = bank.issue(x)
    live = torch.arange(n)<n-1
    q = torch.randn(n-1,5,count,16,dtype=torch.double)
    score = torch.full((count,3,n-1,5),.3,dtype=torch.double)
    score[:,:,:,2] = .9
    post = bank.choose(live,q,score)
    return forecast,post


class FramesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261230)
        self.like = torch.empty(0,dtype=torch.double)

    def test_first_column_matches_locked_writer(self):
        x = frame.value.Events(torch.randn(5,5,20,dtype=torch.double),
                               torch.randn(5,5,5,10,dtype=torch.double))
        model = frame.value.ReturnMemory("ring",2).double()
        u = frame.features(model,x,3,"ordered")
        torch.testing.assert_close(u[:,:,0],model.encode(*x)/4,rtol=1.e-13,atol=1.e-13)
        actual = u+frame.starts(u,3)
        gram = actual@actual.transpose(-1,-2)
        torch.testing.assert_close(gram,torch.eye(3,dtype=torch.double).expand_as(gram),rtol=1.e-14,atol=1.e-14)
        for style in ("ordered","sum","swap","recent"):
            sub = frame.features(model,x,1,style)
            torch.testing.assert_close(sub,frame.features(model,x,3,style)[:,:,:1])

    def test_first_column_can_alias_distinct_histories(self):
        # Both histories rotate (2,3) through pi/2 in three bounded writes.
        # Coordinates (1,2) are now zero in column one but not in column two.
        code = torch.zeros(2,5,16,dtype=torch.double)
        code[:,:3,1] = torch.pi/(6*.65)
        code[1,3,8] = .8
        self.assertLess(float(code.abs().max()),1.)
        u = frame.columns(code,2)
        torch.testing.assert_close(u[0,0],u[1,0],rtol=0.,atol=1.e-14)
        self.assertGreater(float((u[1,1]-u[0,1]).norm()),.1)

    def test_ordered_product_and_set_control(self):
        code = torch.randn(9,5,16,dtype=torch.double)
        perm = code[:,[0,2,1,3,4]]
        torch.testing.assert_close(frame.columns(code,3,"sum"),frame.columns(perm,3,"sum"))
        torch.testing.assert_close(frame.columns(code,3,"swap"),frame.columns(perm,3))
        self.assertGreater(float((frame.columns(code,3)-frame.columns(perm,3)).abs().max()),.1)

    def test_selected_only_no_current_label_in_issued_output(self):
        bank = frame.FrameBank("grow",self.like,4)
        prediction,post = batch(bank)
        self.assertFalse(prediction.innovation.any())
        self.assertFalse(post.correction.any())
        self.assertEqual(post.action.tolist(),[2]*3)
        x = torch.randn(3,4,dtype=torch.double)
        with self.assertRaises(ValueError):
            bank.commit(x,torch.ones(3,5,dtype=torch.bool))
        with self.assertRaises(ValueError):
            bank.issue(prediction.support)
        old = post.scores.clone()
        y = torch.tensor([True,False,True])
        report = bank.commit(x,y)
        self.assertEqual(report["event"],"collect")
        self.assertTrue(torch.equal(post.scores,old))
        self.assertFalse(prediction.innovation.any())
        a = prediction.support[:3,0]
        b = post.query[:,2,0]
        torch.testing.assert_close(bank.vision[0].rhs,a.T@x)
        torch.testing.assert_close(bank.value[0].rhs,b.T@(y.double()-.9)[:,None])
        with self.assertRaises(ValueError):
            bank.commit(x,y)
        self.assertGreater(float(bank.issue(prediction.support).innovation.abs().max()),0.)

    def test_proposal_starts_neutral_and_has_cost(self):
        bank = frame.FrameBank("grow",self.like,4)
        initial = bank.nbytes
        for i in range(2):
            batch(bank,5)
            result = bank.commit(torch.randn(4,4,dtype=torch.double),torch.ones(4,dtype=torch.bool))
        self.assertEqual(result["event"],"propose")
        self.assertEqual(bank.nbytes,initial*2)
        prior,post = batch(bank,5)
        self.assertEqual(prior.depth,1)
        self.assertTrue(torch.equal(prior.innovation[:,0],prior.innovation[:,1]))
        self.assertTrue(torch.equal(post.correction[:,:,0],post.correction[:,:,1]))

    def test_mutating_issued_copies_cannot_rewrite_selected_update(self):
        bank = frame.FrameBank("grow",self.like,4)
        prediction,plans = batch(bank)
        a,b = prediction.support[:3,0].clone(),plans.query[:,2,0].clone()
        self.assertEqual(bank.pending_bytes,8*((4+16)*4+115*3+3)+4)
        for tensor in (*prediction[:2],*plans):
            tensor.zero_()
        obs = torch.randn(3,4,dtype=torch.double)
        reward = torch.tensor([False,True,True])
        event = bank.commit(obs,reward)
        self.assertAlmostEqual(event["brier"][0],.83)
        torch.testing.assert_close(bank.vision[0].rhs,a.T@obs)
        torch.testing.assert_close(bank.value[0].rhs,b.T@(reward.double()-.9)[:,None])
        self.assertEqual(bank.pending_bytes,0)

    def test_cannot_admit_on_training_batch_or_just_one_metric(self):
        gate = frame.Admission.build("grow")
        self.assertEqual(gate.observe(6,0,0),"collect")
        self.assertEqual(gate.observe(2,0,0),"propose")
        self.assertEqual(gate.observe(0,0,0),"absent")
        self.assertEqual(gate.observe(10,80.,80.),"train")
        for i in range(4):
            event = gate.observe(3,.001,-.01)
        self.assertEqual((event,gate.depth),("retain",1))
        for i in range(4):
            event = gate.observe(1,1.,1.)
        self.assertEqual(event,"evaluate")
        self.assertEqual(gate.observe(4,.1,.1),"admit")
        self.assertEqual((gate.depth,gate.allocated),(2,3))
        self.assertFalse(gate.trained)
        self.assertEqual(gate.observe(3,1.,1.),"train")
        for i in range(4):
            event = gate.observe(2,.1,.1)
        self.assertEqual((event,gate.depth,gate.allocated),("admit",3,3))
        self.assertEqual(gate.observe(2,.1,.1),"fixed")

    def test_replay_and_no_eligible_suffix(self):
        for kind in frame.KINDS:
            bank = frame.FrameBank(kind,self.like,4)
            forecast,post = batch(bank,1)
            before = bank.nbytes
            result = bank.commit(torch.empty(0,4,dtype=torch.double),torch.empty(0,dtype=torch.bool))
            self.assertEqual(result["used"],0)
            self.assertEqual(before,bank.nbytes)
            self.assertEqual(post.action.numel(),0)
            self.assertEqual(int(asdict(bank.rule)["batches"]),1)
            self.assertTrue(torch.equal(forecast.innovation,torch.zeros_like(forecast.innovation)))


if __name__=="__main__":
    unittest.main()

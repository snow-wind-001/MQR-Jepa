"""Online admission, geometric closure and contribution to the actual contact command."""
import unittest

import torch

from mqr.jepa import contact_online as m


def sample(n=12):
    q = torch.randn(n,5,48,dtype=torch.double)
    init = torch.randn(n,48,dtype=torch.double)
    return m.Encoding(torch.randn(n,4,dtype=torch.double),q,torch.randn_like(init),init,torch.randn_like(init))


class PathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(682)
        self.x = sample()

    def test_symmetry_and_reversal(self):
        q,z = self.x.q,self.x.initial
        a = m.loop(q,z)
        torch.testing.assert_close(a.norm(dim=1),z.norm(dim=1),atol=1.e-13,rtol=1.e-14)
        rev = torch.cat([q[:,:1],q[:,1:].flip(1)],1)
        torch.testing.assert_close(m.loop(rev,a),z,atol=1.e-13,rtol=1.e-14)
        torch.testing.assert_close(m.signed_area(rev),-m.signed_area(q))
        self.assertGreater(float((a-z).norm()),1.)

    def test_commuting_and_backtracking_cancel(self):
        q,z = self.x.q,self.x.initial
        for value in (m.loop(q,z,True),m.loop(q[:,:2],z),m.loop(q[:,[0,1,2,1,0]],z)):
            torch.testing.assert_close(value,z,atol=1.e-13,rtol=1.e-14)
        torch.testing.assert_close(m.loop(q+q[:,0:1]*3.,z),m.loop(q,z))

    def test_order_changes_despite_same_set(self):
        x = self.x
        change = x._replace(q=x.q[:,[0,2,1,3,4]])
        torch.testing.assert_close(m.features(change,"sum"),m.features(x,"sum"))
        torch.testing.assert_close(m.features(change,"double"),m.features(x,"swap"))
        self.assertFalse(torch.equal(m.features(change,"double"),m.features(x,"double")))

    def test_automatic_derivative_closed_branch(self):
        q = self.x.q[:2,:,:6].requires_grad_()
        state = self.x.initial[:2,:6]
        self.assertTrue(torch.autograd.gradcheck(lambda x:m.loop(x,state),(q,),fast_mode=True))

    def test_shapes_and_failures(self):
        for name,width in m.DIM.items():
            output = m.features(self.x,name)
            self.assertEqual(output.shape,(12,width))
        with self.assertRaises(ValueError):
            m.loop(self.x.q[:,:,1:],self.x.initial[:,1:])
        with self.assertRaises(ValueError):
            m.features(self.x._replace(gru=None),"gru")


class OnlineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6822)
        self.x = sample()
        self.mask = torch.ones(12,dtype=torch.bool)
        self.truth = self.x.pose.clone()
        self.truth[:,:2] += torch.linspace(-.5,.5,12,dtype=torch.double)[:,None]

    def test_never_reuse_labels(self):
        a,b = m.Stream("single","cpu"),m.Stream("single","cpu")
        p = a.submit(self.x)
        with self.assertRaises(RuntimeError):
            a.submit(self.x)
        with self.assertRaises(RuntimeError):
            b.observe(p,self.truth,self.mask)
        with self.assertRaises(ValueError):
            a.observe(p,self.truth[:2],self.mask)
        first = a.snapshot()
        a.observe(p,self.truth,self.mask)
        with self.assertRaises(RuntimeError):
            a.observe(p,self.truth,self.mask)
        self.assertTrue(torch.equal(p.deployed,self.x.pose))
        self.assertTrue(torch.equal(first(self.x),self.x.pose))
        self.assertFalse(torch.equal(a.snapshot()(self.x),self.x.pose))

    def test_only_eligible_histories(self):
        a,b = m.Stream("single","cpu"),m.Stream("single","cpu")
        self.mask[::2] = False
        damaged = self.truth.clone()
        damaged[~self.mask] = float("nan")
        for stream,labels in ((a,self.truth),(b,damaged)):
            stream.observe(stream.submit(self.x),labels,self.mask)
            self.assertEqual(stream.base.count,6)
        torch.testing.assert_close(a.snapshot().weight,b.snapshot().weight)

    def test_ridge_matches_batch_with_identity_rows(self):
        reader = m.Stream("double","cpu")
        features, errors = [],[]
        for i in range(3):
            x = sample()
            data = reader.submit(x)
            reader.observe(data,self.truth,self.mask)
            features.append(m.features(x,"double"))
            errors.append(self.truth-x.pose)
        X,Y = torch.cat(features),torch.cat(errors)
        d = X.size(1)
        w = torch.linalg.lstsq(torch.cat((X,torch.eye(d,dtype=X.dtype))),
                               torch.cat((Y,Y.new_zeros(d,4)))).solution
        torch.testing.assert_close(reader.snapshot().weight,w,atol=1.e-12,rtol=1.e-11)
        self.assertEqual(reader.storage(),(d*d+8*d)*8)

    def test_shadow_needs_two_new_batches_and_turns_off(self):
        s = m.Stream("grow","cpu")
        occupied = s.storage()
        row = s.observe(s.submit(self.x),self.truth,self.mask)
        self.assertTrue(row["created"])
        self.assertIsNone(row["mse_advantage"])
        self.assertGreater(s.storage(),occupied)
        for i in (1,2):
            p = s.submit(sample())
            self.assertEqual(p.selected,"single")
            self.assertIsNotNone(p.candidate)
            row = s.observe(p,p.candidate,self.mask)
            self.assertEqual(row["streak"],i)
        p = s.submit(sample())
        self.assertEqual(p.selected,"double")
        self.assertTrue(torch.equal(p.deployed,p.candidate))
        self.assertEqual(s.observe(p,p.base,self.mask)["next"],"single")

    def test_no_growth_without_information(self):
        s = m.Stream("grow","cpu")
        for i in range(3):
            flag = self.mask & (torch.arange(12)<3) if i==0 else self.mask
            row = s.observe(s.submit(self.x),self.truth if i==0 else self.x.pose,flag)
            self.assertFalse(row["created"])
            self.assertIsNone(s.candidate)

    def test_controls_and_once(self):
        for name in m.ARMS:
            s = m.Stream(name,"cpu")
            p = s.submit(self.x)
            self.assertTrue(torch.equal(p.deployed,self.x.pose))
            for i in range(3):
                s.observe(p if not i else s.submit(self.x),self.truth,self.mask)
            count = 0 if name=="frozen" else 12 if name=="once" else 36
            self.assertEqual(s.base.count,count)

    def test_equivalent_copy_and_matched_restart(self):
        a,b = [m.Stream(name,"cpu") for name in ("normalized","single")]
        for reader in (a,b):
            reader.observe(reader.submit(self.x),self.truth,self.mask)
        test = sample()
        torch.testing.assert_close(a.snapshot()(test),b.snapshot()(test),atol=1.e-13,rtol=1.e-13)
        c = m.Stream("restart","cpu")
        row = c.observe(c.submit(self.x),self.x.pose,self.mask)
        self.assertFalse(row["created"])
        row = c.observe(c.submit(self.x),self.truth,self.mask)
        self.assertTrue(row["created"])
        self.assertEqual((c.base.count,c.candidate.count),(24,12))
        torch.testing.assert_close(c.candidate.snapshot()(test),b.snapshot()(test))

    def test_partial_batch_updates_without_admission_vote(self):
        a = m.Stream("preallocated","cpu")
        a.observe(a.submit(self.x),self.truth,self.mask)
        before = a.candidate.count
        row = a.observe(a.submit(self.x),self.truth,torch.arange(12)<2)
        self.assertEqual(row["streak"],0)
        self.assertEqual(row["candidate_observations"],before+2)
        self.assertIsNone(row["mse_advantage"])


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2437)
        x = torch.ones(5,2,9,dtype=torch.double)
        x[:,1,5] = 0.
        x[:,0,0] += .3
        goal = x.clone()
        goal[:,1,1] += 3.
        self.p = m.Plan(x,goal,torch.randn(5,5,2),torch.randn(5,25,2)*.07,torch.randn(5,192),
                        torch.randn(5,5,192),.2)
        self.net = m.cp.od.ObjectDynamics().double().eval().requires_grad_(False)
        self.net.output.weight.normal_(std=.02)
        self.response = m.cp.od.Motion(17.,4.)

    def test_no_post_stop_labels(self):
        p = self.p
        slots = torch.tensor([1,3,4])
        measured = p.goal[slots].clone()
        measured[1,1,8] = 0
        y,mask = m.labels(p,slots,measured)
        self.assertEqual(mask.tolist(),[False,True,False,False,True])
        self.assertFalse(y[~mask].any())
        with self.assertRaises(ValueError):
            m.labels(p,slots.flip(0),measured)

    def test_forecast_matches_physical_plan_not_nominal(self):
        x = self.p
        reference = m.cp.linearize(self.net,x.image,x.goal,x.previous[:,-1],x.nominal,x.initial,
                                   m.cp.od.increments(x.initial,x.path),self.response,x.limit)
        for name in ("single","double"):
            reader = m.Calibrated(self.net,m.Stream(name,"cpu").snapshot())
            with torch.inference_mode():
                sent,actual,linear,adjustment = m.act(x,self.response,reader)
            self.assertTrue(torch.equal(linear.pose,reference.pose))
            self.assertTrue(torch.equal(linear.derivative,reference.derivative))
            self.assertTrue(torch.equal(sent[:,20:],x.nominal[:,20:]))
            self.assertFalse(torch.equal(sent,x.nominal))
            self.assertFalse(torch.equal(actual.pose,linear.pose))
            expected = self.net(*m.geometry(x,sent,self.response)).pose[:,-1]
            torch.testing.assert_close(actual.pose,expected)

    def test_learned_readout_derivative_moves_commands(self):
        x = self.p
        fixed = m.Stream("double","cpu")
        before = m.act(x,self.response,m.Calibrated(self.net,fixed.snapshot()))
        w = torch.zeros(101,4,dtype=torch.double)
        w[-48:] = torch.randn_like(w[-48:])
        calibrated = m.Calibrated(self.net,m.Readout("double",w))
        sent,_,lin,_ = m.act(x,self.response,calibrated)
        self.assertFalse(torch.equal(before[0],sent))
        self.assertFalse(torch.equal(before[2].derivative,lin.derivative))
        d = torch.randn(5,8,dtype=torch.double)
        def predict(eps):
            u = x.nominal.double()+m.cp.project(d)*x.limit*eps
            positions = m.cp.od.trajectory(x.image,x.previous[:,-1].double(),u,self.response)
            return calibrated(m.cp.od.geometry(positions),m.cp.od.increments(x.initial,x.path).double()).pose[:,-1]
        diff = (predict(1.e-5)-predict(-1.e-5))/(2.e-5)
        torch.testing.assert_close((lin.derivative@d[:,:,None])[:,:,0],diff,atol=1.e-9,rtol=1.e-6)


if __name__ == "__main__":
    unittest.main()

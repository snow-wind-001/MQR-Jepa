"""Causal and numerical checks for shared action-visual response estimation."""
import unittest

import numpy as np
import torch

from mqr.jepa import reciprocal as model
from mqr.jepa.recording_memory import Prefix


def random_data(n, d, seed=73):
    g = torch.Generator().manual_seed(seed)

    def sample(*dims):
        return torch.randn(n, *dims, generator=g, dtype=torch.float64)

    p = Prefix(sample(6,d),sample(25,2),sample(5,d))
    return p, sample(25,2), sample(d)


def rotation(v, u):
    d = v.shape[0]
    eye = np.eye(d+2)
    a, b = np.linalg.norm(v), np.linalg.norm(u)
    if a*b == 0:
        return eye
    x = np.r_[v/a, 0., 0.]
    y = np.r_[np.zeros(d), u/b]
    t = np.arctan(a*b)
    k = np.outer(x,y)-np.outer(y,x)
    return eye + np.sin(t)*k + (1.-np.cos(t))*(k@k)


class TestReciprocal(unittest.TestCase):
    def setUp(self):
        self.base = random_data(49,7)
        self.data = random_data(6,7,89)

    def test_full_rotation_and_inverse(self):
        v = self.data[0].frames[:,:5].clone()
        u = self.data[0].past[:,:5].clone()
        v[0,1] = 0.
        u[1,3] = 0.
        v[2] = 0.
        h,err = model.memory(v,u,"ring")
        self.assertLess(err.item(),2.e-15)
        for i in range(len(h)):
            r = np.eye(9)
            for a,b in zip(v[i].numpy(),u[i].numpy()):
                r = rotation(a,b) @ r
            np.testing.assert_allclose(r[:7,-2:],h[i],atol=1.e-14)
        self.assertEqual(h[2].abs().max().item(),0.)
        self.assertLessEqual(torch.linalg.matrix_norm(h,ord=2).max().item(),1.+1.e-14)
        initial = torch.eye(9,dtype=v.dtype)[None,:,-2:].expand(len(v),-1,-1)
        state = initial.clone()
        for i in range(5):
            state = model.write(state,v[:,i],u[:,i])
        for i in reversed(range(5)):
            state = model.write(state,-v[:,i],u[:,i])
        torch.testing.assert_close(state,initial,atol=2.e-15,rtol=0.)

    def test_order_controls(self):
        v = self.data[0].frames[:,:5]
        u = self.data[0].past[:,:5]
        idx = [0,2,1,3,4]
        swapped = model.memory(v,u,"swap")[0]
        self.assertGreater((model.memory(v,u,"ring")[0]-swapped).norm(),.1)
        self.assertTrue(torch.equal(swapped,model.memory(v[:,idx],u[:,idx],"ring")[0]))
        for mode in ("last","sum","none"):
            torch.testing.assert_close(model.memory(v,u,mode)[0],model.memory(v[:,idx],u[:,idx],mode)[0])
        with self.assertRaises(ValueError):
            model.memory(v,u,"unknown")

    def test_interventions_never_refit_on_altered_history(self):
        pool = {k:model.Response(*self.base) for k in ("keep","off","reorder")}
        for i in range(3):
            p,u,y = random_data(4+i,7,100+i)
            plans = {k:m.plan(i,p,y,change=k)[0] for k,m in pool.items()}
            images = {k:m.predict(i,u) for k,m in pool.items()}
            for m in pool.values():
                m.update(i,y)
            for k in ("off","reorder"):
                self.assertFalse(torch.allclose(plans[k],plans["keep"]))
                self.assertFalse(torch.allclose(images[k],images["keep"]))
                self.assertTrue(torch.equal(pool[k].gram,pool["keep"].gram))
                for a,b in zip(pool[k].params,pool["keep"].params):
                    self.assertTrue(torch.equal(a,b))

    def test_full_prefix_and_accounting(self):
        m = model.Response(*self.base)
        rows = 0
        gram = torch.zeros_like(m.gram)
        for i,(p,u,y) in enumerate([self.base,self.data,random_data(9,7,100)]):
            x,_ = m.units.describe(p)
            a = m.units.actions(u,True)
            h = (x.h @ (a.reshape(-1,25,2).sum(1)/5.)[:,:,None]).squeeze(2)
            design = torch.cat((x.context,a,(y-x.current)/m.units.change,h),1)
            gram += design.T@design
            rows += len(y)
            if i:
                m.plan(i-1,p,y)
                m.predict(i-1,u)
                m.update(i-1,y)
            self.assertEqual(rows,m.rows)
            torch.testing.assert_close(gram,m.gram)
            for a,b in zip(model.fit(gram,rows,7),m.params):
                torch.testing.assert_close(a,b)
            for prec in m.params[-2:]:
                self.assertGreater(torch.linalg.eigvalsh(prec).min(),0.)
        self.assertEqual(m.nbytes,dict(columns_per_window=9*2*8, statistic=84**2*8,
                                        solution=8*(20*50+70*7+1+50**2+7**2),units=8*(19+3+7+5)))
        for bad in (gram[:-1,:-1],gram*2,gram.clone().fill_(float("nan"))):
            with self.assertRaises(ValueError):
                model.fit(bad,rows,7)

    def test_solution_in_image_space(self):
        p,u,y = self.data
        m = model.Response(*self.base)
        commands,prior,_ = m.plan(0,p,y)
        f = m.predict(0,u)
        x,_ = m.units.describe(p)
        a,b,g,cu,cy = m.params
        S = torch.eye(2,dtype=u.dtype).repeat(1,25)/5.
        for i in range(len(u)):
            op = b[-50:].T+g*x.h[i]@S
            center = x.context[i]@b[:-50]
            ca = torch.linalg.inv(cu)
            cb = torch.linalg.inv(cy)
            mu = prior[i].flatten()/m.units.action
            d = (y[i]-x.current[i])/m.units.change-center-op@mu
            post = mu+ca@op.T@torch.linalg.solve(cb+op@ca@op.T,d)
            torch.testing.assert_close(post*m.units.action,commands[i].flatten())
            expected = center+op@u[i].flatten()/m.units.action
            torch.testing.assert_close(f[i],x.current[i]+m.units.change*expected)

    def test_historical_correction_cannot_read_zero_sum_changes(self):
        p,u,_ = self.data
        m = model.Response(*self.base)
        x,_ = m.units.describe(p)
        off,_ = m.units.describe(p,"off")
        def correction(commands):
            v = m.units.actions(commands,False)
            return model.forecast(m.params,x,v)-model.forecast(m.params,off,v)
        torch.testing.assert_close(correction(u),correction(u.flip(1)),atol=1.e-14,rtol=0.)
        self.assertGreater(correction(u).norm(),1.e-6)

    def test_independent_conditioning_and_error_split(self):
        from analysis import mqr_jepa_reciprocal as audit
        p,u,y = self.base
        m = model.Response(*self.base)
        x,_ = m.units.describe(p)
        train = m.units.actions(u,True)
        d = (y-x.current)/m.units.change
        params = audit.refit(*(v.numpy() for v in (x.context,train,d,x.h)))
        self.assertAlmostEqual(params[2],m.params.gain.item(),places=12)
        p,u,y = self.data
        x,_ = m.units.describe(p)
        d = (y-x.current)/m.units.change
        command = m.units.actions(u,False)
        inv,f,_ = audit.evaluate(params,*(v.numpy() for v in (x.context,d,command,x.h)))
        np.testing.assert_allclose(inv,model.infer(m.params,x,d),atol=1.e-12)
        np.testing.assert_allclose(f,model.forecast(m.params,x,command),atol=1.e-12)
        parts = audit.components((inv-command.numpy()))
        self.assertTrue((parts["temporal"]>0.).all())
        self.assertTrue((parts["constant"]>0.).all())

    def test_no_goal_leakage_or_shared_storage(self):
        p,u,y = self.data
        m,n = (model.Response(*self.base) for _ in range(2))
        first = m.plan(0,p,y)
        altered = n.plan(0,p,2.*y)
        self.assertFalse(torch.equal(first[0],altered[0]))
        self.assertTrue(torch.equal(first[1],altered[1]))
        expected = m.predict(0,u)
        p.frames.zero_()
        p.past.fill_(100.)
        p.forecasts.zero_()
        first[0].zero_()
        altered[1].fill_(400.)
        self.assertTrue(torch.equal(n.predict(0,u),expected))
        u.fill_(100.)
        for learner in (m,n):
            learner.update(0,y)
        self.assertTrue(torch.equal(m.gram,n.gram))

    def test_fit_only_clipping_and_frozen(self):
        m = model.Response(*self.base)
        p,u,y = self.data
        u[0,0] = 1.e6
        self.assertGreater((m.units.actions(u,False)-m.units.actions(u,True)).abs().max(),100.)
        params = m.params
        m.plan(0,p,y)
        m.predict(0,u)
        m.update(0,y,learn=False)
        self.assertIs(params,m.params)
        self.assertEqual(m.rows,49)
        m.plan(1,p,y)
        with self.assertRaises(ValueError):
            m.plan(1,p,y)

    def test_failed_steps_are_atomic(self):
        m = model.Response(*self.base)
        p,u,y = self.data
        for action in (lambda:m.update(0,y),lambda:m.plan(1,p,y),lambda:m.predict(0,u),
                       lambda:m.plan(0,p,y.float()),lambda:m.plan(0,p,y*float("inf"))):
            with self.assertRaises(ValueError):
                action()
        m.plan(0,p,y)
        for action in (lambda:m.predict(1,u),lambda:m.update(0,y),lambda:m.predict(0,u[:1]),
                       lambda:m.predict(0,u*float("nan")),lambda:m.plan(0,p,y)):
            with self.assertRaises(ValueError):
                action()
        m.predict(0,u)
        for action in (lambda:m.predict(0,u),lambda:m.update(0,y[:1]),lambda:m.update(False,y),
                       lambda:m.update(0,y*float("nan"))):
            with self.assertRaises(ValueError):
                action()
        m.update(0,y)
        with self.assertRaises(ValueError):
            m.update(0,y)
        self.assertEqual(m.rows,55)


if __name__ == "__main__":
    unittest.main()

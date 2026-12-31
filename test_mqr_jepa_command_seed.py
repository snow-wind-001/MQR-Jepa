import unittest

import numpy as np
import torch

from analysis import mqr_jepa_command_seed as audit
from mqr.jepa import command_seed as seed


class CommandSeedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(550)
        self.u = torch.randn(7, 10, dtype=torch.float64)

    def test_full_reference(self):
        for name in seed.METHODS:
            net = seed.CommandMemory(name).double()
            self.assertEqual(sum(v.numel() for v in net.parameters()), 31264)
            h = net.for_history(self.u).initial_state(len(self.u))
            expected = audit.initialise(self.u.numpy(), audit.weights(audit.fit.state(net)), name)
            np.testing.assert_allclose(h.h.detach().numpy(), expected, atol=2.e-14, rtol=0.)
            self.assertEqual(h.count, 0)
            if name != "gru":
                torch.testing.assert_close(h.h.norm(dim=1), net.recurrent.initial.norm().expand(7),
                                           atol=2.e-14, rtol=0.)

    def test_recurrence_and_readout(self):
        z = torch.randn(7, 4, 192, dtype=torch.float64)
        commands = torch.randn(7, 4, 10, dtype=torch.float64)
        current = torch.randn_like(z)
        for name in seed.METHODS:
            net = seed.CommandMemory(name).double()
            with torch.no_grad():
                net.recurrent.output.weight.normal_(0., .01)
            for intervention in ("keep", "reset", "off"):
                h = net.for_history(self.u).initial_state(7)
                values = []
                for i in range(4):
                    value, h = net.correct(current[:, i], commands[:, i], z[:, i], h, intervention)
                    values.append(value)
                expected = audit.independent(current.numpy(), commands.numpy(), z.numpy(), self.u.numpy(),
                                             audit.fit.state(net), name, intervention)[0]
                np.testing.assert_allclose(torch.stack(values, 1).detach().numpy(), expected,
                                           atol=3.e-14, rtol=0.)

    def test_information_controls(self):
        swapped = self.u.view(-1, 5, 2)[:, [0, 2, 1, 3, 4]].reshape(-1, 10)
        for name in ("empty", "last", "recent", "sum", "ring", "gru", "flat"):
            net = seed.CommandMemory(name).double()
            a, b = (net.for_history(x).initial_state(7).h for x in (self.u, swapped))
            if name in ("ring", "gru", "flat"):
                self.assertGreater(float((a-b).detach().norm()), 1.e-6)
            else:
                torch.testing.assert_close(a, b, atol=1.e-14, rtol=0.)
            if name == "ring":
                self.assertTrue(torch.equal(b, net.for_history(self.u, "early").initial_state(7).h))

    def test_fresh_view_does_not_mutate_baseline(self):
        net = seed.CommandMemory("ring").double()
        keys = set(net.state_dict())
        u = self.u.requires_grad_(True)
        view = net.for_history(u)
        first = view.initial_state(7).h
        other = net.for_history(u*0.)
        self.assertFalse(torch.equal(first, other.initial_state(7).h))
        self.assertTrue(torch.equal(first, view.initial_state(7).h))
        self.assertEqual(keys, set(view.state_dict()))
        self.assertIs(view.recurrent, net.recurrent)
        first[0].sum().backward()
        self.assertGreater(u.grad[0].abs().min(), 0.)
        self.assertFalse(u.grad[1:].count_nonzero())
        self.assertFalse(net.recurrent.input.weight.grad[:, :-10].count_nonzero())
        self.assertGreater(net.recurrent.input.weight.grad[:, -10:].norm(), 0.)

    def test_wrong_history(self):
        net = seed.CommandMemory("ring").double()
        with self.assertRaises(ValueError):
            net.initial_state(7)
        with self.assertRaises(ValueError):
            net.for_history(self.u.view(-1, 5, 2))
        with self.assertRaises(ValueError):
            net.for_history(self.u).initial_state(8)
        with self.assertRaises(ValueError):
            net.for_history(self.u).for_history(self.u)
        with self.assertRaises(ValueError):
            net.for_history(self.u, "flat")
        self.u[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            net.for_history(self.u)


if __name__ == "__main__":
    unittest.main()

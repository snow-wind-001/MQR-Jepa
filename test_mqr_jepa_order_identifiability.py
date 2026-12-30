"""Identify the axes destroyed by the five-event no_error intervention."""
import unittest

import torch

from mqr.jepa import order_response as order


class OrderIdentifiabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(82144)
        self.events = torch.randn(11, 5, 2, 3, generator=generator, dtype=torch.float64).tanh() * .35

    def test_policy_no_error_annihilates_the_entire_order_readout(self) -> None:
        data = order.shadow.Inputs(torch.zeros(11, 50, 4, dtype=torch.float64),
                                   torch.zeros(11, 50, dtype=torch.float64), self.events)
        base = order.features("policy", data, "sum")
        masked = order.features("policy", data, "no_error")
        torch.testing.assert_close(masked[..., :base.size(-1)], base, rtol=0., atol=0.)
        self.assertLess(masked[..., base.size(-1):].abs().max().item(), 1.e-14)
        self.assertGreater(order.features("policy", data, "order")[..., base.size(-1):].norm(), .1)

    def test_visual_no_error_leaves_only_the_second_coordinate(self) -> None:
        data = order.shadow.Inputs(torch.zeros(11, 2, 3, dtype=torch.float64),
                                   torch.zeros(11, 2, dtype=torch.float64), self.events)
        extra = order.features("f25", data, "no_error")[..., -2:]
        self.assertLess(extra[..., 0].abs().max().item(), 1.e-14)
        self.assertGreater(extra[..., 1].abs().max().item(), .001)

    def test_even_products_of_coplanar_events_are_normal_to_the_plane(self) -> None:
        for removed in range(3):
            events = self.events.clone()
            events[..., removed] = 0.
            for method in ("order", "area"):
                code = order.read_order(events, method)
                for axis in range(2):
                    if axis != removed:
                        self.assertLess(code[..., axis].abs().max().item(), 1.e-14)
                    else:
                        self.assertGreater(code[..., axis].abs().max().item(), .001)


if __name__ == "__main__":
    unittest.main()

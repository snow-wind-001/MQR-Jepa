"""Check causal interfaces of the two-segment PushT observer without data or GPU."""
import unittest

import torch
from torch import nn

from experiments import mqr_jepa_innovation_tokens as tokens


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = nn.Module()
        self.predictor.pos_embedding = nn.Parameter(torch.ones(1, 3, 192))
        self.projector = nn.Linear(192, 192)

    def encode(self, item):
        x = item["pixels"]
        return {"emb": self.projector(x.flatten(0, 1)).reshape_as(x)}

    def rollout_one_step(self, z, u, history, size):
        assert size == 3
        aligned = history.clone()
        aligned[:, -1] = u
        value = z[:, -1:] + u[:, None, :1]
        return torch.cat((z, value), 1), torch.cat((aligned, u[:, None]), 1)


class TestArrivalInputs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53911)
        self.model = Counter()
        self.z = torch.randn(3, 11, 192)
        self.u = torch.randn(3, 10, 10)

    def test_future_and_unobserved_rows_excluded(self):
        expected = tokens.causal_inputs(self.z, self.u)
        self.z[:, 1:5] = self.z[:, 6:10] = float("nan")
        self.u[:, 5:] = float("nan")
        actual = tokens.causal_inputs(self.z, self.u)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(actual, expected)))
        torch.testing.assert_close(actual[-1], self.u[:, 4])

    def test_actual_actions_drive_only_current_and_later_predictions(self):
        x, u, *_ = tokens.causal_inputs(self.z, self.u)
        expected = tokens.forecast(self.model, x, u)
        u[:, 2, 0] += 3.
        other = tokens.forecast(self.model, x, u)
        self.assertTrue(torch.equal(other[:, :2], expected[:, :2]))
        torch.testing.assert_close(other[:, 2:]-expected[:, 2:], torch.full_like(other[:, 2:], 3.))

    def test_different_goal_and_boundary_cannot_influence_first_predictions(self):
        before = tokens.causal_inputs(self.z, self.u)
        self.z[:, 5:] += 12.
        after = tokens.causal_inputs(self.z, self.u)
        self.assertTrue(torch.equal(tokens.forecast(self.model, *before[:2]),
                                    tokens.forecast(self.model, *after[:2])))
        self.assertFalse(torch.equal(before[2], after[2]))
        self.assertFalse(torch.equal(before[3], after[3]))

    def test_projection_hook_removed(self):
        x, z = tokens.encode(self.model, self.z)
        self.assertTrue(torch.equal(x, self.z))
        self.assertTrue(torch.equal(z, self.model.encode({"pixels": self.z})["emb"]))
        self.assertEqual(len(self.model.projector._forward_pre_hooks), 0)

    def test_wrong_context_width(self):
        with self.assertRaises(ValueError):
            tokens.causal_inputs(self.z[:, :-1], self.u)
        with self.assertRaises(ValueError):
            tokens.forecast(self.model, self.z[:, :2], self.u[:, :5])
        with self.assertRaises(ValueError):
            tokens.forecast(self.model, self.z[:, 0], self.u)


if __name__ == "__main__":
    unittest.main()

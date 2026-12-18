"""Deferred checks for the optional training profiles."""
from dataclasses import asdict
import unittest

import torch

from branch_pilot import transfer
from corpus import CONFIGS
from model import Config, Mixture, Vidya, route
from reinforce import advantages, reward


class LearningChecks(unittest.TestCase):
    def test_shapes(self):
        self.assertNotIn("experts", asdict(CONFIGS["pilot"]))
        self.assertEqual(CONFIGS["8b-long"].context, 16384)
        with torch.device("meta"):
            for c in CONFIGS.values():
                self.assertEqual(sum(w.numel() for w in Vidya(c).parameters()), c.parameters())

    def test_routing(self):
        scores = torch.tensor([[2., 2., -5., -4.]], requires_grad=True)
        x = torch.ones(1, 3)
        y, aux = route(x, scores, 2, lambda i, t: t*(i+1), True)
        torch.testing.assert_close(y, x*1.5)
        (y.sum()+aux).backward()
        self.assertGreater(scores.grad.abs().sum().item(), 0)

    def test_pilot_transfer(self):
        common = dict(width=64, vocab=128, layers=1, heads=4, kv_heads=2)
        old = Vidya(Config(**common, hidden=256, context=16))
        new = Vidya(Mixture(**common, hidden=64, context=32))
        transfer(old, new)
        old.eval()
        new.eval()
        x = torch.randn(1, 5, 64)
        g, v = old.blocks[0].up(x).chunk(2, -1)
        expected = old.blocks[0].down(torch.nn.functional.silu(g)*v)
        torch.testing.assert_close(sum(e(x) for e in new.blocks[0].experts)/4, expected)
        ids = torch.arange(24)[None]
        torch.testing.assert_close(new(ids, last_only=True), new(ids)[:, -1:])
        with self.assertRaises(ValueError):
            new(torch.arange(33)[None])

    def test_rewards(self):
        self.assertEqual(reward("  BLUE ", {"blue"}, "exact"), 1.)
        self.assertEqual(reward("red", {"blue"}, "exact"), 0.)
        self.assertAlmostEqual(reward("a b", {"a c"}, "f1"), .5)
        self.assertGreater(reward("red ball", {"red", "ball"}, "words"), 0.)
        torch.testing.assert_close(advantages(torch.tensor([0., 1., 0.])),
                                   torch.tensor([-.5, 1., -.5]))
        torch.testing.assert_close(advantages(torch.ones(3)), torch.zeros(3))

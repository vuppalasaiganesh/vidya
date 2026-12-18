"""Deferred checks for adaptive routing, project separation and evidence review."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch

from adaptive import refine
from corpus import CONFIGS
from inference import Engine
from model import route
from projects import Project
from test_workflows import ByteTokenizer
from verification import exact, verify


class RoutingChecks(TestCase):
    def test_budget_and_normalization(self):
        for scores, expected in [([10., 0, 0, 0], 1), ([5., 5., 0, 0], 2), ([1.]*4, 3)]:
            selected = []
            x = torch.ones(1, 4)
            y, aux = route(x, torch.tensor([scores]), 3,
                           lambda i, t: selected.append(i) or t, False, .85)
            self.assertEqual(len(selected), expected)
            self.assertIsNone(aux)
            torch.testing.assert_close(y, x)

    def test_balancing_and_single_expert_gradient(self):
        scores = torch.tensor([[5., 0., 0., 0.]], requires_grad=True)
        x = torch.ones(1, 8)
        result, aux = route(x, scores, 3, lambda i, t: t*(i+1), True, .85)
        self.assertTrue(torch.isfinite(aux))
        result.sum().backward()
        self.assertGreater(scores.grad.abs().sum().item(), 0)

    def test_profile_costs(self):
        for base in ("pilot", "small", "base", "8b"):
            cfg = CONFIGS[base+"-adaptive"]
            self.assertEqual(cfg.hidden * cfg.experts, CONFIGS[base].hidden)
            self.assertEqual(cfg.hidden % 64, 0)
            self.assertIsNone(CONFIGS[base+"-moe"].route_mass)

    def test_prefill_batch(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(context=256)
        engine.prefill = 96
        engine.eos = 0
        engine.tok = SimpleNamespace(decode=lambda _: "")
        engine.forward = Mock(return_value=torch.tensor([1., 0.]))
        list(engine.generate([1]*195, 1, 0, Event()))
        calls = engine.forward.call_args_list
        self.assertEqual([len(c.args[0]) for c in calls], [96, 96, 3])
        self.assertEqual([c.kwargs["project_logits"] for c in calls], [False, False, True])


class ReviewChecks(TestCase):
    def test_multiple_operations(self):
        self.assertEqual(exact("(0.1 + 0.2) × 3"), Fraction(9, 10))
        self.assertEqual(verify("8", question="Calculate (2+3)*2")["flagged"], 1)
        self.assertEqual(verify("3+4=7. 8/0=5. (2+3)*4=19.")["flagged"], 2)
        self.assertEqual(verify("Hello")["uncertainty"], "unassessed")
        for expr in ("2**100", "open('name')", "8//2", "2^3", "1+"*100+"1"):
            with self.assertRaises(ValueError):
                exact(expr)

    def test_conflict(self):
        report = verify("The team won 8 games [1].",
                        [dict(text="The team won 8 games."), dict(text="The team won 9 games.")])
        self.assertEqual(report["uncertainty"], "review")
        self.assertEqual(report["findings"][0]["kind"], "Source conflict")
        self.assertEqual(verify("The team won 8 games. The team won 9 games.")["flagged"], 1)

    def test_auto_rechecks_without_sources(self):
        engine = SimpleNamespace(cfg=SimpleNamespace(context=2048), tok=ByteTokenizer(),
                                 generate=Mock(side_effect=[[("2+3=6", "stop")], [("2+3=5", "stop")]]))
        _, report = refine(engine, [1], "Calculate 2+3", [], "auto", Event(), 128)
        self.assertEqual(report["verification_warnings"], 1)
        self.assertTrue(report["escalated"])


class ProjectChecks(TestCase):
    def test_binding_and_no_overwrites(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "handoff"
            folder.mkdir()
            a = Project("one", root/"storage", exchange=folder)
            b = Project("two", root/"storage")
            self.assertNotEqual(a.storage, b.storage)
            self.assertNotEqual(a.key, b.key)
            self.assertNotEqual(a.storage, Project("one", root/"storage").storage)
            with self.assertRaises(ValueError):
                Project("one", root/"storage", workspace=root)
            (root/"alias").symlink_to(root)  # a link to a folder that holds the storage
            with self.assertRaises(ValueError):
                Project("one", root/"storage", workspace=root/"alias")
            payload = dict(action="create", name="notes.md", text="Notes")
            a.transfer(payload)
            self.assertEqual(a.transfer(dict(action="read", name="notes.md"))["text"], "Notes")
            with self.assertRaises(FileExistsError):
                a.transfer(payload)
            with self.assertRaises(ValueError):
                b.transfer(payload)
            with self.assertRaises(ValueError):
                a.transfer(dict(action="read", name="../notes.md"))
            (folder/"link.md").symlink_to(folder/"notes.md")
            self.assertEqual(a.transfer(dict(action="list"))["files"], ["notes.md"])
            with self.assertRaises(OSError):
                a.transfer(dict(action="read", name="link.md"))

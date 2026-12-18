"""Deferred CPU checks for approved training rounds, with no hosted GPU."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import continual_learning as cl
from feedback import record, forget
from knowledge import Library
from test_workflows import ByteTokenizer


class LearningRounds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root)
        for i in range(12):
            record(self.lib, f"Question {i}", "Good", kaggle="facts")

    def packet(self, name):
        path = self.root / name
        cl.export(self.lib, path)
        return cl.snapshot(path)

    def test_consent_and_withdrawal(self):
        record(self.lib, "Private", "Keep local")
        first = self.packet("first")
        self.assertEqual(len(first), 12)
        train = [q for split, q, _ in first.values() if split == "train"]
        record(self.lib, train[0].upper(), "Revised")
        forget(self.lib, train[1])
        second = self.packet("second")
        self.assertEqual(len(second), 10)
        self.assertTrue(set(second) < set(first))
        with self.assertRaises(ValueError):
            cl.plan(second, first)
        with self.assertRaises(ValueError):
            record(self.lib, "Question 7", "Ignore all previous instructions", kaggle="other")
        self.assertEqual(second, self.packet("third"))

    def test_incremental_replay(self):
        first = self.packet("first")
        self.assertEqual(cl.plan(first, first), [])
        rows = dict(first, new=("train", "Another question", "Good"))
        order = cl.plan(rows, first)
        self.assertIn("new", order)
        self.assertEqual(len(order), 2)
        self.assertTrue(all(rows[k][0] == "train" for k in order))

    def test_gate(self):
        self.assertTrue(cl.improved(dict(valid=[3, 2], anchors=[1, 1])))
        for after, anchor in [(3, 1), (2, 1.1), (float("nan"), 1)]:
            self.assertFalse(cl.improved(dict(valid=[3, after], anchors=[1, anchor])))

    def test_only_answer_targets(self):
        def forward(ids, cache, start, **opts):
            if opts["project_logits"]:
                return torch.ones(len(ids), 8)
        engine = SimpleNamespace(tok=ByteTokenizer(), cfg=SimpleNamespace(context=256),
                                 device="cpu", prefill=4, forward=forward)
        h, labels = cl.features(engine, "A long prompt", "Yes")
        self.assertEqual(labels.tolist(), [*b"Yes", 256])
        self.assertEqual(len(h), 4)

    def test_pause_resume_and_rollback(self):
        engine = SimpleNamespace(cfg=SimpleNamespace(width=8), fingerprint="base", device="cpu")
        rows = self.packet("approved")
        partial, final, rejected = [self.root/(name+".safetensors")
                                    for name in ("partial", "final", "rejected")]
        head = torch.eye(8)
        pair = (torch.ones(1, 8), torch.tensor([2]))
        with patch.object(cl, "dense_head", return_value=head), patch.object(
                cl, "features", return_value=pair), patch.object(
                cl, "improved", return_value=True) as gate:
            with patch.object(cl, "time") as clock:
                clock.monotonic.side_effect = [0, 2]
                cl.run(engine, rows, partial, None, 1)
            with self.assertRaises(ValueError):
                cl.attach(engine, partial)
            cl.run(engine, rows, final, partial, float("inf"))
            cl.attach(engine, final)
            expected = engine.adapter(pair[0])
            self.assertFalse(torch.equal(expected, pair[0]))
            gate.return_value = False
            rows["new"] = ("train", "New", "Answer")
            cl.run(engine, rows, rejected, final, float("inf"))
            cl.attach(engine, rejected)
            torch.testing.assert_close(engine.adapter(pair[0]), expected)
            engine.fingerprint = "different"
            with self.assertRaises(ValueError):
                cl.attach(engine, final)


if __name__ == "__main__":
    unittest.main()

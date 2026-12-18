"""Offline checks for the new training and memory paths."""
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
import torch

from curriculum import generate
from knowledge import Library
from model import Config, Vidya
from multimodal import MediaPrefix
from prepare import ingest
from reinforce import reward


class Foundations(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_resume_and_deduplication(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        source = self.root / "input.jsonl.gz"
        line = json.dumps(dict(text="A distinct sentence long enough to train on.")) + "\n"
        source.write_bytes(gzip.compress((line*2).encode()))
        first = ingest(db, [source])
        self.assertEqual(first[0]["duplicates"], 1)
        self.assertEqual(first, ingest(db, [source]))
        source.write_bytes(gzip.compress(line.encode()))
        with self.assertRaises(ValueError):
            ingest(db, [source])

    def test_partial_reward_and_split(self):
        self.assertEqual(reward("1,3", {"1,2"}, "steps"), .25)
        self.assertEqual(reward("4,2", {"1,2"}, "steps"), 0)
        self.assertEqual(reward("1,2,3", {"1,2"}, "steps"), 0)
        generate(self.root/"checks", 50, 42)
        train = {json.loads(line)["prompt"] for line in
                 (self.root/"checks/tasks.jsonl").read_text().splitlines()}
        for case in json.loads((self.root/"checks/heldout.json").read_text()):
            self.assertNotIn(case["prompt"], train)

    def test_frozen_decoder_passes_gradients(self):
        cfg = Config(width=32, layers=1, vocab=64, hidden=64, heads=4, kv_heads=2, context=128)
        net = Vidya(cfg).eval().requires_grad_(False)
        encoder = MediaPrefix(cfg.width, hidden=32)
        prefix = encoder(torch.randn(1, 2, 3, 128, 128), torch.randn(1, 1, 16000))
        self.assertEqual(prefix.shape, (1, 64, 32))
        result = net(torch.tensor([[1, 2]]), prefix=prefix, last_only=True)
        result.sum().backward()
        self.assertIsNotNone(encoder.visual.weight.grad)
        self.assertIsNotNone(encoder.sound[0].weight.grad)
        self.assertIsNone(net.tokens.weight.grad)

    def test_vector_scope(self):
        class Encoder:
            fingerprint = "fixture"

            def vector(self, text):
                return np.array([1, 0], dtype="<f4")
        lib = Library(self.root, Encoder())
        for kind in ["document", "memory"]:
            lib.save(kind, "example", "automobile")
        for kind in ["document", "memory"]:
            self.assertEqual([r["kind"] for r in lib.search("car", kind)], [kind])

"""Deferred CPU checks. Run with python -m unittest test_engine on the future host."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from corpus import Corpus, SPLITS, digest, sample
from evaluate import evaluate
from model import Config, FULL, Vidya
from pretrain import rate
from runtime import Runtime, restore, save


class EngineChecks(unittest.TestCase):
    def test_count_and_causality(self):
        with torch.device("meta"):
            self.assertEqual(sum(p.numel() for p in Vidya(FULL).parameters()), 8053338112)
        net = Vidya(Config(vocab=32, width=16, hidden=32, context=8,
                           heads=4, kv_heads=2, layers=2)).eval()
        ids = torch.arange(8)[None, :]
        prefix = net(ids)[:, :4]
        ids = ids.clone()
        ids[:, 4:] += 10
        torch.testing.assert_close(prefix, net(ids)[:, :4])

    def test_gqa_matches_expanded_heads(self):
        torch.manual_seed(0)
        c = Config(vocab=32, width=16, hidden=32, context=8, heads=4, kv_heads=2, layers=1)
        block = Vidya(c).blocks[0].eval()
        x = torch.randn(2, 8, 16)
        cos, sin = Vidya(c).cos, Vidya(c).sin
        d, k = 16, block.k
        q, kk, v = [p.view(2, 8, -1, 4).transpose(1, 2)
                    for p in block.qkv(block.norm1(x)).split((d, k, k), -1)]
        q, kk = block.q_norm(q), block.k_norm(kk)
        from model import rotate
        q, kk = rotate(q, cos, sin), rotate(kk, cos, sin)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, kk.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
        h = x + block.out(ref.transpose(1, 2).reshape(2, 8, d))
        g, u = block.up(block.norm2(h)).chunk(2, -1)
        torch.testing.assert_close(block(x, cos, sin), h + block.down(torch.nn.functional.silu(g) * u))

    def test_partition_and_schedule(self):
        for epoch in range(3):
            workers = [[sample(epoch*60 + 3*i + rank, 60, 42)
                        for i in range(20)] for rank in range(3)]
            self.assertEqual(sorted(sum(workers, [])), list(range(60)))
        plan = dict(steps=10, warmup=2, lr=0.001)
        self.assertAlmostEqual(rate(2, plan), 0.001)
        self.assertAlmostEqual(rate(10, plan), 0.0001)

    def test_shards_and_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok = root / "tokenizer.json"
            tok.write_text("{}")
            parts = []
            for i, rows in enumerate(np.split(np.arange(520, dtype="<u2"), [130, 333])):
                path = root / f"{i}.u16"
                rows.tofile(path)
                parts.append(dict(file=path.name, tokens=len(rows), sha256=digest(path)))
            info = dict(profile="pilot", format="vidya-u16le-v1",
                        tokenizer_sha256=digest(tok), shards={s: parts for s in SPLITS})
            (root / "manifest.json").write_text(json.dumps(info))
            data = Corpus(root, verify=True)
            x, y = data.batch("train", [0, 1], "cpu")
            torch.testing.assert_close(x.flatten(), torch.arange(512))
            torch.testing.assert_close(y, x+1)

            class Uniform(torch.nn.Module):
                def forward(self, x):
                    return torch.zeros((*x.shape, 1024))

            metrics = evaluate(Runtime(torch.device("cpu")), Uniform(), data, "test", 0)
            self.assertEqual(metrics["tokens"], 512)
            self.assertAlmostEqual(metrics["perplexity"], 1024, delta=0.01)
            path.write_bytes(bytes(path.stat().st_size))
            with self.assertRaises(ValueError):
                Corpus(root, verify=True)

    def test_optimizer_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = torch.nn.Linear(4, 4)
            opt = torch.optim.AdamW(model.parameters())
            model(torch.ones(1, 4)).sum().backward()
            opt.step()
            save(Runtime(torch.device("cpu")), root, model, opt, {"step": 1})
            copy = torch.nn.Linear(4, 4)
            other = torch.optim.AdamW(copy.parameters())
            restore(root / "step-000000001", copy, other)
            torch.testing.assert_close(model.weight, copy.weight)
            torch.testing.assert_close(opt.state[model.weight]["exp_avg"],
                                       other.state[copy.weight]["exp_avg"])


if __name__ == "__main__":
    unittest.main()

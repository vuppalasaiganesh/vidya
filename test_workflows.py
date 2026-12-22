"""Deferred CPU checks for monitoring, SFT masks and serialized weights."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed.checkpoint as dcp

from corpus import CONFIGS, digest
from dashboard import snapshot
from export import export, load_bundle, pack, unpack
from finetune import encode
from model import Config, Vidya


class ByteTokenizer:
    def token_to_id(self, name):
        return 256 if name == "<eos>" else None  # like Vidya's own tokenizers: no <think> token

    def encode(self, text):
        from types import SimpleNamespace
        return SimpleNamespace(ids=list(text.encode()))


class WorkflowChecks(unittest.TestCase):
    def test_assistant_targets(self):
        messages = [dict(role=r, content=t) for r, t in
                    (("system", "Brief"), ("user", "First"), ("assistant", "One"),
                     ("user", "Second"), ("assistant", "Two"))]
        row, prompts = encode(messages, ByteTokenizer(), 128)
        self.assertEqual(row[1][row[1] != -100].tolist(), [*b"One", 256, *b"Two", 256])
        self.assertEqual(len(prompts), 2)
        with self.assertRaises(ValueError):
            encode(messages, ByteTokenizer(), 4)
        with self.assertRaises(ValueError):
            encode(messages[:-1], ByteTokenizer(), 128)

    def test_dashboard_partial_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metrics.jsonl").write_text(
                '{"plan":{"steps":4,"stage":"sft"}}\n{"step":1,"loss":4}\n'
                'bad line\n{"step":1,"split":"validation","loss_nats":3}\n{"step":2')
            (root / "step-000000002.partial").mkdir()
            result = snapshot(root, 10)
            self.assertEqual(result["stage"], "sft")
            self.assertEqual(len(result["train"]), 1)
            self.assertEqual(result["valid"][0]["loss_nats"], 3)
            self.assertEqual(result["skipped"], 1)
            self.assertIsNone(result["latest"])

    def test_quantization_error(self):
        original = torch.linspace(-1, 1, 256).reshape(2, 128)
        original[0, :64] = 0
        for mode, bound in (("int4", 7), ("int8", 127)):
            parts = pack(original, mode)
            restored = unpack(parts, mode, original.shape)
            self.assertLessEqual((original-restored).abs().max().item(), 0.5/bound + 1e-6)
            self.assertEqual(parts["codes"].numel(), 128 if mode == "int4" else 256)

    def test_dcp_to_bundle(self):
        cfg = Config(width=64, hidden=128, vocab=256, heads=4, kv_heads=2, layers=1, context=8)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(CONFIGS, {"tiny": cfg}):
            root = Path(tmp)
            checkpoint = root / "step-000000001"
            model = Vidya(cfg).eval()
            dcp.save({"model": model.state_dict()}, checkpoint_id=checkpoint)
            tok = root / "tokenizer.json"
            tok.write_text("{}")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(profile="tiny", tokenizer_sha256=digest(tok))))
            meta = dict(config=asdict(cfg), dataset=digest(manifest), step=1, plan={})
            (checkpoint / "state.json").write_text(json.dumps(meta))
            for mode in ("fp16", "int8", "int4"):
                out = root / mode
                export(checkpoint, root, out, mode)
                restored = load_bundle(out)
                for key, w in model.state_dict().items():
                    expected = unpack(pack(w, mode), mode, w.shape).float()
                    torch.testing.assert_close(restored.state_dict()[key], expected)
                self.assertTrue(torch.isfinite(restored(torch.arange(8)[None])).all())
                (out / "tokenizer.json").write_text("corrupt")
                with self.assertRaises(ValueError):
                    load_bundle(out)


if __name__ == "__main__":
    unittest.main()

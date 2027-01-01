import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from gguf_export import convert, q8, tensor_name


class GgufChecks(unittest.TestCase):
    def test_q8_round_trip(self):
        x = np.random.default_rng(0).normal(size=(4, 64)).astype(np.float32)
        x[0, :32] = 0  # an all-zero block has no scale
        rows = np.frombuffer(q8(x), dtype=[("scale", "<f2"), ("values", "i1", 32)])
        back = (rows["scale"][:, None].astype(np.float32) * rows["values"]).reshape(x.shape)
        self.assertLess(np.abs(back - x).max(), np.abs(x).max() / 127)

    def test_tensor_names(self):
        self.assertEqual(tensor_name("model.layers.3.self_attn.q_norm.weight"), "blk.3.attn_q_norm.weight")
        self.assertEqual(tensor_name("model.layers.12.post_attention_layernorm.weight"), "blk.12.ffn_norm.weight")

    def test_file_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "Modelfile.safetensors").write_text("FROM .")  # not a weights file
            (folder / "config.json").write_text(json.dumps(dict(
                model_type="qwen3", vocab_size=5, num_hidden_layers=1, max_position_embeddings=64, hidden_size=32,
                intermediate_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=16, rms_norm_eps=1e-6,
                rope_theta=1000000, eos_token_id=3, tie_word_embeddings=True)))
            (folder / "tokenizer.json").write_text(json.dumps(dict(
                model=dict(vocab=dict(a=0, b=1, ab=2), merges=[["a", "b"]]),
                added_tokens=[dict(id=3, content="<eos>", special=True)])))
            norm = torch.arange(32, dtype=torch.bfloat16)
            save_file({"model.embed_tokens.weight": torch.ones(5, 32, dtype=torch.bfloat16),
                       "lm_head.weight": torch.ones(5, 32, dtype=torch.bfloat16).clone(),
                       "model.norm.weight": norm}, folder / "model-00001.safetensors")
            raw = convert(folder).read_bytes()
            half = convert(folder, folder / "half.gguf", f16=True).read_bytes()
        self.assertEqual(struct.unpack("<4sIQ", raw[:16]), (b"GGUF", 3, 2))  # the tied lm_head is left out
        self.assertEqual(len(raw) % 32, 0)
        np.testing.assert_array_equal(np.frombuffer(raw[-128:], "<f4"), norm.float().numpy())
        self.assertIn(b"[PAD4]", raw)
        self.assertEqual(len(half) % 32, 0)
        np.testing.assert_array_equal(np.frombuffer(half[-128:], "<f4"), norm.float().numpy())
        self.assertIn(np.ones(5 * 32, "<f2").tobytes(), half)  # the embedding, in 16-bit


if __name__ == "__main__":
    unittest.main()

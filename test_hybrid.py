"""Qwen3.5 hybrid import: exact match with the transformers reference, adapters and export."""
import json
from pathlib import Path
import tempfile
import types
import unittest

import torch

try:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
except ImportError:  # CI installs only the core packages
    Qwen3_5ForCausalLM = None


@unittest.skipIf(Qwen3_5ForCausalLM is None, "needs transformers with Qwen3.5")
class HybridChecks(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        import hybrid
        self.tmp = Path(tempfile.mkdtemp())
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel()
        tok.train_from_iterator(["user\nhello there", "assistant\nhi, how can I help?"] * 40, trainers.BpeTrainer(
            vocab_size=280, special_tokens=["<|endoftext|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        self.n = tok.get_vocab_size()
        cfg = Qwen3_5TextConfig(vocab_size=self.n + 8, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2,
                                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                                linear_conv_kernel_dim=4, max_position_embeddings=512, tie_word_embeddings=False,
                                rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                                     partial_rotary_factor=0.25, mrope_section=[1, 1, 2]))
        torch.manual_seed(0)
        self.ref = Qwen3_5ForCausalLM(cfg).eval()
        with torch.no_grad():  # give the zero-initialized norms and gates real values
            for name, p in self.ref.named_parameters():
                if p.ndim == 1:
                    p.add_(torch.randn_like(p) * 0.2)
        self.ref.save_pretrained(self.tmp / "w")
        tok.save(str(self.tmp / "w/tokenizer.json"))
        hybrid.PROFILES["tiny-hybrid"] = hybrid.Hybrid(
            vocab=1, width=64, layers=4, heads=4, kv_heads=2, hidden=96, context=512, rope_theta=1.0,
            head_dim=32, rotary=8, linear_k_heads=2, linear_v_heads=4, linear_k_dim=16, linear_v_dim=16, conv=4)
        self.addCleanup(hybrid.PROFILES.pop, "tiny-hybrid")

    def logits(self, net, ids):
        with torch.no_grad():
            return net.eval()(ids)[0, :, : self.n]

    def test_matches_reference_then_adapts_and_exports(self):
        import open_weights as ow
        net, tok, eos = ow.load_model(self.tmp / "w", "tiny-hybrid", "cpu", torch.float32)
        self.assertEqual(net.c.vocab, self.n + 1)
        for length in (7, 150):  # within one chunk, and across three 64-token chunks
            ids = torch.randint(0, self.n, (1, length))
            with torch.no_grad():
                expected = self.ref(ids).logits[0, :, : self.n]
            self.assertLess((self.logits(net, ids) - expected).abs().max().item(), 2e-4)

        # A whole Qwen3.5 checkpoint (text under model.language_model, nested config) imports the same way.
        from safetensors.torch import load_file, save_file
        whole = self.tmp / "whole"
        whole.mkdir()
        state = load_file(str(self.tmp / "w/model.safetensors"))
        save_file({k.replace("model.", "model.language_model.", 1): v for k, v in state.items()},
                  str(whole / "model.safetensors"))
        info = json.loads((self.tmp / "w/config.json").read_text())
        (whole / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", text_config=info,
                                                           tie_word_embeddings=False)))
        (whole / "tokenizer.json").write_text((self.tmp / "w/tokenizer.json").read_text())
        same, _, _ = ow.load_model(whole, "tiny-hybrid", "cpu", torch.float32)
        self.assertLess((self.logits(same, ids) - self.logits(net, ids)).abs().max().item(), 1e-6)

        # A mismatched download is refused with the reason.
        bad = dict(info, num_hidden_layers=8)
        (whole / "config.json").write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            ow.hf_config(whole, "tiny-hybrid")
        with self.assertRaises(SystemExit):  # the packed engine does not run DeltaNet layers yet
            ow.export(types.SimpleNamespace(weights=self.tmp / "w", profile="tiny-hybrid", adapter=None,
                                            allow_untuned=True, out=self.tmp / "bundle", precision="int4"))

        # Fine-tune adapters on every block, including the DeltaNet projections.
        row = dict(messages=[dict(role="user", content="hello there"), dict(role="assistant", content="hi, how can I help?")])
        (self.tmp / "d.jsonl").write_text("\n".join(json.dumps(row) for _ in range(4)))
        ow.adapt(types.SimpleNamespace(weights=self.tmp / "w", profile="tiny-hybrid", train=self.tmp / "d.jsonl",
                 valid=self.tmp / "d.jsonl", run=self.tmp / "run", four_bit=False, rank=4, alpha=8, lr=2e-2, steps=6,
                 warmup=1, batch=2, accumulate=1, context=64, eval_every=6, eval_rows=1, seed=1, stop_after_minutes=0))
        adapter = self.tmp / "run/step-000006"
        meta = json.loads((adapter / "adapter.json").read_text())
        self.assertLess(meta["valid"], 5.0)

        # Export merged weights and reload them with transformers.
        ow.export_hf(types.SimpleNamespace(weights=self.tmp / "w", profile="tiny-hybrid", adapter=adapter,
                                           out=self.tmp / "hf", shard_gb=1, allow_untuned=False))
        merged = Qwen3_5ForCausalLM.from_pretrained(self.tmp / "hf", torch_dtype=torch.float32).eval()
        tuned, _, _ = ow.load_model(self.tmp / "w", "tiny-hybrid", "cpu", torch.float32)
        ow.load_adapter(adapter, ow.inject(tuned, 4, 8))
        ids = torch.randint(0, self.n, (1, 90))
        with torch.no_grad():
            exported = merged(ids).logits[0, :, : self.n]
        self.assertLess((exported - self.logits(tuned, ids)).abs().max().item(), 0.05)  # bfloat16 storage
        config = json.loads((self.tmp / "hf/config.json").read_text())
        self.assertEqual((config["model_type"], config["vocab_size"]), ("qwen3_5_text", self.n + 1))


if __name__ == "__main__":
    unittest.main()

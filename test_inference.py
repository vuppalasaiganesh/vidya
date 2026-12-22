"""Deferred checks for the future machine. Build packed.cpp with make first."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from chat import request_args
from export import pack, unpack
from inference import Engine, Kernel, Matrix, prompt_ids
from model import Config, Vidya
from test_workflows import ByteTokenizer


class QwenLikeTokenizer(ByteTokenizer):
    """Bytes, plus <think> and </think> as single tokens, like an imported Qwen-style base."""
    SPECIAL = {"<eos>": 256, "<think>": 257, "</think>": 258}

    def token_to_id(self, name):
        return self.SPECIAL.get(name)


class ChatChecks(unittest.TestCase):
    def test_plain_answers_open_with_an_empty_think_block(self):
        from dialogue import PLAIN, encode_turns, reply_ids, turns
        qwen, own = QwenLikeTokenizer(), ByteTokenizer()
        messages = [dict(role="user", content="Hi"), dict(role="assistant", content="Hello")]
        ids, owners = encode_turns(turns(messages), qwen)
        self.assertEqual(bytes(i for i, own_ in zip(ids, owners) if own_ and i < 256), (PLAIN + "Hello").encode())
        thought = [dict(role="user", content="Hi"), dict(role="assistant", content="Hello", reasoning="Greet back.")]
        ids, _ = encode_turns(turns(thought), qwen)
        self.assertEqual(bytes(i for i in ids if i < 256).count(b"<think>"), 1)  # no second, empty block
        self.assertEqual(prompt_ids(messages[:1], qwen)[-len(reply_ids(qwen)):], reply_ids(qwen))
        self.assertTrue(bytes(reply_ids(qwen)).endswith(PLAIN.encode()))
        self.assertTrue(bytes(reply_ids(qwen, think=True)).endswith(b"<think>\n"))
        self.assertEqual(reply_ids(own), list(b"assistant\n"))  # Vidya's own tokenizers are unchanged
        self.assertEqual(encode_turns(turns(messages), own)[0], [*b"user\nHi", 256, *b"assistant\nHello", 256])

    def test_template(self):
        tok = ByteTokenizer()
        messages = [{"role": "user", "content": "Hi"}]
        expected = [*b"user\nHi", 256, *b"assistant\n"]
        self.assertEqual(prompt_ids(messages, tok), expected)
        engine = SimpleNamespace(cfg=SimpleNamespace(context=len(expected)+2), tok=tok, name="vidya-pilot")
        body = dict(messages=messages, model=engine.name, max_tokens=80)
        self.assertEqual(request_args(body, engine)[1], 2)
        with self.assertRaises(ValueError):
            request_args(dict(body, stream="false"), engine)
        with self.assertRaises(ValueError):
            prompt_ids(messages+messages, tok)
        with self.assertRaises(ValueError):
            prompt_ids([dict(role="user", content="<eos>")], tok)

    def test_every_end_marker_stops(self):
        """Qwen imports keep <|im_end|> scoring like <eos>; both must end a reply."""
        from tokenizers import Tokenizer, models
        from dialogue import end_ids
        tok = Tokenizer(models.WordLevel({"a": 0, "<|im_end|>": 1, "<eos>": 2}, unk_token="a"))
        self.assertEqual(end_ids(tok), {1, 2})
        engine = Engine.__new__(Engine)
        engine.eos, engine.stops = 2, {1, 2}
        self.assertAlmostEqual(engine.token_confidence(torch.tensor([0.0, 5.0, 5.0])), 1.0, places=2)

    def test_native_wide_output(self):
        """Qwen vocabularies (151,670 and 248,320 rows) exceed 65,536 output rows."""
        kernel = Kernel(2)
        self.addCleanup(kernel.pool.shutdown)
        original = torch.randn(151670, 64)
        weights = pack(original, "int4")
        dense = unpack(weights, "int4", original.shape)
        x = torch.randn(2, 64)
        torch.testing.assert_close(Matrix(weights, original.shape, "int4", kernel)(x), F.linear(x, dense),
                                   atol=1e-4, rtol=1e-4)

    def test_native_and_cache(self):
        kernel = Kernel(2)
        self.addCleanup(kernel.pool.shutdown)
        for mode in ("int4", "int8"):
            original = torch.randn(17, 128)
            weights = pack(original, mode)
            dense = unpack(weights, mode, original.shape)
            matrix = Matrix(weights, original.shape, mode, kernel)
            x = torch.randn(128, 3).T
            torch.testing.assert_close(matrix(x), F.linear(x, dense), atol=2e-5, rtol=2e-5)
            ids = torch.tensor([2, 5, 2])
            torch.testing.assert_close(matrix.embed(ids), dense[ids])
            config = Config(vocab=256, width=64, hidden=128, layers=2, heads=4,
                            kv_heads=2, context=16)
            reference = Vidya(config).eval()
            with torch.no_grad():
                for name, w in reference.named_parameters():
                    if w.ndim == 1:
                        w.uniform_(0.5, 1.5)  # exercise every norm gain, including QK-norm
            engine = Engine.__new__(Engine)
            engine.cfg, engine.weights = config, {}
            engine.cos, engine.sin = reference.cos, reference.sin
            with torch.no_grad():
                for name, w in reference.named_parameters():
                    if w.ndim == 1:
                        engine.weights[name] = w.detach()
                    else:
                        parts = pack(w, mode)
                        engine.weights[name] = Matrix(parts, w.shape, mode, kernel)
                        w.copy_(unpack(parts, mode, w.shape))
                tokens = [1, 5, 9, 4, 3, 7]
                expected = reference(torch.tensor([tokens]))[0]
                cache = {}
                for start, end in [(0, 3), (3, 5), (5, 6)]:
                    actual = engine.forward(tokens[start:end], cache, start, capacity=len(tokens))
                    self.assertEqual(cache[0].shape[2], len(tokens))
                    torch.testing.assert_close(actual, expected[end-1], atol=2e-5, rtol=2e-5)
                cache = {}
                self.assertIsNone(engine.forward(tokens[:4], cache, 0, project_logits=False))
                final = engine.forward(tokens[4:], cache, 4)
                torch.testing.assert_close(final, expected[-1], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()

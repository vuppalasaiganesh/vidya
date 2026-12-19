"""Offline verification tests for full-stack Vidya model improvements."""
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from torch.nn import functional as F

import adaptive
import boost
import chat
from export import pack, unpack
from finetune import encode, neftune_hook, pack_dialogues
from gpu_backend import AcceleratorMatrix
from inference import Engine, Kernel, Matrix
from model import AdaptiveMixture, Config, Mixture, Vidya
import open_weights
from pretrain import rate
from reinforce import advantages, reward, rollout
from runtime import Runtime
from speculation import Lookup
from test_improvements import ScriptBrain
from test_workflows import ByteTokenizer


class CoreModelAndQuantizationChecks(unittest.TestCase):
    def test_vidya_native_kv_cache_matches_uncached_dense_and_moe(self):
        for cfg in (
            Config(vocab=128, width=64, hidden=128, layers=2, heads=4, kv_heads=2, context=32, qk_norm=True),
            Mixture(vocab=128, width=64, hidden=64, layers=2, heads=4, kv_heads=2, context=32, experts=4, top_k=2),
            AdaptiveMixture(vocab=128, width=64, hidden=64, layers=2, heads=4, kv_heads=2, context=32, experts=4, top_k=3, route_mass=0.85),
        ):
            torch.manual_seed(3)
            net = Vidya(cfg).eval()
            ids = torch.tensor([[1, 7, 13, 4, 9, 2, 11, 5], [3, 8, 2, 15, 6, 4, 10, 12]])
            prefix = torch.randn(2, 3, cfg.width)
            with torch.no_grad():
                full_logits = net(ids, prefix=prefix)
                # Chunked prefill (prefix + 3 tokens), multi-token continuation (3 tokens), single-token steps (1 + 1)
                cache = {}
                o1 = net(ids[:, :3], prefix=prefix, cache=cache, pos=0)
                o2 = net(ids[:, 3:6], cache=cache, pos=6)
                o3 = net(ids[:, 6:7], cache=cache, pos=9)
                o4 = net(ids[:, 7:8], cache=cache, pos=10)
                stitched = torch.cat([o1, o2, o3, o4], dim=1)
                torch.testing.assert_close(stitched, full_logits, atol=1e-4, rtol=1e-4)

    def test_mse_optimal_quantization_tiled_parity_and_fast_kernels(self):
        torch.manual_seed(0)
        # Heavy-tailed weights with outliers typical of LLM projections
        w = torch.randn(32, 128) * 0.25
        w[:, 0] *= 7.5
        w[:, 64] *= -6.5

        base_q = pack(w, "int4", optimize=False)
        opt_q = pack(w, "int4", optimize=True)
        opt_tiled = pack(w, "int4", tile_elements=512, optimize=True)
        for k in opt_q:
            self.assertTrue(torch.equal(opt_q[k], opt_tiled[k]))

        mse_base = (w - unpack(base_q, "int4", w.shape)).square().mean().item()
        mse_opt = (w - unpack(opt_q, "int4", w.shape)).square().mean().item()
        self.assertLess(mse_opt, mse_base * 0.85)

        # Verify channel-importance weighted scale search
        imp = torch.ones(128)
        imp[1:64] = 10.0
        opt_imp = pack(w, "int4", optimize=True, importance=imp)
        opt_imp_tiled = pack(w, "int4", tile_elements=512, optimize=True, importance=imp)
        for k in opt_imp:
            self.assertTrue(torch.equal(opt_imp[k], opt_imp_tiled[k]))

        # Verify 4-token tiled & tail C++ Kernel + bitwise AcceleratorMatrix parity
        kernel = Kernel(2)
        self.addCleanup(kernel.pool.shutdown)
        for mode in ("int4", "int8"):
            parts = pack(w, mode, optimize=True)
            dense = unpack(parts, mode, w.shape)
            mat = Matrix(parts, w.shape, mode, kernel)
            for m in (1, 3, 4, 7, 9):
                x = torch.randn(m, 128)
                torch.testing.assert_close(mat(x), F.linear(x, dense), atol=2e-5, rtol=2e-5)
            acc = AcceleratorMatrix(mat, torch.device("cpu"), dense=False)
            torch.testing.assert_close(acc.decode(slice(0, 32)).float(), dense.half().float(), atol=1e-3, rtol=1e-3)


class SamplingKVCacheAndSpeculationChecks(unittest.TestCase):
    def test_min_p_top_k_frequency_penalty_and_chat_args(self):
        # min_p filters low-probability tail tokens cleanly
        logits = torch.tensor([6.0, 5.5, 1.0, 0.5, -2.0])
        gen = torch.Generator().manual_seed(0)
        draws = {Engine.pick(logits, 1.0, generator=gen, min_p=0.25) for _ in range(40)}
        self.assertTrue(draws <= {0, 1})

        # top_k=1 forces argmax even at high temperature
        for s in range(10):
            self.assertEqual(Engine.pick(logits, 2.0, generator=torch.Generator().manual_seed(s), top_k=1), 0)

        # frequency_penalty penalizes proportional to count in seen
        f_logits = torch.tensor([2.0, 1.4, 0.0])
        self.assertEqual(Engine.pick(f_logits, 0.0, seen=[0, 0, 0], frequency_penalty=0.3), 1)

        # chat.request_args accepts min_p & top_k while keeping frequency_penalty guard
        tok = ByteTokenizer()
        engine = SimpleNamespace(cfg=SimpleNamespace(context=512), tok=tok, name="vidya-pilot")
        base = dict(model=engine.name, messages=[dict(role="user", content="Hi")])
        *_, extra = chat.request_args(dict(base, min_p=0.08, top_k=40), engine)
        self.assertAlmostEqual(extra["min_p"], 0.08)
        self.assertEqual(extra["top_k"], 40)
        with self.assertRaises(ValueError):
            chat.request_args(dict(base, min_p=1.5), engine)
        with self.assertRaises(ValueError):
            chat.request_args(dict(base, top_k=-1), engine)

    def test_int8_kv_cache_matches_fp32_engine_closely(self):
        torch.manual_seed(1)
        cfg = Config(vocab=128, width=64, hidden=128, layers=2, heads=4, kv_heads=2, context=24)
        ref = Vidya(cfg).eval()
        kernel = Kernel(1)
        self.addCleanup(kernel.pool.shutdown)

        def build_engine(kv_quant):
            eng = Engine.__new__(Engine)
            eng.cfg, eng.weights, eng.kv_quant = cfg, {}, kv_quant
            eng.cos, eng.sin = ref.cos, ref.sin
            with torch.no_grad():
                for name, w in ref.named_parameters():
                    eng.weights[name] = w.detach() if w.ndim == 1 else Matrix(pack(w, "int8"), w.shape, "int8", kernel)
            return eng

        e_fp = build_engine(False)
        e_q = build_engine(True)
        tokens = [1, 5, 9, 4, 3, 7, 2, 11]
        c_fp, c_q = {}, {}
        for start, end in [(0, 4), (4, 7), (7, 8)]:
            l_fp = e_fp.forward(tokens[start:end], c_fp, start, capacity=len(tokens))
            l_q = e_q.forward(tokens[start:end], c_q, start, capacity=len(tokens))
        self.assertEqual(c_q[0][0].dtype, torch.int8)
        self.assertEqual(l_fp.argmax().item(), l_q.argmax().item())
        torch.testing.assert_close(l_q, l_fp, atol=0.08, rtol=0.05)

    def test_multi_order_lookup_4gram_disambiguation_and_2gram_fallback(self):
        # Prompt has two occurrences of (2, 3, 4) with different continuations, distinguished by 4-gram (9, 2, 3, 4)
        prompt = [1, 2, 3, 4, 80, 81, 9, 2, 3, 4, 50, 51, 9, 2, 3]
        lk = Lookup(prompt, 4)
        self.assertEqual(lk.append(4, 2), [50, 51])

        # 2-gram fallback when only a 2-token identifier repeats
        lk2 = Lookup([10, 20, 30, 40, 99, 10], 4)
        self.assertEqual(lk2.append(20, 2), [30, 40])


class TrainingAlignmentAndAdapterChecks(unittest.TestCase):
    def test_wsd_schedule_and_zero_warmup(self):
        plan_wsd = dict(steps=100, warmup=10, lr=1e-3, schedule="wsd", decay_ratio=0.2)
        self.assertAlmostEqual(rate(5, plan_wsd), 5e-4)
        self.assertAlmostEqual(rate(10, plan_wsd), 1e-3)
        self.assertAlmostEqual(rate(50, plan_wsd), 1e-3)  # stable plateau
        self.assertAlmostEqual(rate(80, plan_wsd), 1e-3)  # end of plateau
        self.assertLess(rate(90, plan_wsd), 1e-3)         # decaying
        self.assertAlmostEqual(rate(100, plan_wsd), 1e-4) # final 10% lr
        # Zero warmup never divides by zero
        self.assertAlmostEqual(rate(1, dict(steps=10, warmup=0, lr=1e-3)), rate(1, dict(steps=10, warmup=0, lr=1e-3)))

    def test_sft_pack_dialogues_and_neftune_hook(self):
        tok = ByteTokenizer()
        r1 = encode([dict(role="user", content="Hi"), dict(role="assistant", content="Ok")], tok, 64)[0]
        r2 = encode([dict(role="user", content="2+2"), dict(role="assistant", content="4")], tok, 64)[0]
        r3 = encode([dict(role="user", content="Hey"), dict(role="assistant", content="Yo")], tok, 64)[0]
        packed = pack_dialogues([r1, r2, r3], context=64)
        self.assertEqual(len(packed), 1)
        self.assertEqual(packed[0].size(1), r1.size(1) + r2.size(1) + r3.size(1))
        # Boundary token of the second packed dialogue stays masked (-100)
        first_len = max(r.size(1) for r in (r1, r2, r3))
        self.assertEqual(packed[0][1, first_len].item(), -100)

        cfg = Config(vocab=64, width=32, hidden=64, layers=1, heads=4, kv_heads=2, context=16)
        net = Vidya(cfg)
        ids = torch.tensor([[1, 2, 3, 4]])
        net.train()
        clean = net.tokens(ids).detach()
        with neftune_hook(net, 5.0):
            noisy = net.tokens(ids).detach()
        self.assertFalse(torch.allclose(clean, noisy))
        net.eval()
        with neftune_hook(net, 5.0):
            eval_out = net.tokens(ids).detach()
        torch.testing.assert_close(eval_out, clean)

    def test_reinforce_thinking_math_grpo_and_kv_cached_rollout(self):
        self.assertEqual(reward("<think>2+2 is 4</think> 4", {"4"}, "exact"), 1.0)
        self.assertEqual(reward("<think>half</think> \\boxed{\\frac{1}{2}}", {"0.5"}, "math"), 1.0)
        self.assertEqual(reward("<think>wrong</think> 99", {"0.5"}, "math"), 0.0)

        adv = advantages(torch.tensor([0.0, 1.0, 0.0, 1.0]), std_norm=True)
        self.assertAlmostEqual(float(adv.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(adv.std(unbiased=False)), 1.0, places=4)
        torch.testing.assert_close(advantages(torch.ones(4), std_norm=True), torch.zeros(4))

        # KV-cached rollout matches uncached rollout token-for-token with the same seed!
        torch.manual_seed(0)
        cfg = Config(vocab=64, width=32, hidden=64, layers=2, heads=4, kv_heads=2, context=24)
        net = Vidya(cfg).eval()
        rt = Runtime(torch.device("cpu"))
        plan = dict(group=3, length=6, temperature=0.8)
        seq_cached, mask_cached = rollout(net, rt, [1, 2, 3, 4], eos=0, plan=plan, seed=42)

        class UncachedWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
            def forward(self, ids, last_only=False):
                return self.inner(ids, last_only=last_only)

        seq_ref, mask_ref = rollout(UncachedWrapper(net), rt, [1, 2, 3, 4], eos=0, plan=plan, seed=42)
        self.assertTrue(torch.equal(seq_cached, seq_ref))
        self.assertTrue(torch.equal(mask_cached, mask_ref))

    def test_rslora_and_dora_lossless_merge(self):
        torch.manual_seed(2)
        base = torch.nn.Linear(32, 24, bias=False)
        lora = open_weights.LoRA(base, rank=4, alpha=8.0, dropout=0.0, rslora=True, dora=True).eval()
        self.assertAlmostEqual(lora.scale, 8.0 / 2.0)
        with torch.no_grad():
            lora.b.normal_(std=0.2)
            lora.m.mul_(1.15)
        x = torch.randn(5, 32)
        y_live = lora(x)
        w_merged = lora.merged_weight(base.weight)
        y_merged = F.linear(x, w_merged)
        torch.testing.assert_close(y_live, y_merged, atol=1e-5, rtol=1e-5)

        # _apply_delta matches merged_weight identically
        delta = (lora.a.detach().float(), lora.b.detach().float(), lora.scale, lora.m.detach().float())
        torch.testing.assert_close(open_weights._apply_delta(base.weight.detach().float(), delta), w_merged, atol=1e-5, rtol=1e-5)


class TestTimeReasoningAndMathChecks(unittest.TestCase):
    def test_best_of_n_picks_verified_consensus_candidate(self):
        # Candidate 0 has an arithmetic error ("6 * 7 = 40"), candidates 1 and 2 have verified "6 * 7 = 42"
        replies = [
            [("6 * 7 = 40. Answer: 40", "stop")],
            [("6 * 7 = 42. Answer: 42", "stop")],
            [("Multiplying gives 6 * 7 = 42. Answer: 42", "stop")],
        ]
        engine = SimpleNamespace(generate=Mock(side_effect=replies))
        out = adaptive.best_of_n(engine, [1, 2], question="Calculate 6 * 7", n=3)
        self.assertTrue(out["verified"])
        self.assertEqual(out["candidates"], 3)
        self.assertIn("42", out["answer"])

    def test_solve_math_repairs_failed_program_and_downweights_bad_arithmetic(self):
        # Program 1 fails with NameError -> repair turn fixes it to print 42 (weight 1.5)
        # CoT 1 has an arithmetic bug ("6 * 7 = 40. Answer: 40", down-weighted to 0.25)
        # CoT 2 also has an arithmetic bug ("6 * 7 = 40. Answer: 40", down-weighted to 0.25)
        # Verified repaired program (1.5) beats two buggy CoT attempts (0.5 total)!
        brain = ScriptBrain([
            "```python\nprint(undefined_var)\n```",
            "```python\nprint(6 * 7)\n```",
            "6 * 7 = 40. Answer: 40",
            "6 * 7 = 40. Answer: 40",
        ])
        res = boost.solve_math(brain, "Calculate 6 * 7", samples=2, programs=1)
        self.assertEqual(res["answer"], "42")
        self.assertEqual(res["programs"][0]["output"], "42")


if __name__ == "__main__":
    unittest.main()

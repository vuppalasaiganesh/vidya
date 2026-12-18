"""Checks for the free training path: profiles, FP16 steps, benchmarks, data, sessions and traces."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "recipes"))
import benchmarks  # noqa: E402
from corpus import CONFIGS  # noqa: E402
import free_gpu  # noqa: E402
from model import BASE, SMALL, Vidya  # noqa: E402
import open_data  # noqa: E402
from runtime import Runtime  # noqa: E402
import tool_traces  # noqa: E402
from finetune import encode  # noqa: E402
from test_workflows import ByteTokenizer  # noqa: E402


class ProfileChecks(unittest.TestCase):
    def test_sizes(self):
        self.assertAlmostEqual(SMALL.parameters() / 1e6, 100.7, delta=0.1)
        self.assertAlmostEqual(BASE.parameters() / 1e6, 304.1, delta=0.1)
        for name in ("small", "base", "small-long", "base-long", "small-moe", "base-moe-long"):
            self.assertIn(name, CONFIGS)
        self.assertEqual(CONFIGS["base-long"].context, 4096)

    def test_runtime_step_on_cpu(self):
        rt = Runtime(torch.device("cpu"))
        self.assertIsNone(rt.scaler)
        net = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        rt.backward(net(torch.ones(2, 4)).sum())
        self.assertGreater(rt.step(net, opt), 0)
        net.weight.grad = torch.full_like(net.weight, float("nan"))
        with self.assertRaises(FloatingPointError):
            rt.step(net, opt)


class FakeScorer:
    """Prefers continuations containing 'right' and generates a scripted answer."""
    def __init__(self, reply=""):
        self.reply = reply

    def encode(self, text):
        return list(text.encode())

    def logprob(self, context_ids, continuation_ids):
        return 0.0 if b"right" in bytes(continuation_ids) else -5.0 - len(continuation_ids)

    def generate(self, ids, maximum, stops=()):
        return self.reply


class BenchmarkChecks(unittest.TestCase):
    def test_choice_parsing_and_scoring(self):
        arc = dict(question="Q?", choices=dict(text=["wrong", "right"], label=["A", "B"]), answerKey="B")
        swag = dict(activity_label="Cooking", ctx_a="He cuts", ctx_b="the onion", endings=["right", "no"], label="0")
        mmlu = dict(subject="high_school_math", question="1+1?", choices=["1", "2", "3", "4"], answer=1)
        items = list(benchmarks.choice_items("arc_easy", [arc])) + list(benchmarks.choice_items("hellaswag", [swag]))
        self.assertEqual(items[0][2], 1)
        self.assertEqual(benchmarks.multiple_choice(FakeScorer(), items)["accuracy"], 1.0)
        ctx, options, gold = next(benchmarks.choice_items("mmlu", [mmlu]))
        self.assertIn("high school math", ctx)
        self.assertEqual((options[gold], len(options)), (" B", 4))

    def test_gsm8k_and_numbers(self):
        self.assertEqual(benchmarks.final_number("so 3 + 4 = 7. The answer is 1,234."), "1234")
        row = dict(question="2+2?", answer="2+2=4\n#### 4")
        self.assertEqual(benchmarks.gsm8k(FakeScorer(" 2+2 is 4. The answer is 4"), [row], [row])["accuracy"], 1.0)

    def test_code_execution_is_isolated_and_timed(self):
        self.assertTrue(benchmarks.run_python("assert 1 + 1 == 2"))
        self.assertFalse(benchmarks.run_python("assert False"))
        self.assertFalse(benchmarks.run_python("while True: pass", timeout=1))
        row = dict(prompt="def f(x):\n", test="def check(fn):\n    assert fn(2) == 4\n", entry_point="f")
        self.assertEqual(benchmarks.code_task("humaneval", FakeScorer("    return x * 2\n"), [row])["pass_at_1"], 1.0)


class DataChecks(unittest.TestCase):
    def test_filters(self):
        good = dict(code="x = 1\n" * 50, license="mit", language="Python")
        self.assertTrue(open_data.to_text("code", good))
        self.assertIsNone(open_data.to_text("code", dict(good, license="gpl-3.0")))
        self.assertIsNone(open_data.to_text("code", dict(good, code="x" * 2000)))
        self.assertIsNone(open_data.to_text("web", dict(text="short")))

    def test_dialogues(self):
        ok = [dict(role="user", content="Hi"), dict(role="assistant", content="Hello"), dict(role="user", content="?")]
        self.assertEqual(len(open_data.clean_dialogue(ok)), 2)
        self.assertIsNone(open_data.clean_dialogue([dict(role="assistant", content="first")]))
        self.assertIsNone(open_data.clean_dialogue([dict(role="tool", content="x")]))


class SessionChecks(unittest.TestCase):
    def test_plan_and_checkpoints(self):
        args = type("A", (), dict(profile="small", tokens=1e9, seed=1, save_every=500))
        plan = free_gpu.make_plan(args, dict(profile="small"))
        self.assertEqual(plan["batch"] * plan["accumulate"] * 1024 * plan["steps"], plan["tokens"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session, step in (("s1", 5), ("s2", 9)):
                folder = root / session / f"step-{step:09d}"
                folder.mkdir(parents=True)
                (folder / "state.json").write_text(json.dumps(dict(step=step)))
            (root / "s3" / "step-000000020.partial").mkdir(parents=True)
            (root / "s3" / "step-000000020.partial" / "state.json").write_text('{"step": 20}')
            self.assertEqual([s for s, _ in free_gpu.checkpoints([root])], [5, 9])
            self.assertEqual(free_gpu.checkpoints([root / "s2"])[0][0], 9)


class TraceChecks(unittest.TestCase):
    def test_traces_are_valid_and_verified(self):
        traces = list(tool_traces.generate(40, seed=3))
        self.assertEqual(len(traces), 40)
        tok = ByteTokenizer()
        fixes = 0
        for trace in traces:
            encode(trace["messages"], tok, 100_000, trace["tools"])
            text = json.dumps(trace)
            self.assertNotIn("/var/folders", text)
            self.assertNotIn(tempfile.gettempdir(), text)
            results = [m["content"] for m in trace["messages"] if m["role"] == "tool"]
            if any(r.startswith("exit code 1") for r in results):
                fixes += 1
                self.assertTrue(results[-1].startswith("exit code 0"))
        self.assertGreater(fixes, 5)


if __name__ == "__main__":
    unittest.main()

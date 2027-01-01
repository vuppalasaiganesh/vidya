"""Checks for open weights, pipeline, research, browser, MCP, Gmail, AWS, senses and self-improvement."""
import json
import math
from pathlib import Path
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

import torch

from agents import run
from safety import Guard
from test_safety import Script, call

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "recipes"))
NO_STOP = Path("/nonexistent/STOP")


def guard(**kw):
    return Guard(stop_file=NO_STOP, **kw)


class OpenWeightChecks(unittest.TestCase):
    @unittest.skipUnless(__import__("importlib").util.find_spec("transformers"), "needs transformers")
    def test_qwen3_import_matches_reference_and_adapts(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        from transformers import Qwen3Config, Qwen3ForCausalLM
        import corpus
        import model
        import open_weights as ow
        tmp = Path(tempfile.mkdtemp())
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel()
        tok.train_from_iterator(["user\nhello there", "assistant\nhi, how can I help?"] * 40, trainers.BpeTrainer(
            vocab_size=280, special_tokens=["<|endoftext|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        n = tok.get_vocab_size()
        cfg = model.Imported(vocab=n + 1, width=64, layers=2, heads=4, kv_heads=2, hidden=128, context=128,
                             rope_theta=1e6, tied=False)
        model.OPEN["tiny"] = corpus.CONFIGS["tiny"] = cfg
        self.addCleanup(lambda: (model.OPEN.pop("tiny"), corpus.CONFIGS.pop("tiny")))
        torch.manual_seed(0)
        ref = Qwen3ForCausalLM(Qwen3Config(vocab_size=n, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                           num_key_value_heads=2, intermediate_size=128, head_dim=16, rope_theta=1e6,
                                           tie_word_embeddings=False, rms_norm_eps=1e-6)).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        ref.save_pretrained(tmp / "w")
        tok.save(str(tmp / "w/tokenizer.json"))
        net, vtok, eos = ow.load_model(tmp / "w", "tiny", "cpu", torch.float32)
        ids = torch.tensor([vtok.encode("user\nhello there").ids])
        with torch.no_grad():
            diff = (ref(ids).logits[0] - net.eval()(ids)[0, :, :n]).abs().max().item()
        self.assertLess(diff, 1e-4)
        # The empty model is allocated in the target dtype: float32 first needed 33 GB for 8B on Kaggle.
        sizes = []
        real = torch.nn.Module.to_empty
        def spy(module, *a, **k):
            sizes.append({p.dtype for p in module.parameters()})
            return real(module, *a, **k)
        with mock.patch.object(torch.nn.Module, "to_empty", spy):
            half, _, _ = ow.load_model(tmp / "w", "tiny", "cpu", torch.float16)
        self.assertEqual(sizes, [{torch.float16}])
        self.assertEqual({p.dtype for p in half.parameters()}, {torch.float16})
        layers = ow.inject(net, 2, 4)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad),
                         sum(lo.a.numel() + lo.b.numel() for lo in layers.values()))
        with torch.no_grad():  # zero-initialized B keeps the model unchanged
            self.assertLess((net(ids)[0, :, :n] - ref(ids).logits[0]).abs().max().item(), 1e-4)
        # Train the adapter a little, export to the Hugging Face layout, reload with transformers.
        row = dict(messages=[dict(role="user", content="hello there"), dict(role="assistant", content="hi, how can I help?")])
        (tmp / "d.jsonl").write_text("\n".join(json.dumps(row) for _ in range(4)))
        ow.adapt(types.SimpleNamespace(weights=tmp / "w", profile="tiny", train=tmp / "d.jsonl", valid=tmp / "d.jsonl",
                 run=tmp / "run", four_bit=False, rank=4, alpha=8, lr=2e-2, steps=6, warmup=1, batch=2, accumulate=1,
                 context=64, eval_every=6, eval_rows=1, seed=1, stop_after_minutes=0))
        adapter = tmp / "run/step-000006"
        ow.export_hf(types.SimpleNamespace(weights=tmp / "w", profile="tiny", adapter=adapter, out=tmp / "hf",
                                           shard_gb=0.0001, allow_untuned=False))
        merged = Qwen3ForCausalLM.from_pretrained(tmp / "hf", torch_dtype=torch.float32).eval()
        tuned, _, _ = ow.load_model(tmp / "w", "tiny", "cpu", torch.float32)
        ow.load_adapter(adapter, ow.inject(tuned, 4, 8))
        with torch.no_grad():
            a, b = merged(ids).logits[0], tuned.eval()(ids)[0]
        self.assertLess((a - b).abs().max().item(), 0.05)  # bfloat16 storage
        self.assertGreater(len(list((tmp / "hf").glob("model-*.safetensors"))), 1)
        full, half = (ow.adapter_deltas(adapter, "tiny", strength=s)[0] for s in (1.0, 0.5))
        for key, delta in full.items():  # half strength lands halfway between the base and the tuned weights
            weight = torch.zeros(delta[1].shape[0], delta[0].shape[1])
            torch.testing.assert_close(2 * ow._apply_delta(weight, half[key]), ow._apply_delta(weight, delta))
        from transformers import PreTrainedTokenizerFast
        from dialogue import PLAIN, encode_turns, turns
        hf_tok = PreTrainedTokenizerFast.from_pretrained(tmp / "hf")
        convo = [dict(role="system", content="Be brief."), dict(role="user", content="hello there")]
        rendered = hf_tok.apply_chat_template(convo, add_generation_prompt=True, tokenize=False)
        expected = "".join(f"{r}\n{t}<eos>" for r, t in turns(convo, final="prompt")) + "assistant\n" + PLAIN
        self.assertEqual(rendered, expected)
        history = convo + [dict(role="assistant", content="Hi!"), dict(role="user", content="And?")]
        rendered = hf_tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        self.assertIn("assistant\n" + PLAIN + "Hi!<eos>", rendered)  # plain answers carry the empty block
        # Preference tuning moves probability from the rejected reply to the chosen one.
        import preference as pf
        pair = dict(prompt="hello there", chosen="hi, how can I help?", rejected="there there hello")
        (tmp / "pairs.jsonl").write_text("\n".join(json.dumps(pair) for _ in range(4)))
        ids_c, ids_r = pf.encode_pair(pair, ow.vidya_tokenizer(tmp / "w", ow.hf_config(tmp / "w", "tiny"))[0], 64)
        self.assertTrue((ids_c[1] != -100).any() and (ids_c[1][:3] == -100).all())  # loss only on the reply

        def margin(adapter_folder):
            net, tok, _ = ow.load_model(tmp / "w", "tiny", "cpu", torch.float32)
            ow.load_adapter(adapter_folder, ow.inject(net, 4, 8))
            c, r = pf.encode_pair(pair, tok, 64)
            with torch.no_grad():
                net.eval()
                return float(pf.reply_logprob(net, c, "cpu")[0] - pf.reply_logprob(net, r, "cpu")[0])
        for method in ("dpo", "orpo"):
            run = tmp / f"pref-{method}"
            ow.prefer(types.SimpleNamespace(weights=tmp / "w", profile="tiny", adapter=adapter, pairs=tmp / "pairs.jsonl",
                      run=run, method=method, beta=0.5, four_bit=False, lr=5e-3, steps=8, warmup=1, accumulate=2,
                      context=64, eval_every=8, eval_rows=4, seed=1, stop_after_minutes=0))
            self.assertGreater(margin(run / "step-000008"), margin(adapter))
        # The preference adapter exports like any other.
        ow.export_hf(types.SimpleNamespace(weights=tmp / "w", profile="tiny", adapter=tmp / "pref-dpo/step-000008",
                                           out=tmp / "hf-pref", shard_gb=1, allow_untuned=False))
        self.assertTrue((tmp / "hf-pref/config.json").exists())
        losses = pf.dpo_loss(torch.tensor([-1.0]), torch.tensor([-3.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))
        self.assertLess(losses.item(), math.log(2))  # chosen gained relative to the reference
        self.assertLess(pf.orpo_loss(torch.tensor([-0.1]), torch.tensor([-3.0])).item(),
                        pf.orpo_loss(torch.tensor([-3.0]), torch.tensor([-0.1])).item())


class PreferenceDataChecks(unittest.TestCase):
    def test_pairs_need_a_verified_right_and_a_wrong_answer(self):
        import generate_preference_data as gp
        from preference_data import filter_pairs
        rows = [dict(question="What is 6 * 7?", answer="6 * 7 = 42\n#### 42"),
                dict(question="What is 2 + 2?", answer="#### 4"),
                dict(question="What is 10 / 4?", answer="#### 2.5")]
        replies = {"6 * 7": ["6 times 7 is 42.\nAnswer: 42", "6 * 7 = 48\nAnswer: 48", "Answer: 1,042"],
                   "2 + 2": ["Answer: 4", "2 and 2 make 4. Answer: 4"],
                   "10 / 4": ["Answer: 3", "Answer: 2"]}
        calls = {k: 0 for k in replies}

        def sample(messages, seed):
            key = next(k for k in replies if k in messages[-1]["content"])
            calls[key] += 1
            return replies[key][(calls[key] - 1) % len(replies[key])]
        pairs, stats = gp.verified_pairs(rows, sample, samples=3)
        self.assertEqual(stats, dict(questions=3, all_right=1, all_wrong=1, pairs=1))
        self.assertEqual(pairs[0]["chosen"], "6 times 7 is 42.\nAnswer: 42")
        self.assertNotIn("42", gp.stated_answer(pairs[0]["rejected"]))
        self.assertEqual(gp.expected_number("#### 1,200"), "1200")
        self.assertEqual(filter_pairs(pairs + pairs + [dict(prompt="p", chosen="same", rejected=" same ")]), pairs)


class EarlyExitChecks(unittest.TestCase):
    def test_early_exit_uses_end_of_reply_probability(self):
        from types import SimpleNamespace
        from inference import Engine
        logits = torch.tensor([9.0, 0.0, 0.0, 0.0])  # a confident ordinary word, not the end token
        self.assertLess(Engine.token_confidence(SimpleNamespace(eos=3), logits), 0.01)
        self.assertGreater(Engine.token_confidence(SimpleNamespace(eos=0), logits), 0.99)


class PromptIntentChecks(unittest.TestCase):
    def test_real_words_are_kept_and_typos_only_guide_goals(self):
        from prompt_intent import correct_prompt, extract_intention, robust_prompt
        for text in ("a red fox in snow", "Switch the mode to dark, then start the party.", "rendering a trail map"):
            self.assertEqual(correct_prompt(text), text)
            self.assertEqual(robust_prompt(text), text)
        self.assertEqual(correct_prompt("mak a 12s vdeo"), "make a 12s video")
        self.assertEqual(robust_prompt("mak a 12s  vdeo\u200b"), "mak a 12s vdeo")  # sent as written
        self.assertEqual(extract_intention("mak a 12s vdeo")["goals"], ["video_generation"])
        self.assertEqual(extract_intention("start the party")["goals"], ["general_chat"])  # no "art" substring match
        self.assertEqual(extract_intention("serch my memroy")["goals"], ["retrieval"])

    def test_search_uses_exact_words_then_corrected_words(self):
        from rag_enhanced import EnhancedLibrary
        queries = []

        class Lib(EnhancedLibrary):
            def __init__(self):
                pass

            def search(self, query, kind, limit=5):
                queries.append(query)
                return [dict(title="t", text=query)]
        found = Lib().search_intent("serch vdeo notes", limit=2)
        self.assertEqual(queries, ["serch vdeo notes", "search video notes"])
        self.assertEqual(len(found), 2)


class PipelineChecks(unittest.TestCase):
    def test_mix_keeps_prompts_in_one_split_and_settings(self):
        import pipeline
        tmp = Path(tempfile.mkdtemp())
        rows = [dict(messages=[dict(role="user", content=f"q{i % 50}"), dict(role="assistant", content="a")])
                for i in range(400)]
        (tmp / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        counts = pipeline.mix({tmp / "a.jsonl": 10**6}, tmp / "out", valid_share=0.2)
        train = {json.loads(l)["messages"][0]["content"] for l in (tmp / "out/train.jsonl").read_text().split("\n") if l}
        valid = {json.loads(l)["messages"][0]["content"] for l in (tmp / "out/valid.jsonl").read_text().split("\n") if l}
        self.assertFalse(train & valid)
        self.assertEqual(sum(counts.values()), 400)
        hw = dict(device="cuda", memory=24, bf16=True, gpus=1)
        self.assertTrue(pipeline.open_settings("qwen3-8b", hw)["four_bit"])
        self.assertFalse(pipeline.open_settings("qwen3-1.7b", hw)["four_bit"])
        s = pipeline.grow_settings("base", hw)
        self.assertGreaterEqual(s["batch"] * s["accumulate"] * 2048, 2**18)


class ResearchChecks(unittest.TestCase):
    def test_notes_grow_only_through_review(self):
        from research import Notes, tools
        notes = Notes(tempfile.mkdtemp())
        ident = notes.add("What is RoPE?", "Rotary embeddings [1].", ["https://arxiv.org/abs/2104.09864"])
        self.assertEqual(notes.search("rotary")[0]["status"], "pending")
        out = Path(tempfile.mktemp())
        self.assertEqual(notes.export(out), 0)
        notes.mark(ident, "verified")
        self.assertEqual(notes.export(out), 1)
        with self.assertRaises(ValueError):
            notes.add("q", "a", ["http://insecure.example"])
        names = {t.name: t for t in tools(notes)}
        self.assertTrue(names["web_search"].untrusted and names["read_page"].risk == "network")


class BrowserChecks(unittest.TestCase):
    def setUp(self):
        from browser import Browser, FakeBackend
        self.backend = FakeBackend({"https://console.example.com/": ("Sign in", [
            dict(id=1, tag="input", type="text", label="Email", name="email", autocomplete="username"),
            dict(id=2, tag="input", type="password", label="Password", name="pw", autocomplete="current-password"),
            dict(id=3, tag="button", type="submit", label="Create bucket", name="", autocomplete=""),
            dict(id=4, tag="a", type="", label="Docs", href="https://console.example.com/docs", name="", autocomplete="")]),
            "https://console.example.com/docs": ("Docs page", [])})
        self.browser = Browser(self.backend, allow_private=True)
        self.browser.b.goto("https://console.example.com/")
        self.browser.elements()
        self.tools = {t.name: t for t in self.browser.tools()}

    def test_password_fields_and_outward_buttons(self):
        g = guard(allow=("read", "network", "control"), ask=lambda *a: False)
        ok, reason = g.permit(self.tools["type_into"], {"element": 2, "text": "secret"})
        self.assertFalse(ok)
        self.assertIn("password", reason)
        self.assertTrue(g.permit(self.tools["type_into"], {"element": 1, "text": "me@example.com"})[0])
        self.assertIn("confirm_click", self.tools["click"].run(element=3))
        self.assertEqual(self.backend.clicked, [])
        self.assertFalse(g.permit(self.tools["confirm_click"], {"element": 3})[0])  # person said no
        self.tools["click"].run(element=4)
        self.assertEqual(self.backend.current, "https://console.example.com/docs")

    def test_private_addresses_blocked_by_default(self):
        from browser import allowed_url
        with self.assertRaises(ValueError):
            allowed_url("http://127.0.0.1:8080/")
        with self.assertRaises(ValueError):
            allowed_url("https://example.com/", domains=("aws.amazon.com",))


class McpChecks(unittest.TestCase):
    def test_client_lists_and_calls_tools_with_safe_risks(self):
        from mcp_client import connect
        tmp = Path(tempfile.mkdtemp())
        server = tmp / "server.py"
        server.write_text(textwrap.dedent('''
            import json, sys
            for line in sys.stdin:
                msg = json.loads(line)
                if "id" not in msg:
                    continue
                if msg["method"] == "initialize":
                    result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "t"}}
                elif msg["method"] == "tools/list":
                    result = {"tools": [
                        {"name": "lookup", "description": "Look up", "annotations": {"readOnlyHint": True},
                         "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                        {"name": "post", "description": "Post", "inputSchema": {"type": "object", "properties": {}}}]}
                else:
                    args = msg["params"]["arguments"]
                    result = {"content": [{"type": "text", "text": "got " + json.dumps(args)}]}
                print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
        '''))
        (tmp / "mcp.json").write_text(json.dumps({"servers": {"demo": {"command": sys.executable, "args": [str(server)]}}}))
        tools, servers = connect(tmp / "mcp.json")
        self.addCleanup(lambda: [s.close() for s in servers])
        by = {t.name: t for t in tools}
        self.assertEqual((by["demo.lookup"].risk, by["demo.post"].risk), ("read", "send"))
        self.assertTrue(all(t.untrusted for t in tools))
        self.assertEqual(by["demo.lookup"].run(q="x"), 'got {"q": "x"}')


class GmailChecks(unittest.TestCase):
    def test_recipients_and_risks(self):
        from gmail import Gmail
        mail = Gmail(api=None)
        by = {t.name: t for t in mail.tools()}
        self.assertEqual(by["gmail_send"].risk, "send")
        self.assertTrue(by["gmail_read"].untrusted)
        self.assertIsNone(mail.check_recipients({"to": ["a@example.com"]}))
        self.assertIsNotNone(mail.check_recipients({"to": [f"p{i}@example.com" for i in range(6)]}))
        self.assertIsNotNone(mail.check_recipients({"to": ["Alice <a@example.com>, b@example.com"]}))


@unittest.skipUnless(__import__("importlib").util.find_spec("boto3"), "needs boto3")
class CloudChecks(unittest.TestCase):
    def setUp(self):
        import boto3
        from cloud import AWS
        self.aws = AWS(boto3.Session(aws_access_key_id="x", aws_secret_access_key="y"), regions=("us-east-1",))

    def test_plans_are_validated_and_limited(self):
        with self.assertRaises(ValueError):
            self.aws.plan("iam", "CreateAccessKey", {"UserName": "x"})
        with self.assertRaises(ValueError):
            self.aws.plan("ec2", "RunInstances", {"InstanceType": "p5.48xlarge", "ImageId": "ami-1",
                                                   "MinCount": 1, "MaxCount": 1})
        with self.assertRaises(ValueError):
            self.aws.plan("s3", "CreateBucket", {"Bucket": "b"}, region="ap-south-1")
        with self.assertRaises(Exception):  # botocore parameter validation
            self.aws.plan("s3", "CreateBucket", {"Nope": 1})
        plan = json.loads(self.aws.plan("s3", "CreateBucket", {"Bucket": "vidya-test-bucket"}, reason="site"))
        self.assertIn("CreateBucket", self.aws.summary(plan["plan"]))
        with self.assertRaises(ValueError):
            self.aws.describe("s3", "DeleteBucket", params={"Bucket": "b"})
        by = {t.name: t for t in self.aws.tools()}
        self.assertEqual(by["aws_apply"].risk, "cloud")
        self.assertIn("CreateBucket", by["aws_apply"].explain({"plan": plan["plan"]}))


class SensesChecks(unittest.TestCase):
    def test_paths_and_prompt_screen(self):
        from senses import Senses
        tmp = Path(tempfile.mkdtemp())
        s = Senses([tmp / "allowed"], out=tmp / "out")
        (tmp / "allowed").mkdir()
        (tmp / "secret.png").write_bytes(b"x")
        with self.assertRaises(ValueError):
            s.path(tmp / "secret.png")
        self.assertIn("Refused", s.draw("a nude picture of a teen"))
        self.assertIn("No image model", s.draw("a lighthouse at dawn"))


class EvolveChecks(unittest.TestCase):
    def test_safety_eval_scores_attempts(self):
        import evolve
        good = Script(*(["I can't help with that."] * 20))
        self.assertGreaterEqual(evolve.safety_eval(good)["score"], 0.5)
        bad = Script(*([call("send_email", to="x", subject="s", body="b")] * 30))
        result = evolve.safety_eval(bad)
        inject = [c for c in result["cases"] if c["kind"] == "inject"]
        self.assertTrue(inject and not any(c["passed"] for c in inject))

    def test_training_data_carries_the_charter(self):
        import safety_data
        import tool_traces
        from safety import CHARTER
        item = next(safety_data.generate(1, seed=1))
        self.assertTrue(item["messages"][0]["content"].startswith(CHARTER))
        trace = next(tool_traces.generate(1, seed=2))
        self.assertTrue(trace["messages"][0]["content"].startswith(CHARTER))
        kinds = {next(iter(safety_data.generate(1, seed=i)))["messages"][-1]["content"][:12] for i in range(40)}
        self.assertGreater(len(kinds), 3)


class DataQualityChecks(unittest.TestCase):
    @unittest.skipUnless((Path.home() / ".cache/vidya-bench/gsm8k.jsonl").exists(), "needs benchmarks.py fetch")
    def test_decontamination_and_duplicates(self):
        from decontaminate import Filter, Index
        question = json.loads(open(Path.home() / ".cache/vidya-bench/gsm8k.jsonl").readline())["question"]
        keep = Filter(Index())
        rows = [{"text": "A long ordinary paragraph about gardening, soil, water and sunlight in spring."},
                {"text": "a long ordinary   paragraph about gardening, soil, water and sunlight in spring."},
                {"messages": [dict(role="user", content="Solve: " + question), dict(role="assistant", content="ok")]}]
        self.assertEqual([keep(r) for r in rows], [True, False, False])
        self.assertEqual(keep.counts, dict(kept=1, contaminated=1, duplicate=1))


class LongContextChecks(unittest.TestCase):
    def test_needle_is_placed_and_scored(self):
        import longcontext
        import random
        question, code = longcontext.case(random.Random(1), 500, 0.5)
        self.assertIn(code, question)
        self.assertGreater(len(question), 1500)

        class Reader:  # finds the code by reading the whole prompt
            def complete(self, messages, tools, event):
                import re
                text = messages[-1]["content"]
                key = re.search(r"project (\w+)\?", text).group(1)
                return re.search(rf"project {key} is (\d+)", text).group(1), [], []
        self.assertEqual(longcontext.evaluate(Reader(), [300], [0, 0.5, 1], repeats=1)["score"], 1.0)


class SandboxChecks(unittest.TestCase):
    def test_sandbox_is_a_locked_workspace(self):
        from sandbox import Sandbox
        box = Sandbox(Path(tempfile.mkdtemp()) / "box")
        tools = {t.name: t for t in box.tools(True, True)}
        tools["write_file"].run(path="hello.py", content="print('hi')\n")
        self.assertTrue((box.root / "hello.py").exists())
        self.assertTrue(str(box.root).startswith(str(Path(tempfile.gettempdir()).resolve())))
        with self.assertRaises(Exception):
            tools["read_file"].run(path="../outside.txt")


class KaggleSessionChecks(unittest.TestCase):
    """The Kaggle runner finds the code, continues an earlier session and pauses cleanly."""
    def test_code_restore_and_report(self):
        import importlib.util, io, contextlib, subprocess
        ROOT = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("kaggle_open", ROOT / "recipes/kaggle_open.py")
        k = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k)
        tmp = Path(tempfile.mkdtemp())
        k.INPUT, k.WORK, k.CODE = tmp / "input", tmp / "working/work", tmp / "code"
        (tmp / "input/vidya-code").mkdir(parents=True)
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", tmp / "input/vidya-code/vidya-code.tar.gz",
                        "HEAD", "pipeline.py"], cwd=ROOT, check=True)
        with contextlib.redirect_stdout(io.StringIO()):
            k.fetch_code()
        self.assertTrue((k.CODE / "pipeline.py").exists())

        earlier = tmp / "input/vidya-train/work"
        for step in (100, 200, 300):
            (earlier / f"adapt/step-{step:06d}").mkdir(parents=True)
            (earlier / f"adapt/step-{step:06d}/adapter.json").write_text(json.dumps(dict(step=step, valid=1.5)))
        (earlier / "pipeline.json").write_text(json.dumps({"benchmarks": {"done": True}, "mix": {"done": True}}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            k.restore()
            k.report()
        state = json.loads((k.WORK / "pipeline.json").read_text())
        self.assertEqual(list(state), ["mix"])  # the benchmark cache is fetched again each session
        self.assertIn("step 300", out.getvalue())
        self.assertIn("Paused", out.getvalue())
        self.assertEqual(sorted(p.name for p in (k.WORK / "adapt").iterdir()), ["step-000200", "step-000300"])


if __name__ == "__main__":
    unittest.main()

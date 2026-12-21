"""Standard benchmarks for a Vidya checkpoint, to measure each training part.

Multiple choice (scored by the model's own likelihood of each answer):
  hellaswag (commonsense), arc_easy and arc_challenge (school science), mmlu (57 subjects).
Generation (greedy decoding):
  gsm8k (grade-school math, exact final number),
  humaneval and mbpp (Python, pass@1; runs model-written code, so it needs
  --allow-code-execution and should run on a disposable machine or container).

    python benchmarks.py fetch                       # ~20 MB into ~/.cache/vidya-bench
    python benchmarks.py run --data DATA --checkpoint RUN/step-000004000 \\
        --tasks hellaswag,arc_easy --limit 500 --out runs/bench.jsonl

Results are appended to --out with the checkpoint step so progress across
training parts can be compared. Chance level is 25% for the multiple-choice
tasks; a score near chance means the model has not learned that skill yet.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

CACHE = Path.home() / ".cache" / "vidya-bench"
SOURCES = {  # name: (dataset, config, split)
    "hellaswag": ("Rowan/hellaswag", "default", "validation"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "mmlu": ("cais/mmlu", "all", "test"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "gsm8k_shots": ("openai/gsm8k", "main", "train"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test"),
    "mbpp": ("google-research-datasets/mbpp", "full", "test"),
}
CHOICE_TASKS = ("hellaswag", "arc_easy", "arc_challenge", "mmlu")
CODE_TASKS = ("humaneval", "mbpp")
LICENSES = "HellaSwag MIT; ARC CC BY-SA 4.0; MMLU MIT; GSM8K MIT; HumanEval MIT; MBPP CC BY 4.0"


# Data ------------------------------------------------------------------------
def fetch(names, cache=CACHE):
    import pyarrow.parquet as pq
    cache.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = cache / f"{name}.jsonl"
        if target.exists():
            continue
        dataset, config, split = SOURCES[name]
        api = "https://datasets-server.huggingface.co/parquet?dataset=" + urllib.parse.quote(dataset)
        with urllib.request.urlopen(api, timeout=60) as res:
            files = [f for f in json.load(res)["parquet_files"]
                     if f["config"] == config and f["split"] == split]
        if not files:
            raise RuntimeError(f"No parquet files listed for {dataset} {config} {split}")
        rows = []
        for f in files:
            with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
                with urllib.request.urlopen(f["url"], timeout=300) as res:
                    tmp.write(res.read())
                tmp.flush()
                rows += pq.read_table(tmp.name).to_pylist()
        part = target.with_suffix(".partial")
        with part.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        part.rename(target)
        print(f"{name}: {len(rows)} rows", flush=True)


def load(name, cache=CACHE, limit=None):
    path = cache / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Run `python benchmarks.py fetch` first ({path} missing).")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def hellaswag_text(text):
    text = re.sub(r"\[.*?\]", "", text.replace(" [title]", ". ")).strip()
    return re.sub(r"\s+", " ", text)


def choice_items(name, rows):
    """Yield (context, [continuations], gold index)."""
    for row in rows:
        if name == "hellaswag":
            ctx = hellaswag_text(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            yield ctx, [" " + hellaswag_text(e) for e in row["endings"]], int(row["label"])
        elif name.startswith("arc"):
            labels = list(row["choices"]["label"])
            if row["answerKey"] not in labels:
                continue
            yield ("Question: " + row["question"] + "\nAnswer:",
                   [" " + t for t in row["choices"]["text"]], labels.index(row["answerKey"]))
        elif name == "mmlu":
            subject = row["subject"].replace("_", " ")
            options = "".join(f"\n{l}. {c}" for l, c in zip("ABCD", row["choices"]))
            yield (f"The following is a multiple choice question about {subject}.\n\n"
                   f"{row['question'].strip()}{options}\nAnswer:", [" A", " B", " C", " D"], int(row["answer"]))


def gsm8k_prompt(question, shots):
    lines = [f"Question: {s['question']}\nAnswer: {s['answer'].replace('####', 'The answer is')}\n" for s in shots]
    return "\n".join(lines) + f"\nQuestion: {question}\nAnswer:"


def final_number(text):
    found = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return found[-1].replace(",", "").rstrip(".") if found else None


# Model access ----------------------------------------------------------------
class Scorer:
    """Wraps a Vidya training checkpoint for likelihoods and greedy generation."""
    def __init__(self, net, tok, context, device):
        import torch
        self.torch, self.net, self.tok = torch, net.eval(), tok
        self.context, self.device = context, device
        self.eos = tok.token_to_id("<eos>")
        from dialogue import end_ids
        self.stops = end_ids(tok)

    def encode(self, text):
        return self.tok.encode(text).ids

    def logprob(self, context_ids, continuation_ids):
        torch = self.torch
        ids = (context_ids + continuation_ids)[-self.context - 1:]
        n = len(continuation_ids)
        x = torch.tensor([ids[:-1]], device=self.device)
        with torch.no_grad():
            logits = self.net(x)[0, -n:].float()
        target = torch.tensor(ids[-n:], device=self.device)
        return torch.log_softmax(logits, -1).gather(1, target[:, None]).sum().item()

    def generate(self, ids, maximum, stops=()):
        torch = self.torch
        out = []
        for _ in range(maximum):
            window = (ids + out)[-self.context:]
            with torch.no_grad():
                logits = self.net(torch.tensor([window], device=self.device), last_only=True)[0, -1]
            token = int(logits.argmax())
            if token in self.stops:
                break
            out.append(token)
            if stops and len(out) % 4 == 0:
                text = self.tok.decode(out)
                if any(s in text for s in stops):
                    break
        text = self.tok.decode(out)
        for stop in stops:
            text = text.split(stop)[0]
        return text


def load_checkpoint(data, checkpoint, device="auto"):
    import torch
    from tokenizers import Tokenizer
    from corpus import Corpus
    from model import Vidya
    from runtime import read_metadata, restore
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    corpus = Corpus(Path(data))
    read_metadata(Path(checkpoint), corpus)
    net = Vidya(corpus.cfg)
    restore(Path(checkpoint), net)
    tok = Tokenizer.from_file(str(Path(data) / "tokenizer.json"))
    return Scorer(net.to(device), tok, corpus.cfg.context, torch.device(device))


class ScorerBrain:
    """Adapts a Scorer (or FakeScorer) to the brain.complete() interface used by boost.py."""
    def __init__(self, scorer, maximum=384, temperature=0.2):
        self.scorer, self.maximum, self.temperature = scorer, maximum, temperature
        self.label = "scorer"

    def complete(self, messages, tools, event):
        from dialogue import turns
        prompt = "".join(f"{r}\n{t}\n" for r, t in turns(messages, final="prompt")) + "assistant\n"
        if hasattr(self.scorer, "generate_sampled") and self.temperature > 0:
            text = self.scorer.generate_sampled(self.scorer.encode(prompt), self.maximum, self.temperature)
        else:
            text = self.scorer.generate(self.scorer.encode(prompt), self.maximum)
        return text, [], []


class BundleScorer:
    """Wraps an exported Vidya bundle (inference.Engine) for benchmarks and boosted evaluation."""
    def __init__(self, bundle, device="auto"):
        from agents import LocalBrain
        from inference import Engine
        import threading
        self.engine = Engine(bundle, device=device)
        self.brain = LocalBrain(self.engine, maximum=512)
        self._event = threading.Event()

    def encode(self, text):
        return self.engine.tok.encode(text).ids

    def logprob(self, context_ids, continuation_ids):
        import torch
        ids = (context_ids + continuation_ids)[-self.engine.cfg.context:]
        n = len(continuation_ids)
        start = len(ids) - n
        cache, total = {}, 0.0
        for pos in range(0, start, 32):
            logits = self.engine.forward(ids[pos:min(start, pos + 32)], cache, pos)
        for i in range(n):
            target = ids[start + i]
            total += torch.log_softmax(logits.float(), -1)[target].item()
            if i + 1 < n:
                logits = self.engine.forward([target], cache, start + i)
        return total

    def generate(self, ids, maximum, stops=()):
        text = ""
        for piece, _ in self.engine.generate(ids[-self.engine.cfg.context:], maximum, 0.0, self._event):
            text += piece
            if stops and any(s in text for s in stops):
                break
        for stop in stops:
            text = text.split(stop)[0]
        return text


def _brain_for_scorer(scorer):
    return getattr(scorer, "brain", None) or ScorerBrain(scorer)


# Tasks -----------------------------------------------------------------------
def multiple_choice(scorer, items):
    right = right_norm = total = 0
    for ctx, options, gold in items:
        ctx_ids = scorer.encode(ctx)
        scores = [scorer.logprob(ctx_ids, scorer.encode(o)) for o in options]
        norm = [s / max(1, len(o.encode())) for s, o in zip(scores, options)]
        right += max(range(len(scores)), key=scores.__getitem__) == gold
        right_norm += max(range(len(norm)), key=norm.__getitem__) == gold
        total += 1
    return dict(accuracy=right / total, accuracy_norm=right_norm / total, examples=total) if total else {}


def gsm8k(scorer, rows, shots, maximum=256, boosted=False):
    right = 0
    if boosted:
        from boost import normalize, solve_math
        brain = _brain_for_scorer(scorer)
        for row in rows:
            gold = normalize(final_number(row["answer"].split("####")[-1]))
            got = solve_math(brain, row["question"])["answer"]
            right += got == gold
        return dict(accuracy=right / len(rows), examples=len(rows), boosted=True) if rows else {}
    for row in rows:
        text = scorer.generate(scorer.encode(gsm8k_prompt(row["question"], shots)), maximum, ("\nQuestion:",))
        right += final_number(text) == final_number(row["answer"].split("####")[-1])
    return dict(accuracy=right / len(rows), examples=len(rows)) if rows else {}


def run_python(program, timeout=10):
    """Run model-written code in a separate, isolated interpreter with a time limit."""
    from boost import run_isolated
    return run_isolated(program, timeout=timeout)[0] == 0


def code_task(name, scorer, rows, maximum=384, boosted=False):
    passed = 0
    stops = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert")
    brain = _brain_for_scorer(scorer) if boosted else None
    for row in rows:
        if boosted:
            from boost import solve_code
            if name == "humaneval":
                task = f"Complete this Python function cleanly:\n```python\n{row['prompt']}\n```"
                code = solve_code(brain, task, tests=None, samples=2, repairs=2)["code"]
                body = code if f"def {row['entry_point']}" in code else (row["prompt"] + code)
                program = body + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
            else:
                task = f"{row['text']}\nExample: {row['test_list'][0]}"
                code = solve_code(brain, task, tests=None, samples=2, repairs=2)["code"]
                program = code + "\n\n" + "\n".join(row["test_list"]) + "\n"
        elif name == "humaneval":
            prompt = row["prompt"]
            completion = scorer.generate(scorer.encode(prompt), maximum, stops)
            program = prompt + completion + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
        else:
            prompt = f'"""\n{row["text"]}\n{row["test_list"][0]}\n"""\n'
            completion = scorer.generate(scorer.encode(prompt), maximum, stops[1:])
            program = completion + "\n\n" + "\n".join(row["test_list"]) + "\n"
        passed += run_python(program)
    out = dict(pass_at_1=passed / len(rows), examples=len(rows)) if rows else {}
    if boosted and out:
        out["boosted"] = True
    return out


def evaluate(scorer, tasks, limit=None, cache=CACHE, allow_code=False, boosted=False):
    results = {}
    for name in tasks:
        tick = time.time()
        if name in CHOICE_TASKS:
            results[name] = multiple_choice(scorer, choice_items(name, load(name, cache, limit)))
        elif name == "gsm8k":
            results[name] = gsm8k(scorer, load(name, cache, limit), load("gsm8k_shots", cache, 4), boosted=boosted)
        elif name in CODE_TASKS:
            if not allow_code:
                results[name] = dict(skipped="needs --allow-code-execution")
                print(name, json.dumps(results[name]), flush=True)
                continue
            results[name] = code_task(name, scorer, load(name, cache, limit), boosted=boosted)
        else:
            raise ValueError(f"Unknown task {name}")
        results[name]["seconds"] = round(time.time() - tick, 1)
        print(name, json.dumps(results[name]), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="Download benchmark files (" + LICENSES + ")")
    f.add_argument("--cache", type=Path, default=CACHE)
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, help="Prepared data folder (tokenizer, manifest)")
    r.add_argument("--checkpoint", type=Path)
    r.add_argument("--bundle", type=Path, help="Exported Vidya bundle folder (alternative to --data/--checkpoint)")
    r.add_argument("--tasks", default="hellaswag,arc_easy,arc_challenge,mmlu,gsm8k")
    r.add_argument("--limit", type=int, help="Examples per task, for quick checks")
    r.add_argument("--cache", type=Path, default=CACHE)
    r.add_argument("--device", default="auto")
    r.add_argument("--boost", action="store_true",
                   help="Use boost.py inference helpers (solve_math / solve_code) for gsm8k and code tasks")
    r.add_argument("--allow-code-execution", action="store_true",
                   help="Run model-written Python for humaneval and mbpp")
    r.add_argument("--out", type=Path, help="Append results here as JSON lines")
    args = p.parse_args()
    if args.command == "fetch":
        fetch(list(SOURCES), args.cache)
        return
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.bundle:
        scorer = BundleScorer(args.bundle, args.device)
        source_id, step = str(args.bundle), None
    else:
        if not args.data or not args.checkpoint:
            p.error("Provide --bundle, or both --data and --checkpoint.")
        scorer = load_checkpoint(args.data, args.checkpoint, args.device)
        source_id = str(args.checkpoint)
        step = json.loads((args.checkpoint / "state.json").read_text()).get("step")
    results = evaluate(scorer, tasks, args.limit, args.cache, args.allow_code_execution, boosted=args.boost)
    record = dict(checkpoint=source_id, step=step, limit=args.limit, boosted=args.boost, results=results,
                  time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as out:
            out.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()

"""Run Vidya's whole training plan with one command, resuming after any stop.

Two tracks:

* `grow`: train a Vidya from scratch (small 101M or base 304M): open data,
  pretraining, chat tuning, tool use, export and benchmarks.
* `open`: adapt open Qwen3 weights (1.7B, 8B or 14B) with LoRA or QLoRA on the
  same chat, tool-use and safety data, then export and benchmark. This is the
  route to strong ability on one GPU.

    python pipeline.py grow --work ~/vidya-work --profile base --tokens 6e9
    python pipeline.py open --work ~/vidya-work --profile qwen3-8b
    python pipeline.py status --work ~/vidya-work

Each stage writes its output under WORK and is recorded in WORK/pipeline.json,
so rerunning the same command skips finished stages and resumes the current
one. Settings come from the detected GPU; --dry-run prints the plan. Creating
~/.vidya/STOP (python safety.py stop) halts the pipeline between stages.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PY = sys.executable
OPEN_REPOS = {"qwen3-1.7b": "Qwen/Qwen3-1.7B", "qwen3-8b": "Qwen/Qwen3-8B", "qwen3-14b": "Qwen/Qwen3-14B",
              "qwen3.5-9b": "Qwen/Qwen3.5-9B"}
# Hybrid (Gated DeltaNet) profiles train and export to Hugging Face format; Vidya's packed engine does not run them.
HYBRID = {"qwen3.5-9b"}


def hardware(assume=None):
    if assume:  # plan for a GPU you do not have yet
        return dict(device="cuda", name=f"assumed {assume:g} GB NVIDIA GPU", memory=assume, bf16=True, gpus=1)
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return dict(device="cuda", name=props.name, memory=props.total_memory / 2**30,
                    bf16=torch.cuda.is_bf16_supported(including_emulation=False), gpus=torch.cuda.device_count())
    if torch.backends.mps.is_available():
        import os
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        return dict(device="mps", name="Apple GPU", memory=memory * 0.6, bf16=True, gpus=1)
    return dict(device="cpu", name="CPU", memory=0, bf16=False, gpus=0)


def grow_settings(profile, hw):
    """Micro-batch and accumulation for about 0.5M tokens per optimizer step."""
    context = {"small": 1024, "base": 2048}[profile]
    per_gb = {"small": 0.75, "base": 0.25}[profile] * (1 if hw["bf16"] else 0.8)
    batch = max(1, min(32, int(hw["memory"] * per_gb)))
    accumulate = max(1, round(2**19 / (batch * context * max(1, hw["gpus"]))))
    return dict(batch=batch, accumulate=accumulate)


def open_settings(profile, hw):
    size = {"qwen3-1.7b": 1.7, "qwen3-8b": 8.2, "qwen3-14b": 14.8, "qwen3.5-9b": 9.0}[profile]
    full_memory = size * 2 + 10  # bfloat16 base plus activations, logits and adapters
    four_bit = hw["device"] == "cuda" and hw["memory"] < full_memory
    if not four_bit and hw["memory"] < full_memory:
        raise SystemExit(f"{profile} needs about {full_memory:.0f} GB of GPU memory without 4-bit; "
                         f"this machine has {hw['memory']:.0f} GB. Use an NVIDIA GPU or a smaller profile.")
    return dict(four_bit=four_bit, batch=1, accumulate=16, context=4096 if hw["memory"] >= 20 else 2048)


def mix(sources, out, valid_share=0.02, seed=0, fits=None):
    """Combine finetune JSONL files {path: max rows} with no prompt shared across splits.

    fits(item) -> bool drops dialogues that do not fit the model's context.
    """
    rng = random.Random(seed)
    rows = []
    for path, limit in sources.items():
        lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(lines)
        rows += lines[:limit]
    rng.shuffle(rows)
    owner, kept = {}, {"train": [], "valid": []}
    for line in rows:
        item = json.loads(line)
        if fits and not fits(item):
            continue
        prompts = [" ".join(m["content"].split()) for m in item["messages"] if m.get("role") == "user"]
        key = hashlib.sha256(min(prompts).encode()).hexdigest()
        split = "valid" if int(key[:8], 16) % 1000 < valid_share * 1000 else "train"
        if any(owner.get(p, split) != split for p in prompts):
            continue
        for p in prompts:
            owner[p] = split
        kept[split].append(line)
    out.mkdir(parents=True, exist_ok=True)
    for split, lines in kept.items():
        (out / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {k: len(v) for k, v in kept.items()}


class Pipeline:
    def __init__(self, work, dry):
        self.work, self.dry = work, dry
        self.state_file = work / "pipeline.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        (work / "logs").mkdir(parents=True, exist_ok=True)

    def save(self):
        self.state_file.write_text(json.dumps(self.state, indent=2))

    def stage(self, name, action, outputs=()):
        if self.state.get(name, {}).get("done"):
            print(f"[done] {name}", flush=True)
            return
        from safety import STOP_FILE
        if STOP_FILE.exists():
            raise SystemExit(f"Stopped before {name}: {STOP_FILE} exists (python safety.py resume).")
        print(f"[run ] {name}", flush=True)
        if self.dry:
            print("       " + (" ".join(map(str, action)) if isinstance(action, list) else action.__doc__ or name))
            return
        began = time.time()
        if callable(action):
            result = action()
        else:
            with (self.work / "logs" / f"{name}.log").open("a") as log:
                proc = subprocess.Popen([str(a) for a in action], cwd=ROOT, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    sys.stdout.write("       " + line)
                    log.write(line)
                if proc.wait():
                    raise SystemExit(f"Stage {name} failed (exit {proc.returncode}); see logs/{name}.log. "
                                     "Rerun the same command to resume.")
            result = None
        missing = [str(o) for o in outputs if not Path(o).exists()]
        if missing:
            raise SystemExit(f"Stage {name} finished without {missing}; rerun to resume.")
        self.state[name] = dict(done=True, minutes=round((time.time() - began) / 60, 1), result=result)
        self.save()


def newest(folder, pattern):
    found = sorted(Path(folder).glob(pattern))
    return found[-1] if found else None


def fitter(tokenizer, context):
    from tokenizers import Tokenizer
    from finetune import encode
    tok = Tokenizer.from_file(str(tokenizer))

    def fits(item):
        try:
            encode(item["messages"], tok, context, item.get("tools"))
            return True
        except ValueError:
            return False
    return fits


def shared_data(p, w, args, tokenizer=None, context=None):
    """Chat, tool-use, reasoning and safety dialogues used by both tracks."""
    p.stage("benchmarks", [PY, "benchmarks.py", "fetch"])  # skipped when grow already fetched them
    p.stage("chat_data", [PY, "recipes/open_data.py", "sft", "--out", w / "chat", "--examples", args.chat],
            [w / "chat/train.jsonl"])
    p.stage("tool_traces", [PY, "recipes/tool_traces.py", "--out", w / "traces", "--count", args.traces],
            [w / "traces/train.jsonl"])
    p.stage("reasoning_data", [PY, "recipes/reasoning_data.py", "--out", w / "reasoning", "--count", args.reasoning],
            [w / "reasoning/train.jsonl"])
    p.stage("safety_data", [PY, "recipes/safety_data.py", "--out", w / "safety", "--count", args.safety],
            [w / "safety/train.jsonl"])

    if args.identity:
        p.stage("identity_data", [PY, "recipes/identity_data.py", "--out", w / "identity", "--count", args.identity],
                [w / "identity/train.jsonl"])

    def mixed():
        """Mix chat, tools, reasoning, safety, identity and extra data into one dataset without shared prompts."""
        sources = {folder / f"{split}.jsonl": 10**9 for folder in args.extra for split in ("train", "valid")
                   if (folder / f"{split}.jsonl").exists()}
        if len(args.extra) > len({path.parent for path in sources}):
            raise SystemExit(f"--extra needs folders with a train.jsonl: {[str(x) for x in args.extra]}")
        for name in ("chat", "traces", "reasoning", "safety", *(["identity"] if args.identity else [])):
            for split in ("train", "valid"):
                path = w / name / f"{split}.jsonl"
                if path.exists():
                    sources[path] = 10**9
        from decontaminate import Filter
        clean, fits = Filter(), fitter(tokenizer, context) if tokenizer else None
        from identity import claims_other_identity  # e.g. "I'm ChatGPT, made by OpenAI" in open chat data
        counts = mix(sources, w / "mixed", fits=lambda item: (fits is None or fits(item)) and clean(item)
                     and not claims_other_identity(item))
        return dict(counts, **{k: v for k, v in clean.counts.items() if k != "kept"})
    p.stage("mix", mixed, [w / "mixed/train.jsonl"])


def grow(args):
    w = args.work
    hw = hardware(args.assume_gpu)
    s = grow_settings(args.profile, hw)
    print(f"Hardware: {hw['name']}, {hw['memory']:.0f} GB, bf16={hw['bf16']}. Settings: {s}")
    p = Pipeline(w, args.dry_run)
    p.stage("open_data", [PY, "recipes/open_data.py", "pretrain", "--out", w / "open", "--tokens", args.tokens],
            [w / "open/web.jsonl"])
    p.stage("benchmarks", [PY, "benchmarks.py", "fetch"])

    def decontaminate():
        """Drop documents that overlap benchmark test questions, and exact duplicates."""
        from decontaminate import Filter, Index, clean_file
        index = Index()
        return {name: clean_file(w / f"open/{name}.jsonl", w / f"open/{name}.clean.jsonl", Filter(index))
                for name in ("web", "code", "math")}
    p.stage("decontaminate", decontaminate, [w / "open/math.clean.jsonl"])
    p.stage("prepare", [PY, "prepare.py", w / "open/web.clean.jsonl", w / "open/code.clean.jsonl",
                        w / "open/math.clean.jsonl",
                        "--profile", args.profile, "--out", w / "data", "--scratch", w,
                        "--provenance", "FineWeb-Edu (ODC-By), permissive GitHub code, OpenWebMath (ODC-By)"],
            [w / "data/manifest.json"])
    p.stage("pretrain", [PY, "recipes/free_gpu.py", "--data", w / "data", "--runs", w / "pretrain",
                         "--profile", args.profile, "--tokens", args.tokens, "--minutes", 10**6,
                         "--keep", 3, "--bench-limit", 500, "--batch", s["batch"], "--accumulate", s["accumulate"]])
    from corpus import CONFIGS
    shared_data(p, w, args, w / "data/tokenizer.json", CONFIGS[args.profile].context)
    base = newest(w / "pretrain", "session-*/step-*") if not args.dry_run else "PRETRAIN_LAST"
    p.stage("chat_tune", [PY, "finetune.py", "--data", w / "data", "--base", base, "--train", w / "mixed/train.jsonl",
                          "--valid", w / "mixed/valid.jsonl", "--run", w / "sft", "--steps", 4000,
                          "--batch", max(1, s["batch"] // 2), "--accumulate", 8, "--lr", 1e-4, "--interval", 500])
    sft = newest(w / "sft", "step-*") if not args.dry_run else "SFT_LAST"
    p.stage("export", [PY, "export.py", "--checkpoint", sft, "--data", w / "data", "--out", w / "exports/vidya-int8",
                       "--precision", "int8"], [w / "exports/vidya-int8/bundle.json"])
    p.stage("evaluate", [PY, "benchmarks.py", "run", "--data", w / "data", "--checkpoint", sft, "--limit", 1000,
                         "--allow-code-execution", "--out", w / "bench.jsonl"])
    print(f"Finished. Bundle: {w / 'exports/vidya-int8'}. Scores: {w / 'bench.jsonl'}")


def open_track(args):
    began = time.time()
    w = args.work
    hw = hardware(args.assume_gpu)
    s = open_settings(args.profile, hw)
    if args.profile in HYBRID and args.prefer:
        raise SystemExit(f"--prefer samples answers with Vidya's packed engine, which does not run {args.profile} yet. "
                         "Run without --prefer, or use a qwen3 profile.")
    print(f"Hardware: {hw['name']}, {hw['memory']:.0f} GB. Settings: {s}")
    p = Pipeline(w, args.dry_run)
    weights = args.weights or w / "weights" / args.profile

    def download():
        """Download the open base weights (public, Apache-2.0) from Hugging Face."""
        from huggingface_hub import snapshot_download
        snapshot_download(OPEN_REPOS[args.profile], local_dir=weights,
                          allow_patterns=["*.json", "*.safetensors", "LICENSE*", "NOTICE*", "*.txt"])
    if not args.weights:
        p.stage("download", download, [weights / "config.json"])
    p.stage("check", [PY, "open_weights.py", "check", "--weights", weights, "--profile", args.profile])
    shared_data(p, w, args)
    adapt = [PY, "open_weights.py", "adapt", "--weights", weights, "--profile", args.profile,
             "--train", w / "mixed/train.jsonl", "--valid", w / "mixed/valid.jsonl", "--run", w / "adapt",
             "--steps", args.adapt_steps, "--batch", s["batch"], "--accumulate", s["accumulate"],
             "--context", s["context"]] + (["--four-bit"] if s["four_bit"] else [])
    if args.session_minutes:
        # Free GPU sessions end at a fixed time: stop training early enough to save and export.
        left = args.session_minutes - (time.time() - began) / 60 - 45
        if left < 20 and not p.state.get("adapt", {}).get("done"):
            raise SystemExit("Not enough session time left to train; run again in a new session to continue.")
        adapt += ["--stop-after-minutes", int(left)]
    # Done only when the last step is saved, so a paused run continues next session.
    p.stage("adapt", adapt, [w / "adapt" / f"step-{args.adapt_steps:06d}" / "adapter.json"])
    adapter = newest(w / "adapt", "step-*") if not args.dry_run else "ADAPT_LAST"
    if args.profile in HYBRID:
        merged = w / f"exports/vidya-{args.profile}-hf"
        p.stage("export_hf", [PY, "open_weights.py", "export-hf", "--weights", weights, "--profile", args.profile,
                              "--adapter", adapter, "--out", merged], [merged / "config.json"])
        print(f"Finished. Merged model: {merged}. Run it with transformers or vLLM (Qwen3.5 support needed); "
              f"see {merged / 'README.md'}.")
        return
    p.stage("export", [PY, "open_weights.py", "export", "--weights", weights, "--profile", args.profile,
                       "--adapter", adapter, "--out", w / f"exports/vidya-{args.profile}-int4", "--precision", "int4"],
            [w / f"exports/vidya-{args.profile}-int4/bundle.json"])
    bundle = w / f"exports/vidya-{args.profile}-int4"
    if args.prefer:
        # Preference tuning on Vidya's own maths answers, kept only when checked right or wrong.
        pairs = w / "prefer/pairs.jsonl"  # GSM8K train questions, fetched with the benchmarks above
        p.stage("math_pairs", [PY, "generate_preference_data.py", "--bundle", bundle, "--gsm8k", args.prefer,
                               "--samples", 4, "--out", pairs], [pairs])
        p.stage("prefer", [PY, "open_weights.py", "prefer", "--weights", weights, "--profile", args.profile,
                           "--adapter", adapter, "--pairs", pairs, "--run", w / "prefer/run",
                           "--context", min(s["context"], 2048)] + (["--four-bit"] if s["four_bit"] else []))
        preferred = newest(w / "prefer/run", "step-*") if not args.dry_run else "PREFER_LAST"
        tuned = w / f"exports/vidya-{args.profile}-int4-pref"
        p.stage("export_prefer", [PY, "open_weights.py", "export", "--weights", weights, "--profile", args.profile,
                                  "--adapter", preferred, "--out", tuned, "--precision", "int4"], [tuned / "bundle.json"])
        for name, folder in (("compare_sft", bundle), ("compare_pref", tuned)):
            p.stage(name, [PY, "benchmarks.py", "run", "--bundle", folder, "--tasks", "gsm8k,arc_challenge",
                           "--limit", 300, "--out", w / "compare.jsonl"])
        bundle = tuned
    p.stage("safety_eval", [PY, "evolve.py", "safety-eval", "--bundle", bundle,
                            "--out", w / "safety_eval.json"], [w / "safety_eval.json"])
    if args.prefer:
        print(f"Compare the tuned and preference-tuned scores in {w / 'compare.jsonl'}; "
              "keep the preference bundle only if it scores at least as well.")
    print(f"Finished. Bundle: {bundle}. Run: python chat.py {bundle}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("grow", "open", "status"):
        s = sub.add_parser(name)
        s.add_argument("--work", type=Path, required=True)
        if name == "status":
            continue
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--assume-gpu", type=float, metavar="GB", help="Plan for an NVIDIA GPU with this much memory")
        s.add_argument("--chat", type=int, default=80000, help="Chat dialogues")
        s.add_argument("--traces", type=int, default=8000, help="Tool-use traces")
        s.add_argument("--reasoning", type=int, default=6000, help="Reasoning, math and research SFT dialogues")
        s.add_argument("--safety", type=int, default=6000, help="Safety dialogues")
        s.add_argument("--identity", type=int, default=900, help="Dialogues about Vidya's name and creator (0: none)")
        s.add_argument("--extra", type=Path, nargs="*", default=[], metavar="DIR",
                       help="More folders with train.jsonl and valid.jsonl, e.g. from recipes/verified_math.py")
    sub.choices["grow"].add_argument("--profile", choices=("small", "base"), default="base")
    sub.choices["grow"].add_argument("--tokens", type=float, default=6e9)
    sub.choices["open"].add_argument("--profile", choices=sorted(OPEN_REPOS), default="qwen3-8b")
    sub.choices["open"].add_argument("--weights", type=Path, help="Already downloaded model folder")
    sub.choices["open"].add_argument("--adapt-steps", type=int, default=3000)
    sub.choices["open"].add_argument("--session-minutes", type=float, default=0, metavar="M",
                                     help="Session length (e.g. 690 on Kaggle): pause training in time to save")
    sub.choices["open"].add_argument("--prefer", type=int, default=0, metavar="N",
                                     help="Preference-tune on N GSM8K train questions with verified answers (e.g. 2000)")
    args = p.parse_args()
    args.work = args.work.expanduser()
    if args.command == "status":
        state = json.loads((args.work / "pipeline.json").read_text()) if (args.work / "pipeline.json").exists() else {}
        for name, info in state.items():
            print(f"{name:12} done in {info['minutes']} min" + (f"  {info['result']}" if info.get("result") else ""))
        return
    args.work.mkdir(parents=True, exist_ok=True)
    (grow if args.command == "grow" else open_track)(args)


if __name__ == "__main__":
    main()

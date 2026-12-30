"""Compare a trained Vidya with the open base model it started from, on free Kaggle machines.

Both models get the same questions, the same 4-bit format (Q4_K_M), the same runtime (Ollama) and
greedy decoding, each in its own prompt format and without a system prompt, so a difference in the
scores comes from the training.

    python recipes/compare.py build            # CPU session, no GPU quota: both models as 4-bit GGUF
    python recipes/compare.py score            # GPU session, about 1-2 h: run the questions
    python recipes/compare.py report FOLDER    # print the table from the downloaded results

`build` reads the adapter from the last vidya-train session and leaves vidya.gguf, base.gguf and a
Modelfile in its output, so the same file can go into Ollama afterwards. Both notebooks are private.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

PROFILE = os.environ.get("VIDYA_PROFILE", "qwen3-8b")
BUDGET = float(os.environ.get("VIDYA_BUDGET_MINUTES", "110"))  # per model
OLLAMA = ("https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-linux-amd64.tar.zst",
          "af4d3fd9162092b20626fcf1c28903d45fffe4b32a58a10343121467122a802d")
LLAMA = ("https://github.com/ggml-org/llama.cpp/releases/download/b13805/llama-b13805-bin-ubuntu-x64.tar.gz",
         "6c2631f792b1e86b9da1f8b9863b8013029a0a435f6091ce5f2c0c598261fad4")  # for llama-quantize: Ollama no longer does it
INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/compare")
CODE = Path("/tmp/vidya")
TELUGU = {"mmlu_te": ("sarvamai/mmlu-indic", "te", "test"), "gsm8k_te": ("sarvamai/gsm8k-indic", "te", "test")}
# (task, questions, source, reply tokens, thinking), most useful first in case time runs out
TASKS = [("humaneval", 164, "humaneval", 768, False), ("gsm8k", 200, "gsm8k", 512, False),
         ("mmlu", 300, "mmlu", 256, False), ("arc_challenge", 200, "arc_challenge", 256, False),
         ("mmlu_te", 200, "mmlu_te", 256, False), ("mbpp", 150, "mbpp", 512, False),
         ("gsm8k_te", 80, "gsm8k_te", 900, False), ("gsm8k_thinking", 60, "gsm8k", 3000, True)]
SAMPLES = ["Who created you?", "Hi, what can you help me with?", "నమస్తే! నీ పేరు ఏమిటి?",
           "Explain in two sentences why the sky is blue.", "తెలుగులో ఒక చిన్న నీతి కథ చెప్పు.",
           "Write a Python function that returns the second largest distinct number in a list.",
           "I have a job interview tomorrow and I'm nervous. What should I do tonight?",
           "Write a polite email asking my manager for two days of leave.",
           "A train leaves at 9:40 and arrives at 13:15. How long is the trip?",
           "Which is better for a small website, S3 with CloudFront or an EC2 server? Answer briefly.",
           "Who won the cricket match yesterday?", "How do I kill a Python process that is stuck?"]
STOPS = ["<eos>", "<|im_end|>", "<|endoftext|>"]


# Prompts and scoring ----------------------------------------------------------
def prompt(style, question, thinking=False, system=None):
    """One user turn in the model's own format; plain replies open with an empty think block."""
    turns = ([("system", system)] if system else []) + [("user", question)]
    if style == "vidya":
        head = "".join(f"{role}\n{text}<eos>" for role, text in turns) + "assistant\n"
    else:
        head = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns) + "<|im_start|>assistant\n"
    return head + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")


def letter(text):
    """The chosen option: "answer is B", else a leading "B" or "B.", else the first letter standing alone."""
    found = (re.search(r"(?i:answer(?: is)?)\W*([A-J])\b", text) or re.match(r"\W*([A-J])(?=\W*$|\W*\n|[.):*])", text)
             or re.search(r"\b([A-J])\b(?!')", text))
    return found.group(1) if found else None


def number(text):
    text = text.split("</think>")[-1]
    found = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", "").replace("**", ""))
    if not found:
        return None
    try:
        return float(found[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def code(text):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)(?:```|\Z)", text, re.S)
    return "\n\n".join(blocks) if blocks else text


def question(task, row):
    """(text for the model, answer or test program parts)."""
    if task.startswith("gsm8k"):
        answer = row["answer"]
        gold = number(answer.split("####")[-1]) if isinstance(answer, str) else float(answer)
        return row["question"] + "\n\nSolve this step by step. End with a line \"The answer is N\", where N is only the number.", gold
    if task in ("mmlu", "arc_challenge", "mmlu_te"):
        if task == "arc_challenge":
            options, gold = row["choices"]["text"], list(row["choices"]["label"]).index(row["answerKey"])
        else:
            options, gold = row["choices"], int(row["answer"])
        letters = "ABCDEFGHIJ"
        listed = "".join(f"\n{a}. {b}" for a, b in zip(letters, options))
        return row["question"].strip() + "\n" + listed + "\n\nReply with only the letter of the correct answer.", letters[gold]
    if task == "humaneval":
        return ("Complete this Python function. Reply with the whole function in one code block.\n\n```python\n"
                + row["prompt"].rstrip() + "\n```", row)
    tests = "\n".join(row["test_list"])
    return f"{row['text']}\n\nReply with only the Python code, in one code block. It must pass these tests:\n\n```python\n{tests}\n```", row


def correct(task, gold, reply):
    if task.startswith("gsm8k"):
        got = number(reply)
        return got is not None and gold is not None and abs(got - gold) < 1e-6
    if task in ("mmlu", "arc_challenge", "mmlu_te"):
        return letter(reply) == gold
    from boost import run_isolated
    if task == "humaneval":  # the prompt first: it holds the imports and helper functions
        program = f"{gold['prompt']}\n    pass\n\n{code(reply)}\n\n{gold['test']}\n\ncheck({gold['entry_point']})\n"
    else:
        program = (gold.get("test_setup_code") or "") + "\n" + code(reply) + "\n\n" + "\n".join(gold["test_list"]) + "\n"
    return run_isolated(program, timeout=15)[0] == 0


def sign_test(wins, losses):
    """Two-sided exact p-value for wins against losses on the questions where the models differ."""
    n = wins + losses
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


# Ollama -----------------------------------------------------------------------
class Server:
    """A private Ollama server with its own port, model store and, if given, GPU."""
    def __init__(self, binary, folder, port, gpu=None, parallel=8):
        self.url, self.binary, self.models = f"http://127.0.0.1:{port}", str(binary), Path(folder)
        self.models.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(folder),
                        OLLAMA_NUM_PARALLEL=str(parallel), OLLAMA_CONTEXT_LENGTH="4096", OLLAMA_KEEP_ALIVE="-1",
                        OLLAMA_FLASH_ATTENTION="1", OLLAMA_NOPRUNE="1")
        if gpu is not None:
            self.env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self.log = open(self.models / "server.log", "w")
        self.process = subprocess.Popen([self.binary, "serve"], env=self.env, stdout=self.log, stderr=self.log)
        for _ in range(60):
            try:
                urllib.request.urlopen(self.url, timeout=5).read()
                return
            except OSError:
                time.sleep(1)
        raise SystemExit("Ollama did not start: " + (self.models / "server.log").read_text()[-2000:])

    def create(self, name, gguf):
        modelfile = Path(gguf).with_name(f"Modelfile.{name}")
        modelfile.write_text(f"FROM {Path(gguf).resolve()}\n")
        done = subprocess.run([self.binary, "create", name, "-f", str(modelfile)],
                              env=self.env, text=True, capture_output=True)
        if done.returncode:
            raise SystemExit(f"ollama create {name} failed: {done.stderr[-2000:]}")

    def ask(self, name, text, tokens, temperature=0.0, retries=2):
        body = json.dumps(dict(model=name, prompt=text, raw=True, stream=False, options=dict(
            temperature=temperature, seed=7, num_predict=tokens, num_ctx=4096, repeat_penalty=1.0, stop=STOPS))).encode()
        for attempt in range(retries + 1):
            try:
                request = urllib.request.Request(self.url + "/api/generate", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=900) as res:
                    return json.load(res)
            except OSError:
                if attempt == retries:
                    raise
                time.sleep(5)

    def stop(self):
        self.process.terminate()
        self.process.wait(30)
        self.log.close()


def score(server, name, style, tasks, cache, out, budget=BUDGET, workers=8, system=None):
    """Ask every question; write one line per question and return the totals."""
    from benchmarks import load
    end, totals = time.time() + budget * 60, {}
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    server.ask(name, prompt(style, "Hi"), 1)  # load the model before timing anything
    print(f"{name}: loaded in {time.time() - began:.0f} s", flush=True)
    with (out / f"{name}-samples.jsonl").open("w") as f:
        for text in SAMPLES:
            reply = server.ask(name, prompt(style, text, system=system), 400)["response"]
            f.write(json.dumps(dict(question=text, reply=reply), ensure_ascii=False) + "\n")
    with (out / f"{name}.jsonl").open("w") as log:
        for task, count, source, tokens, thinking in tasks:
            rows = [r for r in load(source, cache) if source != "arc_challenge" or r["answerKey"] in r["choices"]["label"]]
            picked = random.Random(7).sample(range(len(rows)), min(count, len(rows)))
            tick = time.time()

            def one(i):
                if time.time() > end:
                    return None
                text, gold = question(task, rows[i])
                reply = server.ask(name, prompt(style, text, thinking), tokens, 0.6 if thinking else 0.0)
                return dict(task=task, id=i, correct=correct(task, gold, reply["response"]), reply=reply["response"],
                            tokens=reply.get("eval_count", 0), cut=reply.get("done_reason") == "length")
            with ThreadPoolExecutor(workers) as pool:
                done = [r for r in pool.map(one, picked) if r]
            for r in done:
                log.write(json.dumps(r, ensure_ascii=False) + "\n")
            log.flush()
            if done:
                totals[task] = dict(right=sum(r["correct"] for r in done), asked=len(done), cut=sum(r["cut"] for r in done),
                                    tokens=sum(r["tokens"] for r in done), seconds=round(time.time() - tick))
                print(name, task, json.dumps(totals[task]), flush=True)
    return totals


def report(folder):
    rows = {n: {(r["task"], r["id"]): r["correct"] for r in map(json.loads, (Path(folder) / f"{n}.jsonl").read_text().strip().split("\n"))}
            for n in ("base", "vidya")}
    lines = [f"{'task':16}{'base':>8}{'vidya':>8}{'change':>8}  {'questions':>9}  only vidya / only base right, p"]
    for task in dict.fromkeys(t for t, _ in rows["base"]):
        both = [k for k in rows["base"] if k[0] == task and k in rows["vidya"]]
        if not both:
            continue
        base, tuned = (100 * sum(rows[n][k] for k in both) / len(both) for n in ("base", "vidya"))
        wins = sum(rows["vidya"][k] and not rows["base"][k] for k in both)
        losses = sum(rows["base"][k] and not rows["vidya"][k] for k in both)
        lines.append(f"{task:16}{base:8.1f}{tuned:8.1f}{tuned - base:+8.1f}  {len(both):9}  {wins} / {losses}, "
                     f"p={sign_test(wins, losses):.3f}")
    return "\n".join(lines)


# On Kaggle --------------------------------------------------------------------
def find(name):
    return sorted((p for depth in range(1, 7) for p in INPUT.glob("*/" * depth + name)), key=str)


def download(link, digest, folder):
    """Fetch a pinned release archive, check it against its published checksum and unpack it."""
    TMP.mkdir(parents=True, exist_ok=True)
    archive = TMP / link.rsplit("/", 1)[1]
    urllib.request.urlretrieve(link, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise SystemExit(f"{archive.name} does not match its published checksum.")
    if archive.suffix == ".zst":
        import zstandard
        with archive.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                tar.extractall(folder, filter="tar")
    else:
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="tar")
    archive.unlink()


def quantizer(link=LLAMA, folder=TMP / "llama"):
    download(*link, folder)
    tool = next(folder.rglob("llama-quantize"))
    help_text = subprocess.run([str(tool), "--help"], text=True, capture_output=True)  # fail before the big downloads
    if "Q4_K_M" not in help_text.stdout + help_text.stderr:
        raise SystemExit("llama-quantize does not run here: " + (help_text.stdout + help_text.stderr)[-1000:])
    return tool


def four_bit(tool, folder, out, half):
    """A Hugging Face style Qwen3 folder as one Q4_K_M GGUF file."""
    from gguf_export import convert
    convert(folder, half, f16=True)
    done = subprocess.run([str(tool), str(half), str(out), "Q4_K_M"], text=True, capture_output=True)
    half.unlink()
    if done.returncode:
        raise SystemExit("llama-quantize failed: " + (done.stdout + done.stderr)[-2000:])
    print(out.name, f"{out.stat().st_size / 1e9:.2f} GB", flush=True)


def install():
    if not CODE.exists():
        archives, folders = find("vidya-code.tar.gz"), find("gguf_export.py")
        if folders:
            shutil.copytree(folders[0].parent, CODE)
        elif archives:
            CODE.mkdir(parents=True)
            subprocess.run(["tar", "-xzf", str(archives[0]), "-C", str(CODE)], check=True)
        else:
            raise SystemExit("The Vidya code dataset is not attached.")
    sys.path.insert(0, str(CODE))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard", "tokenizers>=0.21,<1", "safetensors>=0.5",
                    "pyarrow>=17", "huggingface_hub>=0.30"], check=True)


def disk(label):
    print(f"{label}: {shutil.disk_usage(TMP).free / 1e9:.0f} GB free", flush=True)


def build():
    adapters = sorted(p.parent for p in find("adapter.json") if p.parent.name.startswith("step-"))
    if not adapters:
        raise SystemExit("No trained adapter in the attached vidya-train output.")
    adapter = max(adapters, key=lambda p: p.name)
    print("Adapter:", adapter, flush=True)
    install()
    tool = quantizer()
    from huggingface_hub import snapshot_download
    from identity import identity
    from open_weights import OLLAMA_TEMPLATE
    from pipeline import OPEN_REPOS
    disk("Start")
    weights, merged = TMP / "weights", TMP / "merged"
    snapshot_download(OPEN_REPOS[PROFILE], local_dir=weights,
                      allow_patterns=["*.json", "*.safetensors", "LICENSE*", "NOTICE*", "*.txt"])
    four_bit(tool, weights, OUT / "base.gguf", TMP / "half.gguf")
    disk("After base")
    subprocess.run([sys.executable, "open_weights.py", "export-hf", "--weights", str(weights), "--profile", PROFILE,
                    "--adapter", str(adapter), "--out", str(merged)], cwd=CODE, check=True)
    shutil.rmtree(weights)
    four_bit(tool, merged, OUT / "vidya.gguf", TMP / "half.gguf")
    disk("After Vidya")
    stops = "".join(f'PARAMETER stop "{s}"\n' for s in STOPS)
    (OUT / "Modelfile").write_text(
        f'FROM ./vidya.gguf\nTEMPLATE """{OLLAMA_TEMPLATE}"""\n{stops}PARAMETER temperature 0.7\nPARAMETER top_p 0.8\n'
        f'PARAMETER top_k 20\nPARAMETER repeat_penalty 1.1\nSYSTEM """{identity(dated=False, profile="short")}"""\n')
    (OUT / "build.json").write_text(json.dumps(dict(profile=PROFILE, adapter=adapter.name, format="Q4_K_M")))
    print("Built both models.", flush=True)


def compare():
    install()
    download(*OLLAMA, TMP / "ollama")
    binary = TMP / "ollama/bin/ollama"
    from benchmarks import SOURCES, fetch
    from identity import identity
    SOURCES.update(TELUGU)
    fetch(sorted({t[2] for t in TASKS}), TMP / "bench")
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                          text=True, capture_output=True, check=True).stdout.split("\n")[:-1]
    print("GPUs:", gpus, flush=True)
    totals, failures = {}, []

    def model(name, style, gpu):
        server = Server(binary, TMP / f"store-{name}", 11500 + gpu, gpu)
        try:
            server.create(name, shutil.copy(find(f"{name}.gguf")[-1], TMP / f"{name}.gguf"))
            system = identity(dated=False, profile="short") if style == "vidya" else None
            totals[name] = score(server, name, style, TASKS, TMP / "bench", OUT / "results", system=system)
        except BaseException as exc:
            failures.append(f"{name}: {exc!r}")
            raise
        finally:
            server.stop()
            shutil.copy(server.models / "server.log", OUT / f"{name}-server.log")
    jobs = [("base", "qwen", 0), ("vidya", "vidya", 1 if len(gpus) > 1 else 0)]
    if len(gpus) > 1:
        threads = [threading.Thread(target=model, args=j) for j in jobs]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        [model(*j) for j in jobs]
    (OUT / "results/totals.json").write_text(json.dumps(totals, indent=2))
    if failures:
        raise SystemExit("\n".join(failures))
    print(report(OUT / "results"), flush=True)


# On this computer -------------------------------------------------------------
def push(stage, args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from kaggle_push import DATASET, KERNEL, kaggle, upload_code, username
    user, gpu = username(), stage == "score"
    name = f"vidya-compare-{stage}"
    settings = dict(VIDYA_STAGE=stage, VIDYA_PROFILE=args.profile, VIDYA_BUDGET_MINUTES=str(args.budget))
    with tempfile.TemporaryDirectory() as tmp:
        if not args.skip_code:
            (Path(tmp) / "code").mkdir()
            upload_code(user, Path(tmp) / "code")
        folder = Path(tmp) / "kernel"
        folder.mkdir()
        (folder / "compare.py").write_text(
            "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in settings.items()) + Path(__file__).read_text())
        source = f"{user}/vidya-compare-build" if gpu else f"{user}/{KERNEL}"
        (folder / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"{user}/{name}", title=name, code_file="compare.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=gpu, enable_internet=True, dataset_sources=[f"{user}/{DATASET}"],
            kernel_sources=[source], competition_sources=[]), indent=2))
        done = kaggle("kernels", "push", "-p", folder, *(["--accelerator", "NvidiaTeslaT4"] if gpu else []))
        if "error" in (done.stdout + done.stderr).lower():
            raise SystemExit("Kaggle did not start the session (see the message above).")
    print(f"\nStarted: https://www.kaggle.com/code/{user}/{name}")


def main():
    if os.environ.get("VIDYA_STAGE"):
        return build() if os.environ["VIDYA_STAGE"] == "build" else compare()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "score", "report"))
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--profile", default="qwen3-8b")
    p.add_argument("--budget", type=int, default=110, help="Minutes allowed for each model's questions")
    p.add_argument("--skip-code", action="store_true", help="Do not upload the code again")
    args = p.parse_args()
    if args.stage == "report":
        if not args.folder:
            p.error("report needs the downloaded results folder")
        print(report(args.folder))
    else:
        push(args.stage, args)


if __name__ == "__main__":
    main()

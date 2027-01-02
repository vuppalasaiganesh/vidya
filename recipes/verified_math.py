"""Maths dialogues with the working shown and the final answer checked, in English and Telugu.

The first 8B round lost maths against its base model. These rows keep the base model's own way of
working: it answers grade-school questions step by step, and only replies that reach the known
answer are kept. Telugu questions are machine translations; one whose meaning changed leads to a
different answer, so most bad translations drop out at the same check.

    python recipes/verified_math.py solutions --out DIR   # harder English problems, no GPU
    python recipes/verified_math.py answers               # Kaggle GPU session: the base model answers
    python recipes/verified_math.py collect --answers FILE --out DIR

Sources: openai/gsm8k train (MIT), therajasekhar/gsm8k-indic train (MIT, machine-translated),
open-r1/OpenR1-Math-220k (Apache-2.0, written by DeepSeek R1), answers by Qwen3-8B (Apache-2.0).
Test questions, in English and in Telugu, are filtered out.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

CODE, INPUT = Path("/tmp/vidya"), Path("/kaggle/input")
if "__file__" in globals() and not os.environ.get("VIDYA_ANSWERS"):
    CODE = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/"
GSM8K = HF + "openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
TELUGU = HF + "therajasekhar/gsm8k-indic/resolve/main/data/te/train.parquet"
OPENR1 = HF + "open-r1/OpenR1-Math-220k/resolve/main/all/default-{:05d}-of-00010.parquet"
MODEL = "Qwen/Qwen3-8B-AWQ"
MINUTES = float(os.environ.get("VIDYA_ANSWER_MINUTES", "150"))
KERNEL = "vidya-maths-answers"
# What the base model is asked. Training rows use the wordings in ASKS, not the benchmark's.
INSTRUCT = {"en": "Solve this step by step and show the working. End with a line \"Answer: N\", where N is only the number.",
            "te": "ఈ లెక్కను దశలవారీగా తెలుగులో వివరిస్తూ చేయండి. చివరి వరుసలో \"సమాధానం: N\" అని రాయండి, N అంటే సంఖ్య మాత్రమే."}
ASKS = {"en": ["{}", "{}", "{}\n\nShow your working.", "{}\n\nExplain each step.", "Help me solve this: {}",
               "{}\n\nWork it out step by step and give the final answer."],
        "te": ["{}", "{}", "{}\n\nదశలవారీగా వివరించండి.", "ఈ లెక్క చేయండి: {}", "{}\n\nప్రతి దశ చూపించండి."]}


def numbers(text):
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def final(text):
    """The number on the closing answer line, or None when there is no such line."""
    lines = [x for x in text.strip().splitlines() if x.strip()]
    if not lines or not re.search(r"(?i)answer|సమాధానం", lines[-1]):
        return None
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", lines[-1])
    return float(found[-1].replace(",", "")) if found else None


def telugu_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum("\u0c00" <= c <= "\u0c7f" for c in letters) / max(1, len(letters))


def loops(text, size=8, times=3):
    """True when a run of words keeps repeating, as small models do when they get stuck."""
    seq = text.split()
    counts = Counter(tuple(seq[i:i + size]) for i in range(len(seq) - size + 1))
    return bool(counts) and max(counts.values()) >= times


def good_answer(text, gold, language):
    """Right answer, working shown, in the language of the question and not stuck in a loop."""
    return (final(text) == gold and len(numbers(text)) >= 4 and len(text.strip().splitlines()) >= 3 and not loops(text)
            and "<think>" not in text and not re.search(r"[\u3400-\u9fff]", text)
            and (language != "te" or telugu_share(re.sub(r"\\[a-z]+", "", text)) >= 0.7))


def table(source, folder):
    import pyarrow.parquet as pq
    path = Path(source)
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / hashlib.sha256(str(source).encode()).hexdigest()[:16]
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(source, part)
            part.replace(path)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def questions(folder, english=GSM8K, telugu=TELUGU):
    """Training-split questions as {id, language, question, answer}, Telugu and English in turn."""
    en = [dict(id=f"en-{i}", language="en", question=r["question"].strip(), answer=numbers(r["answer"].split("####")[-1])[-1]
               * (-1 if r["answer"].split("####")[-1].strip().startswith("-") else 1)) for i, r in enumerate(table(english, folder))]
    te = [dict(id=f"te-{r['index']}", language="te", question=r["question"].strip(),
               answer=float(r["final_answer"].replace(",", ""))) for r in table(telugu, folder)
          # a translation that lost or changed a figure cannot be answered
          if sorted(numbers(r["question"])) == sorted(numbers(r["source_question"])) and telugu_share(r["question"]) > 0.9]
    rng = random.Random(0)
    rng.shuffle(en)
    rng.shuffle(te)
    mixed = [q for pair in zip(en, te) for q in pair]
    return mixed + en[len(te):] + te[len(en):]


def test_filter():
    """decontaminate.Filter over the English and the Telugu test questions."""
    sys.path.insert(0, str(CODE))
    from benchmarks import CACHE, SOURCES, fetch
    from decontaminate import TEST_SETS, Filter, Index
    extra = {"gsm8k_te": ("sarvamai/gsm8k-indic", "te", "test"), "mmlu_te": ("sarvamai/mmlu-indic", "te", "test")}
    SOURCES.update(extra)
    fetch([n for n in (*TEST_SETS, *extra) if not (Path(CACHE) / f"{n}.jsonl").exists()], CACHE)
    return Filter(Index(sets=(*TEST_SETS, *extra)))


def write(rows, out, clean):
    """Split by question (a question and its translation stay together) and save what passes the filter."""
    out.mkdir(parents=True, exist_ok=True)
    kept = {"train": [], "valid": []}
    for key, messages in rows:
        if clean(dict(messages=messages)):
            split = "valid" if int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16) % 100 < 2 else "train"
            kept[split].append(json.dumps(dict(messages=messages), ensure_ascii=False) + "\n")
    for split, lines in kept.items():
        (out / f"{split}.jsonl").write_text("".join(lines), encoding="utf-8")
    print(f"{out}: {len(kept['train'])} training, {len(kept['valid'])} validation; filter {clean.counts}")
    return {k: len(v) for k, v in kept.items()}


def solutions(out, count, files, folder):
    """Checked DeepSeek R1 solutions to problems with a numeric answer; only the final write-up is kept."""
    def rows():
        found = 0
        for source in files:
            for r in table(source, folder):
                answer, problem = (r["answer"] or "").strip(), r["problem"].strip()
                if (r["question_type"] != "math-word-problem" or not re.fullmatch(r"-?\d+(\.\d+)?", answer)
                        or not 40 <= len(problem) <= 1200 or re.search(r"http|!\[|figure|diagram|\(\s*[a-d]\s*\)|[\u0400-\u9fff]", problem, re.I)):
                    continue
                problem = re.sub(r"^(?:#+ .*\n+|\s*(?:Example|Problem|Task|Exercise)?\s*\d+[.)]\s*|\(\s*\d+\s*points?\s*\)\s*)+", "", problem).strip()
                best = [text.split("</think>")[-1].strip() for text, right in zip(r["generations"], r["correctness_math_verify"] or [])
                        if right and "</think>" in text]
                best = [t for t in best if 250 <= len(t) <= 3000 and re.search(r"\\boxed\{\s*" + re.escape(answer) + r"\s*\}", t)
                        and not loops(t) and not re.search(r"[\u0400-\u9fff]|<think>", t)]
                if best and len(problem) >= 40:
                    yield problem, [dict(role="user", content=problem), dict(role="assistant", content=min(best, key=len))]
                    found += 1
                    if found == count:
                        return
    return write(rows(), out, test_filter())


def collect(answers, out, folder):
    """Check every reply again and keep one right answer for each question."""
    asked = {q["id"]: q for q in questions(folder)}
    rng, done, seen = random.Random(1), {}, Counter()
    for line in answers.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        q = asked[r["id"]]
        seen[q["language"]] += 1
        good = [t.strip() for t in r["replies"] if good_answer(t, q["answer"], q["language"])]
        if good:
            done[r["id"]] = [dict(role="user", content=rng.choice(ASKS[q["language"]]).format(q["question"])),
                             dict(role="assistant", content=good[0])]
    for language in ASKS:
        right = sum(k.startswith(language) for k in done)
        print(f"{language}: {right} of {seen[language]} questions have a checked answer")
    return write(((k.split("-")[1], m) for k, m in done.items()), out, test_filter())


# On Kaggle --------------------------------------------------------------------
WORKER = '''
import json, os, sys, time
from vllm import LLM, SamplingParams
source, out, model, until = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
rows = [json.loads(x) for x in open(source, encoding="utf-8")]
llm = LLM(model, dtype="half", max_model_len=3072, gpu_memory_utilization=0.92, max_num_seqs=64, enforce_eager=True)
def settings(row):
    telugu = row["id"].startswith("te")
    return SamplingParams(temperature=0.5, top_p=0.9, n=3 if telugu else 2,
                          max_tokens=2400 if telugu else 1300, stop=["<|im_end|>", "<|endoftext|>"], seed=7)
with open(out, "w", encoding="utf-8") as sink:
    for i in range(0, len(rows), 128):
        began = time.time()
        if began > until:
            break
        part = rows[i:i + 128]
        done = llm.generate([r["prompt"] for r in part], [settings(r) for r in part], use_tqdm=False)
        for r, d in zip(part, done):
            sink.write(json.dumps(dict(id=r["id"], replies=[o.text for o in d.outputs if o.finish_reason == "stop"]), ensure_ascii=False) + "\\n")
        sink.flush()
        tokens = sum(len(o.token_ids) for d in done for o in d.outputs)
        print(f"{i + len(part)} of {len(rows)}: {tokens / (time.time() - began):.0f} tokens/s", flush=True)
'''


def earlier(out):
    """Answers from this notebook's previous run, attached as its own input, so none is asked twice."""
    done = {}
    for path in sorted(INPUT.glob("*/answers*.jsonl")) if INPUT.exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done[json.loads(line)["id"]] = line
    if done:  # kept on disk in case this session stops before it merges them
        (out / "answers-earlier.jsonl").write_text("\n".join(done.values()) + "\n", encoding="utf-8")
    print(f"{len(done)} questions were answered in an earlier run", flush=True)
    return done


def answers():
    """Two workers, one on each T4, until the questions or the minutes run out."""
    began = time.time()
    out, tmp = Path("/kaggle/working"), Path("/tmp/answers")
    tmp.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "pyarrow"], check=True)
    print(f"Installed in {(time.time() - began) / 60:.1f} min", flush=True)
    before = earlier(out)
    rows = [q for q in questions(tmp) if q["id"] not in before]
    for r in rows:
        r["prompt"] = (f"<|im_start|>user\n{r['question']}\n\n{INSTRUCT[r['language']]}<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    from huggingface_hub import snapshot_download
    model = snapshot_download(MODEL)
    (tmp / "worker.py").write_text(WORKER)
    gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.split("\n")) - 1
    print(f"{len(rows)} questions, {gpus} GPUs", flush=True)
    jobs = []
    for g in range(gpus):
        # pairs of (English, Telugu) go to the GPUs in turn
        mine = [r for i, r in enumerate(rows) if i // 2 % gpus == g]
        (tmp / f"q{g}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mine), encoding="utf-8")
        jobs.append(subprocess.Popen([sys.executable, tmp / "worker.py", tmp / f"q{g}.jsonl", out / f"answers-{g}.jsonl", model,
                                      str(began + MINUTES * 60)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    codes = [j.wait() for j in jobs]
    asked, count, right = {r["id"]: r for r in rows}, Counter(), Counter()
    with (out / "answers.jsonl").open("w", encoding="utf-8") as sink:
        for line in before.values():
            sink.write(line + "\n")
        for g in range(gpus):
            part = out / f"answers-{g}.jsonl"
            for line in part.read_text(encoding="utf-8").splitlines() if part.exists() else []:
                r = json.loads(line)
                q = asked[r["id"]]
                count[q["language"]] += 1
                right[q["language"]] += any(good_answer(t, q["answer"], q["language"]) for t in r["replies"])
                sink.write(line + "\n")
            part.unlink(missing_ok=True)
    (out / "answers-earlier.jsonl").unlink(missing_ok=True)
    print("Answered", dict(count), "with a checked answer", dict(right), f"in {(time.time() - began) / 60:.0f} min", flush=True)
    if any(codes) or not count:
        raise SystemExit(f"Worker exit codes {codes}")


def push(minutes, accelerator):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from kaggle_push import kaggle, username
    user = username()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "answers.py").write_text("import os\nos.environ['VIDYA_ANSWERS'] = '1'\n"
                                              f"os.environ['VIDYA_ANSWER_MINUTES'] = '{minutes}'\n" + Path(__file__).read_text())
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"{user}/{KERNEL}", title=KERNEL, code_file="answers.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[],
            kernel_sources=[f"{user}/{KERNEL}"], competition_sources=[]), indent=2))
        done = kaggle("kernels", "push", "-p", tmp, "--accelerator", accelerator)
        if "error" in (done.stdout + done.stderr).lower():
            raise SystemExit("Kaggle did not start the session (see the message above).")
    print(f"\nStarted: https://www.kaggle.com/code/{user}/{KERNEL}")


def main():
    if os.environ.get("VIDYA_ANSWERS"):
        return answers()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("solutions", "answers", "collect"))
    p.add_argument("--out", type=Path)
    p.add_argument("--count", type=int, default=4000, help="solutions: how many problems to keep")
    p.add_argument("--files", nargs="+", default=[OPENR1.format(i) for i in range(3)], help="solutions: OpenR1 parquet files")
    p.add_argument("--answers", type=Path, help="collect: answers.jsonl from the Kaggle session")
    p.add_argument("--minutes", type=int, default=150, help="answers: session length")
    p.add_argument("--accelerator", default="NvidiaTeslaT4",
                   help="answers: Kaggle machine. NvidiaTeslaT4 means T4 x2, which queues longest.")
    args = p.parse_args()
    if args.stage == "answers":
        return push(args.minutes, args.accelerator)
    if not args.out or (args.stage == "collect" and not args.answers):
        p.error(f"{args.stage} needs --out" + (" and --answers" if args.stage == "collect" else ""))
    folder = Path.home() / ".cache/vidya-maths"
    if args.stage == "solutions":
        solutions(args.out.expanduser(), args.count, args.files, folder)
    else:
        collect(args.answers.expanduser(), args.out.expanduser(), folder)


if __name__ == "__main__":
    main()

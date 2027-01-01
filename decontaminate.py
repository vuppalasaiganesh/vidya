"""Keep benchmark questions out of training data, and drop exact duplicates.

A training document is dropped when it shares any 13-word sequence with a
benchmark test question (the same rule GPT-3 used); questions shorter than 13
words are matched with an 8-word window. Without this, scores can rise because
the model saw the test, not because it got better. GSM8K problems, for
example, are known to appear in web math collections.

    python decontaminate.py IN.jsonl OUT.jsonl        # {"text": ...} or {"messages": [...]} rows
    python benchmarks.py fetch                        # the benchmark sets it checks against

Kept, dropped and duplicate counts are printed and written to OUT.report.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from benchmarks import CACHE, hellaswag_text

N, SHORT = 13, 8
# Indian scripts too (Devanagari to Malayalam), so translated test questions are matched as well.
WORD = re.compile(r"[a-z0-9]+|[\u0900-\u0d7f]+")
# Benchmarks we test on (the few-shot examples come from GSM8K's train split and are not test items).
TEST_SETS = ("hellaswag", "arc_easy", "arc_challenge", "mmlu", "gsm8k", "humaneval", "mbpp")


def words(text):
    return WORD.findall(text.lower())


def grams(seq, n):
    return {hash(" ".join(seq[i:i + n])) for i in range(len(seq) - n + 1)}


def question_texts(name, row):
    if name == "hellaswag":
        return [hellaswag_text(row["ctx"])] + [hellaswag_text(e) for e in row["endings"]]
    if name in ("arc_easy", "arc_challenge"):
        return [row["question"]] + list(row["choices"]["text"])
    if name.startswith("mmlu"):
        return [row["question"]] + list(row["choices"])
    if name.startswith("gsm8k"):
        return [row["question"], str(row["answer"])]
    if name == "humaneval":
        return [row["prompt"], row["canonical_solution"]]
    if name == "mbpp":
        return [row["text"], row["code"]]
    return []


class Index:
    def __init__(self, cache=CACHE, sets=TEST_SETS):
        self.long, self.short, self.items = set(), set(), 0
        for name in sets:
            path = Path(cache) / f"{name}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run python benchmarks.py fetch")
            with path.open(encoding="utf-8") as rows:  # not splitlines(): JSON text may hold U+2028
                rows = [json.loads(line) for line in rows if line.strip()]
            for row in rows:
                self.items += 1
                for text in question_texts(name, row):
                    seq = words(text)
                    if len(seq) >= N:
                        self.long |= grams(seq, N)
                    elif len(seq) >= SHORT:
                        self.short.add(hash(" ".join(seq)))

    def contaminated(self, text):
        seq = words(text)
        if any(g in self.long for g in grams(seq, N)):
            return True
        return bool(self.short) and any(g in self.short for g in grams(seq, SHORT))


def row_text(item):
    if "text" in item:
        return item["text"]
    return "\n".join(m.get("content") or "" for m in item.get("messages", []))


class Filter:
    """Call with a parsed row: True to keep. Tracks why rows were dropped."""
    def __init__(self, index=None):
        self.index = index or Index()
        self.seen = set()
        self.counts = dict(kept=0, contaminated=0, duplicate=0)

    def __call__(self, item):
        text = row_text(item)
        key = hashlib.blake2b(" ".join(text.split()).lower().encode(), digest_size=12).digest()
        if key in self.seen:
            self.counts["duplicate"] += 1
            return False
        if self.index.contaminated(text):
            self.counts["contaminated"] += 1
            return False
        self.seen.add(key)
        self.counts["kept"] += 1
        return True


def clean_file(source, target, keep=None):
    keep = keep or Filter()
    stage = Path(str(target) + ".partial")
    with open(source, encoding="utf-8") as src, open(stage, "w", encoding="utf-8") as out:
        for line in src:
            if line.strip() and keep(json.loads(line)):
                out.write(line if line.endswith("\n") else line + "\n")
    stage.replace(target)
    Path(str(target) + ".report.json").write_text(json.dumps(keep.counts, indent=2))
    return keep.counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    args = p.parse_args()
    if args.source.resolve() == args.target.resolve():
        p.error("Write to a different file.")
    print(json.dumps(clean_file(args.source, args.target, Filter(Index(args.cache)))))


if __name__ == "__main__":
    main()

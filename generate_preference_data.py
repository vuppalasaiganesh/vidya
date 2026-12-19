"""Make preference pairs for DPO/ORPO from verified answers, never from made-up text.

Two sources:

1. Your corrections, as JSONL rows of {prompt, good, bad}:

       python generate_preference_data.py --corrections corrections.jsonl --out pairs.jsonl

2. Vidya's own answers to maths questions, checked against the known result. Several
   answers are sampled per question; a pair is kept only when at least one answer is
   right (chosen) and another is wrong (rejected). Questions come from the GSM8K
   *train* split, so the GSM8K test benchmark stays clean:

       python benchmarks.py fetch                      # also caches the GSM8K train split
       python generate_preference_data.py --bundle BUNDLE --gsm8k 2000 --samples 4 --out pairs.jsonl

   Or give your own JSONL of {question, answer} with --math FILE.
"""
import argparse
import json
from pathlib import Path
import random
import re
import threading

from preference_data import build_pair, filter_pairs, from_corrections, write_jsonl

INSTRUCTION = "\n\nWork through it step by step, then finish with a line of the form: Answer: <number>"


def load_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def expected_number(answer):
    """GSM8K answers end with '#### 42'; plain answers are taken as given."""
    text = str(answer)
    text = text.split("####")[-1] if "####" in text else text
    return normal(text)


def normal(text):
    from benchmarks import final_number
    found = final_number(str(text or ""))
    if found is None:
        return None
    try:
        value = float(found)
    except ValueError:
        return None
    return str(int(value)) if value == int(value) else repr(value)


def stated_answer(reply):
    """The number after 'Answer:' if the reply has one, else its last number."""
    marked = re.findall(r"(?i)answer\s*[:=]\s*([^\n]+)", reply)
    return normal(marked[-1] if marked else reply)


def verified_pairs(rows, sample, samples=4, seed=0, limit_per_question=1):
    """sample(messages, seed) -> reply text. Returns pairs whose chosen reply is checked correct."""
    rng = random.Random(seed)
    pairs, stats = [], dict(questions=0, all_right=0, all_wrong=0, pairs=0)
    for row in rows:
        target = expected_number(row["answer"])
        if target is None:
            continue
        stats["questions"] += 1
        messages = [dict(role="user", content=row["question"].strip() + INSTRUCTION)]
        replies = [sample(messages, rng.randrange(2**31)).strip() for _ in range(samples)]
        right = [r for r in replies if r and stated_answer(r) == target]
        wrong = [r for r in replies if r and stated_answer(r) != target]
        if not right:
            stats["all_wrong"] += 1
            continue
        if not wrong:
            stats["all_right"] += 1
            continue
        right.sort(key=len)  # prefer the most direct correct working
        for chosen, rejected in list(zip(right, wrong))[:limit_per_question]:
            pair = build_pair(messages[0]["content"], chosen, rejected, source="verified-math")
            pair["messages"] = messages
            pairs.append(pair)
    stats["pairs"] = len(pairs)
    return pairs, stats


def engine_sampler(bundle, device="auto", temperature=0.8, maximum=384):
    from inference import Engine, prompt_ids
    engine = Engine(bundle, device=device)
    stop = threading.Event()

    def sample(messages, seed):
        ids = prompt_ids(messages, engine.tok)
        return "".join(delta for delta, _ in engine.generate(ids, maximum, temperature, stop, top_p=0.95, seed=seed))
    return sample


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corrections", type=Path, help="JSONL of {prompt, good, bad}")
    p.add_argument("--bundle", type=Path, help="Vidya bundle to sample answers from")
    p.add_argument("--math", type=Path, help="JSONL of {question, answer} to verify answers against")
    p.add_argument("--gsm8k", type=int, default=0, help="Use this many GSM8K train questions")
    p.add_argument("--samples", type=int, default=4, help="Answers sampled per question")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-diff", type=int, default=0, help="Drop pairs whose texts differ by fewer characters")
    args = p.parse_args()

    pairs = []
    if args.corrections:
        pairs.extend(from_corrections(load_jsonl(args.corrections)))
    if args.math or args.gsm8k:
        if not args.bundle:
            p.error("--bundle is needed to sample answers for --math or --gsm8k")
        if args.samples < 2:
            p.error("--samples must be at least 2 to find a right and a wrong answer")
        if args.math:
            rows = load_jsonl(args.math)
        else:
            from benchmarks import load
            rows = load("gsm8k_shots")[4:4 + args.gsm8k]  # skip the few-shot examples
        sampler = engine_sampler(args.bundle, args.device, args.temperature)
        found, stats = verified_pairs(rows, sampler, args.samples, args.seed)
        print(json.dumps(stats))
        pairs.extend(found)
    if not (args.corrections or args.math or args.gsm8k):
        p.error("Give --corrections, or --bundle with --math or --gsm8k")
    pairs = filter_pairs(pairs, min_diff=args.min_diff)
    write_jsonl(pairs, args.out)
    print(f"Wrote {len(pairs)} preference pairs to {args.out}")


if __name__ == "__main__":
    main()

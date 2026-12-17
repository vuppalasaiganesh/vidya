"""TinyStories pilot recipe: convert parquet to JSONL and build instruction dialogues.

    python recipes/tinystories.py jsonl OUT.jsonl train-*.parquet validation-*.parquet
    python recipes/tinystories.py sft STORIES.jsonl TOKENIZER.json OUT_DIR --context 256

The SFT rows are templated from the stories themselves: tell a story, write one
about a named character, write one using given words, continue an opening, and
a few identity answers. Every prompt is answerable from the paired story, and
train and validation never share a user prompt.
"""
import argparse
import json
from pathlib import Path
import random
import re

STOP = set("""a an the and or but so to of in on at for with from by is was were are be been
it its he she they them his her their we you i me my our your this that there then than
very too also just not no yes one two said says say did do does had has have will would
could can about into out up down over again when what who how why where all some any each
little big day time""".split())

SYSTEMS = ["You are Vidya, a friendly storyteller for young children.",
           "You are Vidya. Write simple, kind stories.", None, None, None]
IDENTITY = [
    ("Who are you?", "I am Vidya, a small language model trained from scratch to tell simple stories."),
    ("What is your name?", "My name is Vidya."),
    ("What can you do?", "I can tell short, simple stories. Ask me for a story about a character, or give me some words to use."),
    ("Who made you?", "I was trained from scratch as the Vidya pilot model, using the TinyStories collection of simple English stories."),
    ("Can you help me with math homework?", "I am a small story model, so I am not good at math. I can tell you a story instead!"),
]


# TinyStories has UTF-8 punctuation decoded as Windows-1252 in about 6% of stories.
# A bare "â€" is a right double quote whose final byte was lost.
REPAIRS = [("â€œ", '"'), ("â€\x9d", '"'), ("â€™", "'"), ("â€˜", "'"), ("â€“", "-"), ("â€”", "-"),
           ("â€¦", "..."), ("â€", '"'), ("Ã©", "é"), ("Â ", " ")]
ASCII = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                       "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " "})


def clean(text):
    for bad, good in REPAIRS:
        text = text.replace(bad, good)
    return " ".join(text.translate(ASCII).split())


def jsonl(out, paths):
    import pyarrow.parquet as pq
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=10000):
                for text in batch.column(0).to_pylist():
                    text = clean(text or "")
                    if text:
                        f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                        n += 1
    print(f"{n} stories")


def prompt_for(story, rng):
    """Return (prompt, answer) or None. The answer is always story text."""
    sentences = re.split(r"(?<=[.!?])\s+", story)
    kind = rng.random()
    if kind < 0.25 and len(sentences) > 3:
        head = sentences[0]
        rest = " ".join(sentences[1:])
        return f"Continue this story: {head}", rest
    if kind < 0.5:
        name = re.search(r"\bnamed ([A-Z][a-z]+)", story)
        if name:
            return f"Write a short story about {name.group(1)}.", story
    if kind < 0.85:
        words = [w for w in dict.fromkeys(re.findall(r"\b[a-z]{4,}\b(?!')", story.lower())) if w not in STOP]
        if len(words) >= 3:
            picked = rng.sample(words, 3)
            return f'Write a story that uses the words "{picked[0]}", "{picked[1]}" and "{picked[2]}".', story
    return rng.choice(["Tell me a story.", "Tell me a short story.", "Can you tell me a story?",
                       "Write a story for a child.", "I want to hear a story."]), story


def sft(stories, tokenizer, out, context, count, seed):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    rng = random.Random(seed)
    # Stream and subsample so the whole corpus never sits in memory.
    keep = min(1.0, 4 * count / max(1, sum(1 for _ in open(stories, "rb"))))
    with open(stories, encoding="utf-8") as f:
        lines = [line for line in f if rng.random() < keep]
    rng.shuffle(lines)
    out.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "valid": []}
    prompts = {"train": set(), "valid": set()}
    budget = context - 24  # role headers, EOS and the optional system line
    for raw in lines:
        if len(rows["train"]) >= count and len(rows["valid"]) >= max(64, count // 50):
            break
        story = json.loads(raw)["text"]
        pair = prompt_for(story, rng)
        system = rng.choice(SYSTEMS)
        used = sum(len(tok.encode(t).ids) for t in (pair[0], pair[1], system or ""))
        if used > budget:
            continue
        split = "valid" if rng.random() < 0.02 else "train"
        other = "train" if split == "valid" else "valid"
        if pair[0] in prompts[other] or len(rows[split]) >= (count if split == "train" else max(64, count // 50)):
            continue
        messages = ([dict(role="system", content=system)] if system else []) + [
            dict(role="user", content=pair[0]), dict(role="assistant", content=pair[1])]
        rows[split].append(dict(messages=messages))
        prompts[split].add(pair[0])
    for question, answer in IDENTITY:
        for _ in range(20):  # small but repeated, so the pilot learns its name
            rows["train"].append(dict(messages=[dict(role="user", content=question),
                                                dict(role="assistant", content=answer)]))
    for split, data in rows.items():
        rng.shuffle(data)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        print(split, len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("jsonl")
    a.add_argument("out", type=Path)
    a.add_argument("parquet", type=Path, nargs="+")
    b = sub.add_parser("sft")
    b.add_argument("stories", type=Path)
    b.add_argument("tokenizer", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--context", type=int, default=256)
    b.add_argument("--count", type=int, default=20000)
    b.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if args.cmd == "jsonl":
        jsonl(args.out, args.parquet)
    else:
        sft(args.stories, args.tokenizer, args.out, args.context, args.count, args.seed)

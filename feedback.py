"""Collect explicit corrections and export disjoint training and validation sets."""
import argparse
import hashlib
import json
from pathlib import Path

from knowledge import Library, clean


def record(library, prompt, answer):
    prompt, answer = clean(prompt, 16000), clean(answer, 16000)
    key = hashlib.sha256(" ".join(prompt.split()).casefold().encode()).hexdigest()
    with library.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS corrections(
                    key TEXT PRIMARY KEY, prompt TEXT NOT NULL, answer TEXT NOT NULL)""")
        db.execute("INSERT OR REPLACE INTO corrections VALUES(?,?,?)", (key, prompt, answer))


def export(library, folder, tokenizer, context):
    from finetune import encode
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    with library.connect() as db:
        rows = db.execute("SELECT * FROM corrections ORDER BY key").fetchall()
    if len(rows) < 5:
        raise ValueError("Review at least five distinct corrections before export.")
    examples = {"train": [], "valid": []}
    for i, row in enumerate(rows):
        turns = [dict(role="user", content=row["prompt"]),
                 dict(role="assistant", content=row["answer"])]
        encode(turns, tok, context)
        examples["valid" if i % 5 == 0 else "train"].append(json.dumps(dict(messages=turns)))
    if folder.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Keep feedback outside Git.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for split, lines in examples.items():
        (folder / (split+".jsonl")).write_text("\n".join(lines)+"\n")
        print(split, len(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=Path.home()/".local/share/vidya")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from corpus import Corpus
    data = Corpus(a.data)
    export(Library(a.storage), a.out, a.data/"tokenizer.json", data.cfg.context)

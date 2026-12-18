"""Collect explicit corrections and export disjoint training and validation sets."""
import argparse
import hashlib
import json
from pathlib import Path

from knowledge import Library, clean


def key_for(prompt):
    return hashlib.sha256(" ".join(prompt.split()).casefold().encode()).hexdigest()


def recall(library, prompt):
    with library.connect() as db:
        row = db.execute("SELECT answer FROM corrections WHERE key=?", (key_for(prompt),)).fetchone()
    if row:
        return dict(title="Approved correction", kind="correction", text=row["answer"])


def forget(library, prompt):
    key = key_for(clean(prompt, 16000))
    with library.connect() as db:
        db.execute("DELETE FROM kaggle_consent WHERE key=?", (key,))
        return bool(db.execute("DELETE FROM corrections WHERE key=?", (key,)).rowcount)


CATEGORIES = ("facts", "reasoning", "code", "style", "other")


def screen_pair(prompt, answer):
    from safety import has_secret, normalize_text, redact, suspicious
    for value in (prompt, answer):
        text = normalize_text(clean(value, 16000))
        if (not text.strip() or has_secret(text) or redact(text) != text or suspicious(text)
                or any(tag in text.lower() for tag in
                       ("<eos>", "<tool_call>", "</tool_call>", "<think>", "</think>"))):
            raise ValueError("Remove sensitive data, control tags or suspicious instructions.")


def record(library, prompt, answer, *, kaggle=None):
    prompt, answer = clean(prompt, 16000), clean(answer, 16000)
    key = key_for(prompt)
    with library.connect() as db:
        db.execute("DELETE FROM kaggle_consent WHERE key=?", (key,))
        if kaggle is not None:
            if kaggle not in CATEGORIES:
                raise ValueError("Choose a correction category.")
            screen_pair(prompt, answer)
            db.execute("INSERT INTO kaggle_consent VALUES(?,?)", (key, kaggle))
        db.execute("INSERT OR REPLACE INTO corrections VALUES(?,?,?)", (key, prompt, answer))


def assigned_rows(library, cloud=False):
    selection = ("c.*, a.split, k.category" if cloud else "c.*, a.split")
    consent = "JOIN kaggle_consent k USING(key)" if cloud else ""
    with library.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(f"""SELECT {selection} FROM corrections c {consent}
                           LEFT JOIN assignments a USING(key) ORDER BY c.key""").fetchall()
        if len(rows) < 5:
            raise ValueError("Review at least five distinct corrections before export.")
        # Preserve the original sorted split on migration. Never reshuffle old examples.
        assigned = sum(row["split"] is not None for row in rows)
        valid = sum(row["split"] == "valid" for row in rows)
        splits = {}
        for row in rows:
            split = row["split"]
            if split is None:
                split = "valid" if valid * 5 <= assigned else "train"
                db.execute("INSERT INTO assignments VALUES(?,?)", (row["key"], split))
                assigned += 1
                valid += int(split == "valid")
            splits[row["key"]] = split
        if not 0 < valid < len(rows):
            raise ValueError("Missing training or validation examples. Approve more distinct prompts.")
    return rows, splits


def export(library, folder, tokenizer, context):
    from finetune import encode
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    rows, splits = assigned_rows(library)
    examples = {"train": [], "valid": []}
    for row in rows:
        turns = [dict(role="user", content=row["prompt"]),
                 dict(role="assistant", content=row["answer"])]
        encode(turns, tok, context)
        examples[splits[row["key"]]].append(json.dumps(dict(messages=turns)))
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

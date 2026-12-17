"""Build a fresh corpus from permitted UTF-8 text or JSONL documents."""
import argparse
from array import array
from collections import Counter
from contextlib import closing
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unicodedata

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from corpus import CONFIGS, SPLITS, digest


def ingest(db, paths):
    db.execute("CREATE TABLE docs (id BLOB PRIMARY KEY, split TEXT, text TEXT) WITHOUT ROWID")
    stats = Counter()
    sources = []
    for path in paths:
        if path.suffix not in (".txt", ".jsonl"):
            raise ValueError(f"Unsupported input {path}")
        h = hashlib.sha256()
        with path.open("rb") as f:
            for line_no, raw in enumerate(f, 1):
                h.update(raw)
                if not raw.strip():
                    stats["blank"] += 1
                    continue
                text = raw.decode("utf8")
                if path.suffix == ".jsonl":
                    obj = json.loads(text)
                    if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                        raise ValueError(f"{path}:{line_no} requires a text string")
                    text = obj["text"]
                text = unicodedata.normalize("NFC", text.strip())
                if len(text) < 32 or len(text) > 100000 or "\x00" in text or "<eos>" in text:
                    stats["filtered"] += 1
                    continue
                key = hashlib.sha256(" ".join(text.split()).encode()).digest()
                bucket = int.from_bytes(key[:4], "big") % 1000
                split = "test" if bucket < 10 else "validation" if bucket < 20 else "train"
                inserted = db.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?)",
                                      (key, split, text)).rowcount
                stats[split if inserted else "duplicates"] += 1
                if line_no % 50000 == 0:
                    db.commit()
        db.commit()
        sources.append(dict(file=path.name, sha256=h.hexdigest()))
    return dict(stats), sources


def documents(db, split):
    for (text,) in db.execute("SELECT text FROM docs WHERE split=? ORDER BY id", (split,)):
        yield text


def pack(db, tok, split, root, limit):
    shards = []
    buf = array("H")

    def flush():
        path = root / f"{split}-{len(shards):06d}.u16"
        if sys.byteorder == "big":
            buf.byteswap()
        with path.open("wb") as f:
            buf.tofile(f)
        shards.append(dict(file=path.name, tokens=len(buf), sha256=digest(path)))
        del buf[:]

    eos = tok.token_to_id("<eos>")
    for text in documents(db, split):
        buf.extend(tok.encode(text).ids)
        buf.append(eos)
        if len(buf) >= limit:
            flush()
    if buf:
        flush()
    return shards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=CONFIGS, required=True)
    p.add_argument("--provenance", required=True, help="Source and permission or license")
    p.add_argument("--scratch", type=Path, help="Existing directory for temporary SQLite corpus")
    p.add_argument("--bpe-docs", type=int, default=50000)
    p.add_argument("--shard-tokens", type=int, default=16_777_216)
    a = p.parse_args()
    if min(a.bpe_docs, a.shard_tokens) < 1 or not a.provenance.strip():
        p.error("Positive limits and a provenance statement are required")
    cfg = CONFIGS[a.profile]
    root = a.out
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.scratch) as tmp, closing(
            sqlite3.connect(Path(tmp) / "docs.sqlite")) as db:
        counts, sources = ingest(db, a.inputs)
        print(counts, flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        # Read the sample on this thread: tokenizers may consume the iterator on a worker
        # thread, and SQLite connections are bound to the thread that created them.
        sample = list(itertools.islice(documents(db, "train"), a.bpe_docs))
        tok.train_from_iterator(sample,
            trainers.BpeTrainer(vocab_size=cfg.vocab, special_tokens=["<eos>"],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        if tok.get_vocab_size() != cfg.vocab:
            raise ValueError("Insufficient BPE diversity. Increase corpus or --bpe-docs.")
        tok.save(str(root / "tokenizer.json"))
        shards = {}
        for split in SPLITS:
            shards[split] = pack(db, tok, split, root, a.shard_tokens)
            if sum(s["tokens"] for s in shards[split]) <= cfg.context:
                raise ValueError(f"Insufficient {split} tokens. Supply more distinct documents.")
    info = dict(format="vidya-u16le-v1", profile=a.profile, provenance=a.provenance,
                sources=sources, documents=counts, shards=shards, bpe_docs=a.bpe_docs,
                tokenizer_sha256=digest(root / "tokenizer.json"))
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True))
    tmp.replace(root / "manifest.json")


if __name__ == "__main__":
    main()

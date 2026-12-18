"""Build a fresh corpus from permitted UTF-8 text or JSONL documents."""
import argparse
from array import array
from collections import Counter
from contextlib import closing
import gzip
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


def source_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as parquet:
            if "text" not in parquet.schema_arrow.names:
                raise ValueError(f"{path} requires a text column")
            for batch in parquet.iter_batches(batch_size=256, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        raise ValueError(f"{path} requires text strings")
                    yield text
        return
    compressed = path.suffix == ".gz"
    suffix = path.with_suffix("").suffix if compressed else path.suffix
    if suffix not in (".txt", ".jsonl"):
        raise ValueError(f"Unsupported input {path}")
    with (gzip.open if compressed else open)(path, "rb") as stream:
        for line_no, raw in enumerate(iter(lambda: stream.readline(4_194_305), b""), 1):
            if len(raw) > 4_194_304:
                raise ValueError(f"{path}:{line_no} exceeds 4 MiB")
            text = raw.decode("utf8")
            if suffix == ".jsonl" and text.strip():
                obj = json.loads(text)
                if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                    raise ValueError(f"{path}:{line_no} requires a text string")
                text = obj["text"]
            yield text


def ingest(db, paths):
    db.execute("CREATE TABLE IF NOT EXISTS docs (id BLOB PRIMARY KEY, split TEXT, text TEXT) WITHOUT ROWID")
    db.execute("CREATE TABLE IF NOT EXISTS inputs (name TEXT PRIMARY KEY, sha TEXT, counts TEXT)")
    stats = Counter()
    sources = []
    for path in paths:
        name = str(path.resolve())
        checksum = digest(path)
        sources.append(dict(file=path.name, sha256=checksum))
        cached = db.execute("SELECT sha,counts FROM inputs WHERE name=?", (name,)).fetchone()
        if cached:
            if cached[0] != checksum:
                raise ValueError("Source changed. Use a fresh staging directory.")
            stats.update(json.loads(cached[1]))
            continue
        counts = Counter()
        with db:
            for text in source_rows(path):
                if not text.strip():
                    counts["blank"] += 1
                    continue
                text = unicodedata.normalize("NFC", text.strip())
                if len(text) < 32 or len(text) > 100000 or "\x00" in text or "<eos>" in text:
                    counts["filtered"] += 1
                    continue
                key = hashlib.sha256(" ".join(text.split()).encode()).digest()
                bucket = int.from_bytes(key[:4], "big") % 1000
                split = "test" if bucket < 10 else "validation" if bucket < 20 else "train"
                inserted = db.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?)",
                                      (key, split, text)).rowcount
                counts[split if inserted else "duplicates"] += 1
            db.execute("INSERT INTO inputs VALUES(?,?,?)", (name, checksum, json.dumps(counts)))
        stats.update(counts)
        print(f"Indexed {path.name} {dict(counts)}", flush=True)
    return dict(stats), sources


def batches(rows, size=64):
    stream = iter(rows)
    while batch := list(itertools.islice(stream, size)):
        yield batch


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
    for batch in batches(documents(db, split)):
        for encoded in tok.encode_batch(batch):
            buf.extend(encoded.ids)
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
    p.add_argument("--stage", type=Path, help="Keep a resumable, private SQLite source index")
    a = p.parse_args()
    a.inputs = [child for source in a.inputs for child in (
        sorted(f for f in source.rglob("*") if f.is_file() and f.name.endswith(
            (".txt", ".txt.gz", ".jsonl", ".jsonl.gz", ".parquet"))) if source.is_dir() else [source])]
    names = [str(path.resolve()) for path in a.inputs]
    if not names or len(set(names)) != len(names):
        p.error("Supply distinct source files")
    if min(a.bpe_docs, a.shard_tokens) < 1 or not a.provenance.strip():
        p.error("Positive limits and a provenance statement are required")
    cfg = CONFIGS[a.profile]
    root = a.out
    if root.exists():
        p.error("Choose a new output path")
    if a.stage:
        a.stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.scratch) as tmp, closing(
            sqlite3.connect((a.stage or Path(tmp)) / "docs.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS plan (id INTEGER PRIMARY KEY, files TEXT)")
        with db:
            db.execute("INSERT OR IGNORE INTO plan VALUES(1,?)", (json.dumps(names),))
        if json.loads(db.execute("SELECT files FROM plan WHERE id=1").fetchone()[0]) != names:
            p.error("File list changed. Use a new --stage.")
        counts, sources = ingest(db, a.inputs)
        print(counts, flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        # Read the sample on this thread: tokenizers may consume the iterator on a worker
        # thread, and SQLite connections are bound to the thread that created them.
        def sample():
            size = 0
            for text in itertools.islice(documents(db, "train"), a.bpe_docs):
                size += len(text.encode("utf8"))
                if size > 128 * 1024**2:
                    break
                yield text
        tok.train_from_iterator(list(sample()),
            trainers.BpeTrainer(vocab_size=cfg.vocab, special_tokens=["<eos>"],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        if tok.get_vocab_size() != cfg.vocab:
            raise ValueError("Insufficient BPE diversity. Increase corpus or --bpe-docs.")
        root.mkdir(parents=True, exist_ok=False)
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

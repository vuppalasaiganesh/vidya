"""Free, openly licensed training data for the small and base profiles.

    python recipes/open_data.py pretrain --out ~/vidya-data/open --tokens 2.5e9
    python recipes/open_data.py sft --out ~/vidya-data/open-sft --examples 60000

pretrain writes one JSONL file per source ({"text": ...}) for prepare.py:

| source | dataset | share | license |
|---|---|---|---|
| web | HuggingFaceFW/fineweb-edu (sample-10BT) | 75% | ODC-By 1.0 |
| code | codeparrot/github-code-clean, permissive licenses only | 15% | per file: MIT, Apache-2.0, BSD, ISC |
| math | open-web-math/open-web-math | 10% | ODC-By 1.0 |

sft writes train.jsonl and valid.jsonl dialogues for finetune.py from
HuggingFaceTB/smoltalk (Apache-2.0), with no prompt shared between the files.

Downloads go one parquet file at a time into OUT/.download and are deleted
after use. Progress is saved in OUT/state.json, so an interrupted run resumes.
Token counts are estimated at 4 characters per token.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue import turns  # noqa: E402

HF = "https://huggingface.co"
CHARS_PER_TOKEN = 4
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
LANGUAGES = {"Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "Go", "Rust", "Shell",
             "SQL", "Ruby", "PHP", "Kotlin", "Swift", "HTML", "CSS"}
SOURCES = {
    "web": dict(repo="HuggingFaceFW/fineweb-edu", folder="sample/10BT", columns=["text"],
                license="ODC-By 1.0", share=0.75),
    "code": dict(repo="codeparrot/github-code-clean", folder="data",
                 columns=["code", "path", "language", "license"], license="per-file permissive", share=0.15),
    "math": dict(repo="open-web-math/open-web-math", folder="data", columns=["text"],
                 license="ODC-By 1.0", share=0.10),
}
CHAT = dict(repo="HuggingFaceTB/smoltalk", folder="data/all", license="Apache-2.0")


def listing(repo, folder, prefix=""):
    url = f"{HF}/api/datasets/{repo}/tree/main/{urllib.parse.quote(folder)}"
    with urllib.request.urlopen(url, timeout=60) as res:
        rows = json.load(res)
    return sorted(r["path"] for r in rows if r["type"] == "file" and r["path"].endswith(".parquet")
                  and Path(r["path"]).name.startswith(prefix))


def download(repo, path, folder):
    """Fetch one file with resume support; returns the local path."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(path).name
    part = target.with_suffix(".part")
    if target.exists():
        return target
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(f"{HF}/datasets/{repo}/resolve/main/{urllib.parse.quote(path)}",
                                 headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=300) as res, part.open("ab" if have else "wb") as out:
        if have and res.status != 206:
            out.seek(0)
            out.truncate()
        while chunk := res.read(1 << 22):
            out.write(chunk)
    part.rename(target)
    return target


def to_text(name, row):
    """Clean text for one row, or None to skip it."""
    if name == "code":
        if row.get("license") not in PERMISSIVE or row.get("language") not in LANGUAGES:
            return None
        text = row.get("code") or ""
        if len(text) > 60_000 or max((len(l) for l in text.splitlines()), default=0) > 1000:
            return None  # minified or generated files
    else:
        text = row.get("text") or ""
    text = text.strip()
    if len(text) < 200 or "\x00" in text or "<eos>" in text:
        return None
    return text


class State:
    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def get(self, key, default):
        return self.data.setdefault(key, default)

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def pretrain(out, tokens, mix):
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    state = State(out / "state.json")
    for name, share in mix.items():
        src = SOURCES[name]
        budget = int(tokens * share * CHARS_PER_TOKEN)
        info = state.get(name, dict(done=[], chars=0, documents=0, repo=src["repo"], license=src["license"]))
        info["budget_chars"] = budget
        files = listing(src["repo"], src["folder"])
        with (out / f"{name}.jsonl").open("a", encoding="utf-8") as sink:
            for path in files:
                if info["chars"] >= budget:
                    break
                if path in info["done"]:
                    continue
                local = download(src["repo"], path, out / ".download")
                for batch in pq.ParquetFile(local).iter_batches(batch_size=2048, columns=src["columns"]):
                    for row in batch.to_pylist():
                        text = to_text(name, row)
                        if text:
                            sink.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                            info["chars"] += len(text)
                            info["documents"] += 1
                            if info["chars"] >= budget:
                                break
                    if info["chars"] >= budget:
                        break
                sink.flush()
                local.unlink()
                info["done"].append(path)
                state.save()
                print(f"{name}: {info['chars'] / CHARS_PER_TOKEN / 1e6:,.1f}M of "
                      f"{budget / CHARS_PER_TOKEN / 1e6:,.1f}M tokens ({info['documents']:,} documents)", flush=True)
        state.save()
    print("Next: python prepare.py " + " ".join(str(out / f"{n}.jsonl") for n in mix) +
          " --profile small --out DATA --provenance \"" + provenance(mix) + "\"")


def provenance(mix):
    return "; ".join(f"{SOURCES[n]['repo']} ({SOURCES[n]['license']})" for n in mix)


def clean_dialogue(messages):
    if not isinstance(messages, list):
        return None
    rows = [dict(role=m.get("role"), content=(m.get("content") or "").strip()) for m in messages
            if isinstance(m, dict)]
    if not rows or any(r["role"] not in ("system", "user", "assistant") or not r["content"]
                       or "<eos>" in r["content"] for r in rows):
        return None
    if rows[-1]["role"] != "assistant":
        rows = rows[:-1]
    try:
        turns(rows, final="assistant")
    except ValueError:
        return None
    return rows


def sft(out, examples, valid_share=0.02):
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    seen, kept = {}, {"train": 0, "valid": 0}
    files = listing(CHAT["repo"], CHAT["folder"], prefix="train")
    with (out / "train.jsonl").open("w", encoding="utf-8") as train, \
            (out / "valid.jsonl").open("w", encoding="utf-8") as valid:
        for path in files:
            local = download(CHAT["repo"], path, out / ".download")
            for batch in pq.ParquetFile(local).iter_batches(batch_size=1024, columns=["messages"]):
                for row in batch.to_pylist():
                    rows = clean_dialogue(row["messages"])
                    if rows is None:
                        continue
                    prompts = {hashlib.sha256(r["content"].encode()).hexdigest()
                               for r in rows if r["role"] == "user"}
                    first = min(prompts)
                    split = "valid" if int(first[:8], 16) % 1000 < valid_share * 1000 else "train"
                    if any(seen.get(p, split) != split for p in prompts):
                        continue  # a prompt already used by the other split
                    for p in prompts:
                        seen[p] = split
                    (valid if split == "valid" else train).write(
                        json.dumps({"messages": rows}, ensure_ascii=False) + "\n")
                    kept[split] += 1
                    if sum(kept.values()) >= examples:
                        break
                if sum(kept.values()) >= examples:
                    break
            local.unlink()
            if sum(kept.values()) >= examples:
                break
    (out / "SOURCE.txt").write_text(f"{CHAT['repo']} ({CHAT['license']}): {kept}\n")
    print(f"Wrote {kept['train']} training and {kept['valid']} validation dialogues to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("pretrain")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--tokens", type=float, default=2.5e9, help="Approximate total tokens")
    a.add_argument("--mix", default="web=0.75,code=0.15,math=0.10")
    b = sub.add_parser("sft")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--examples", type=int, default=60000)
    args = p.parse_args()
    if args.command == "pretrain":
        mix = {k: float(v) for k, v in (part.split("=") for part in args.mix.split(","))}
        if set(mix) - set(SOURCES) or abs(sum(mix.values()) - 1) > 1e-6:
            p.error(f"Mix sources from {sorted(SOURCES)} with shares summing to 1.")
        pretrain(args.out.expanduser(), args.tokens, mix)
    else:
        sft(args.out.expanduser(), args.examples)


if __name__ == "__main__":
    main()

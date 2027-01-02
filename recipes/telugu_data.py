"""Telugu conversation and grammar-correction dialogues.

Vidya's Telugu is its weakest side: Telugu MMLU 41% against 67% in English, replies that
loop or break off. The only Telugu it had seen was machine-translated maths. This recipe
uses the Telugu part of the Aya dataset, which people wrote by hand (Apache-2.0), for two
things: the conversations themselves, and correct sentences to build grammar exercises from.

    python recipes/telugu_data.py chat --out DIR --count 7000
    python recipes/telugu_data.py grammar --out DIR --count 3000

The grammar rows are made by damaging a correct sentence in ways that are certainly wrong:
a letter is swapped for one it is often confused with, or two words are run together. The
damaged form is kept only when it does not appear anywhere in the corpus, so the exercise
never asks the model to "correct" a real word, and the answer is the untouched sentence.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue import turns  # noqa: E402
from identity import claims_other_identity  # noqa: E402

AYA = ("https://huggingface.co/datasets/CohereForAI/aya_dataset/resolve/main/data/train-00000-of-00001.parquet",
       "CohereForAI/aya_dataset (Apache-2.0), Telugu rows, written by people")
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
# Letters that Telugu writers mix up: short for long, aspirated for plain, retroflex for dental.
CONFUSED = ["ిీ", "ుూ", "ెే", "ొో", "కఖ", "గఘ", "చఛ", "జఝ", "టఠ", "డఢ", "తథ", "దధ", "పఫ", "బభ",
            "నణ", "లళ", "రఱ", "శష", "సశ", "వబ"]
ASK_FIX = ["ఈ వాక్యంలో తప్పులు ఉన్నాయా? ఉంటే సరిచేసి చెప్పండి:\n\n{}",
           "కింది వాక్యాన్ని సరిచేయండి:\n\n{}",
           "ఇందులో ఏమైనా అక్షర దోషాలు ఉన్నాయా?\n\n{}",
           "Correct the Telugu sentence if it has mistakes:\n\n{}",
           "ee vakyam lo thappulu unnaya? correct cheyyandi:\n\n{}"]
FIXED = "సరిచేసిన వాక్యం:\n{}\n\nసరిచేసినవి:\n{}"
NO_MISTAKE = ["ఈ వాక్యంలో తప్పులు లేవు. అది సరిగ్గానే ఉంది.", "వాక్యం సరైనది. మార్చవలసినది ఏమీ లేదు.",
              "No mistakes in this sentence; it is correct as written."]


def telugu_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(bool(TELUGU.match(c)) for c in letters) / max(1, len(letters))


def loops(text, size=8, times=3):
    seq = text.split()
    counts = Counter(tuple(seq[i:i + size]) for i in range(len(seq) - size + 1))
    return bool(counts) and max(counts.values()) >= times


def table(folder, link=AYA[0]):
    import pyarrow.parquet as pq
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (hashlib.sha256(link.encode()).hexdigest()[:16] + ".parquet")
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(link, part)
        part.replace(path)
    for group in pq.ParquetFile(path).iter_batches(batch_size=2048):
        yield from group.to_pylist()


def pairs(folder):
    """Telugu question-and-answer pairs that read as whole, ordinary Telugu."""
    out = []
    for row in table(folder):
        ask, reply = (row.get("inputs") or "").strip(), (row.get("targets") or "").strip()
        if row.get("language_code") != "tel" or not ask or not reply:
            continue
        if not (10 <= len(ask) <= 1200 and 40 <= len(reply) <= 2500):
            continue
        if telugu_share(reply) < 0.8 or telugu_share(ask) < 0.5 or loops(reply):
            continue
        if re.search(r"https?://|<\||<eos>|<think>|\\n", ask + reply) or reply.endswith((",", "మరియు")):
            continue
        out.append((ask, reply))
    return out


def sentences(text):
    """Whole Telugu sentences of a usable length."""
    for part in re.split(r"(?<=[.!?।])\s+|\n+", text):
        part = part.strip()
        if 40 <= len(part) <= 220 and telugu_share(part) > 0.9 and len(part.split()) >= 5:
            yield part


def words_of(text):
    return [w for w in re.findall(r"[\u0c00-\u0c7f]+", text) if len(w) >= 4]


def damage(sentence, vocabulary, rng):
    """(broken sentence, [(wrong, right), ...]) or None when nothing safe could be changed."""
    words = words_of(sentence)
    rng.shuffle(words)
    wanted = rng.choice([1, 1, 2])
    edits = []
    broken = sentence
    for word in words:
        if len(edits) >= wanted:
            break
        if rng.random() < 0.3:  # run this word into the next one
            following = re.search(re.escape(word) + r"\s+([\u0c00-\u0c7f]+)", broken)
            if following:
                joined = word + following.group(1)
                if joined not in vocabulary:
                    broken = broken.replace(following.group(0), joined, 1)
                    edits.append((joined, f"{word} {following.group(1)}"))
                continue
        places = [(i, pair) for i, c in enumerate(word) for pair in CONFUSED if c in pair]
        rng.shuffle(places)
        for i, pair in places:
            swapped = word[:i] + pair[1 - pair.index(word[i])] + word[i + 1:]
            if swapped in vocabulary or swapped == word:
                continue
            if unicodedata.normalize("NFC", swapped) == unicodedata.normalize("NFC", word):
                continue
            # An earlier edit may have swallowed this word, and then there is nothing to replace.
            after = re.sub(r"(?<![\u0c00-\u0c7f])" + re.escape(word) + r"(?![\u0c00-\u0c7f])", swapped, broken, count=1)
            if after == broken:
                break
            broken, _ = after, edits.append((swapped, word))
            break
    return (broken, edits) if edits and broken != sentence else None


def chat_rows(folder, count, seed=0):
    rng = random.Random(seed)
    found = pairs(folder)
    rng.shuffle(found)
    for ask, reply in found[:count]:
        messages = [dict(role="user", content=ask), dict(role="assistant", content=reply)]
        turns(messages, None, final="assistant")
        if not claims_other_identity(dict(messages=messages)):
            yield ask, dict(messages=messages)


def grammar_rows(folder, count, seed=0):
    """A fifth of them are already correct, so the model does not invent mistakes."""
    rng = random.Random(seed)
    lines = sorted({s for _, reply in pairs(folder) for s in sentences(reply)})
    rng.shuffle(lines)
    vocabulary = {w for line in lines for w in words_of(line)}
    made = 0
    for line in lines:
        if made == count:
            return
        if rng.random() < 0.2:
            ask, reply = rng.choice(ASK_FIX).format(line), rng.choice(NO_MISTAKE)
        else:
            hurt = damage(line, vocabulary, rng)
            if not hurt:
                continue
            broken, edits = hurt
            listed = "\n".join(f"- {wrong} → {right}" for wrong, right in edits)
            ask, reply = rng.choice(ASK_FIX).format(broken), FIXED.format(line, listed)
        messages = [dict(role="user", content=ask), dict(role="assistant", content=reply)]
        turns(messages, None, final="assistant")
        made += 1
        yield ask, dict(messages=messages)


def write(rows, out, source):
    out.mkdir(parents=True, exist_ok=True)
    kept = {"train": [], "valid": []}
    for key, item in rows:
        split = "valid" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100 < 3 else "train"
        kept[split].append(json.dumps(item, ensure_ascii=False) + "\n")
    for split, lines in kept.items():
        (out / f"{split}.jsonl").write_text("".join(lines), encoding="utf-8")
    (out / "SOURCE.txt").write_text(source + "\n", encoding="utf-8")
    print(f"Wrote {len(kept['train'])} training and {len(kept['valid'])} validation dialogues to {out}")
    return {k: len(v) for k, v in kept.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("chat", "grammar"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=7000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    folder = Path.home() / ".cache/vidya-telugu"
    rows = (chat_rows if args.stage == "chat" else grammar_rows)(folder, args.count, args.seed)
    write(rows, args.out.expanduser(), AYA[1])


if __name__ == "__main__":
    main()

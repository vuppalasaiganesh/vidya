"""Generate preference pairs for DPO/ORPO training.

Sources:
- User corrections
- Model self-samples (chosen = better, rejected = worse)
- Synthetic variations

Usage:
  python generate_preference_data.py --corrections corrections.jsonl --out pairs.jsonl
  python generate_preference_data.py --prompts prompts.txt --model-samples --out pairs.jsonl
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict

from preference_data import build_pair, from_corrections, filter_pairs, write_jsonl


def load_jsonl(path: Path) -> List[Dict]:
    items = []
    if not path.exists():
        return items
    with path.open() as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def generate_from_prompts(prompts: List[str], n_rejected: int = 1) -> List[Dict]:
    """Placeholder: in practice call the model multiple times and rank."""
    pairs = []
    for p in prompts:
        # Simulated: real version would sample and score
        chosen = f"Clear, accurate answer to: {p}"
        rejected = f"Vague or incorrect answer to: {p}"
        pairs.append(build_pair(p, chosen, rejected, source="synthetic"))
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corrections", type=Path, help="JSONL of {prompt, good, bad}")
    p.add_argument("--prompts", type=Path, help="Plain text file, one prompt per line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-diff", type=int, default=10)
    args = p.parse_args()

    pairs: List[Dict] = []

    if args.corrections:
        raw = load_jsonl(args.corrections)
        pairs.extend(from_corrections(raw))

    if args.prompts:
        prompts = [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
        pairs.extend(generate_from_prompts(prompts))

    pairs = filter_pairs(pairs, min_diff=args.min_diff)
    write_jsonl(pairs, args.out)
    print(f"Wrote {len(pairs)} preference pairs to {args.out}")


if __name__ == "__main__":
    main()

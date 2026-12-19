"""Preference-data tooling for stronger alignment (DPO / ORPO / SimPO style).

Generates, filters, and prepares high-quality chosen/rejected pairs
from corrections, model samples, or human feedback.
"""
import json
from pathlib import Path
from typing import List, Dict


def build_pair(prompt: str, chosen: str, rejected: str, source: str = "human") -> Dict:
    return {
        "prompt": prompt.strip(),
        "chosen": chosen.strip(),
        "rejected": rejected.strip(),
        "source": source,
    }


def from_corrections(corrections: List[Dict]) -> List[Dict]:
    """Turn user corrections into preference pairs."""
    pairs = []
    for c in corrections:
        if "prompt" in c and "bad" in c and "good" in c:
            pairs.append(build_pair(c["prompt"], c["good"], c["bad"], "correction"))
    return pairs


def filter_pairs(pairs: List[Dict], min_diff: int = 20) -> List[Dict]:
    """Keep pairs where chosen and rejected differ meaningfully."""
    out = []
    for p in pairs:
        if abs(len(p["chosen"]) - len(p["rejected"])) >= min_diff or p["chosen"] != p["rejected"]:
            out.append(p)
    return out


def write_jsonl(pairs: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: Path) -> List[Dict]:
    pairs = []
    with path.open() as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    return pairs

"""Stronger evaluation utilities: multi-sample consistency, tool success rate, and retrieval precision."""
from typing import List, Callable, Dict
import json
from pathlib import Path


def consistency_score(generate: Callable, prompts: List[str], n: int = 3) -> float:
    """Fraction of prompts where majority of samples agree."""
    agree = 0
    for p in prompts:
        samples = [generate(p).strip() for _ in range(n)]
        if len(set(samples)) == 1 or samples.count(max(set(samples), key=samples.count)) >= (n // 2 + 1):
            agree += 1
    return agree / max(1, len(prompts))


def retrieval_precision_at_k(queries: List[Dict], k: int = 5) -> float:
    """Simple precision: fraction of top-k that contain expected keywords."""
    hits = 0
    total = 0
    for q in queries:
        expected = set(q.get("keywords", []))
        retrieved = q.get("results", [])[:k]
        for r in retrieved:
            text = (r.get("text") or "").lower()
            if any(kw.lower() in text for kw in expected):
                hits += 1
        total += min(k, len(retrieved))
    return hits / max(1, total)


def save_report(metrics: Dict, path: Path):
    path.write_text(json.dumps(metrics, indent=2))
    return path

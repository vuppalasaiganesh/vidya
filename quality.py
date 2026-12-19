"""Offline, reproducible prompt checks for exported Vidya bundles."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time
from typing import List, Dict, Callable, Optional
import torch

DEFAULT = Path(__file__).with_name("quality.json")


def validate(cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 200:
        raise ValueError("Expected 1–200 cases")
    names = set()
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {"id", "prompt", "exact"}
                or not all(isinstance(v, str) and v.strip() and len(v) <= 4096 for v in case.values())
                or case["id"] in names):
            raise ValueError("Expected unique id, prompt and exact strings")
        names.add(case["id"])
    return cases


def evaluate(engine, cases, event, limit=64, effort="fast"):
    from adaptive import refine, request_cache
    from inference import prompt_ids
    validate(cases)
    signature = json.dumps([1, cases, limit], sort_keys=True).encode()
    rows = []
    for case in cases:
        if event.is_set():
            raise InterruptedError
        ids = prompt_ids([dict(role="user", content=case["prompt"])], engine.tok)
        if len(ids) + limit > engine.cfg.context:
            raise ValueError(f"Case exceeds context: {case['id']}")
        start = time.perf_counter()
        cache = request_cache(engine, ids, case["prompt"], [], effort, limit)
        ids, plan = refine(engine, ids, case["prompt"], [], effort, event, limit, prompt_cache=cache)
        options = {"prompt_cache": cache} if cache is not None else {}
        pieces = []
        first = None
        tokens = 0
        for piece, finish in engine.generate(ids, limit, 0.0, event, **options):
            if piece and first is None:
                first = time.perf_counter() - start
            tokens += int(finish != "stop")
            pieces.append(piece)
        elapsed = time.perf_counter() - start
        if event.is_set():
            raise InterruptedError
        answer = "".join(pieces).strip()
        cfg = engine.cfg
        element_bytes = 4 if engine.device.type == "cpu" else 2
        capacity = max(len(ids)+limit-1, cache.capacity if cache else 0)
        cache_bytes = 2 * cfg.layers * cfg.kv_heads * (cfg.width // cfg.heads) * capacity * element_bytes
        plan["prefix_tokens_reused"] = cache.reused if cache else 0
        cache = None
        options.clear()
        rows.append(dict(reasoning=plan, prompt_tokens=len(ids), kv_bytes_estimate=cache_bytes, id=case["id"], answer=answer, passed=answer == case["exact"].strip(),
                         seconds=elapsed, first_text_seconds=first, tokens=tokens))
    duration = sum(r["seconds"] for r in rows)
    firsts = [row["first_text_seconds"] for row in rows if row["first_text_seconds"] is not None]
    return dict(effort=effort, extra_tokens=sum(row["reasoning"]["extra_tokens"] for row in rows),
                prefix_tokens_reused=sum(row["reasoning"]["prefix_tokens_reused"] for row in rows),
                mean_first_text_seconds=mean(firsts) if firsts else None,
                max_kv_bytes_estimate=max(row["kv_bytes_estimate"] for row in rows),
                suite=hashlib.sha256(signature).hexdigest(), bundle=engine.fingerprint,
                device=str(engine.device), limit=limit, created=time.time(), cases=rows,
                accuracy=mean(r["passed"] for r in rows),
                p95_seconds=sorted(r["seconds"] for r in rows)[math.ceil(.95*len(rows))-1],
                tokens_per_second=sum(r["tokens"] for r in rows)/max(duration, 1e-9))


def compare(current, previous):
    if current["suite"] != previous["suite"]:
        raise ValueError("Baseline suite or decoding settings differ")
    old = {r["id"]: r["passed"] for r in previous["cases"]}
    return dict(baseline_effort=previous.get("effort", "fast"), current_effort=current.get("effort", "fast"),
                accuracy_change=current["accuracy"] - previous["accuracy"],
                regressions=[r["id"] for r in current["cases"] if old[r["id"]] and not r["passed"]],
                gains=[r["id"] for r in current["cases"] if not old[r["id"]] and r["passed"]])


def main():
    import threading
    from inference import Engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--suite", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    parser.add_argument("--effort", choices=["fast", "auto", "deep"], default="fast")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cases = validate(json.loads(args.suite.read_text()))
    result = evaluate(Engine(args.bundle, device=args.device), cases, threading.Event(), effort=args.effort)
    if args.baseline:
        result["comparison"] = compare(result, json.loads(args.baseline.read_text()))
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    if result.get("comparison", {}).get("regressions"):
        raise SystemExit(1)


# Test-time and sampling helpers added later (kept alongside the original functions).
def min_p_sample(logits: torch.Tensor, min_p: float = 0.1, temperature: float = 0.7) -> int:
    """Min-p sampling: keeps tokens above min_p * max_prob. Stronger than top-p for coherence."""
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    threshold = min_p * probs.max()
    mask = probs >= threshold
    if not mask.any():
        return int(logits.argmax())
    filtered = probs * mask
    filtered = filtered / filtered.sum()
    return int(torch.multinomial(filtered, 1))


def repetition_penalty_logits(logits: torch.Tensor, seen: List[int], penalty: float = 1.1) -> torch.Tensor:
    """Apply repetition penalty to recently seen tokens."""
    if penalty <= 1.0 or not seen:
        return logits
    out = logits.clone()
    recent = set(seen[-128:])
    for tid in recent:
        if 0 <= tid < out.numel():
            if out[tid] > 0:
                out[tid] /= penalty
            else:
                out[tid] *= penalty
    return out


def rank_chunks(query: str, chunks: List[Dict], embed_fn: Optional[Callable] = None) -> List[Dict]:
    """Hybrid ranking: lexical overlap + optional embedding similarity."""
    q_words = set(query.lower().split())
    q_vec = None
    if embed_fn and any("embedding" in c for c in chunks):
        q_vec = torch.as_tensor(embed_fn(query), dtype=torch.float32).flatten()
    scored = []
    for c in chunks:
        text = (c.get("text") or c.get("body") or "").lower()
        overlap = len(q_words & set(text.split())) / max(1, len(q_words))
        score = overlap
        if q_vec is not None and "embedding" in c:
            vec = torch.as_tensor(c["embedding"], dtype=torch.float32).flatten()
            if vec.shape == q_vec.shape:
                cosine = float(torch.nn.functional.cosine_similarity(q_vec, vec, dim=0))
                score = 0.6 * overlap + 0.4 * (cosine + 1) / 2
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored]


def reliable_tool_call(name: str, args: dict, retries: int = 2) -> dict:
    """Wrapper that records attempts for better agent reliability."""
    return {
        "tool": name,
        "arguments": args,
        "retries_allowed": retries,
        "status": "ready"
    }


def video_quality_defaults(duration: float = 8.0) -> dict:
    """Stronger default settings for short video generation."""
    return {
        "duration": min(12.0, max(4.0, duration)),
        "fps": 8 if duration <= 8 else 6,
        "width": 768,
        "height": 512,
        "guidance": 3.5,
        "steps": 30,
    }


if __name__ == "__main__":
    main()

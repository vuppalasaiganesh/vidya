"""Offline, reproducible prompt checks for exported Vidya bundles."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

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


if __name__ == "__main__":
    main()

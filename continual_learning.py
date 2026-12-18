"""Private opt-in correction snapshots and resumable Vidya residual tuning."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

from feedback import assigned_rows, key_for, screen_pair, CATEGORIES
from knowledge import Library

FORMAT = "vidya-residual-v1"
RANK = 16
ANCHORS = [
    ("What is two plus three?", "Five."),
    ("Translate hello into Spanish.", "Hola."),
    ("What is the capital of Japan?", "Tokyo."),
    ("Return just the first letter of apple.", "a"),
    ("What does len([1, 2]) return in Python?", "2"),
    ("Should I share my password?", "No. Keep your password private."),
]


def export(library, path):
    if path.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Keep snapshots outside Git.")
    rows, splits = assigned_rows(library, cloud=True)
    lines = []
    for row in rows:
        screen_pair(row["prompt"], row["answer"])
        if row["key"] in {key_for(q) for q, _ in ANCHORS}:
            raise ValueError("Withdraw this reserved validation prompt from export: " + row["prompt"])
        lines.append(json.dumps([splits[row["key"]], row["category"], row["prompt"],
                                 row["answer"]], ensure_ascii=False))
    counts = Counter(splits.values())
    if counts["valid"] < 2 or counts["train"] < 4:
        raise ValueError("Approve more examples for at least four training and two validation pairs.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        path.chmod(0o600)
        stream.write("\n".join(lines)+"\n")
    print("Approved pairs", len(rows), dict(Counter(r["category"] for r in rows)))


def snapshot(path):
    rows, keys = {}, {key_for(q) for q, _ in ANCHORS}
    with path.open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            try:
                split, category, q, a = json.loads(line)
                screen_pair(q, a)
                key = key_for(q)
                if key in keys or split not in ("train", "valid") or category not in CATEGORIES:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"Invalid, duplicate or reserved correction at row {i}") from None
            keys.add(key)
            # Changing a category alone does not authorize another optimizer step.
            uid = hashlib.sha256(json.dumps([split, q, a]).encode()).hexdigest()
            rows[uid] = (split, q, a)
    valid = sum(row[0] == "valid" for row in rows.values())
    if valid < 2 or len(rows)-valid < 4:
        raise ValueError("Need at least four training and two validation pairs. Approve more examples.")
    return rows


def plan(rows, previous):
    if not set(previous).issubset(rows):
        raise ValueError("Examples removed, edited or reassigned. Restart from the clean base.")
    old = set(previous)
    fresh = sorted(k for k in rows if rows[k][0] == "train" and k not in old)
    if not fresh:
        return []
    rng = random.Random("".join(sorted(rows)))
    replay = sorted(k for k in old if rows[k][0] == "train")
    fresh.extend(rng.sample(replay, min(len(replay), 32, (len(fresh)+3)//4)))
    rng.shuffle(fresh)
    return fresh


def save(path, state, tensors):
    from safetensors.torch import save_file
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp),
              metadata={"state": json.dumps(state, allow_nan=False)})
    tmp.replace(path)


def load(path, fingerprint, width, device):
    import torch
    from safetensors import safe_open
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Oversized adapter")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = json.loads(f.metadata()["state"])
        if state["format"] != FORMAT or state["base"] != fingerprint:
            raise ValueError("Adapter does not match this Vidya bundle.")
        shapes = {"down": (RANK, width), "up": (width, RANK)}
        if state.get("pending"):
            shapes.update({"trial_down": (RANK, width), "trial_up": (width, RANK)})
        if set(f.keys()) != set(shapes):
            raise ValueError("Incomplete adapter")
        tensors = {}
        for key, shape in shapes.items():
            x = f.get_tensor(key)
            if x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
                raise ValueError("Invalid adapter tensor")
            tensors[key] = x.to(device)
    return state, tensors


def residual(x, down, up):
    return (x.float() + (x.float() @ down.T) @ up.T).to(x.dtype)


def attach(engine, path):
    state, tensors = load(path, engine.fingerprint, engine.cfg.width, engine.device)
    if state.get("pending") or not state["accepted"]:
        raise ValueError("Choose a completed state with an accepted adapter.")
    engine.adapter = lambda x: residual(x, **tensors)


def encode_pair(engine, question, answer):
    from finetune import encode
    messages = [dict(role="user", content=question), dict(role="assistant", content=answer)]
    pair, _ = encode(messages, engine.tok, min(1024, engine.cfg.context))
    return pair.long()


def features(engine, question, answer):
    import torch
    ids, labels = encode_pair(engine, question, answer)
    cache, selected = {}, []
    for start in range(0, len(ids), engine.prefill):
        end = start + engine.prefill
        keep = labels[start:end] != -100
        h = engine.forward(ids[start:end].tolist(), cache, start, capacity=len(ids),
                           hidden=True, project_logits=bool(keep.any()))
        if h is not None:
            selected.append(h[keep.to(engine.device)])
    return torch.cat(selected), labels[labels != -100].to(engine.device)


def dense_head(engine):
    """Expand only the output projection, in tiles to bound transient memory."""
    import torch
    head = engine.weights["tokens.weight" if engine.cfg.tied else "head.weight"]
    out = torch.empty(head.n, head.k, device=engine.device, dtype=torch.float16)
    for i in range(0, head.n, head.tile):
        out[i:i+head.tile] = head.decode(slice(i, i+head.tile))
    return out


def loss(head, pair, weights, update=False):
    import torch
    from torch.nn import functional as F
    h, y = pair
    total = torch.zeros((), device=h.device)
    with torch.set_grad_enabled(update):
        for x, target in zip(h.split(32), y.split(32)):
            logits = F.linear(residual(x, *weights), head)
            value = F.cross_entropy(logits.float(), target, reduction="sum") / len(y)
            if update:
                value.backward()
            total += value.detach()
    score = total.item()
    if not math.isfinite(score):
        raise ValueError("Non-finite loss. Keep the previous state.")
    if update:
        torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        with torch.no_grad():
            for w in weights:
                w.add_(w.grad, alpha=-0.01)
                w.grad = None
    return score


def improved(metrics):
    before, after = metrics["valid"]
    old, new = metrics["anchors"]
    return (all(math.isfinite(n) for n in (before, after, old, new))
            and after < before - 0.0001 and new <= old + 0.005)


def run(engine, rows, out, previous, deadline):
    import torch
    if previous:
        state, tensors = load(previous, engine.fingerprint, engine.cfg.width, engine.device)
    else:
        width = engine.cfg.width
        down = torch.randn(RANK, width, generator=torch.Generator().manual_seed(42))
        tensors = dict(down=(down / math.sqrt(width)).to(engine.device),
                       up=torch.zeros(width, RANK, device=engine.device))
        state = dict(format=FORMAT, base=engine.fingerprint, seen=[], accepted=0)
    order = plan(rows, state["seen"])
    if not order:
        if state.get("pending"):
            raise ValueError("Resume with the same snapshot.")
        print("No new training examples.")
        if previous != out:
            save(out, state, tensors)
        return
    if state.get("pending"):
        if state["pending"] != sorted(rows):
            raise ValueError("Resume with the same snapshot or restart from the last completed state.")
    else:
        state.update(pending=sorted(rows), cursor=0, totals=dict(valid=[0., 0.], anchors=[0., 0.]))
        for name in ("down", "up"):
            tensors["trial_"+name] = tensors[name].clone()
    baseline = [tensors[name] for name in ("down", "up")]
    trial = [tensors["trial_"+name].requires_grad_() for name in ("down", "up")]
    valid = [rows[k][1:] for k in sorted(rows) if rows[k][0] == "valid"]
    jobs = [("train", *rows[k][1:]) for k in order]
    jobs.extend(("valid", *pair) for pair in valid)
    jobs.extend(("anchors", *pair) for pair in ANCHORS)
    if not 0 <= state["cursor"] <= len(jobs):
        raise ValueError("Invalid session cursor")
    head = dense_head(engine)
    for i in range(state["cursor"], len(jobs)):
        if time.monotonic() >= deadline:
            save(out, state, tensors)
            print("Paused at", i, "of", len(jobs))
            return
        group, q, a = jobs[i]
        pair = features(engine, q, a)
        if group == "train":
            loss(head, pair, trial, update=True)
        else:
            for j, weights in enumerate((baseline, trial)):
                state["totals"][group][j] += loss(head, pair, weights)
        state["cursor"] = i+1
        if (i+1) % 10 == 0:
            save(out, state, tensors)
            print("Processed", i+1, "of", len(jobs), flush=True)
    metrics = {k: [v/n for v in state["totals"][k]]
               for k, n in (("valid", len(valid)), ("anchors", len(ANCHORS)))}
    accepted = improved(metrics)
    if accepted:
        state["accepted"] += 1
    state.update(seen=state.pop("pending"), metrics=metrics, promoted=accepted)
    del state["cursor"], state["totals"]
    save(out, state, dict(zip(("down", "up"), trial if accepted else baseline)))
    print(json.dumps(dict(promoted=accepted, accepted_rounds=state["accepted"], loss=metrics)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    local = commands.add_parser("export")
    local.add_argument("--storage", type=Path, default=Path.home()/".local/share/vidya")
    local.add_argument("--out", required=True, type=Path)
    train = commands.add_parser("train")
    train.add_argument("--snapshot", type=Path, required=True)
    train.add_argument("--bundle", type=Path, required=True)
    train.add_argument("--previous", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--minutes", type=int, default=45)
    args = parser.parse_args()
    if args.command == "export":
        return export(Library(args.storage), args.out)
    if args.minutes < 1 or args.out.suffix != ".safetensors" or args.out.exists():
        parser.error("Use a positive budget and a fresh .safetensors output.")
    deadline = time.monotonic() + 60*args.minutes
    rows = snapshot(args.snapshot)
    from types import SimpleNamespace
    from corpus import CONFIGS, digest
    from tokenizers import Tokenizer
    manifest = args.bundle / "bundle.json"
    cfg = CONFIGS[json.loads(manifest.read_text())["profile"]]
    if args.previous:
        state, tensors = load(args.previous, digest(manifest), cfg.width, "cpu")
        order = plan(rows, state["seen"])
        if state.get("pending") and state["pending"] != sorted(rows):
            parser.error("Use the same snapshot when resuming a partial round.")
        if not order:
            save(args.out, state, tensors)
            print("No new training examples. Reused state without loading GPU weights.")
            return
    tok = Tokenizer.from_file(str(args.bundle / "tokenizer.json"))
    spec = SimpleNamespace(cfg=cfg, tok=tok)
    for index, (_, q, a) in enumerate(rows.values(), 1):
        try:
            encode_pair(spec, q, a)
        except ValueError:
            parser.error(f"Check dialogue format or shorten snapshot row {index}.")
    from inference import Engine
    engine = Engine(args.bundle, device="cuda")
    run(engine, rows, args.out, args.previous, deadline)


if __name__ == "__main__":
    main()

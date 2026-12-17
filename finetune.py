"""Full-parameter supervised instruction tuning with assistant-only targets."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from corpus import sample
from model import param_groups
from evaluate import evaluate
from pretrain import rate
from runtime import common, read_metadata, restore, save, session

TEMPLATE = "vidya-dialogue-v1"


def encode(messages, tok, context):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected messages")
    ids, labels, prompts = [], [], []
    expected = "user"
    eos = tok.token_to_id("<eos>")
    for i, msg in enumerate(messages):
        role, text = msg["role"], msg["content"]
        if not isinstance(text, str) or not text.strip() or "<eos>" in text:
            raise ValueError("Invalid content")
        if role != expected and not (i == 0 and role == "system"):
            raise ValueError("Expected optional system then alternating user and assistant")
        header = tok.encode(role + "\n").ids
        content = tok.encode(text.strip()).ids + [eos]
        ids.extend(header + content)
        labels.extend([-100] * len(header))
        labels.extend(content if role == "assistant" else [-100] * len(content))
        if role == "user":
            prompts.append(hashlib.sha256(" ".join(text.split()).encode()).digest())
        expected = "assistant" if role == "user" else "user"
    if role != "assistant" or len(ids) > context + 1:
        raise ValueError("Must finish with assistant and fit model context")
    return torch.tensor([ids[:-1], labels[1:]], dtype=torch.int32), prompts


class Dialogues:
    def __init__(self, base, paths):
        self.cfg = base.cfg
        tok = Tokenizer.from_file(str(base.root / "tokenizer.json"))
        self.rows = {}
        seen = set()
        checksums = {}
        for split, path in paths.items():
            rows = self.rows[split] = []
            checksum = hashlib.sha256()
            split_prompts = set()
            with path.open("rb") as f:
                for line, raw in enumerate(f, 1):
                    checksum.update(raw)
                    if not raw.strip():
                        continue
                    try:
                        row, prompts = encode(json.loads(raw)["messages"], tok, self.cfg.context)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"Invalid dialogue at {path}:{line}: {exc}") from exc
                    if seen.intersection(prompts):
                        raise ValueError(f"Training prompt repeated in {path}:{line}")
                    split_prompts.update(prompts)
                    rows.append(row)
            if not rows:
                raise ValueError(f"No dialogues in {path}")
            seen.update(split_prompts)
            checksums[split] = checksum.hexdigest()
        self.id = hashlib.sha256(json.dumps([base.id, TEMPLATE, checksums],
                                            sort_keys=True).encode()).hexdigest()

    def windows(self, split):
        return len(self.rows[split])

    def batch(self, split, indices, device):
        rows = [self.rows[split][idx] for idx in indices]
        length = max(row.size(1) for row in rows)
        x = torch.zeros((len(rows), length), dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, row in enumerate(rows):
            x[i, :row.size(1)], y[i, :row.size(1)] = row[0], row[1]
        return x.to(device), y.to(device)


def run(args, rt, base):
    data = Dialogues(base, {"train": args.train, "validation": args.valid})
    if rt.world > 1:
        hashes = [None] * rt.world
        torch.distributed.all_gather_object(hashes, data.id)
        if len(set(hashes)) > 1:
            raise ValueError("Different dialogue data across ranks")
    source = args.resume or args.base
    meta = read_metadata(source, base)
    plan = dict(stage="sft", template=TEMPLATE, dialogues=data.id, world=rt.world,
                seed=args.seed, batch=args.batch, accumulate=args.accumulate,
                steps=args.steps, warmup=args.warmup, lr=args.lr)
    start = tokens_seen = 0
    if args.resume:
        if meta["plan"] != plan:
            raise ValueError("Changed SFT plan or dialogue data")
        start, tokens_seen = meta["step"], meta["tokens_seen"]
    stride = args.batch * rt.world
    count = stride * args.accumulate
    if data.windows("train") < count:
        raise ValueError("Provide at least one global batch of training examples")
    if not rt.rank:
        args.run.mkdir(parents=True, exist_ok=False)
    rt.barrier()
    log = args.run / "metrics.jsonl"
    rt.emit(dict(plan=plan, start=start, profile=base.name, dataset=data.id,
                 parent=str(source)), log)
    net = rt.build(base, args.seed)
    opt = torch.optim.AdamW(param_groups(net, 0.01), lr=args.lr, foreach=False)
    restore(source, net, opt if args.resume else None)
    for step in range(start+1, args.steps+1):
        tick = time.monotonic()
        net.train()
        opt.zero_grad(set_to_none=True)
        lr = rate(step, plan)
        for group in opt.param_groups:
            group["lr"] = lr
        batches = []
        for micro in range(args.accumulate):
            offset = (step-1)*count + micro*stride + rt.rank*args.batch
            ids = [sample(offset+i, data.windows("train"), args.seed) for i in range(args.batch)]
            batches.append(data.batch("train", ids, rt.device))
        targets = rt.sum(sum((y != -100).sum() for _, y in batches)).item()
        total = torch.zeros((), device=rt.device)
        for x, y in batches:
            with rt.precision():
                scores = net(x).flatten(0, 1)
                loss = F.cross_entropy(scores.float(), y.flatten(), ignore_index=-100,
                                       reduction="sum")
            # FSDP averages gradients across ranks. Weight by all supervised tokens.
            (loss * (rt.world / targets)).backward()
            total += loss.detach()
            del scores, loss
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False)
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        if not torch.isfinite(norm).item():
            raise FloatingPointError(f"Non-finite gradient at {step}")
        opt.step()
        mean = rt.sum(total).item()/targets
        tokens_seen += targets
        rt.emit(dict(step=step, loss=mean, grad_norm=norm.item(), lr=lr,
                     tokens_seen=tokens_seen, tokens_s=targets/(time.monotonic()-tick)), log)
        if step % args.interval == 0 or step == args.steps:
            save(rt, args.run, net, opt, dict(config=asdict(base.cfg), dataset=base.id,
                 plan=plan, step=step, cursor=step*count, tokens_seen=tokens_seen,
                 parent=str(source)))
            result = evaluate(rt, net, data, "validation", args.eval_examples)
            rt.emit(dict(result, step=step), log)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", type=Path)
    src.add_argument("--resume", type=Path)
    for key in ("train", "valid", "run"):
        p.add_argument("--"+key, type=Path, required=True)
    for key, default in dict(steps=100, warmup=5, batch=1, accumulate=4,
                             interval=25, eval_examples=64).items():
        p.add_argument("--"+key.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (min(args.steps, args.batch, args.accumulate, args.interval, args.eval_examples) < 1
            or not 0 <= args.warmup < args.steps or not 0 < args.lr < 1):
        p.error("Use positive counts, warmup below steps and 0 < lr < 1")
    with session(args) as (rt, base):
        run(args, rt, base)


if __name__ == "__main__":
    main()

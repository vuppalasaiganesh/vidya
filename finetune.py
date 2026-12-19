"""Full-parameter supervised instruction tuning with assistant-only targets."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from corpus import sample
from dialogue import encode_turns, turns
from model import param_groups
from evaluate import evaluate
from pretrain import rate
from runtime import common, read_metadata, restore, save, session

TEMPLATE = "vidya-dialogue-v1"


def encode(messages, tok, context, tools=None):
    """Training row with loss only on assistant turns, including their tool calls."""
    segments = turns(messages, tools, final="assistant")
    ids, owners = encode_turns(segments, tok)
    if len(ids) > context + 1:
        raise ValueError("Must finish with assistant and fit model context")
    labels = [t if own else -100 for t, own in zip(ids, owners)]
    prompts = [hashlib.sha256(" ".join(m["content"].split()).encode()).digest()
               for m in messages if m.get("role") == "user"]
    return torch.tensor([ids[:-1], labels[1:]], dtype=torch.int32), prompts


@contextmanager
def neftune_hook(net, alpha):
    """Add NEFTune uniform noise to token embeddings during training (zero inference cost)."""
    if not alpha or float(alpha) <= 0.0:
        yield
        return
    scale = float(alpha)

    def _add_noise(_mod, _inp, out):
        if not net.training or out.ndim < 3:
            return out
        mag = scale / math.sqrt(max(1, out.size(1) * out.size(2)))
        return out + torch.empty_like(out).uniform_(-1.0, 1.0) * mag

    handle = net.tokens.register_forward_hook(_add_noise)
    try:
        yield
    finally:
        handle.remove()


def pack_dialogues(rows, context):
    """Pack short encoded [2, L] dialogue tensors into dense <= context bins (Best-Fit-Decreasing)."""
    bins = []
    lengths = []
    for row in sorted(rows, key=lambda r: int(r.size(1)), reverse=True):
        rlen = int(row.size(1))
        if rlen > context:
            raise ValueError("Dialogue row exceeds model context")
        best_idx = -1
        best_rem = context + 1
        for idx, cur in enumerate(lengths):
            rem = context - cur - rlen
            if 0 <= rem < best_rem:
                best_rem = rem
                best_idx = idx
        if best_idx >= 0:
            bins[best_idx].append(row)
            lengths[best_idx] += rlen
        else:
            bins.append([row])
            lengths.append(rlen)
    packed = []
    for group in bins:
        if len(group) == 1:
            packed.append(group[0])
        else:
            parts = []
            for pos, row in enumerate(group):
                r = row.clone()
                if pos > 0:
                    # Never supervise predicting the first token of a new dialogue from the prior dialogue.
                    r[1, 0] = -100
                parts.append(r)
            packed.append(torch.cat(parts, dim=1))
    return packed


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
                        item = json.loads(raw)
                        row, prompts = encode(item["messages"], tok, self.cfg.context, item.get("tools"))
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
        # Round up to a multiple of 64 so the device sees a handful of shapes;
        # one shape per batch makes the MPS allocator cache grow without bound.
        longest = max(row.size(1) for row in rows)
        length = min(-(-longest // 64) * 64, max(self.cfg.context, longest))
        x = torch.zeros((len(rows), length), dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, row in enumerate(rows):
            x[i, :row.size(1)], y[i, :row.size(1)] = row[0], row[1]
        return x.to(device), y.to(device)


def run(args, rt, base):
    data = Dialogues(base, {"train": args.train, "validation": args.valid})
    if getattr(args, "pack", False):
        data.rows["train"] = pack_dialogues(data.rows["train"], base.cfg.context)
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
    neftune = float(getattr(args, "neftune", 0.0) or 0.0)
    if neftune > 0.0:
        plan["neftune"] = neftune
    if getattr(args, "pack", False):
        plan["pack"] = True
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
    net.recompute = not args.no_recompute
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
        with neftune_hook(net, neftune):
            for x, y in batches:
                with rt.precision():
                    logits, balance = net(x, return_aux=True)
                    scores = logits.flatten(0, 1)
                    loss = F.cross_entropy(scores.float(), y.flatten(), ignore_index=-100,
                                           reduction="sum")
                # FSDP averages gradients across ranks. Weight by all supervised tokens.
                rt.backward(loss * (rt.world / targets) + 0.01*balance/args.accumulate)
                total += loss.detach()
                del logits, scores, loss
        try:
            norm = rt.step(net, opt)
        except FloatingPointError as exc:
            raise FloatingPointError(f"Non-finite gradient at {step}") from exc
        mean = rt.sum(total).item()/targets
        tokens_seen += targets
        rt.emit(dict(step=step, loss=mean, grad_norm=norm, lr=lr,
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
    p.add_argument("--neftune", type=float, default=0.0, help="NEFTune embedding noise alpha (e.g. 5.0)")
    p.add_argument("--pack", action="store_true", help="Pack short dialogues into dense context bins")
    args = p.parse_args()
    if (min(args.steps, args.batch, args.accumulate, args.interval, args.eval_examples) < 1
            or not 0 <= args.warmup < args.steps or not 0 < args.lr < 1):
        p.error("Use positive counts, warmup below steps and 0 < lr < 1")
    with session(args) as (rt, base):
        run(args, rt, base)


if __name__ == "__main__":
    main()

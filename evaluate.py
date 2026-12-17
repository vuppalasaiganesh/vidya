"""Corpus-level, token-weighted language modeling metrics."""
import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from runtime import common, session, read_metadata, restore


@torch.no_grad()
def evaluate(rt, net, data, split, limit):
    net.eval()
    available = data.windows(split)
    count = min(available, limit) if limit else available
    # MPS has no float64; window counts there are small enough for float32 sums.
    totals = torch.zeros(3, device=rt.device,
                         dtype=torch.float32 if rt.device.type == "mps" else torch.float64)
    # All ranks enter the same number of FSDP forward calls. Mask dummy rows.
    for start in range(0, count, rt.world):
        idx = start + rt.rank
        x, y = data.batch(split, [idx if idx < count else 0], rt.device)
        with rt.precision():
            scores = net(x).flatten(0, 1)
            target = y.flatten()
            nll = F.cross_entropy(scores.float(), target, reduction="sum")
        if idx < count:
            totals[0] += nll
            totals[1] += (scores.argmax(-1) == target).sum()
            totals[2] += (target != -100).sum()
    nll, correct, tokens = rt.sum(totals).tolist()
    loss = nll / tokens
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite evaluation loss")
    return dict(split=split, dataset=data.id, windows=count, tokens=int(tokens),
                loss_nats=loss, perplexity=math.exp(loss) if loss < 709 else None,
                accuracy=correct/tokens, available_windows=available)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--windows", type=int, default=0, help="0 evaluates all complete windows")
    p.add_argument("--report", type=Path, help="Append one JSON line to this path")
    args = p.parse_args()
    if args.windows < 0:
        p.error("Window count must be nonnegative")
    with session(args) as (rt, data):
        info = read_metadata(args.checkpoint, data)
        net = rt.build(data, info["plan"]["seed"])
        restore(args.checkpoint, net)
        result = evaluate(rt, net, data, args.split, args.windows)
        rt.emit(dict(result, checkpoint=str(args.checkpoint), step=info["step"]), args.report)


if __name__ == "__main__":
    main()

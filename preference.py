"""Preference optimization for Vidya (DPO and ORPO).

Trains on pairwise preference data (chosen vs rejected) after SFT.
Works with the existing Vidya model and checkpoint format.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from model import param_groups
from runtime import common, session, save, read_metadata, restore


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    """Direct Preference Optimization loss."""
    pi_logratios = policy_chosen - policy_rejected
    ref_logratios = ref_chosen - ref_rejected
    logits = beta * (pi_logratios - ref_logratios)
    return -F.logsigmoid(logits).mean()


def orpo_loss(policy_chosen, policy_rejected, beta=0.1):
    """Odds Ratio Preference Optimization (no reference model needed)."""
    log_odds = (policy_chosen - policy_rejected) - math.log(beta)
    return -F.logsigmoid(log_odds).mean()


def sequence_logprob(logits, labels):
    """Average log-prob of the sequence (assistant tokens only, ignore prompt)."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                           shift_labels.view(-1), reduction="none")
    # Mask prompt tokens if they are marked with -100
    mask = shift_labels.view(-1) != -100
    return -(loss * mask).sum() / mask.sum().clamp_min(1)


def train_preference(args, rt, data):
    plan = {k: getattr(args, k) for k in
            ("seed", "steps", "lr", "beta", "method", "batch", "accumulate")}
    plan["world"] = rt.world
    start = 0
    if args.resume:
        previous = read_metadata(args.resume, data)
        if previous["plan"] != plan:
            raise ValueError("Resume requires identical plan")
        start = previous["step"]
    net = rt.build(data, args.seed)
    opt = torch.optim.AdamW(param_groups(net, 0.01), lr=args.lr, betas=(0.9, 0.95))
    if args.resume:
        restore(args.resume, net, opt)

    # Optional frozen reference model for DPO
    ref = None
    if args.method == "dpo" and args.ref:
        ref = rt.build(data, args.seed)
        restore(args.ref, ref, None)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)

    log = args.run / "metrics.jsonl"
    rt.emit(dict(plan=plan, start=start), log)

    for step in range(start + 1, args.steps + 1):
        tick = time.monotonic()
        net.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.accumulate):
            # Expect data to yield (prompt_ids, chosen_ids, rejected_ids)
            prompt, chosen, rejected = data.preference_batch(rt.device)
            with rt.precision():
                chosen_logits = net(torch.cat([prompt, chosen], 1))
                rejected_logits = net(torch.cat([prompt, rejected], 1))
                pol_c = sequence_logprob(chosen_logits, torch.cat([prompt, chosen], 1))
                pol_r = sequence_logprob(rejected_logits, torch.cat([prompt, rejected], 1))
                if args.method == "dpo" and ref is not None:
                    with torch.no_grad():
                        ref_c = sequence_logprob(ref(torch.cat([prompt, chosen], 1)),
                                                 torch.cat([prompt, chosen], 1))
                        ref_r = sequence_logprob(ref(torch.cat([prompt, rejected], 1)),
                                                 torch.cat([prompt, rejected], 1))
                    loss = dpo_loss(pol_c, pol_r, ref_c, ref_r, args.beta)
                else:
                    loss = orpo_loss(pol_c, pol_r, args.beta)
            rt.backward(loss / args.accumulate)
            total_loss += loss.item()
        norm = rt.step(net, opt)
        rt.emit(dict(step=step, loss=total_loss / args.accumulate,
                     grad_norm=norm, tokens_s=0), log)
        if step % args.save_every == 0 or step == args.steps:
            save(rt, args.run, net, opt, dict(config=asdict(data.cfg),
                 step=step, plan=plan, method=args.method))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--ref", type=Path, help="Reference checkpoint for DPO")
    p.add_argument("--method", choices=["dpo", "orpo"], default="orpo")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    with session(args) as (rt, data):
        train_preference(args, rt, data)


if __name__ == "__main__":
    main()

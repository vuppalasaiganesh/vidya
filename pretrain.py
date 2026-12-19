"""Deterministic next-token pretraining with a global sample cursor."""
import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from corpus import sample
from evaluate import evaluate
from model import param_groups
from runtime import common, session, save, read_metadata, restore


def rate(step, plan):
    warm, total = plan["warmup"], plan["steps"]
    if warm > 0 and step <= warm:
        return plan["lr"] * step / warm
    span = max(1, total - warm)
    if plan.get("schedule", "cosine") == "wsd":
        decay_ratio = float(plan.get("decay_ratio", 0.2))
        decay_steps = max(1, int(round(span * decay_ratio)))
        decay_start = total - decay_steps
        if step <= decay_start:
            return float(plan["lr"])
        d_phase = min(1.0, max(0.0, (step - decay_start) / float(decay_steps)))
        return plan["lr"] * (0.55 + 0.45 * math.cos(math.pi * d_phase))
    phase = (step - warm) / span
    return plan["lr"] * (0.55 + 0.45*math.cos(math.pi*phase))


def train(args, rt, data):
    plan = {key: getattr(args, key) for key in
            ("seed", "steps", "warmup", "lr", "batch", "accumulate", "z_loss")}
    if getattr(args, "schedule", "cosine") != "cosine":
        plan["schedule"] = args.schedule
    plan["world"] = rt.world
    batch = args.batch * rt.world
    per_step = batch * args.accumulate
    n = data.windows("train")
    if n < per_step:
        raise ValueError("Supply at least one global batch of training windows")
    start = 0
    if args.resume:
        previous = read_metadata(args.resume, data)
        if previous["plan"] != plan:
            raise ValueError("Resume with the same schedule, seed, world and batch settings")
        start = previous["step"]
        if previous["cursor"] != start * per_step:
            raise ValueError("Invalid checkpoint sample cursor")
    until = getattr(args, "until_step", None)
    if until is None:
        until = args.steps
    if not start < until <= args.steps:
        raise ValueError("Session end must follow the checkpoint and fit the training schedule")
    if not rt.rank:
        args.run.mkdir(parents=True, exist_ok=False)
    rt.barrier()
    log = args.run / "metrics.jsonl"
    rt.emit(dict(plan=plan, dataset=data.id, start=start, profile=data.name,
                 torch_version=torch.__version__, tokens_per_step=per_step*data.cfg.context), log)
    net = rt.build(data, args.seed)
    net.recompute = not args.no_recompute
    opt = torch.optim.AdamW(param_groups(net, 0.1), lr=args.lr, betas=(0.9, 0.95),
                            foreach=False)
    if args.resume:
        restore(args.resume, net, opt)
    began, budget = time.monotonic(), args.stop_after_minutes * 60
    for step in range(start+1, until+1):
        tick = time.monotonic()
        net.train()
        opt.zero_grad(set_to_none=True)
        lr = rate(step, plan)
        for group in opt.param_groups:
            group["lr"] = lr
        value = torch.zeros((), device=rt.device)
        for micro in range(args.accumulate):
            offset = (step-1)*per_step + micro*batch + rt.rank*args.batch
            indices = [sample(offset+i, n, args.seed) for i in range(args.batch)]
            x, y = data.batch("train", indices, rt.device)
            with rt.precision():
                logits, balance = net(x, return_aux=True)
                flat = logits.flatten(0, 1)
                loss = F.cross_entropy(flat, y.reshape(-1))
                # z-loss keeps the softmax normalizer near 1 and prevents logit drift.
                objective = loss + 0.01*balance + args.z_loss * flat.float().logsumexp(-1).square().mean()
            rt.backward(objective / args.accumulate)
            value += loss.detach() / args.accumulate
            del logits, flat, loss, objective
        try:
            norm = rt.step(net, opt)
        except FloatingPointError as exc:
            raise FloatingPointError(f"Non-finite gradient at {step}") from exc
        mean = rt.sum(value).item()/rt.world
        tokens = per_step * data.cfg.context
        rt.emit(dict(step=step, loss=mean, grad_norm=norm, lr=lr,
                     tokens_seen=step*tokens, tokens_s=tokens/(time.monotonic()-tick)), log)
        out_of_time = bool(budget and time.monotonic() - began >= budget)
        if budget and rt.world > 1:
            # Every rank must enter the same collective checkpoint calls.
            out_of_time = bool(rt.sum(torch.tensor(int(out_of_time), device=rt.device)).item())
        if step % args.save_every == 0 or step == until or out_of_time:
            save(rt, args.run, net, opt, dict(config=asdict(data.cfg), dataset=data.id,
                 step=step, cursor=step*per_step, plan=plan))
        if not getattr(args, "external_eval", False) and (step % args.eval_every == 0 or step == args.steps):
            metrics = evaluate(rt, net, data, "validation", args.eval_windows)
            rt.emit(dict(metrics, step=step), log)
        if out_of_time and step < args.steps:
            rt.emit(dict(stopped="time budget", step=step,
                         resume=str(args.run / f"step-{step:09d}")), log)
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--run", required=True, type=Path, help="New directory, even on resume")
    p.add_argument("--resume", type=Path)
    p.add_argument("--until-step", type=int, help="End this session without changing the global LR plan")
    p.add_argument("--external-eval", action="store_true", help="Queue validation on a separate worker")
    for name, default in dict(steps=500, batch=1, accumulate=4, warmup=25,
                              save_every=100, eval_every=100, eval_windows=32).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine",
                   help="Learning-rate schedule: cosine or warmup-stable-decay (wsd)")
    p.add_argument("--z-loss", type=float, default=1e-4, help="Auxiliary log-partition penalty")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stop-after-minutes", type=float, default=0,
                   help="Save and exit cleanly after this long, to resume in the next session")
    args = p.parse_args()
    if min(args.steps, args.batch, args.accumulate, args.save_every, args.eval_every,
           args.eval_windows) < 1 or not 0 <= args.warmup < args.steps:
        p.error("Use positive counts and 0 <= warmup < steps")
    if not 0 <= args.z_loss < 1:
        p.error("Use a z-loss weight between 0 and 1")
    if not 0 < args.lr < 1:
        p.error("Use a learning rate between 0 and 1")
    if args.stop_after_minutes < 0:
        p.error("Use a non-negative time budget")
    with session(args) as (rt, data):
        train(args, rt, data)


if __name__ == "__main__":
    main()

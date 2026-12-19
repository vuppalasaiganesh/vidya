"""On-policy REINFORCE with a leave-one-out baseline for short, verifiable answers."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import re
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from corpus import sample
from inference import prompt_ids
from runtime import common, session, restore, save, read_metadata


def normalize(text):
    return " ".join(text.casefold().split())


def reward(text, answers, metric):
    from boost import final_answer, normalize as norm_math, split_thinking
    visible = split_thinking(text)[1] or text or ""
    if metric == "math":
        pred = final_answer(text)
        if pred is None:
            return 0.0
        targets = {norm_math(a) for a in answers}
        return 1.0 if pred in targets else 0.0
    text = normalize(visible)
    if metric == "steps":
        # A lucky final guess earns nothing if the first intermediate result is wrong.
        if not re.fullmatch(r"-?[0-9]+(?:, *-?[0-9]+)*", text):
            return 0.0
        actual = text.replace(" ", "").split(",")
        best = 0.
        for answer in answers:
            target = answer.replace(" ", "").split(",")
            if len(actual) > len(target):
                continue
            correct = 0
            for predicted, expected in zip(actual, target):
                if predicted != expected:
                    break
                correct += 1
            best = max(best, (correct / len(target))**2)
        return best
    if metric == "words":
        words = re.findall(r"[^\W_]+", text)
        hits = len(set(words) & answers) / len(answers)
        return hits * min(1., len(words)/20) * min(1., 2*len(set(words))/max(1,len(words)))
    if text in answers:
        return 1.0
    if metric == "exact":
        return 0.0
    tokens = Counter(text.split())
    return max(2*sum((tokens & Counter(a.split())).values()) /
               (sum(tokens.values()) + len(a.split())) for a in answers)


def advantages(scores, std_norm=False):
    if scores.numel() < 2:
        raise ValueError("At least two completions are required")
    if std_norm:
        centered = scores - scores.mean()
        std = scores.std(unbiased=False)
        if float(std) < 1e-8:
            return torch.zeros_like(scores)
        return centered / (std + 1e-6)
    return scores - (scores.sum()-scores)/(scores.numel()-1)


def examples(path, tok, context, length):
    raw = path.read_bytes()
    rows = []
    for number, line in enumerate(raw.decode("utf8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        answers = entry.get("answers")
        if (not isinstance(answers, list) or not answers or
                any(not isinstance(a, str) or not a.strip() for a in answers)):
            raise ValueError(f"Expected nonempty answer strings on line {number}")
        ids = prompt_ids([dict(role="user", content=entry["prompt"])], tok)
        if len(ids)+length > context:
            raise ValueError(f"Prompt plus rollout exceeds context on line {number}")
        rows.append((ids, {normalize(a) for a in answers}))
    if not rows:
        raise ValueError("Empty reward dataset")
    return rows, hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def rollout(net, rt, prompt, eos, plan, seed):
    net.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq = torch.tensor(prompt, device=rt.device).expand(plan["group"], -1)
    active = torch.ones(plan["group"], dtype=torch.bool, device=rt.device)
    masks = []
    cache = {}
    use_cache = True
    # Every rank executes identical forward counts even if all its samples end.
    for step_idx in range(plan["length"]):
        with rt.precision():
            if use_cache:
                try:
                    inp = seq if step_idx == 0 else seq[:, -1:]
                    pos = 0 if step_idx == 0 else len(prompt) + step_idx - 1
                    logits = net(inp, last_only=True, cache=cache, pos=pos)[:, -1].float()
                except TypeError:
                    use_cache = False
                    logits = net(seq, last_only=True)[:, -1].float()
            else:
                logits = net(seq, last_only=True)[:, -1].float()
        probs = F.softmax(logits/plan["temperature"], -1)
        token = torch.multinomial(probs.cpu(), 1, generator=gen).squeeze(1).to(rt.device)
        token = torch.where(active, token, eos)
        masks.append(active)
        active = active & (token != eos)
        seq = torch.cat((seq, token[:, None]), dim=1)
    return seq, torch.stack(masks, dim=1)


def update(net, opt, rt, seq, mask, scores, plan):
    advantage = advantages(scores, std_norm=bool(plan.get("grpo", False)))
    signal = rt.sum((scores.max() != scores.min()).float()).item()
    opt.zero_grad(set_to_none=True)
    if not signal:
        return 0., False
    net.train()
    value = torch.zeros((), device=rt.device)
    length = plan["length"]
    entropy_coef = float(plan.get("entropy_coef", 0.0) or 0.0)
    # Recompute each trajectory with gradients, without retaining a whole group.
    for i in range(plan["group"]):
        with rt.precision():
            logits, balance = net(seq[i:i+1, :-1], return_aux=True)
            pred = logits[0, -length:].float()/plan["temperature"]
            nll = F.cross_entropy(pred, seq[i, -length:], reduction="none")
            loss = (nll*mask[i]).sum()*advantage[i]/plan["group"]
            if entropy_coef > 0.0:
                log_p = F.log_softmax(pred, dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)
                active_n = mask[i].float().sum().clamp_min(1.0)
                loss = loss - entropy_coef * (ent * mask[i]).sum() / (active_n * plan["group"])
        rt.backward(loss + 0.01*balance/plan["group"])
        value += loss.detach()
        del pred, logits, nll, loss
    try:
        rt.step(net, opt)
    except FloatingPointError as exc:
        raise FloatingPointError("Non-finite policy gradient") from exc
    return rt.sum(value).item()/rt.world, True


def train(args, rt, data):
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    rows, sha = examples(args.tasks, tok, data.cfg.context, args.length)
    if rt.world > 1:
        hashes = [None]*rt.world
        torch.distributed.all_gather_object(hashes, sha)
        if len(set(hashes)) != 1:
            raise ValueError("Reward dataset differs across ranks")
    plan = {k: getattr(args, k) for k in
            ("steps", "group", "length", "lr", "temperature", "metric", "seed")}
    if getattr(args, "grpo", False):
        plan["grpo"] = True
    if getattr(args, "entropy_coef", 0.0) > 0.0:
        plan["entropy_coef"] = float(args.entropy_coef)
    plan.update(world=rt.world, tasks=sha, stage="reinforce", template="vidya-dialogue-v1")
    parent = args.resume or args.base
    info = read_metadata(parent, data)
    if info["plan"].get("template") != plan["template"]:
        raise ValueError("Start from an instruction-tuned checkpoint")
    start = updates = 0
    if args.resume:
        if info["plan"] != plan:
            raise ValueError("Resume requires identical policy settings and tasks")
        start, updates = info["step"], info["updates"]
    if not rt.rank:
        args.run.mkdir(parents=True, exist_ok=False)
    rt.barrier()
    log = args.run/"metrics.jsonl"
    rt.emit(dict(plan=plan, profile=data.name, start=start, parent=str(parent)), log)
    net = rt.build(data, args.seed)
    net.recompute = not args.no_recompute
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0., foreach=False)
    restore(parent, net, opt if args.resume else None)
    for step in range(start+1, args.steps+1):
        index = (step-1)*rt.world + rt.rank
        prompt, keys = rows[sample(index, len(rows), args.seed)]
        seq, mask = rollout(net, rt, prompt, tok.token_to_id("<eos>"), plan,
                            args.seed + index)
        answers = tok.decode_batch(seq[:, len(prompt):].tolist(), skip_special_tokens=True)
        scores = torch.tensor([reward(a, keys, args.metric) for a in answers], device=rt.device)
        loss, changed = update(net, opt, rt, seq, mask, scores, plan)
        updates += int(changed)
        rt.emit(dict(step=step, loss=loss, updates=updates, lr=args.lr,
                     reward=rt.sum(scores.mean()).item()/rt.world), log)
        if updates and (step % args.interval == 0 or step == args.steps):
            save(rt, args.run, net, opt, dict(config=asdict(data.cfg), dataset=data.id,
                 plan=plan, step=step, updates=updates, parent=str(parent)))
    if not updates:
        raise RuntimeError("No reward variation. Policy unchanged. No checkpoint written.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", type=Path)
    src.add_argument("--resume", type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--metric", choices=["exact", "f1", "words", "steps", "math"], default="exact")
    p.add_argument("--grpo", action="store_true", help="Use GRPO group-std advantage normalization")
    p.add_argument("--entropy-coef", type=float, default=0.0, help="Optional entropy bonus weight")
    args = p.parse_args()
    if (args.group < 2 or min(args.steps, args.length, args.interval) < 1 or
            not 0 < args.lr < 1 or not 0.01 <= args.temperature <= 2):
        p.error("Check group size, positive counts, learning rate and temperature")
    with session(args) as (rt, data):
        train(args, rt, data)

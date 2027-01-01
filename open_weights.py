"""Grow Vidya from open weights: import a Qwen3 model, fine-tune adapters, export a bundle.

Qwen3 dense models (Apache-2.0) use the same architecture as Vidya (RoPE, GQA,
RMSNorm, SwiGLU, per-head QK-norm), so their weights load into model.Vidya
directly. Instead of updating all 8 billion parameters, LoRA trains small
low-rank adapters on the attention and MLP projections; with --four-bit the
frozen base is held in 4-bit NF4 (QLoRA), which fits a 16-24 GB laptop GPU.

    hf download Qwen/Qwen3-8B --local-dir ~/models/qwen3-8b
    python open_weights.py check --weights ~/models/qwen3-8b --profile qwen3-8b
    python open_weights.py adapt --weights ~/models/qwen3-8b --profile qwen3-8b \\
        --train data/train.jsonl --valid data/valid.jsonl --run runs/adapt-8b --four-bit
    python open_weights.py export --weights ~/models/qwen3-8b --profile qwen3-8b \\
        --adapter runs/adapt-8b/step-002000 --out exports/vidya-8b-int4 --precision int4

The exported bundle loads in inference.Engine, chat.py, agents.py and the MCP
server like any Vidya export. It remains a derivative of the base model: keep
its license and NOTICE, and say so when you share it.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch
from torch import nn
from torch.nn import functional as F

from corpus import digest
from model import OPEN, Vidya
import hybrid
from identity import identity

TARGETS = ("qkv", "out", "up", "down")
TEMPLATE = "vidya-dialogue-v1"
IM_END = "<|im_end|>"


def profiles():
    """Every importable profile: Qwen3 dense (model.OPEN) and Qwen3.5 hybrid."""
    return {**OPEN, **hybrid.PROFILES}


def is_hybrid(cfg):
    return isinstance(cfg, hybrid.Hybrid)


def architecture(cfg):
    return hybrid.HybridVidya if is_hybrid(cfg) else Vidya


def hf_config(folder, profile):
    """Check that a downloaded model matches the chosen profile exactly."""
    cfg = profiles()[profile]
    info = json.loads((folder / "config.json").read_text())
    if is_hybrid(cfg):
        wrong = hybrid.check_config(info, cfg)
        if wrong:
            raise ValueError(f"{folder} is not {profile}: " + ", ".join(f"{k} is {a}, expected {b}"
                                                                     for k, (a, b) in wrong.items()))
        from dataclasses import replace
        from tokenizers import Tokenizer
        text = hybrid.text_config(info)
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        size = tok.get_vocab_size() + (tok.token_to_id("<eos>") is None)
        return replace(cfg, vocab=size, tied=bool(text["tie_word_embeddings"]),
                       rope_theta=float((text.get("rope_parameters") or {}).get("rope_theta", cfg.rope_theta)),
                       norm_eps=float(text.get("rms_norm_eps", cfg.norm_eps)))
    head = info.get("head_dim", info["hidden_size"] // info["num_attention_heads"])
    rope = info.get("rope_parameters") or {}  # newer transformers nest RoPE settings here
    info.setdefault("rope_theta", rope.get("rope_theta"))
    scaling = info.get("rope_scaling") or (rope if rope.get("rope_type", "default") != "default" else None)
    expected = dict(hidden_size=cfg.width, num_hidden_layers=cfg.layers, num_attention_heads=cfg.heads,
                    num_key_value_heads=cfg.kv_heads, intermediate_size=cfg.hidden,
                    tie_word_embeddings=cfg.tied, rope_theta=cfg.rope_theta)
    wrong = {k: (info.get(k), v) for k, v in expected.items() if info.get(k) != v}
    if info.get("model_type") != "qwen3":
        wrong["model_type"] = (info.get("model_type"), "qwen3")
    if head != cfg.width // cfg.heads:
        wrong["head_dim"] = (head, cfg.width // cfg.heads)
    if scaling:
        wrong["rope_scaling"] = (scaling, None)
    if wrong:
        raise ValueError(f"{folder} is not {profile}: " + ", ".join(f"{k} is {a}, expected {b}"
                                                                 for k, (a, b) in wrong.items()))
    return cfg


def vidya_tokenizer(folder, cfg):
    """The base tokenizer plus Vidya's <eos> turn marker. Returns (tokenizer, eos id, im_end id)."""
    from tokenizers import AddedToken, Tokenizer
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if tok.token_to_id("<eos>") is None:
        tok.add_special_tokens([AddedToken("<eos>", special=True, normalized=False)])
    eos, im_end = tok.token_to_id("<eos>"), tok.token_to_id(IM_END)
    if tok.get_vocab_size() != cfg.vocab or eos != cfg.vocab - 1 or im_end is None:
        raise ValueError(f"Tokenizer has {tok.get_vocab_size()} tokens; this profile expects {cfg.vocab}.")
    return tok, eos, im_end


class Weights:
    """Lazy access to Hugging Face SafeTensors shards under Vidya parameter names."""
    def __init__(self, folder, cfg, im_end):
        self.folder, self.cfg, self.im_end = folder, cfg, im_end
        index = folder / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open
            with safe_open(folder / "model.safetensors", "pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.handles = {}
        # Whole Qwen3.5 checkpoints keep the text model under model.language_model.
        self.prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in self.where else "model."

    def raw(self, name):
        from safetensors import safe_open
        file = self.where[name]
        if file not in self.handles:
            self.handles[file] = safe_open(self.folder / file, "pt")
        return self.handles[file].get_tensor(name)

    def vocab_rows(self, name):
        table = self.raw(name)[: self.cfg.vocab - 1]
        # <eos> starts as the base model's end-of-turn token, so stopping works from step zero.
        return torch.cat((table, table[self.im_end: self.im_end + 1]))

    def get(self, name):
        if name == "tokens.weight":
            return self.vocab_rows(self.prefix + "embed_tokens.weight")
        if name == "head.weight":
            return self.vocab_rows("lm_head.weight")
        if is_hybrid(self.cfg):
            return hybrid.from_hf(name, self.raw, self.cfg, self.prefix)
        if name == "norm.weight":
            return self.raw("model.norm.weight")
        _, i, rest = name.split(".", 2)
        p = f"model.layers.{i}."
        if rest == "qkv.weight":
            return torch.cat([self.raw(p + f"self_attn.{x}_proj.weight") for x in "qkv"])
        if rest == "up.weight":
            return torch.cat([self.raw(p + f"mlp.{x}_proj.weight") for x in ("gate", "up")])
        simple = {"out.weight": "self_attn.o_proj.weight", "down.weight": "mlp.down_proj.weight",
                  "norm1.weight": "input_layernorm.weight", "norm2.weight": "post_attention_layernorm.weight",
                  "q_norm.weight": "self_attn.q_norm.weight", "k_norm.weight": "self_attn.k_norm.weight"}
        return self.raw(p + simple[rest])


def load_model(folder, profile, device, dtype):
    cfg = hf_config(folder, profile)
    tok, eos, im_end = vidya_tokenizer(folder, cfg)
    source = Weights(folder, cfg, im_end)
    with torch.device("meta"):
        net = architecture(cfg)(cfg).to(dtype)  # allocate in the target dtype: float32 would need 33 GB for 8B
    net.to_empty(device="cpu")  # RoPE tables are built in float64, which some GPUs lack
    with torch.no_grad():
        for name, param in net.named_parameters():
            value = source.get(name)
            if value.shape != param.shape:
                raise ValueError(f"{name}: {tuple(value.shape)} does not fit {tuple(param.shape)}")
            param.copy_(value.to(dtype))
    net.reset_rope()
    return net.to(device=device, dtype=dtype), tok, eos


class LoRA(nn.Module):
    """y = base(x) + scale * B(A(dropout(x))), with optional rsLoRA scaling and DoRA magnitude."""
    def __init__(self, base, rank, alpha, dropout=0.05, *, rslora=False, dora=False):
        super().__init__()
        self.base = base
        self.rank = rank
        self.rslora = bool(rslora)
        self.dora = bool(dora)
        self.scale = alpha / (math.sqrt(rank) if self.rslora else rank)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        if self.dora:
            if not hasattr(base, "weight") or base.weight.ndim != 2:
                raise ValueError("DoRA requires a standard 2D linear weight (disable --four-bit).")
            self.m = nn.Parameter(base.weight.detach().float().norm(p=2, dim=1))
        else:
            self.m = None

    def forward(self, x):
        delta = F.linear(F.linear(self.drop(x).to(self.a.dtype), self.a), self.b) * self.scale
        out = self.base(x) + delta.to(x.dtype)
        if self.dora:
            full_w = self.base.weight.detach().float() + self.scale * (self.b.float() @ self.a.float())
            denom = full_w.norm(p=2, dim=1).clamp_min(1e-8)
            ratio = (self.m.float() / denom).to(out.dtype)
            return out * ratio
        return out

    def merged(self):
        return self.scale * (self.b.float() @ self.a.float())

    def merged_weight(self, base_weight=None):
        w0 = self.base.weight.detach().float() if base_weight is None else base_weight.float()
        w = w0 + self.merged()
        if self.dora:
            denom = w.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
            return w * (self.m.detach().float().unsqueeze(1) / denom)
        return w


def four_bit(net):
    """Hold frozen block projections in NF4 (QLoRA). Needs CUDA and bitsandbytes."""
    import bitsandbytes as bnb
    for block in net.blocks:
        for name in TARGETS:
            old = getattr(block, name)
            new = bnb.nn.Linear4bit(old.in_features, old.out_features, bias=False,
                                    compute_dtype=torch.bfloat16, quant_type="nf4")
            new.weight = bnb.nn.Params4bit(old.weight.data.cpu(), requires_grad=False, quant_type="nf4")
            setattr(block, name, new.cuda())
    torch.cuda.empty_cache()


def inject(net, rank, alpha, dropout=0.05, *, rslora=False, dora=False):
    for p in net.parameters():
        p.requires_grad_(False)
    layers = {}
    for i, block in enumerate(net.blocks):
        for name in TARGETS:
            base = getattr(block, name)
            lora = LoRA(base, rank, alpha, dropout, rslora=rslora, dora=dora).to(base.weight.device)
            setattr(block, name, lora)
            layers[f"blocks.{i}.{name}"] = lora
    return layers


def adapter_state(layers):
    out = {}
    for key, lora in layers.items():
        out[key + ".a"] = lora.a.detach().float().cpu().contiguous()
        out[key + ".b"] = lora.b.detach().float().cpu().contiguous()
        if lora.m is not None:
            out[key + ".m"] = lora.m.detach().float().cpu().contiguous()
    return out


def save_adapter(folder, layers, meta, opt=None):
    from safetensors.torch import save_file
    stage = folder.with_name(folder.name + ".partial")
    stage.mkdir(parents=True, exist_ok=True)
    save_file(adapter_state(layers), str(stage / "adapter.safetensors"))
    if opt is not None:
        torch.save(opt.state_dict(), stage / "optimizer.pt")
    (stage / "adapter.json").write_text(json.dumps(meta, indent=2))
    if folder.exists():
        shutil.rmtree(folder)
    stage.rename(folder)


def load_adapter(folder, layers):
    from safetensors.torch import load_file
    state = load_file(str(folder / "adapter.safetensors"))
    if set(state) != set(adapter_state(layers)):
        raise ValueError("Adapter does not match this model and rank.")
    with torch.no_grad():
        for key, lora in layers.items():
            lora.a.copy_(state[key + ".a"])
            lora.b.copy_(state[key + ".b"])
            if lora.m is not None:
                lora.m.copy_(state[key + ".m"])
    return json.loads((folder / "adapter.json").read_text())


def read_rows(path, tok, context):
    from finetune import encode
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            try:
                rows.append(encode(item["messages"], tok, context, item.get("tools"))[0])
            except ValueError:
                continue  # too long for the chosen context
    if not rows:
        raise ValueError(f"No usable dialogues in {path}")
    return rows


def batch(rows, device):
    width = max(r.shape[1] for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : r.shape[1]], labels[i, : r.shape[1]] = r[0], r[1]
    return ids.to(device), labels.to(device)


def loss_of(net, ids, labels):
    logits = net(ids)
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)


def latest(run):
    found = sorted(run.glob("step-*/adapter.json"))
    return found[-1].parent if found else None


def training_model(weights, profile, use_four_bit):
    """Base model on the best device, optionally with an NF4 base (QLoRA)."""
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16 if cuda else torch.float32
    if use_four_bit and not cuda:
        raise SystemExit("--four-bit needs an NVIDIA GPU and bitsandbytes.")
    net, tok, _ = load_model(weights, profile, "cpu" if use_four_bit else device, dtype)
    if use_four_bit:
        net.tokens.cuda(), net.norm.cuda()
        if not net.c.tied:
            net.head.cuda()
        for block in net.blocks:  # norms and, for hybrid blocks, the small DeltaNet parts
            for name, part in block.named_children():
                if name not in TARGETS:
                    part.cuda()
        four_bit(net)
        net.reset_rope()
    return net, tok, device, dtype


def adapt(args):
    net, tok, device, dtype = training_model(args.weights, args.profile, args.four_bit)
    rslora = bool(getattr(args, "rslora", False))
    dora = bool(getattr(args, "dora", False))
    neftune = float(getattr(args, "neftune", 0.0) or 0.0)
    layers = inject(net, args.rank, args.alpha, rslora=rslora, dora=dora)
    net.recompute = True
    context = min(args.context, net.c.context)
    train, valid = read_rows(args.train, tok, context), read_rows(args.valid, tok, context)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    plan = dict(profile=args.profile, rank=args.rank, alpha=args.alpha, lr=args.lr, steps=args.steps,
                batch=args.batch, accumulate=args.accumulate, context=context, seed=args.seed,
                four_bit=args.four_bit, base=hashlib.sha256((args.weights / "config.json").read_bytes()).hexdigest(),
                train=digest(args.train), template=TEMPLATE)
    if rslora:
        plan["rslora"] = True
    if dora:
        plan["dora"] = True
    if neftune > 0.0:
        plan["neftune"] = neftune
    start = 0
    resume = latest(args.run)
    if resume:
        meta = load_adapter(resume, layers)
        if meta["plan"] != plan:
            raise SystemExit(f"{resume} was trained with different settings; use a new --run folder.")
        opt.load_state_dict(torch.load(resume / "optimizer.pt", weights_only=True))
        start = meta["step"]
        print(f"Resuming from {resume} at step {start}", flush=True)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    trainable = sum(p.numel() for p in params)
    print(f"{args.profile}: training {trainable / 1e6:.1f}M adapter parameters on {len(train)} dialogues "
          f"({device}, {dtype}{', 4-bit base' if args.four_bit else ''})", flush=True)
    began = time.time()
    for step in range(start + 1, args.steps + 1):
        rng = random.Random(f"{args.seed}/{step}")
        lr = args.lr * min(1, step / max(1, args.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in opt.param_groups:
            group["lr"] = lr
        net.train()
        total = 0.0
        micro_batches = [batch(rng.sample(train, min(args.batch, len(train))), device) for _ in range(args.accumulate)]
        total_targets = max(1, sum(int((lbl != -100).sum().item()) for _, lbl in micro_batches))
        from finetune import neftune_hook
        with neftune_hook(net, neftune):
            for ids, labels in micro_batches:
                with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                    logits = net(ids)
                    loss_sum = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                               ignore_index=-100, reduction="sum")
                    loss = loss_sum / float(total_targets)
                (scaler.scale(loss) if scaler else loss).backward()
                total += loss.item()
                del logits, loss_sum, loss
        if scaler:
            scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        opt.zero_grad(set_to_none=True)
        out = dict(step=step, loss=round(total, 4), lr=lr, grad_norm=round(norm.item(), 3))
        timeout = args.stop_after_minutes and time.time() - began > args.stop_after_minutes * 60
        if step % args.eval_every == 0 or step == args.steps or timeout:
            net.eval()
            with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                sample = valid[: args.eval_rows]
                out["valid_loss"] = round(sum(loss_of(net, *batch([r], device)).item() for r in sample) / len(sample), 4)
            save_adapter(args.run / f"step-{step:06d}", layers, dict(step=step, plan=plan, valid=out["valid_loss"]), opt)
        print(json.dumps(out), flush=True)
        if timeout:
            print(json.dumps(dict(stopped="time budget", step=step)), flush=True)
            break


def prefer(args):
    """DPO or ORPO on chosen/rejected pairs, continuing from a fine-tuned adapter."""
    import preference as pf
    start_meta = json.loads((args.adapter / "adapter.json").read_text())
    base = start_meta["plan"]
    if base["profile"] != args.profile:
        raise SystemExit("The adapter was trained for a different profile.")
    net, tok, device, dtype = training_model(args.weights, args.profile, args.four_bit)
    layers = inject(net, base["rank"], base["alpha"], rslora=base.get("rslora", False), dora=base.get("dora", False))
    load_adapter(args.adapter, layers)
    net.recompute = True
    context = min(args.context, net.c.context)
    rows = {"train": [], "valid": []}
    skipped = 0
    for line in args.pairs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        try:
            rows[pf.split_of(item)].append(pf.encode_pair(item, tok, context))
        except ValueError:
            skipped += 1
    if not rows["train"]:
        raise SystemExit(f"No usable pairs in {args.pairs}")
    if not rows["valid"]:
        rows["valid"] = rows["train"][-max(1, len(rows["train"]) // 20):]
    plan = {k: base[k] for k in ("profile", "rank", "alpha", "base", "template") if k in base}
    plan.update({k: True for k in ("rslora", "dora") if base.get(k)})
    plan.update(method=args.method, beta=args.beta, lr=args.lr, steps=args.steps, accumulate=args.accumulate,
                context=context, seed=args.seed, four_bit=args.four_bit, pairs=digest(args.pairs),
                start=hashlib.sha256((args.adapter / "adapter.safetensors").read_bytes()).hexdigest())
    args.run.mkdir(parents=True, exist_ok=True)

    def logprobs(pair):
        c, cn = pf.reply_logprob(net, pair[0], device)
        r, rn = pf.reply_logprob(net, pair[1], device)
        return c, cn, r, rn

    reference = {}
    if args.method == "dpo":  # the starting adapter, scored once and cached
        cache = args.run / "reference.json"
        saved = json.loads(cache.read_text()) if cache.exists() else {}
        if saved.get("plan") == plan:
            reference = {k: [tuple(v) for v in vs] for k, vs in saved["values"].items()}
        else:
            net.eval()
            with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                for split, pairs in rows.items():
                    reference[split] = [(float(c), float(r)) for c, _, r, _ in map(logprobs, pairs)]
            cache.write_text(json.dumps(dict(plan=plan, values=reference)))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    start = 0
    resume = latest(args.run)
    if resume:
        meta = load_adapter(resume, layers)
        if meta["plan"] != plan:
            raise SystemExit(f"{resume} was trained with different settings; use a new --run folder.")
        opt.load_state_dict(torch.load(resume / "optimizer.pt", weights_only=True))
        start = meta["step"]
        print(f"Resuming from {resume} at step {start}", flush=True)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    print(f"{args.method.upper()} on {len(rows['train'])} pairs ({len(rows['valid'])} held out, "
          f"{skipped} skipped) from {args.adapter}", flush=True)

    def evaluate():
        net.eval()
        margins = []
        with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            for i, pair in enumerate(rows["valid"][: args.eval_rows]):
                ref = reference["valid"][i] if reference else None
                margins.append(pf.reward_margin(args.method, args.beta, logprobs(pair), ref))
        return dict(valid_accuracy=round(sum(m > 0 for m in margins) / len(margins), 4),
                    valid_margin=round(sum(margins) / len(margins), 4))

    began = time.time()
    for step in range(start + 1, args.steps + 1):
        rng = random.Random(f"{args.seed}/{step}")
        lr = args.lr * min(1, step / max(1, args.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in opt.param_groups:
            group["lr"] = lr
        net.train()
        total = 0.0
        for i in rng.sample(range(len(rows["train"])), min(args.accumulate, len(rows["train"]))):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                ref = reference["train"][i] if reference else None
                loss = pf.pair_loss(args.method, args.beta, logprobs(rows["train"][i]), ref) / args.accumulate
            (scaler.scale(loss) if scaler else loss).backward()
            total += loss.item()
        if scaler:
            scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        opt.zero_grad(set_to_none=True)
        out = dict(step=step, loss=round(total, 4), lr=lr, grad_norm=round(norm.item(), 3))
        timeout = args.stop_after_minutes and time.time() - began > args.stop_after_minutes * 60
        if step % args.eval_every == 0 or step == args.steps or timeout:
            out.update(evaluate())
            save_adapter(args.run / f"step-{step:06d}", layers,
                         dict(step=step, plan=plan, valid=out["valid_accuracy"]), opt)
        print(json.dumps(out), flush=True)
        if timeout:
            print(json.dumps(dict(stopped="time budget", step=step)), flush=True)
            break


def adapter_deltas(adapter, profile, allow_untuned=False, strength=1.0):
    """{vidya weight name: (A, B, scale, m_or_None)} from a saved adapter, and its metadata.

    strength below 1 merges only part of the training, keeping more of the base model's behaviour."""
    from safetensors.torch import load_file
    if not adapter:
        if not allow_untuned:
            raise SystemExit("Give --adapter. Untuned base weights do not speak the Vidya dialogue format.")
        return {}, None
    meta = json.loads((adapter / "adapter.json").read_text())
    if meta["plan"]["profile"] != profile:
        raise SystemExit("The adapter was trained for a different profile.")
    state = load_file(str(adapter / "adapter.safetensors"))
    rank = meta["plan"]["rank"]
    scale = meta["plan"]["alpha"] / (math.sqrt(rank) if meta["plan"].get("rslora") else rank)
    if strength != 1 and any(k.endswith(".m") for k in state):
        raise SystemExit("--strength does not work with DoRA adapters.")
    scale *= strength
    bases = {k.rsplit(".", 1)[0] for k in state}
    return {key + ".weight": (state[key + ".a"], state[key + ".b"], scale, state.get(key + ".m"))
            for key in bases}, meta


def _apply_delta(weight, delta):
    a, b, scale = delta[0], delta[1], delta[2]
    m = delta[3] if len(delta) > 3 else None
    merged = weight + scale * (b @ a)
    if m is not None:
        denom = merged.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
        merged = merged * (m.float().unsqueeze(1) / denom)
    return merged


def hf_parts(name, weight, cfg):
    """Split a Vidya tensor back into Hugging Face Qwen3 tensors."""
    if name == "tokens.weight":
        return {"model.embed_tokens.weight": weight}
    if name == "head.weight":
        return {"lm_head.weight": weight}
    if name == "norm.weight":
        return {"model.norm.weight": weight}
    _, i, rest = name.split(".", 2)
    p = f"model.layers.{i}."
    kv = cfg.kv_heads * (cfg.width // cfg.heads)
    if rest == "qkv.weight":
        q, k, v = weight.split((cfg.width, kv, kv))
        return {p + "self_attn.q_proj.weight": q, p + "self_attn.k_proj.weight": k, p + "self_attn.v_proj.weight": v}
    if rest == "up.weight":
        gate, up = weight.chunk(2)
        return {p + "mlp.gate_proj.weight": gate, p + "mlp.up_proj.weight": up}
    simple = {"out.weight": "self_attn.o_proj.weight", "down.weight": "mlp.down_proj.weight",
              "norm1.weight": "input_layernorm.weight", "norm2.weight": "post_attention_layernorm.weight",
              "q_norm.weight": "self_attn.q_norm.weight", "k_norm.weight": "self_attn.k_norm.weight"}
    return {p + simple[rest]: weight}


# Plain-chat rendering of vidya-dialogue-v1 for other runtimes. Tool calling needs chat.py,
# which renders tool definitions exactly as in training.
# Plain answers open with an empty think block, as in training (dialogue.PLAIN).
CHAT_TEMPLATE = ("{%- for m in messages -%}{{ m['role'] }}\n"
                 "{% if m['role'] == 'assistant' and not (m['content'] | trim).startswith('<think>') %}"
                 "<think>\n\n</think>\n\n{% endif %}{{ m['content'] | trim }}<eos>{%- endfor -%}"
                 "{%- if add_generation_prompt %}assistant\n<think>\n\n</think>\n\n{% endif -%}")
OLLAMA_TEMPLATE = ('{{- range .Messages }}{{ .Role }}\n{{ if eq .Role "assistant" }}<think>\n\n</think>\n\n{{ end }}'
                   '{{ .Content }}<eos>{{ end }}assistant\n<think>\n\n</think>\n\n')


@torch.no_grad()
def export_hf(args):
    """Merged weights in the Hugging Face Qwen3 layout, ready for llama.cpp, Ollama or vLLM."""
    from safetensors.torch import save_file
    cfg = hf_config(args.weights, args.profile)
    tok, eos, im_end = vidya_tokenizer(args.weights, cfg)
    source = Weights(args.weights, cfg, im_end)
    deltas, meta = adapter_deltas(args.adapter, args.profile, args.allow_untuned,
                                  getattr(args, "strength", 1.0))
    out = args.out
    if out.exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name + ".partial")
    stage.mkdir(parents=True)
    with torch.device("meta"):
        names = list(architecture(cfg)(cfg).state_dict())
    split = (lambda n, w, c: hybrid.to_hf(n, w, c)) if is_hybrid(cfg) else hf_parts
    shard, size, index, number = {}, 0, {}, 1
    limit = int(args.shard_gb * 2**30)

    def flush():
        nonlocal shard, size, number
        if shard:
            file = f"model-{number:05d}.safetensors"
            save_file(shard, str(stage / file), metadata={"format": "pt"})
            index.update({k: file for k in shard})
            shard, size, number = {}, 0, number + 1
    for name in names:
        weight = source.get(name).float()
        if name in deltas:
            weight = _apply_delta(weight, deltas[name])
        for key, part in split(name, weight, cfg).items():
            part = part.to(torch.bfloat16).contiguous()
            if size + part.numel() * 2 > limit:
                flush()
            shard[key] = part
            size += part.numel() * 2
    flush()
    total = sum((stage / f).stat().st_size for f in set(index.values()))
    (stage / "model.safetensors.index.json").write_text(json.dumps(
        dict(metadata=dict(total_size=total), weight_map=index), indent=2))
    config = json.loads((args.weights / "config.json").read_text())
    if is_hybrid(cfg):  # text-only model; vision and multi-token-prediction weights are left out
        config = hybrid.text_config(config)
        config.update(architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text")
    config.update(vocab_size=cfg.vocab, eos_token_id=eos, torch_dtype="bfloat16")
    (stage / "config.json").write_text(json.dumps(config, indent=2))
    (stage / "generation_config.json").write_text(json.dumps(dict(eos_token_id=[eos, im_end], do_sample=True,
                                                                  temperature=0.7, top_p=0.9), indent=2))
    tok.save(str(stage / "tokenizer.json"))
    (stage / "tokenizer_config.json").write_text(json.dumps(dict(
        tokenizer_class="PreTrainedTokenizerFast", eos_token="<eos>", pad_token="<|endoftext|>",
        bos_token=None, add_bos_token=False, chat_template=CHAT_TEMPLATE, model_max_length=cfg.context), indent=2))
    (stage / "Modelfile").write_text(f'FROM ./vidya.gguf\nTEMPLATE """{OLLAMA_TEMPLATE}"""\n'
                                     'PARAMETER stop "<eos>"\nPARAMETER stop "<|im_end|>"\nPARAMETER stop "<|endoftext|>"\n'
                                     'PARAMETER temperature 0.7\nPARAMETER top_p 0.8\nPARAMETER top_k 20\nPARAMETER repeat_penalty 1.1\n'
                                     f'SYSTEM """{identity(dated=False, profile="short")}"""\n')
    for extra in ("LICENSE", "NOTICE"):
        if (args.weights / extra).exists():
            shutil.copy(args.weights / extra, stage / f"BASE_{extra}")
    (stage / "README.md").write_text(
        f"# Vidya ({args.profile})\n\nMerged from {args.weights.name}"
        f"{' with adapter step ' + str(meta['step']) if meta else ''}. A derivative of "
        f"{'Qwen3.5' if is_hybrid(cfg) else 'Qwen3'} (Apache-2.0); "
        "see BASE_LICENSE.\n\nRun in Ollama:\n\n```sh\n"
        + ("" if is_hybrid(cfg) else "# 8-bit, from the Vidya repo:\npython gguf_export.py THIS_FOLDER\n# or 4-bit, with llama.cpp:\n")
        + "python llama.cpp/convert_hf_to_gguf.py . --outfile vidya-f16.gguf\n"
        "llama.cpp/build/bin/llama-quantize vidya-f16.gguf vidya.gguf Q4_K_M\n\nollama create vidya -f Modelfile\n"
        "ollama run vidya\n```\n\nUse the GGUF file: Ollama's direct safetensors import ignores the Modelfile's "
        "TEMPLATE and prompts Vidya in the wrong format.\n\nPlain chat works everywhere; tool calling uses Vidya's chat.py server.\n")
    stage.rename(out)
    print(f"Wrote {out}. See {out / 'README.md'} for Ollama and llama.cpp steps.")


@torch.no_grad()
def export(args):
    from export import FORMAT, pack
    from safetensors.torch import save_file
    cfg = hf_config(args.weights, args.profile)
    if is_hybrid(cfg):
        raise SystemExit(f"{args.profile} has Gated DeltaNet layers, which Vidya's packed engine does not run yet. "
                         "Use `open_weights.py export-hf` and a runtime with Qwen3.5 support (transformers, vLLM, "
                         "or llama.cpp/Ollama builds that support it).")
    tok, _, im_end = vidya_tokenizer(args.weights, cfg)
    source = Weights(args.weights, cfg, im_end)
    deltas, meta = adapter_deltas(args.adapter, args.profile, args.allow_untuned,
                                  getattr(args, "strength", 1.0))
    out = args.out
    if out.exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name + ".partial")
    stage.mkdir(parents=True)
    tok.save(str(stage / "tokenizer.json"))
    for extra in ("LICENSE", "NOTICE"):
        if (args.weights / extra).exists():
            shutil.copy(args.weights / extra, stage / f"BASE_{extra}")
    with torch.device("meta"):
        shapes = Vidya(cfg).state_dict()
    index = {}
    for i, (name, spec) in enumerate(shapes.items()):
        weight = source.get(name).float()
        if name in deltas:
            weight = _apply_delta(weight, deltas[name])
        path = stage / f"weight-{i:04d}.safetensors"
        save_file(pack(weight, args.precision, optimize=getattr(args, "optimize_scales", False)), str(path))
        index[name] = dict(file=path.name, shape=list(spec.shape), sha256=digest(path))
        if i % 20 == 0:
            print(f"{i + 1}/{len(shapes)} {name}", flush=True)
    info = dict(format=FORMAT, precision=args.precision, profile=args.profile, config=asdict(cfg),
                source_step=meta["step"] if meta else 0, dataset="open:" + args.weights.name,
                template=TEMPLATE if meta else None, group_size=64, weights=index,
                tokenizer_sha256=digest(stage / "tokenizer.json"),
                base=dict(folder=args.weights.name, note="Derivative of open weights; see BASE_LICENSE."))
    (stage / "bundle.json").write_text(json.dumps(info, indent=2))
    stage.rename(out)
    print(f"Wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("check", "adapt", "prefer", "export", "export-hf"):
        s = sub.add_parser(name)
        s.add_argument("--weights", type=Path, required=True, help="Downloaded Hugging Face model folder")
        s.add_argument("--profile", choices=sorted(profiles()), required=True)
    a = sub.choices["adapt"]
    a.add_argument("--train", type=Path, required=True)
    a.add_argument("--valid", type=Path, required=True)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--four-bit", action="store_true", help="QLoRA: frozen base in NF4 (CUDA)")
    a.add_argument("--rank", type=int, default=16)
    a.add_argument("--alpha", type=float, default=32)
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--warmup", type=int, default=50)
    a.add_argument("--batch", type=int, default=1)
    a.add_argument("--accumulate", type=int, default=16)
    a.add_argument("--context", type=int, default=4096)
    a.add_argument("--eval-every", type=int, default=200)
    a.add_argument("--eval-rows", type=int, default=64)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--rslora", action="store_true", help="Use rank-stabilized LoRA scaling (alpha / sqrt(rank))")
    a.add_argument("--dora", action="store_true", help="Use DoRA weight-decomposed magnitude adaptation")
    a.add_argument("--neftune", type=float, default=0.0, help="NEFTune embedding noise alpha (e.g. 5.0)")
    a.add_argument("--stop-after-minutes", type=float, default=0)
    f = sub.choices["prefer"]
    f.add_argument("--adapter", type=Path, required=True, help="Fine-tuned adapter to start from (step-* folder)")
    f.add_argument("--pairs", type=Path, required=True, help="JSONL of chosen/rejected pairs")
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--method", choices=["dpo", "orpo"], default="dpo")
    f.add_argument("--beta", type=float, default=0.1, help="DPO strength, or ORPO odds-ratio weight")
    f.add_argument("--four-bit", action="store_true")
    f.add_argument("--lr", type=float, default=5e-6)
    f.add_argument("--steps", type=int, default=300)
    f.add_argument("--warmup", type=int, default=20)
    f.add_argument("--accumulate", type=int, default=16)
    f.add_argument("--context", type=int, default=2048)
    f.add_argument("--eval-every", type=int, default=50)
    f.add_argument("--eval-rows", type=int, default=64)
    f.add_argument("--seed", type=int, default=7)
    f.add_argument("--stop-after-minutes", type=float, default=0)
    e = sub.choices["export"]
    e.add_argument("--adapter", type=Path)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--precision", choices=("int4", "int8"), default="int4")
    e.add_argument("--optimize-scales", action="store_true", help="Use MSE-optimal group-64 scale search")
    e.add_argument("--allow-untuned", action="store_true")
    e.add_argument("--strength", type=float, default=1.0, help="Share of the adapter to merge, e.g. 0.5")
    h = sub.choices["export-hf"]
    h.add_argument("--adapter", type=Path)
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--shard-gb", type=float, default=4.0)
    h.add_argument("--allow-untuned", action="store_true")
    h.add_argument("--strength", type=float, default=1.0, help="Share of the adapter to merge, e.g. 0.5")
    args = p.parse_args()
    args.weights = args.weights.expanduser()
    if args.command == "check":
        cfg = hf_config(args.weights, args.profile)
        vidya_tokenizer(args.weights, cfg)
        print(f"{args.weights} matches {args.profile}: {cfg.parameters() / 1e9:.2f}B parameters.")
    elif args.command == "adapt":
        args.run = args.run.expanduser()
        adapt(args)
    elif args.command == "prefer":
        args.run, args.adapter, args.pairs = (x.expanduser() for x in (args.run, args.adapter, args.pairs))
        prefer(args)
    elif args.command == "export-hf":
        export_hf(args)
    else:
        export(args)


if __name__ == "__main__":
    main()

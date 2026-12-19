"""Vidya causal decoder. No pretrained components."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Config:
    vocab: int = 65536
    width: int = 4096
    layers: int = 32
    heads: int = 32
    kv_heads: int = 8
    hidden: int = 16384
    context: int = 8192
    rope_theta: float = 500000.0
    qk_norm: bool = True

    # Dense checkpoints retain their original serialized dataclass fields.
    experts = 1
    top_k = 1
    route_mass = None
    tied = True  # output head shares the embedding matrix
    norm_eps = 1e-5

    def parameters(self):
        d = self.width
        kv = d * self.kv_heads // self.heads
        qk = 2 * (d // self.heads) if self.qk_norm else 0
        router = self.experts if self.experts > 1 else 0
        ffn = 3*self.hidden*self.experts + router
        head = 0 if self.tied else self.vocab
        return d * (self.vocab + head + 1 + self.layers * (2*d + 2*kv + ffn + 2)) + self.layers*qk


@dataclass(frozen=True)
class Mixture(Config):
    experts: int = 4
    top_k: int = 2

    def __post_init__(self):
        if not 2 <= self.top_k <= self.experts or self.hidden % 64:
            raise ValueError("Invalid expert configuration")


@dataclass(frozen=True)
class AdaptiveMixture(Mixture):
    """Use the shortest ranked prefix reaching route_mass, up to top_k."""
    route_mass: float = .85

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.route_mass <= 1:
            raise ValueError("Invalid expert probability threshold")


@dataclass(frozen=True)
class Imported(Config):
    """Open weights converted into the Vidya layout by open_weights.py."""
    tied: bool = False
    norm_eps: float = 1e-6


FULL = Config()
# Keep the same vocabulary, 128-wide heads, tied output and group-64 projections.
LARGE = Config(width=5120, layers=40, heads=40, kv_heads=8, hidden=16384)
XL = Config(width=6144, layers=60, heads=48, kv_heads=8, hidden=22528)
PILOT = Config(vocab=4096, width=512, layers=8, heads=8,
               kv_heads=2, hidden=1536, context=256, rope_theta=10000.0)
# Stepping stones that train on free GPUs (see TRAINING_PLAN.md).
SMALL = Config(vocab=32768, width=768, layers=12, heads=12, kv_heads=4, hidden=2048,
               context=1024, rope_theta=10000.0)
BASE = Config(vocab=32768, width=1024, layers=24, heads=16, kv_heads=4, hidden=2816,
              context=2048, rope_theta=50000.0)
# Qwen3 dense models (Apache-2.0) share this architecture exactly when head width is
# width/heads. The vocabulary is the Qwen3 tokenizer plus Vidya's <eos> turn marker.
QWEN3_VOCAB = 151670
OPEN = {
    "qwen3-1.7b": Imported(vocab=QWEN3_VOCAB, width=2048, layers=28, heads=16, kv_heads=8, hidden=6144,
                           context=8192, rope_theta=1e6, tied=True),
    "qwen3-8b": Imported(vocab=QWEN3_VOCAB, width=4096, layers=36, heads=32, kv_heads=8, hidden=12288,
                         context=8192, rope_theta=1e6),
    "qwen3-14b": Imported(vocab=QWEN3_VOCAB, width=5120, layers=40, heads=40, kv_heads=8, hidden=17408,
                          context=8192, rope_theta=1e6),
}


def rope_tables(c, device=None):
    """Rotary angles in float64 so long contexts with a large base stay accurate."""
    h = c.width // c.heads
    freq = c.rope_theta ** (-torch.arange(0, h, 2, device=device, dtype=torch.float64) / h)
    angles = torch.outer(torch.arange(c.context, device=device, dtype=torch.float64), freq)
    return angles.cos().float(), angles.sin().float()


def param_groups(net, decay):
    """Decay matrices only; RMSNorm gains are left undecayed."""
    params = [p for p in net.parameters() if p.requires_grad]
    return [dict(params=[p for p in params if p.ndim >= 2], weight_decay=decay),
            dict(params=[p for p in params if p.ndim < 2], weight_decay=0.0)]


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


def route(inputs, logits, k, expert, training, mass=None):
    """Cap fan-out while keeping at least the highest scoring expert per token."""
    x = inputs.reshape(-1, inputs.size(-1))
    scores = logits.reshape(-1, logits.size(-1)).float()
    values, indices = scores.topk(k, dim=-1)
    probs = scores.softmax(-1) if training or mass is not None else None
    if mass is not None:
        ranked = probs.gather(-1, indices)
        keep = F.pad(ranked.cumsum(-1)[:, :-1], (1, 0)) < mass
        values = values.masked_fill(~keep, -torch.inf)
        indices = indices.masked_fill(~keep, -1)
    weights = values.softmax(-1)
    if training and mass is not None:
        # A normalized single branch has zero task gradient. Use a straight-through
        # estimator for its gate while preserving unit weight in the forward pass.
        single = keep.sum(-1, keepdim=True) == 1
        gate = ranked[:, :1]
        weights = weights * torch.where(single, 1 + (gate - gate.detach()), 1.)
    weights = weights.to(x.dtype)
    # A single host transfer for the whole dispatch list during autoregressive decoding.
    if not training and x.size(0) == 1:
        parts = [expert(number, x).to(x.dtype) * weights[0, slot]
                 for slot, number in enumerate(indices[0].tolist()) if number >= 0]
        return sum(parts).view_as(inputs), None
    result = torch.zeros_like(x)
    for number in range(scores.size(-1)):
        tokens, slots = (indices == number).nonzero(as_tuple=True)
        # Preserve even empty branches during sharded backward.
        if not training and tokens.numel() == 0:
            continue
        out = expert(number, x.index_select(0, tokens))
        result = result.index_add(0, tokens, out.to(x.dtype) * weights[tokens, slots, None])
    balance = None
    if training:
        # Count actual assignments without materializing tokens × k × experts.
        counts = scores.new_zeros(scores.size(-1)+1)
        flat = indices.flatten() + 1
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=scores.dtype))
        load = counts[1:] / counts[1:].sum().clamp_min(1)
        balance = scores.size(-1) * (load * probs.mean(0)).sum()
    return result.view_as(inputs), balance


class Expert(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.width, 2*c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate)*value)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.width
        self.k = d * c.kv_heads // c.heads
        self.norm1 = nn.RMSNorm(d, eps=c.norm_eps)
        self.norm2 = nn.RMSNorm(d, eps=c.norm_eps)
        self.qkv = nn.Linear(d, d + 2*self.k, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        if c.experts > 1:
            self.router = nn.Linear(d, c.experts, bias=False)
            self.experts = nn.ModuleList(Expert(c) for _ in range(c.experts))
        else:
            self.up = nn.Linear(d, 2*c.hidden, bias=False)
            self.down = nn.Linear(c.hidden, d, bias=False)
        if c.qk_norm:
            # Per-head query/key RMSNorm keeps attention logits bounded at high learning rates.
            self.q_norm = nn.RMSNorm(d // c.heads, eps=1e-6)
            self.k_norm = nn.RMSNorm(d // c.heads, eps=1e-6)

    def forward(self, x, cos, sin, cache=None, pos=0):
        b, t, d = x.shape
        c = self.c
        parts = self.qkv(self.norm1(x)).split((d, self.k, self.k), -1)
        q, k, v = [p.view(b, t, -1, d//c.heads).transpose(1, 2) for p in parts]
        if c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            store, layer_idx = cache
            if layer_idx in store:
                past_k, past_v = store[layer_idx]
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
            store[layer_idx] = (k, v)
            if t == 1:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
            elif k.size(2) == t:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                k_pos = torch.arange(k.size(2), device=x.device)
                q_pos = torch.arange(pos, pos + t, device=x.device)
                mask = k_pos[None, :] <= q_pos[:, None]
                attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
        else:
            # Grouped heads share K/V inside the kernel instead of copying them per query head.
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        if c.experts > 1:
            y = self.norm2(x)
            update, aux = route(y, self.router(y), c.top_k,
                                lambda i, z: self.experts[i](z), self.training, c.route_mass)
            return x + update, aux
        gate, value = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Vidya(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tokens = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=c.norm_eps)
        if not c.tied:
            self.head = nn.Linear(c.width, c.vocab, bias=False)
        self.recompute = True  # activation checkpointing during training
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        # Also rebuild nonpersistent RoPE buffers after FSDP meta materialization.
        # Residual output projections are scaled by depth so the stream variance stays flat.
        residual = 0.02 / (2 * self.c.layers) ** 0.5
        for name, p in self.named_parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=residual if name.endswith(("out.weight", "down.weight")) else 0.02)
            else:
                nn.init.ones_(p)
        self.reset_rope()

    def reset_rope(self):
        self.cos, self.sin = rope_tables(self.c, self.tokens.weight.device)

    def forward(self, ids, return_aux=False, last_only=False, prefix=None, cache=None, pos=0):
        use_prefix = prefix is not None and (cache is None or pos == 0)
        t = ids.shape[1] + (prefix.shape[1] if use_prefix else 0)
        if pos < 0 or pos + t > self.c.context:
            raise ValueError("Input exceeds context")
        x = self.tokens(ids)
        if use_prefix:
            x = torch.cat((prefix.to(x), x), dim=1)
        cos_s, sin_s = self.cos[pos:pos + t], self.sin[pos:pos + t]
        penalties = []
        for idx, block in enumerate(self.blocks):
            if cache is not None:
                x = block(x, cos_s, sin_s, cache=(cache, idx), pos=pos)
            else:
                args = (x, cos_s, sin_s)
                x = checkpoint(block, *args, use_reentrant=False) if self.training and self.recompute else block(*args)
            if self.c.experts > 1:
                x, penalty = x
                if penalty is not None:
                    penalties.append(penalty)
        head = self.tokens.weight if self.c.tied else self.head.weight
        logits = F.linear(self.norm(x[:, -1:] if last_only else x), head)
        if return_aux:
            aux = torch.stack(penalties).mean() if penalties else logits.new_zeros(())
            return logits, aux
        return logits


if __name__ == "__main__":
    # Inspect shapes without allocating parameter storage.
    with torch.device("meta"):
        for config in (PILOT, FULL):
            count = sum(p.numel() for p in Vidya(config).parameters())
            assert count == config.parameters()
            print(f"{count:,} parameters")

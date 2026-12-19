"""Hybrid Vidya blocks for Qwen3.5-style open weights: Gated DeltaNet plus gated attention.

Qwen3.5 text layers repeat three Gated DeltaNet (linear attention) layers and one full
attention layer. The full-attention layer adds a sigmoid output gate, uses 256-wide heads
and rotates only part of each head. Each block keeps Vidya's projection names
(qkv, out, up, down), so LoRA, QLoRA and export work as for Qwen3:

* full attention: qkv = [q_proj (query and gate per head), k_proj, v_proj]
* Gated DeltaNet: qkv = [in_proj_qkv, in_proj_z]; small frozen parts live in `delta`

Text only: vision and multi-token-prediction weights are not loaded. Training and HF
export are supported; Vidya's packed INT4 engine (inference.py) does not run these
layers yet, so use `open_weights.py export-hf` and a runtime with Qwen3.5 support.

The chunked delta rule follows the reference implementation in Hugging Face
transformers (Apache-2.0), checked against it in test_capabilities.py.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model import Imported


@dataclass(frozen=True)
class Hybrid(Imported):
    head_dim: int = 256
    rotary: int = 64  # rotated dimensions of each attention head
    linear_k_heads: int = 16
    linear_v_heads: int = 32
    linear_k_dim: int = 128
    linear_v_dim: int = 128
    conv: int = 4
    full_every: int = 4  # every fourth layer is full attention

    def full(self, i):
        return (i + 1) % self.full_every == 0

    def parameters(self):
        with torch.device("meta"):
            return sum(p.numel() for p in HybridVidya(self).parameters())


def rope_tables(c, device=None):
    freq = c.rope_theta ** (-torch.arange(0, c.rotary, 2, device=device, dtype=torch.float64) / c.rotary)
    angles = torch.outer(torch.arange(c.context, device=device, dtype=torch.float64), freq)
    return angles.cos().float(), angles.sin().float()


def rotate_part(x, cos, sin, dims):
    turn, keep = x[..., :dims], x[..., dims:]
    a, b = turn.chunk(2, dim=-1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin, keep), -1)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_delta_rule(q, k, v, g, beta, chunk=64):
    """Gated delta rule over a whole sequence. q, k: [b, t, h, dk]; v: [b, t, h, dv]; g, beta: [b, t, h]."""
    dtype = q.dtype
    t = q.shape[1]
    q, k = l2norm(q.float()), l2norm(k.float())
    q, k, v, beta, g = (x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g))
    q = q * q.shape[-1] ** -0.5
    pad = (chunk - t % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    b, h, n = q.shape[0], q.shape[1], (t + pad) // chunk
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(b, h, n, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(b, h, n, chunk).cumsum(-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ k.transpose(-1, -2)) * decay
    inner = (q @ k.transpose(-1, -2)) * decay
    values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_decay = torch.linalg.solve_triangular(system, k_beta * g.exp()[..., None], upper=False, unitriangular=True)
    state = q.new_zeros(b, h, q.shape[-1], v.shape[-1])
    out = torch.zeros_like(values)
    q = q * g.exp()[..., None]
    k = k * (g[..., -1:] - g).exp()[..., None]
    step = g[..., -1].exp()[..., None, None]
    for i in range(n):
        fresh = values[:, :, i] - k_decay[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + inner[:, :, i] @ fresh
        state = state * step[:, :, i] + k[:, :, i].transpose(-1, -2) @ fresh
    out = out.reshape(b, h, -1, v.shape[-1])[:, :, :t]
    return out.transpose(1, 2).to(dtype)


class Delta(nn.Module):
    """The frozen parts of a Gated DeltaNet layer."""
    def __init__(self, c):
        super().__init__()
        channels = 2 * c.linear_k_heads * c.linear_k_dim + c.linear_v_heads * c.linear_v_dim
        self.conv = nn.Conv1d(channels, channels, c.conv, groups=channels, bias=False, padding=c.conv - 1)
        self.ba = nn.Linear(c.width, 2 * c.linear_v_heads, bias=False)  # [in_proj_b; in_proj_a]
        self.A_log = nn.Parameter(torch.zeros(c.linear_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(c.linear_v_heads))
        self.gnorm = nn.Parameter(torch.ones(c.linear_v_dim))


class HybridBlock(nn.Module):
    def __init__(self, c, full):
        super().__init__()
        self.c, self.is_full = c, full
        d = c.width
        self.norm1 = nn.RMSNorm(d, eps=c.norm_eps)
        self.norm2 = nn.RMSNorm(d, eps=c.norm_eps)
        if full:
            kv = c.kv_heads * c.head_dim
            self.qkv = nn.Linear(d, 2 * c.heads * c.head_dim + 2 * kv, bias=False)
            self.out = nn.Linear(c.heads * c.head_dim, d, bias=False)
            self.q_norm = nn.RMSNorm(c.head_dim, eps=c.norm_eps)
            self.k_norm = nn.RMSNorm(c.head_dim, eps=c.norm_eps)
        else:
            key, value = c.linear_k_heads * c.linear_k_dim, c.linear_v_heads * c.linear_v_dim
            self.qkv = nn.Linear(d, 2 * key + 2 * value, bias=False)  # [in_proj_qkv; in_proj_z]
            self.out = nn.Linear(value, d, bias=False)
            self.delta = Delta(c)
        self.up = nn.Linear(d, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, d, bias=False)

    def attend(self, x, cos, sin):
        b, t, _ = x.shape
        c = self.c
        kv = c.kv_heads * c.head_dim
        qg, k, v = self.qkv(x).split((2 * c.heads * c.head_dim, kv, kv), -1)
        q, gate = qg.view(b, t, c.heads, 2 * c.head_dim).chunk(2, -1)
        gate = gate.reshape(b, t, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k.view(b, t, c.kv_heads, c.head_dim)).transpose(1, 2)
        v = v.view(b, t, c.kv_heads, c.head_dim).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = rotate_part(q, cos, sin, c.rotary), rotate_part(k, cos, sin, c.rotary)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.out(attn.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate))

    def recur(self, x):
        b, t, _ = x.shape
        c, m = self.c, self.delta
        key, value = c.linear_k_heads * c.linear_k_dim, c.linear_v_heads * c.linear_v_dim
        mixed, z = self.qkv(x).split((2 * key + value, value), -1)
        mixed = F.silu(F.conv1d(mixed.transpose(1, 2).to(m.conv.weight.dtype), m.conv.weight,
                                padding=c.conv - 1, groups=mixed.shape[-1])[..., :t]).transpose(1, 2).to(x.dtype)
        q, k, v = mixed.split((key, key, value), -1)
        q = q.reshape(b, t, c.linear_k_heads, c.linear_k_dim)
        k = k.reshape(b, t, c.linear_k_heads, c.linear_k_dim)
        v = v.reshape(b, t, c.linear_v_heads, c.linear_v_dim)
        if c.linear_v_heads != c.linear_k_heads:
            share = c.linear_v_heads // c.linear_k_heads
            q, k = q.repeat_interleave(share, 2), k.repeat_interleave(share, 2)
        beta, a = m.ba(x).chunk(2, -1)
        beta = beta.sigmoid()
        g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
        y = chunk_delta_rule(q, k, v, g, beta).float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.norm_eps)
        y = (m.gnorm * y.to(x.dtype)).float() * F.silu(z.view(b, t, c.linear_v_heads, c.linear_v_dim).float())
        return self.out(y.to(x.dtype).reshape(b, t, -1))

    def forward(self, x, cos, sin):
        y = self.norm1(x)
        x = x + (self.attend(y, cos, sin) if self.is_full else self.recur(y))
        gate, value = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class HybridVidya(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tokens = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(HybridBlock(c, c.full(i)) for i in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=c.norm_eps)
        if not c.tied:
            self.head = nn.Linear(c.width, c.vocab, bias=False)
        self.recompute = True
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)

    def reset_rope(self):
        self.cos, self.sin = rope_tables(self.c, self.tokens.weight.device)

    def forward(self, ids, return_aux=False, last_only=False, prefix=None, cache=None, pos=0):
        if cache is not None or pos:
            raise NotImplementedError("Incremental decoding of hybrid layers is not supported; use export-hf.")
        t = ids.shape[1] + (prefix.shape[1] if prefix is not None else 0)
        if t > self.c.context:
            raise ValueError("Input exceeds context")
        x = self.tokens(ids)
        if prefix is not None:
            x = torch.cat((prefix.to(x), x), dim=1)
        cos, sin = self.cos[:t], self.sin[:t]
        for block in self.blocks:
            args = (x, cos, sin)
            x = checkpoint(block, *args, use_reentrant=False) if self.training and self.recompute else block(*args)
        head = self.tokens.weight if self.c.tied else self.head.weight
        logits = F.linear(self.norm(x[:, -1:] if last_only else x), head)
        return (logits, logits.new_zeros(())) if return_aux else logits


# Hugging Face names --------------------------------------------------------------------------
# Qwen3.5 stores most RMSNorm gains as (gain - 1); Vidya stores the gain itself.
CENTERED = ("norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight")


def from_hf(name, raw, cfg, prefix):
    """The Vidya tensor `name`, read through raw(hf_name). prefix is 'model.' or 'model.language_model.'."""
    if name == "norm.weight":
        return raw(prefix + "norm.weight").float() + 1
    _, i, rest = name.split(".", 2)
    p = f"{prefix}layers.{i}."
    if rest in CENTERED:
        key = {"norm1.weight": "input_layernorm.weight", "norm2.weight": "post_attention_layernorm.weight",
               "q_norm.weight": "self_attn.q_norm.weight", "k_norm.weight": "self_attn.k_norm.weight"}[rest]
        return raw(p + key).float() + 1
    if rest == "up.weight":
        return torch.cat([raw(p + "mlp.gate_proj.weight"), raw(p + "mlp.up_proj.weight")])
    if rest == "down.weight":
        return raw(p + "mlp.down_proj.weight")
    if cfg.full(int(i)):
        if rest == "qkv.weight":
            return torch.cat([raw(p + f"self_attn.{x}_proj.weight") for x in "qkv"])
        return raw(p + "self_attn.o_proj.weight")  # out.weight
    a = p + "linear_attn."
    return {"qkv.weight": lambda: torch.cat([raw(a + "in_proj_qkv.weight"), raw(a + "in_proj_z.weight")]),
            "out.weight": lambda: raw(a + "out_proj.weight"),
            "delta.conv.weight": lambda: raw(a + "conv1d.weight"),
            "delta.ba.weight": lambda: torch.cat([raw(a + "in_proj_b.weight"), raw(a + "in_proj_a.weight")]),
            "delta.A_log": lambda: raw(a + "A_log"),
            "delta.dt_bias": lambda: raw(a + "dt_bias"),
            "delta.gnorm": lambda: raw(a + "norm.weight")}[rest]()


def to_hf(name, weight, cfg):
    """Split a Vidya tensor back into Qwen3.5 text-model tensors (Qwen3_5ForCausalLM names)."""
    if name == "tokens.weight":
        return {"model.embed_tokens.weight": weight}
    if name == "head.weight":
        return {"lm_head.weight": weight}
    if name == "norm.weight":
        return {"model.norm.weight": weight - 1}
    _, i, rest = name.split(".", 2)
    p = f"model.layers.{i}."
    if rest in CENTERED:
        key = {"norm1.weight": "input_layernorm.weight", "norm2.weight": "post_attention_layernorm.weight",
               "q_norm.weight": "self_attn.q_norm.weight", "k_norm.weight": "self_attn.k_norm.weight"}[rest]
        return {p + key: weight - 1}
    if rest == "up.weight":
        gate, up = weight.chunk(2)
        return {p + "mlp.gate_proj.weight": gate, p + "mlp.up_proj.weight": up}
    if rest == "down.weight":
        return {p + "mlp.down_proj.weight": weight}
    if cfg.full(int(i)):
        if rest == "qkv.weight":
            kv = cfg.kv_heads * cfg.head_dim
            q, k, v = weight.split((2 * cfg.heads * cfg.head_dim, kv, kv))
            return {p + "self_attn.q_proj.weight": q, p + "self_attn.k_proj.weight": k,
                    p + "self_attn.v_proj.weight": v}
        return {p + "self_attn.o_proj.weight": weight}
    a = p + "linear_attn."
    key, value = cfg.linear_k_heads * cfg.linear_k_dim, cfg.linear_v_heads * cfg.linear_v_dim
    if rest == "qkv.weight":
        mixed, z = weight.split((2 * key + value, value))
        return {a + "in_proj_qkv.weight": mixed, a + "in_proj_z.weight": z}
    if rest == "delta.ba.weight":
        b, alpha = weight.chunk(2)
        return {a + "in_proj_b.weight": b, a + "in_proj_a.weight": alpha}
    return {a + {"out.weight": "out_proj.weight", "delta.conv.weight": "conv1d.weight", "delta.A_log": "A_log",
                 "delta.dt_bias": "dt_bias", "delta.gnorm": "norm.weight"}[rest]: weight}


def text_config(info):
    """The text part of a Qwen3.5 config.json (whole-model or text-only)."""
    text = dict(info.get("text_config") or info)
    text.setdefault("tie_word_embeddings", info.get("tie_word_embeddings", False))
    return text


def check_config(info, cfg):
    """Mismatches between a downloaded Qwen3.5 config and the profile, as {field: (found, expected)}."""
    text = text_config(info)
    rope = text.get("rope_parameters") or {}
    rotary = int(text.get("head_dim", cfg.head_dim) * rope.get("partial_rotary_factor", 0.25))
    kinds = text.get("layer_types") or ["full_attention" if cfg.full(i) else "linear_attention"
                                        for i in range(text.get("num_hidden_layers", 0))]
    expected = dict(model_type=("qwen3_5", "qwen3_5_text"), hidden_size=cfg.width, num_hidden_layers=cfg.layers,
                    num_attention_heads=cfg.heads, num_key_value_heads=cfg.kv_heads, intermediate_size=cfg.hidden,
                    head_dim=cfg.head_dim, linear_num_key_heads=cfg.linear_k_heads,
                    linear_num_value_heads=cfg.linear_v_heads, linear_key_head_dim=cfg.linear_k_dim,
                    linear_value_head_dim=cfg.linear_v_dim, linear_conv_kernel_dim=cfg.conv)
    wrong = {}
    for k, v in expected.items():
        found = text.get(k) if k != "model_type" else info.get("model_type")
        if (found not in v) if isinstance(v, tuple) else found != v:
            wrong[k] = (found, v)
    if rotary != cfg.rotary:
        wrong["rotary dimensions"] = (rotary, cfg.rotary)
    if kinds != ["full_attention" if cfg.full(i) else "linear_attention" for i in range(cfg.layers)]:
        wrong["layer_types"] = ("a different pattern", f"full attention every {cfg.full_every} layers")
    if rope.get("rope_type", "default") != "default":
        wrong["rope_type"] = (rope.get("rope_type"), "default")
    return wrong


PROFILES = {
    # Qwen3.5-9B (Apache-2.0). rope_theta, tied output and vocabulary are read from the download.
    "qwen3.5-9b": Hybrid(vocab=1, width=4096, layers=32, heads=16, kv_heads=4, hidden=12288,
                         context=32768, rope_theta=1e7),
}

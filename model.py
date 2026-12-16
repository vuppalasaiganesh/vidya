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
    context: int = 2048

    def parameters(self):
        d = self.width
        kv = d * self.kv_heads // self.heads
        return d * (self.vocab + 1 + self.layers * (2*d + 2*kv + 3*self.hidden + 2))


FULL = Config()
PILOT = Config(vocab=4096, width=512, layers=8, heads=8,
               kv_heads=2, hidden=1536, context=256)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.width
        self.k = d * c.kv_heads // c.heads
        self.norm1 = nn.RMSNorm(d, eps=1e-5)
        self.norm2 = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, d + 2*self.k, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        c = self.c
        parts = self.qkv(self.norm1(x)).split((d, self.k, self.k), -1)
        q, k, v = [p.view(b, t, -1, d//c.heads).transpose(1, 2) for p in parts]
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        repeats = c.heads // c.kv_heads
        attn = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1),
            is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        gate, value = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Vidya(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tokens = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        # Also rebuild nonpersistent RoPE buffers after FSDP meta materialization.
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
            else:
                nn.init.ones_(p)
        self.reset_rope()

    def reset_rope(self):
        c = self.c
        h = c.width // c.heads
        device = self.tokens.weight.device
        freq = 10000 ** (-torch.arange(0, h, 2, device=device).float() / h)
        angles = torch.outer(torch.arange(c.context, device=device).float(), freq)
        self.cos = angles.cos()
        self.sin = angles.sin()

    def forward(self, ids):
        t = ids.shape[1]
        if t > self.c.context:
            raise ValueError("Input exceeds context")
        x = self.tokens(ids)
        for block in self.blocks:
            args = (x, self.cos[:t], self.sin[:t])
            x = checkpoint(block, *args, use_reentrant=False) if self.training else block(*args)
        return F.linear(self.norm(x), self.tokens.weight)


if __name__ == "__main__":
    # Inspect shapes without allocating parameter storage.
    with torch.device("meta"):
        for config in (PILOT, FULL):
            count = sum(p.numel() for p in Vidya(config).parameters())
            assert count == config.parameters()
            print(f"{count:,} parameters")

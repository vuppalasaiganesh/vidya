"""Bounded inference attention for an extended absolute position range."""
from dataclasses import replace

import torch

LIMIT = 1_048_576


def extend(engine):
    """Opt in after validating the original bundle against its training profile."""
    if getattr(engine, "sparse", False):
        return
    c = engine.cfg
    engine.native_context = c.context
    engine.cfg = replace(c, context=LIMIT)
    engine.sparse = True
    engine.fingerprint += "-sparse-v1"
    h = c.width // c.heads
    # Stretch the lower frequencies progressively. High frequencies retain local detail.
    theta = c.rope_theta * (LIMIT / c.context) ** (h / max(1, h-2))
    engine.frequencies = theta ** (-torch.arange(0, h, 2, dtype=torch.float64) / h)


def angles(engine, start, end, dtype):
    if not getattr(engine, "sparse", False):
        return engine.cos[start:end].to(dtype), engine.sin[start:end].to(dtype)
    phase = torch.outer(torch.arange(start, end, dtype=torch.float64), engine.frequencies)
    return tuple(t.to(device=engine.cos.device, dtype=dtype) for t in (phase.cos(), phase.sin()))


class Layout:
    """One shared mask and write schedule per chunk, reused by all layers."""
    def __init__(self, start, end, capacity, device, window=2048, stride=2048):
        if not 0 <= start < end <= capacity <= LIMIT or end-start > 512:
            raise ValueError("Use ordered sparse chunks of 1 to 512 tokens")
        self.start, self.end = start, end
        self.ring = min(capacity, window+512)
        self.offset = start % self.ring
        self.cut = min(end-start, self.ring-self.offset)
        self.size = self.ring + (capacity-1)//stride+1
        self.first = (-start) % stride
        self.stride = stride
        self.slot = self.ring + (start+self.first)//stride
        self.visible = min(self.ring, end)
        self.anchors = (end-1)//stride+1 if end > self.ring else 0
        slots = torch.arange(self.visible, device=device)
        # Translate ring slots back to their latest absolute position.
        positions = end-1 - (end-1-slots) % self.ring
        q = torch.arange(start, end, device=device)[:, None]
        mask = (positions <= q) & ((positions > q-window) | (positions % stride == 0))
        if self.anchors:
            remote = torch.arange(self.anchors, device=device)*stride
            # Only landmarks evicted from the ring participate. Never count a key twice.
            mask = torch.cat((mask, (remote < end-self.ring).expand(end-start, -1)), dim=1)
        self.mask = mask

    def write(self, buf, keys, values):
        for target, current in zip(buf.unbind(0), (keys, values)):
            target[:, self.offset:self.offset+self.cut].copy_(current[:, :self.cut])
            if self.cut < self.end-self.start:
                target[:, :self.end-self.start-self.cut].copy_(current[:, self.cut:])
            marks = current[:, self.first::self.stride]
            if marks.size(1):
                target[:, self.slot:self.slot+marks.size(1)].copy_(marks)
        stop = self.ring+self.anchors if self.anchors else self.visible
        return buf[:, :, :stop].unbind(0)

"""Versioned packed token shards shared by preparation, training and evaluation."""
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
import math
import random

import numpy as np
import torch

from model import BASE, FULL, LARGE, XL, OPEN, PILOT, SMALL, Mixture, AdaptiveMixture
from dataclasses import asdict, replace

CONFIGS = {"pilot": PILOT, "small": SMALL, "base": BASE, "8b": FULL, "13b": LARGE, "31b": XL}
for name, base, length in (("pilot", PILOT, 1024), ("small", SMALL, 4096), ("base", BASE, 4096),
                           ("8b", FULL, 16384), ("13b", LARGE, 16384), ("31b", XL, 16384)):
    extended = replace(base, context=length, rope_theta=base.rope_theta*length/base.context)
    CONFIGS[name+"-long"] = extended
    for suffix, cfg in (("-moe", base), ("-moe-long", extended)):
        CONFIGS[name+suffix] = Mixture(**dict(asdict(cfg), hidden=cfg.hidden//4))

        count = 8 if cfg.hidden % 512 == 0 else 4
        CONFIGS[name+suffix.replace("-moe", "-adaptive")] = AdaptiveMixture(
            **dict(asdict(cfg), hidden=cfg.hidden//count), experts=count, top_k=3)

CONFIGS.update(OPEN)  # imported open weights; fine-tuned with adapters, never pretrained here

SPLITS = ("train", "validation", "test")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Corpus:
    def __init__(self, root, verify=False):
        self.root = root
        raw = (root / "manifest.json").read_bytes()
        self.id = hashlib.sha256(raw).hexdigest()
        self.info = json.loads(raw)
        self.name = self.info["profile"]
        self.cfg = CONFIGS[self.name]
        if self.info["format"] != "vidya-u16le-v1":
            raise ValueError("Unknown token format")
        if digest(root / "tokenizer.json") != self.info["tokenizer_sha256"]:
            raise ValueError("Tokenizer checksum mismatch")
        self.ends = {}
        for split in SPLITS:
            ends = self.ends[split] = []
            total = 0
            for item in self.info["shards"][split]:
                path = root / item["file"]
                if path.stat().st_size != item["tokens"] * 2:
                    raise ValueError(f"Wrong shard size: {path}")
                if verify and digest(path) != item["sha256"]:
                    raise ValueError(f"Checksum mismatch: {path}")
                total += item["tokens"]
                ends.append(total)
            if total <= self.cfg.context:
                raise ValueError(f"Need more {split} data")

    def windows(self, split):
        return (self.ends[split][-1] - 1) // self.cfg.context

    @lru_cache(maxsize=16)
    def mapped(self, split, index):
        item = self.info["shards"][split][index]
        return np.memmap(self.root / item["file"], mode="r", dtype="<u2")

    def batch(self, split, indices, device):
        # Adjacent windows share one boundary token but never a prediction target.
        t = self.cfg.context
        ends = self.ends[split]
        rows = np.empty((len(indices), t + 1), dtype=np.int64)
        for row, idx in zip(rows, indices):
            if not 0 <= idx < self.windows(split):
                raise IndexError(idx)
            pos = idx*t
            done = 0
            while done <= t:
                i = bisect_right(ends, pos)
                offset = pos - (ends[i-1] if i else 0)
                n = min(ends[i]-pos, t+1-done)
                row[done:done+n] = self.mapped(split, i)[offset:offset+n]
                pos += n
                done += n
        ids = torch.from_numpy(rows).to(device)
        return ids[:, :-1], ids[:, 1:]


@lru_cache(maxsize=4)
def permutation(n, epoch, seed):
    # A bijection per epoch with constant memory, even for billions of windows.
    rng = random.Random(f"{seed}/{epoch}")
    stride = rng.randrange(1, n+1)
    while math.gcd(stride, n) != 1:
        stride = rng.randrange(1, n+1)
    return stride, rng.randrange(n)


def sample(index, n, seed):
    epoch, offset = divmod(index, n)
    stride, shift = permutation(n, epoch, seed)
    return (stride*offset + shift) % n

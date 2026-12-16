"""Vidya single-sequence decoder for CPU, Apple Metal and NVIDIA CUDA."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from gpu_backend import AcceleratorMatrix, select_device
from corpus import CONFIGS, digest
from model import Vidya, rotate


class Kernel:
    def __init__(self, threads):
        if not 1 <= threads <= 128:
            raise ValueError("Choose between 1 and 128 threads")
        lib = "packed.dylib" if sys.platform == "darwin" else "packed.so"
        self.fn = ctypes.CDLL(str(Path(__file__).resolve().with_name(lib))).vidya_project
        self.fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*6
        self.fn.restype = None
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.threads = threads

    def __call__(self, x, codes, scales, n, k, bits):
        if (bits not in (4, 8) or k % 64 or not 0 < n <= 65536 or not 0 < k <= 65536
                or codes.shape != (n*k//64, bits*8) or scales.shape != (n*k//64, 1)
                or codes.dtype != (torch.uint8 if bits == 4 else torch.int8)
                or x.dtype != torch.float32 or scales.dtype != torch.float32
                or x.shape[-1] != k or not 0 < x.numel()//k <= 2048
                or any(t.device.type != "cpu" or t.layout != torch.strided for t in (x, codes, scales))
                or not codes.is_contiguous() or not scales.is_contiguous()):
            raise ValueError("Invalid native projection arguments")
        x = x.contiguous()
        out = torch.empty((*x.shape[:-1], n), dtype=torch.float32, device="cpu")
        args = (x.data_ptr(), codes.data_ptr(), scales.data_ptr(), out.data_ptr(),
                x.numel()//k, n, k)
        chunk = (n+self.threads-1)//self.threads
        jobs = [self.pool.submit(self.fn, *args, r, min(n, r+chunk), bits)
                for r in range(0, n, chunk)]
        for job in jobs:
            job.result()
        return out


class Matrix:
    def __init__(self, parts, shape, mode, kernel):
        self.n, self.k = shape
        self.kernel = kernel
        self.bits = {"int4": 4, "int8": 8}[mode]
        self.codes, self.scales = parts["codes"], parts["scales"]
        groups = self.n*self.k//64
        if (self.codes.shape != (groups, self.bits*8) or self.scales.shape != (groups, 1)
                or self.scales.dtype != torch.float32
                or self.codes.dtype != (torch.uint8 if self.bits == 4 else torch.int8)):
            raise ValueError("Invalid packed matrix")

    def __call__(self, x):
        return self.kernel(x, self.codes, self.scales, self.n, self.k, self.bits)

    def embed(self, ids):
        # Decode only the requested rows of the tied input/output matrix.
        rows = self.codes.view(self.n, -1)[ids]
        if self.bits == 4:
            rows = torch.stack((rows & 15, rows >> 4), -1).float() - 8
        scales = self.scales.view(self.n, -1)[ids]
        return (rows.reshape(-1, self.k//64, 64).float()*scales.unsqueeze(-1)).reshape(-1, self.k)


def prompt_ids(messages, tok):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Provide a conversation ending in a user message.")
    expected = "user"
    ids = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError("Invalid message.")
        role, content = msg.get("role"), msg.get("content")
        if role != expected and not (i == 0 and role == "system"):
            raise ValueError("Use an optional system message then alternating user and assistant turns.")
        if not isinstance(content, str) or not content.strip() or "<eos>" in content:
            raise ValueError("Each message needs plain text without EOS markers.")
        ids.extend(tok.encode(role+"\n").ids)
        ids.extend(tok.encode(content.strip()).ids)
        ids.append(tok.token_to_id("<eos>"))
        expected = "assistant" if role == "user" else "user"
    if expected != "assistant":
        raise ValueError("End the conversation with a user message.")
    return ids + tok.encode("assistant\n").ids


class Engine:
    def __init__(self, root, threads=4, device="cpu", dense=False):
        root = Path(root)
        info = json.loads((root / "bundle.json").read_text())
        self.profile, self.mode = info["profile"], info["precision"]
        self.cfg = c = CONFIGS[self.profile]
        self.name = "vidya-" + self.profile
        if (info["format"] != "vidya-weights-v1" or info["group_size"] != 64
                or self.mode not in ("int4", "int8") or info["config"] != asdict(c)
                or info.get("template") != "vidya-dialogue-v1"):
            raise ValueError("Use an INT4 or INT8 export of a Vidya instruction-tuned checkpoint.")
        path = root / "tokenizer.json"
        if digest(path) != info["tokenizer_sha256"]:
            raise ValueError("Tokenizer checksum mismatch")
        self.tok = Tokenizer.from_file(str(path))
        self.eos = self.tok.token_to_id("<eos>")
        if self.tok.get_vocab_size() != c.vocab or self.eos is None:
            raise ValueError("Unexpected vocabulary")
        self.device = select_device(device)
        self.fingerprint = hashlib.sha256((root / "bundle.json").read_bytes()).hexdigest()
        gpu = self.device.type != "cpu"
        if dense and not gpu:
            raise ValueError("Expanded GPU weights require CUDA or MPS.")
        self.kernel = None if gpu else Kernel(threads)
        with torch.device("meta"):
            shapes = Vidya(c).state_dict()
        self.weights = {}
        if set(shapes) != set(info["weights"]):
            raise ValueError("Incorrect bundle keys")
        for i, (key, spec) in enumerate(shapes.items()):
            entry = info["weights"][key]
            file = root / f"weight-{i:04d}.safetensors"
            if (entry["file"] != file.name or entry["shape"] != list(spec.shape)
                    or digest(file) != entry["sha256"]):
                raise ValueError(f"Invalid bundle file for {key}")
            parts = load_file(str(file), device="cpu")
            if spec.ndim == 2:
                matrix = Matrix(parts, spec.shape, self.mode, self.kernel)
                self.weights[key] = AcceleratorMatrix(matrix, self.device, dense) if gpu else matrix
            else:
                weight = parts["weight"]
                if weight.shape != spec.shape or weight.dtype != torch.float32:
                    raise ValueError("Invalid norm weight")
                self.weights[key] = weight.to(self.device, dtype=torch.float16 if gpu else torch.float32)
        h = c.width//c.heads
        angles = torch.outer(torch.arange(c.context).float(),
                             10000 ** (-torch.arange(0, h, 2).float()/h))
        self.cos, self.sin = angles.cos().to(self.device), angles.sin().to(self.device)

    @torch.inference_mode()
    def forward(self, ids, cache, start, features=False):
        c, w = self.cfg, self.weights
        end = start + len(ids)
        if start < 0 or not ids or end > c.context:
            raise ValueError("Invalid cache position")
        h = c.width//c.heads
        x = w["tokens.weight"].embed(torch.tensor(ids, dtype=torch.long, device=self.cos.device))
        cos, sin = self.cos[start:end].to(x.dtype), self.sin[start:end].to(x.dtype)
        def norm(x, name):
            return F.rms_norm(x, (c.width,), w[name], 1e-5)
        for i in range(c.layers):
            p = f"blocks.{i}."
            qkv = w[p+"qkv.weight"](norm(x, p+"norm1.weight"))
            q, k, v = [part.view(len(ids), -1, h).transpose(0, 1)
                       for part in qkv.split([c.width, c.kv_heads*h, c.kv_heads*h], -1)]
            if i not in cache:
                cache[i] = x.new_empty((2, c.kv_heads, c.context, h))
            keys, values = cache[i].unbind(0)
            keys[:, start:end] = rotate(k, cos, sin)
            values[:, start:end] = v
            repeat = c.heads//c.kv_heads
            mask = None
            if len(ids) > 1:
                mask = torch.arange(end, device=x.device)[None, :] <= torch.arange(start, end, device=x.device)[:, None]
            attn = F.scaled_dot_product_attention(
                rotate(q, cos, sin), keys[:, :end].repeat_interleave(repeat, 0),
                values[:, :end].repeat_interleave(repeat, 0), attn_mask=mask)
            x = x + w[p+"out.weight"](attn.transpose(0, 1).reshape(len(ids), c.width))
            gate, up = w[p+"up.weight"](norm(x, p+"norm2.weight")).chunk(2, dim=-1)
            x = x + w[p+"down.weight"](F.silu(gate)*up)
            if features and i+1 == max(1, 3*c.layers//4):
                return F.normalize(x.float(), dim=-1).sum(0)
        return w["tokens.weight"](norm(x[-1:], "norm.weight"))[0].float()

    @torch.inference_mode()
    def vector(self, text):
        ids = self.tok.encode(text).ids[:min(384, self.cfg.context)]
        if not ids:
            raise ValueError("Cannot embed empty text")
        cache = {}
        total = sum(self.forward(ids[i:i+32], cache, i, features=True)
                    for i in range(0, len(ids), 32))
        return F.normalize(total, dim=0).cpu().numpy().astype("<f4")

    def generate(self, ids, maximum, temperature, cancelled):
        cache, output, emitted = {}, [], ""
        for start in range(0, len(ids), 32):
            if cancelled.is_set():
                return
            logits = self.forward(ids[start:start+32], cache, start)
        for i in range(maximum):
            if cancelled.is_set():
                return
            if temperature:
                token = torch.multinomial((logits/temperature).softmax(0), 1).item()
            else:
                token = logits.argmax().item()
            stop = token == self.eos
            if not stop:
                output.append(token)
            final = stop or i+1 == maximum
            text = self.tok.decode(output)
            if not final:
                text = text.rstrip("\ufffd")
            delta = text[len(emitted):]
            emitted = text
            yield delta, ("stop" if stop else "length") if final else None
            if final or cancelled.is_set():
                return
            logits = self.forward([token], cache, len(ids)+i)

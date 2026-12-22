"""Vidya single-sequence decoder for CPU, Apple Metal and NVIDIA CUDA.

Deepened with stronger speculative decoding, higher-quality sampling,
confidence-based early exit, and better generation controls.
"""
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

from sparse_context import angles, Layout
from gpu_backend import AcceleratorMatrix, select_device
from corpus import CONFIGS, digest
from dialogue import encode_turns, end_ids, turns, reply_ids
from model import Vidya, rope_tables, rotate, route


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
        if (bits not in (4, 8) or k % 64 or not 0 < n <= 1 << 18 or not 0 < k <= 65536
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
        if self.threads == 1 or n <= 16:
            self.fn(*args, 0, n, bits)
            return out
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
        rows = self.codes.view(self.n, -1)[ids]
        if self.bits == 4:
            rows = torch.stack((rows & 15, rows >> 4), -1).float() - 8
        scales = self.scales.view(self.n, -1)[ids]
        return (rows.reshape(-1, self.k//64, 64).float()*scales.unsqueeze(-1)).reshape(-1, self.k)


def prompt_ids(messages, tok, tools=None, choice="auto", think=False):
    """Render a request with the shared vidya-dialogue-v1 template, ready for the reply."""
    ids, _ = encode_turns(turns(messages, tools, choice, final="prompt"), tok)
    return ids + reply_ids(tok, think)


class PromptCache:
    """Single request only. Reuse complete prefix chunks across sequential draft passes."""
    def __init__(self, engine, ids, reserve):
        self.engine = engine
        self.prefix = tuple(ids[:max(0, (len(ids)-1)//32*32)])
        self.capacity = min(engine.cfg.context, len(ids)+reserve)
        self.layers = {}
        self.ready = False
        self.reused = 0

    def begin(self, engine, ids, required):
        if engine is not self.engine or tuple(ids[:len(self.prefix)]) != self.prefix:
            raise ValueError("The draft prefix must belong to this request")
        if required > self.capacity or len(ids) <= len(self.prefix):
            self.layers.clear()
            self.ready = False
            return {}, 0, required
        start = len(self.prefix) if self.ready else 0
        self.reused += start
        return self.layers, start, self.capacity


class Engine:
    def __init__(self, root, threads=4, device="cpu", dense=False, *, prefill=None, expand_mb=0, speculate=0, kv_quant=False):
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
        self.stops = end_ids(self.tok)
        if self.tok.get_vocab_size() != c.vocab or self.eos is None:
            raise ValueError("Unexpected vocabulary")
        self.device = select_device(device)
        self.fingerprint = hashlib.sha256((root / "bundle.json").read_bytes()).hexdigest()
        gpu = self.device.type != "cpu"
        self.prefill = (128 if gpu else 32) if prefill is None else prefill
        if type(self.prefill) is not int or not 1 <= self.prefill <= 512:
            raise ValueError("Choose a prefill batch between 1 and 512")
        if type(expand_mb) is not int or expand_mb < 0 or (expand_mb and (not gpu or dense)):
            raise ValueError("Use a nonnegative expansion budget with packed GPU inference")
        if type(speculate) is not int or not 0 <= speculate <= 16:
            raise ValueError("Choose 0 to 16 speculative tokens")
        if type(kv_quant) is not bool:
            raise ValueError("kv_quant must be boolean")
        self.speculate = speculate
        self.kv_quant = kv_quant
        remaining = expand_mb * 1024**2
        self.expanded_bytes = 0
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
                cost = 2 * spec.numel()
                expand = dense or (cost <= remaining and ".experts." not in key)
                if expand:
                    self.expanded_bytes += cost
                    remaining -= cost
                self.weights[key] = AcceleratorMatrix(matrix, self.device, expand) if gpu else matrix
            else:
                weight = parts["weight"]
                if weight.shape != spec.shape or weight.dtype != torch.float32:
                    raise ValueError("Invalid norm weight")
                self.weights[key] = weight.to(self.device, dtype=torch.float16 if gpu else torch.float32)
        self.cos, self.sin = (t.to(self.device) for t in rope_tables(c))

    @torch.inference_mode()
    def forward(self, ids, cache, start, features=False, *, capacity=None, project_logits=True, all_logits=False, hidden=False):
        c, w = self.cfg, self.weights
        end = start + len(ids)
        capacity = c.context if capacity is None else capacity
        if start < 0 or not ids or not end <= capacity <= c.context:
            raise ValueError("Invalid cache position")
        h = c.width//c.heads
        x = w["tokens.weight"].embed(torch.tensor(ids, dtype=torch.long, device=self.cos.device))
        cos, sin = angles(self, start, end, x.dtype)
        sparse = getattr(self, "sparse", False)
        layout = Layout(start, end, capacity, x.device) if sparse else None
        if sparse and start != cache.get("position", 0):
            raise ValueError("Sparse decoding requires sequential positions")
        if sparse:
            cache["position"] = end
        mask = layout.mask if sparse else None
        if not sparse and len(ids) > 1 and start:
            positions = torch.arange(end, device=x.device)
            mask = positions[None, :] <= positions[start:, None]

        def norm(x, name):
            return F.rms_norm(x, (c.width,), w[name], c.norm_eps)
        for i in range(c.layers):
            p = f"blocks.{i}."
            qkv = w[p+"qkv.weight"](norm(x, p+"norm1.weight"))
            q, k, v = [part.view(len(ids), -1, h).transpose(0, 1)
                       for part in qkv.split([c.width, c.kv_heads*h, c.kv_heads*h], -1)]
            if c.qk_norm:
                q = F.rms_norm(q, (h,), w[p+"q_norm.weight"], 1e-6)
                k = F.rms_norm(k, (h,), w[p+"k_norm.weight"], 1e-6)
            use_kv_q = getattr(self, "kv_quant", False) and not sparse
            if i not in cache:
                if start:
                    raise ValueError("Missing attention prefix")
                if use_kv_q:
                    cache[i] = (
                        torch.empty((2, c.kv_heads, capacity, h), dtype=torch.int8, device=x.device),
                        torch.empty((2, c.kv_heads, capacity, 1), dtype=x.dtype, device=x.device),
                    )
                else:
                    cache[i] = x.new_empty((2, c.kv_heads, layout.size if sparse else capacity, h))
            if sparse:
                keys, values = layout.write(cache[i], rotate(k, cos, sin), v)
            elif use_kv_q:
                q_buf, s_buf = cache[i]
                if q_buf.size(2) < end:
                    raise ValueError("Attention cache capacity exceeded")
                rot_k = rotate(k, cos, sin)
                for idx_kv, tensor in enumerate((rot_k, v)):
                    sc = tensor.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
                    q_buf[idx_kv, :, start:end] = (tensor / sc).round().clamp(-127, 127).to(torch.int8)
                    s_buf[idx_kv, :, start:end] = sc.to(x.dtype)
                keys = q_buf[0, :, :end].to(x.dtype) * s_buf[0, :, :end]
                values = q_buf[1, :, :end].to(x.dtype) * s_buf[1, :, :end]
            else:
                if cache[i].size(2) < end:
                    raise ValueError("Attention cache capacity exceeded")
                keys, values = cache[i].unbind(0)
                keys[:, start:end] = rotate(k, cos, sin)
                values[:, start:end] = v
                keys, values = keys[:, :end], values[:, :end]
            attn = F.scaled_dot_product_attention(
                rotate(q, cos, sin), keys, values,
                attn_mask=mask, is_causal=(not sparse and start == 0 and len(ids) > 1), enable_gqa=True)
            x = x + w[p+"out.weight"](attn.transpose(0, 1).reshape(len(ids), c.width))
            y = norm(x, p+"norm2.weight")
            def project(prefix, inputs):
                gate, up = w[prefix+"up.weight"](inputs).chunk(2, dim=-1)
                return w[prefix+"down.weight"](F.silu(gate)*up)
            if c.experts > 1:
                delta, _ = route(y, w[p+"router.weight"](y), c.top_k,
                                 lambda j, z: project(f"{p}experts.{j}.", z), False, c.route_mass)
                x = x + delta
            else:
                x = x + project(p, y)
            if features and i+1 == max(1, 3*c.layers//4):
                return F.normalize(x.float(), dim=-1).sum(0)
        if not project_logits:
            return None
        head = w["tokens.weight"] if c.tied else w["head.weight"]
        x = norm(x if hidden or all_logits else x[-1:], "norm.weight")
        if hidden:
            return x
        if getattr(self, "adapter", None) is not None:
            x = self.adapter(x)
        logits = head(x).float()
        return logits if all_logits else logits[0]

    @torch.inference_mode()
    def vector(self, text):
        ids = self.tok.encode(text).ids[:min(384, self.cfg.context)]
        if not ids:
            raise ValueError("Cannot embed empty text")
        cache = {}
        total = sum(self.forward(ids[i:i+32], cache, i, features=True, capacity=len(ids))
                    for i in range(0, len(ids), 32))
        return F.normalize(total, dim=0).cpu().numpy().astype("<f4")

    @staticmethod
    def pick(logits, temperature, top_p=1.0, generator=None, seen=(), repetition_penalty=1.0,
             *, min_p=0.0, top_k=0, frequency_penalty=0.0):
        """Improved sampling: min-p + top-k + nucleus with repetition/frequency penalties."""
        if (repetition_penalty > 1.0 or frequency_penalty > 0.0) and seen:
            logits = logits.float().clone()
            recent = seen[-256:]
            if repetition_penalty > 1.0:
                idx = torch.tensor(list(set(recent)), dtype=torch.long, device=logits.device)
                logits[idx] = torch.where(logits[idx] > 0, logits[idx] / repetition_penalty,
                                          logits[idx] * repetition_penalty)
            if frequency_penalty > 0.0:
                counts = {}
                for tok_id in recent:
                    counts[tok_id] = counts.get(tok_id, 0) + 1
                f_idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=logits.device)
                f_cnt = torch.tensor(list(counts.values()), dtype=logits.dtype, device=logits.device)
                logits[f_idx] = logits[f_idx] - float(frequency_penalty) * f_cnt
        if not temperature:
            return logits.argmax().item()
        probs = (logits.float() / max(temperature, 1e-5)).softmax(0)
        if generator is not None or probs.device.type != "cuda":
            probs = probs.cpu()
        # Min-p first (strong coherence)
        if 0.0 < min_p <= 1.0:
            threshold = float(min_p) * probs.max()
            probs = probs.masked_fill(probs < threshold, 0.0)
        # Top-k
        if top_k and 0 < int(top_k) < probs.numel():
            k_vals, k_idx = probs.topk(int(top_k))
            probs = torch.zeros_like(probs).scatter(0, k_idx, k_vals)
        # Nucleus
        if top_p < 1.0:
            probs = probs / probs.sum().clamp_min(1e-12)
            ranked, order = probs.sort(descending=True)
            keep = ranked.cumsum(0) - ranked < top_p
            probs = torch.zeros_like(probs).scatter(0, order, ranked.masked_fill(~keep, 0))
        probs = probs / probs.sum().clamp_min(1e-12)
        return torch.multinomial(probs, 1, generator=generator).item()

    def token_confidence(self, logits) -> float:
        """Probability that the reply ends here (end-of-sequence token), for early exit."""
        probs = torch.softmax(logits.float(), dim=-1)
        return float(probs[list(getattr(self, "stops", None) or {self.eos})].sum())

    def generate(self, ids, maximum, temperature, cancelled, top_p=1.0, seed=None, repetition_penalty=1.0,
                 prompt_cache=None, decode_stats=None, *, min_p=0.05, top_k=0, frequency_penalty=0.0,
                 early_exit_confidence=0.0):
        """Generate with deepened controls.

        early_exit_confidence: if > 0, finish once the end-of-reply probability reaches this
        value after a minimum number of tokens, even when sampling picked another token
        (useful for short factual answers). A confident ordinary word never ends the reply.
        """
        if not ids or maximum < 1 or len(ids) > self.cfg.context:
            raise ValueError("Expected a nonempty prompt and a positive output budget")
        maximum = min(maximum, self.cfg.context - len(ids) + 1)
        capacity = len(ids) + maximum - 1
        cache, offset, output, emitted = {}, 0, [], ""
        if getattr(self, "sparse", False):
            prompt_cache = None
        if prompt_cache is not None:
            cache, offset, capacity = prompt_cache.begin(self, ids, capacity)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        batch = getattr(self, "prefill", 32)
        for start in range(offset, len(ids), batch):
            if cancelled.is_set():
                return
            logits = self.forward(ids[start:start+batch], cache, start, capacity=capacity,
                                  project_logits=start+batch >= len(ids))
        if prompt_cache is not None and cache is prompt_cache.layers:
            prompt_cache.ready = True
        lookup, pending = None, []
        speculate_n = getattr(self, "speculate", 0)
        if (speculate_n and not temperature and repetition_penalty == 1 and frequency_penalty == 0
                and not getattr(self, "sparse", False) and maximum >= 4):
            try:
                from speculation import Lookup
                lookup = Lookup(ids, min(speculate_n, 12))
            except Exception:
                lookup = None
        min_tokens_before_exit = 8
        for i in range(maximum):
            if cancelled.is_set():
                return
            speculated = bool(pending)
            token = pending.pop(0) if pending else self.pick(
                logits, temperature, top_p, generator, seen=output, repetition_penalty=repetition_penalty,
                min_p=min_p, top_k=top_k, frequency_penalty=frequency_penalty)
            stop = token in (getattr(self, "stops", None) or {self.eos})
            # Confidence-based early exit
            if (early_exit_confidence > 0 and i >= min_tokens_before_exit and not stop
                    and not speculated and self.token_confidence(logits) >= early_exit_confidence):
                stop = True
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
            draft = lookup.append(token, 0 if pending else maximum-i-2) if lookup else []
            if pending:
                continue
            if draft:
                scores = self.forward([token, *draft], cache, len(ids)+i, capacity=capacity, all_logits=True)
                pending = lookup.verify(draft, scores.argmax(-1).tolist())
                if decode_stats is not None:
                    decode_stats.update(proposed=lookup.proposed, accepted=lookup.accepted, batches=lookup.batches)
                del scores
            else:
                logits = self.forward([token], cache, len(ids)+i, capacity=capacity)

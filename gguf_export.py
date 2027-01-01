"""Write an exported Vidya folder as one GGUF file for Ollama or llama.cpp, without installing either's tools.

Ollama's direct safetensors import picks Qwen's own prompt format from the architecture and ignores the
Modelfile's TEMPLATE, so Vidya is prompted in a format it was not trained on. GGUF imports use TEMPLATE.

    python gguf_export.py EXPORT_FOLDER            # EXPORT_FOLDER/vidya.gguf, 8-bit
    python gguf_export.py EXPORT_FOLDER --f16      # 16-bit, for `ollama create --quantize q4_K_M`
    cd EXPORT_FOLDER && ollama create vidya -f Modelfile
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from safetensors import safe_open
import torch

U32, F32, BOOL, STRING, ARRAY = 4, 6, 7, 8, 9  # GGUF metadata types
I32 = 5
FLOAT, HALF, Q8 = 0, 1, 8  # ggml tensor types
ALIGN, BLOCK = 32, 32
NORMAL, CONTROL, USER, UNUSED = 1, 3, 4, 5  # token types
NAMES = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
         "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


def tensor_name(name):
    fixed = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    if name in fixed:
        return fixed[name]
    _, _, layer, part = name.split(".", 3)
    return f"blk.{layer}.{NAMES[part.removesuffix('.weight')]}.weight"


def q8(x):
    """ggml Q8_0: per 32 values, a float16 scale and 32 int8s."""
    x = x.reshape(-1, BLOCK)
    scale = np.abs(x).max(axis=1, keepdims=True) / 127
    with np.errstate(divide="ignore", invalid="ignore"):
        ints = np.where(scale > 0, np.rint(x / scale), 0).astype(np.int8)
    out = np.empty(len(x), dtype=[("scale", "<f2"), ("values", "i1", BLOCK)])
    out["scale"], out["values"] = scale[:, 0], ints
    return out.tobytes()


def text(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def value(kind, v):
    if kind == STRING:
        return text(v)
    if kind == ARRAY:
        item, values = v
        return struct.pack("<IQ", item, len(values)) + b"".join(value(item, x) for x in values)
    return struct.pack({U32: "<I", I32: "<i", F32: "<f", BOOL: "<?"}[kind], v)


def vocabulary(folder, size):
    data = json.loads((folder / "tokenizer.json").read_text())
    tokens, kinds = [f"[PAD{i}]" for i in range(size)], [UNUSED] * size
    for token, i in data["model"]["vocab"].items():
        tokens[i], kinds[i] = token, NORMAL
    for added in data["added_tokens"]:
        tokens[added["id"]] = added["content"]
        kinds[added["id"]] = CONTROL if added["special"] else USER
    merges = [m if isinstance(m, str) else " ".join(m) for m in data["model"]["merges"]]
    return tokens, kinds, merges


def convert(folder, out=None, f16=False):
    folder = Path(folder)
    out = Path(out or folder / "vidya.gguf")
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["model_type"] != "qwen3":
        raise SystemExit(f"Only Qwen3-based exports are supported, not {cfg['model_type']}.")
    rope = cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"]
    tokens, kinds, merges = vocabulary(folder, cfg["vocab_size"])
    head = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    eos = cfg["eos_token_id"]
    meta = [("general.architecture", STRING, "qwen3"), ("general.name", STRING, "Vidya"),
            ("general.alignment", U32, ALIGN), ("general.file_type", U32, 1 if f16 else 7),
            ("general.quantization_version", U32, 2),
            ("qwen3.block_count", U32, cfg["num_hidden_layers"]),
            ("qwen3.context_length", U32, cfg["max_position_embeddings"]),
            ("qwen3.embedding_length", U32, cfg["hidden_size"]),
            ("qwen3.feed_forward_length", U32, cfg["intermediate_size"]),
            ("qwen3.attention.head_count", U32, cfg["num_attention_heads"]),
            ("qwen3.attention.head_count_kv", U32, cfg["num_key_value_heads"]),
            ("qwen3.attention.key_length", U32, head), ("qwen3.attention.value_length", U32, head),
            ("qwen3.attention.layer_norm_rms_epsilon", F32, cfg["rms_norm_eps"]),
            ("qwen3.rope.freq_base", F32, float(rope)),
            ("tokenizer.ggml.model", STRING, "gpt2"), ("tokenizer.ggml.pre", STRING, "qwen2"),
            ("tokenizer.ggml.tokens", ARRAY, (STRING, tokens)),
            ("tokenizer.ggml.token_type", ARRAY, (I32, kinds)),
            ("tokenizer.ggml.merges", ARRAY, (STRING, merges)),
            ("tokenizer.ggml.eos_token_id", U32, eos[0] if isinstance(eos, list) else eos),
            ("tokenizer.ggml.add_bos_token", BOOL, False)]
    tensors = []
    for path in sorted(folder.glob("model*.safetensors")):
        with safe_open(path, "pt") as f:
            for name in f.keys():
                shape = f.get_slice(name).get_shape()
                if name == "lm_head.weight" and cfg.get("tie_word_embeddings"):
                    continue
                count = int(np.prod(shape))
                if len(shape) == 1 or (shape[-1] % BLOCK and not f16):
                    kind, size = FLOAT, count * 4
                elif f16:
                    kind, size = HALF, count * 2
                else:
                    kind, size = Q8, count // BLOCK * (BLOCK + 2)
                tensors.append((path, name, shape, kind, size))
    info, offset = b"", 0
    for _, name, shape, kind, size in tensors:
        info += text(tensor_name(name)) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset)
        offset += size + -size % ALIGN
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    header += b"".join(text(k) + struct.pack("<I", kind) + value(kind, v) for k, kind, v in meta) + info
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f:
        f.write(header + b"\0" * (-len(header) % ALIGN))
        for path, name, _, kind, size in tensors:  # one tensor in memory at a time
            with safe_open(path, "pt") as source:
                x = source.get_tensor(name).to(torch.float32).numpy()
            raw = q8(x) if kind == Q8 else x.astype("<f2" if kind == HALF else "<f4").tobytes()
            assert len(raw) == size, name
            f.write(raw + b"\0" * (-size % ALIGN))
    part.replace(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--f16", action="store_true", help="Keep 16-bit weights, to quantize to 4-bit afterwards")
    args = p.parse_args()
    done = convert(args.folder, args.out, args.f16)
    print(f"{done} ({done.stat().st_size / 1e9:.1f} GB)")

"""Stream Vidya distributed checkpoints into versioned SafeTensors bundles."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file

from corpus import CONFIGS, digest
from model import Vidya
from runtime import read_metadata

FORMAT = "vidya-weights-v1"
MODES = ("fp16", "int8", "int4")


def pack(weight, mode, *, tile_elements=8_388_608, optimize=False, importance=None):
    # Bound temporary FP32 quantization buffers even for wide output matrices.
    if weight.ndim == 2 and mode in ("int4", "int8") and weight.numel() > tile_elements:
        if weight.size(1) % 64 or tile_elements < 64:
            raise ValueError("Expected group-64 aligned weights and a positive tile budget")
        cols = weight.size(1)
        rows_total = weight.numel() // 64
        bits = 4 if mode == "int4" else 8
        codes = torch.empty((rows_total, bits*8), dtype=torch.uint8 if bits==4 else torch.int8, device=weight.device)
        scales = torch.empty((rows_total, 1), dtype=torch.float32, device=weight.device)
        if cols <= tile_elements:
            r_step = max(1, tile_elements // cols)
            for r0 in range(0, weight.size(0), r_step):
                r1 = min(weight.size(0), r0 + r_step)
                imp = importance if (importance is None or importance.ndim == 1) else importance[r0:r1]
                part = pack(weight[r0:r1], mode, tile_elements=r_step * cols, optimize=optimize, importance=imp)
                g0, g1 = r0 * (cols // 64), r1 * (cols // 64)
                codes[g0:g1].copy_(part["codes"])
                scales[g0:g1].copy_(part["scales"])
            return dict(codes=codes, scales=scales)
        tile = tile_elements // 64 * 64
        flat_imp = None
        if importance is not None:
            flat_imp = (importance.expand_as(weight) if importance.ndim == 1 else importance).reshape(-1)
        for start in range(0, weight.numel(), tile):
            imp = flat_imp[start:start+tile].reshape(-1, 64) if flat_imp is not None else None
            part = pack(weight.reshape(-1)[start:start+tile].reshape(-1, 64), mode,
                        tile_elements=tile, optimize=optimize, importance=imp)
            span = slice(start//64, start//64 + part["codes"].size(0))
            codes[span].copy_(part["codes"])
            scales[span].copy_(part["scales"])
        return dict(codes=codes, scales=scales)
    if mode not in MODES or not torch.isfinite(weight).all():
        raise ValueError("Unsupported precision or non-finite weights")
    if weight.ndim == 1:
        return {"weight": weight.float().contiguous()}
    if mode == "fp16":
        result = weight.half().contiguous()
        if not torch.isfinite(result).all():
            raise ValueError("FP16 overflow")
        return {"weight": result}
    bits = 8 if mode == "int8" else 4
    bound = (1 << (bits-1)) - 1
    if weight.shape[-1] % 64:
        raise ValueError("Matrix width must be divisible by 64")
    groups = weight.float().reshape(-1, 64)
    if optimize:
        lo, hi = (-8, 7) if bits == 4 else (-127, 127)
        pos_scale = groups.amax(1, keepdim=True).clamp_min(0.0) / float(hi)
        neg_scale = (-groups.amin(1, keepdim=True)).clamp_min(0.0) / float(-lo)
        base = torch.maximum(pos_scale, neg_scale).clamp_min(1e-12)
        if importance is not None:
            imp = importance.to(device=groups.device, dtype=torch.float32)
            if imp.ndim == 1:
                imp = imp.view(1, -1).expand(weight.shape).reshape(-1, 64)
            else:
                imp = imp.reshape(-1, 64)
            w_imp = imp.clamp_min(1e-6)
        else:
            w_imp = None
        best_scale = base.clone()
        best_err = torch.full((groups.size(0), 1), float("inf"), device=groups.device, dtype=torch.float32)
        for alpha in torch.linspace(0.72, 1.0, 17, device=groups.device, dtype=torch.float32):
            cand = (base * alpha).clamp_min(1e-12)
            q_cand = (groups / cand).round().clamp(lo, hi)
            diff2 = (q_cand * cand - groups).square()
            if w_imp is not None:
                diff2 = diff2 * w_imp
            err = diff2.sum(1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, cand, best_scale)
        scale = best_scale
        q = (groups / scale).round_().clamp_(lo, hi).to(torch.int8)
    else:
        scale = groups.abs().amax(1, keepdim=True).clamp_min(1e-12) / bound
        q = (groups / scale).round_().clamp_(-bound, bound).to(torch.int8)
    if bits == 4:
        u = (q + 8).to(torch.uint8)
        q = u[:, 0::2] | (u[:, 1::2] << 4)
    return {"codes": q.contiguous(), "scales": scale.contiguous()}


def unpack(parts, mode, shape):
    if mode == "fp16" or len(shape) == 1:
        weight = parts["weight"]
        if tuple(weight.shape) != tuple(shape):
            raise ValueError("Invalid dense shape")
        return weight
    codes = parts["codes"]
    if mode == "int4":
        codes = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(-1, 64).to(torch.int8) - 8
    return (codes.float() * parts["scales"]).reshape(shape)


class Source:
    """Export only requires the original manifest and tokenizer, not token shards."""
    def __init__(self, root):
        path = root / "manifest.json"
        info = json.loads(path.read_bytes())
        self.name = info["profile"]
        self.cfg = CONFIGS[self.name]
        self.id = digest(path)
        self.tokenizer = root / "tokenizer.json"
        if digest(self.tokenizer) != info["tokenizer_sha256"]:
            raise ValueError("Tokenizer checksum mismatch")


@torch.no_grad()
def export(checkpoint, root, out, mode, *, optimize=False):
    data = Source(root)
    meta = read_metadata(checkpoint, data)
    if out.exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(data.tokenizer, stage / "tokenizer.json")
    with torch.device("meta"):
        shapes = Vidya(data.cfg).state_dict()
    index = {}
    for i, (name, spec) in enumerate(shapes.items()):
        # Partial DCP reads gather just one parameter on the CPU. No optimizer.
        tensor = torch.empty(spec.shape, dtype=torch.float32, device="cpu")
        state = {"model": {name: tensor}}
        dcp.load(state, checkpoint_id=checkpoint)
        path = stage / f"weight-{i:04d}.safetensors"
        save_file(pack(state["model"][name], mode, optimize=optimize), str(path))
        index[name] = dict(file=path.name, shape=list(spec.shape), sha256=digest(path))
        print(f"{i+1}/{len(shapes)} {name}", flush=True)
        del tensor, state
    info = dict(format=FORMAT, precision=mode, profile=data.name, config=asdict(data.cfg),
                source_step=meta["step"], dataset=data.id, template=meta["plan"].get("template"),
                group_size=64, weights=index, tokenizer_sha256=digest(stage / "tokenizer.json"))
    (stage / "bundle.json").write_text(json.dumps(info, indent=2))
    stage.rename(out)


def load_bundle(root, dtype=torch.float32, device="cpu"):
    """Restore dense weights for reference inference. Requires dense model memory."""
    root = Path(root)
    info = json.loads((root / "bundle.json").read_text())
    mode = info["precision"]
    cfg = CONFIGS[info["profile"]]
    if (info["format"] != FORMAT or mode not in MODES or info["config"] != asdict(cfg)
            or info["group_size"] != 64 or digest(root / "tokenizer.json") != info["tokenizer_sha256"]):
        raise ValueError("Invalid Vidya bundle")
    with torch.device("meta"):
        model = Vidya(cfg)
    entries = info["weights"]
    if set(entries) != set(model.state_dict()):
        raise ValueError("Unexpected parameter names")
    for i, (name, param) in enumerate(model.named_parameters()):
        entry = entries[name]
        path = root / f"weight-{i:04d}.safetensors"
        if (entry["file"] != path.name or entry["shape"] != list(param.shape)
                or digest(path) != entry["sha256"]):
            raise ValueError(f"Invalid tensor entry {name}")
        weight = unpack(load_file(str(path)), mode, param.shape)
        module, key = name.rsplit(".", 1)
        setattr(model.get_submodule(module), key,
                torch.nn.Parameter(weight.to(device=device, dtype=dtype), requires_grad=False))
        del weight
    model.reset_rope()
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--precision", choices=MODES, required=True)
    p.add_argument("--optimize-scales", action="store_true", help="Search group-64 scales for minimum MSE")
    args = p.parse_args()
    export(args.checkpoint, args.data, args.out, args.precision, optimize=args.optimize_scales)

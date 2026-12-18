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


def pack(weight, mode, *, tile_elements=8_388_608):
    # Bound temporary FP32 quantization buffers even for wide output matrices.
    if weight.ndim == 2 and mode in ("int4", "int8") and weight.numel() > tile_elements:
        if weight.size(1) % 64 or tile_elements < 64:
            raise ValueError("Expected group-64 aligned weights and a positive tile budget")
        tile = tile_elements // 64 * 64
        rows = weight.numel() // 64
        bits = 4 if mode == "int4" else 8
        codes = torch.empty((rows, bits*8), dtype=torch.uint8 if bits==4 else torch.int8, device=weight.device)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
        for start in range(0, weight.numel(), tile):
            part = pack(weight.reshape(-1)[start:start+tile].reshape(-1,64), mode, tile_elements=tile)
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
def export(checkpoint, root, out, mode):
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
        save_file(pack(state["model"][name], mode), str(path))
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
    args = p.parse_args()
    export(args.checkpoint, args.data, args.out, args.precision)

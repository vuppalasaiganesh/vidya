"""Branch a trained pilot, small or base checkpoint into its long-context or expert variant,
without changing source data or weights."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from corpus import Corpus, CONFIGS
from model import Vidya
from runtime import read_metadata, restore


@torch.no_grad()
def transfer(source, target):
    """Copy dense tensors, splitting corresponding SwiGLU channels into experts."""
    state = source.state_dict()
    for name, param in target.named_parameters():
        if name in state:
            param.copy_(state[name])
    if target.c.experts == 1:
        return
    for old, new in zip(source.blocks, target.blocks):
        gate, value = old.up.weight.chunk(2, dim=0)
        width = target.c.hidden
        for i, expert in enumerate(new.experts):
            segment = slice(i*width, (i+1)*width)
            expert.up.weight.copy_(torch.cat((gate[segment], value[segment]), dim=0))
            # With uniform routing each channel contributes 1/E in expectation.
            expert.down.weight.copy_(old.down.weight[:, segment]*target.c.experts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    variants = sorted(n for n in CONFIGS if n.startswith(("pilot-", "small-", "base-")))
    parser.add_argument("--profile", choices=variants, required=True)
    args = parser.parse_args()
    source = Corpus(args.data)
    if source.name not in ("pilot", "small", "base") or not args.profile.startswith(source.name + "-"):
        parser.error(f"Branch a dense pilot, small or base corpus into one of its own variants, "
                     f"such as {source.name}-long.")
    parent = read_metadata(args.base, source)
    if min(ends[-1] for ends in source.ends.values()) <= CONFIGS[args.profile].context:
        parser.error("Each split must exceed the new context length")
    args.out.mkdir(parents=True, exist_ok=False)
    folder = args.out/"data"
    folder.mkdir()
    manifest = dict(source.info, profile=args.profile)
    # Link immutable inputs instead of copying or changing the original files.
    for split in manifest["shards"].values():
        for entry in split:
            file = entry["file"]
            if Path(file).name != file:
                raise ValueError("Expected a flat shard directory")
            (folder/file).symlink_to((args.data/file).resolve(strict=True))
    (folder/"tokenizer.json").symlink_to((args.data/"tokenizer.json").resolve(strict=True))
    (folder/"manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))
    data = Corpus(folder)
    torch.manual_seed(42)
    old = Vidya(source.cfg)
    restore(args.base, old)
    net = Vidya(data.cfg)
    transfer(old, net)
    # Model-only initialization for a fresh schedule. Never reuse dense optimizer state.
    import torch.distributed.checkpoint as dcp
    stage = args.out/"initial.partial"
    dcp.save({"model": net.state_dict()}, checkpoint_id=stage)
    meta = dict(step=0, parent=str(args.base), config=asdict(data.cfg), dataset=data.id,
                plan=dict(stage="branch", seed=42, template=parent["plan"].get("template")))
    (stage/"state.json").write_text(json.dumps(meta, indent=2))
    stage.rename(args.out/"initial")


if __name__ == "__main__":
    main()

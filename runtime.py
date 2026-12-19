"""Shared process group, FSDP2 materialization and distributed checkpoint I/O."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict, get_state_dict, set_model_state_dict, set_state_dict)
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from corpus import Corpus
from model import Vidya


class Runtime:
    def __init__(self, device):
        self.device = device
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        # Free cloud GPUs (T4, P100) lack bfloat16: use FP16 autocast with loss scaling.
        self.half = device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
        self.scaler = torch.amp.GradScaler("cuda") if self.half else None

    def backward(self, loss):
        (self.scaler.scale(loss) if self.scaler else loss).backward()

    def step(self, net, opt, clip=1.0):
        """Clip and apply gradients. Returns the gradient norm, or None for a step
        that FP16 loss scaling skipped because of an overflow."""
        if self.scaler:
            self.scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, foreach=False)
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        finite = torch.isfinite(norm).item()
        if self.scaler:
            self.scaler.step(opt)
            self.scaler.update()
            return norm.item() if finite else None
        if not finite:
            raise FloatingPointError("Non-finite gradient")
        opt.step()
        return norm.item()

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def sum(self, tensor):
        if self.world > 1:
            dist.all_reduce(tensor)
        return tensor

    def emit(self, event, path=None):
        if self.rank == 0:
            line = json.dumps(event, allow_nan=False, sort_keys=True)
            print(line, flush=True)
            if path:
                with path.open("a") as f:
                    f.write(line + "\n")

    def precision(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16 if self.half else torch.bfloat16)
        return nullcontext()

    def build(self, data, seed):
        torch.manual_seed(seed)
        if self.world == 1:
            return Vidya(data.cfg).to(self.device)
        with torch.device("meta"):
            net = Vidya(data.cfg)
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32,
            reduce_dtype=torch.float32)
        for block in net.blocks:
            fully_shard(block, mp_policy=policy, reshard_after_forward=True)
        fully_shard(net, mp_policy=policy, reshard_after_forward=False)
        net.to_empty(device=self.device)
        net.reset_parameters()
        return net


@contextmanager
def session(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not torch.cuda.is_available():
        raise RuntimeError("Multi-process execution requires CUDA and NCCL")
    choice = getattr(args, "device", "auto")
    device = torch.device("cpu")
    if torch.cuda.is_available() and choice in ("auto", "cuda"):
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    elif torch.backends.mps.is_available() and choice in ("auto", "mps") and world == 1:
        # Apple GPU for single-process pilots. Training stays in FP32 there.
        device = torch.device("mps")
    elif choice not in ("auto", "cpu"):
        raise RuntimeError(f"Requested device {choice} is not available")
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        rt = Runtime(device)
        if rt.half and world > 1:
            raise RuntimeError("Multi-GPU training needs bfloat16 GPUs (A100, H100, L4, RTX 30/40). "
                               "On T4 or P100, train on one GPU.")
        data = Corpus(args.data, verify=args.verify)
        if data.name.startswith(("13b", "31b")) and (not getattr(args, "allow_large", False) or world < 2):
            raise ValueError("Large profiles require --allow-large and a multi-GPU launch")
        if data.name.startswith("8b") and (not args.allow_8b or world < 2):
            raise ValueError("8B requires --allow-8b and a multi-GPU launch")
        if world > 1:
            identities = [None] * world
            dist.all_gather_object(identities, data.id)
            if len(set(identities)) != 1:
                raise ValueError("Ranks have different manifests")
        yield rt, data
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def common(parser):
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="Hash all shards on each worker")
    parser.add_argument("--allow-8b", action="store_true")
    parser.add_argument("--allow-large", action="store_true", help="Enable profiles above 8B")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--no-recompute", action="store_true",
                        help="Keep activations instead of recomputing them; faster for small models")


def save(rt, root, net, opt, metadata):
    final = root / f"step-{metadata['step']:09d}"
    tmp = final.with_suffix(".partial")
    if not rt.rank:
        tmp.mkdir(parents=True, exist_ok=False)
        if final.exists():
            raise FileExistsError(final)
    rt.barrier()
    model_state, optim_state = get_state_dict(net, opt)
    dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=tmp)
    rt.barrier()
    if not rt.rank:
        (tmp / "state.json").write_text(json.dumps(metadata, indent=2))
        tmp.rename(final)
    rt.barrier()


def read_metadata(path, data):
    if path.suffix == ".partial":
        raise ValueError("Incomplete checkpoint")
    info = json.loads((path / "state.json").read_text())
    if info["dataset"] != data.id or info["config"] != asdict(data.cfg):
        raise ValueError("Checkpoint does not match the model or dataset manifest")
    return info


def restore(path, net, opt=None):
    if opt is None:
        model_state = get_model_state_dict(net)
        dcp.load({"model": model_state}, checkpoint_id=path)
        set_model_state_dict(net, model_state)
    else:
        model_state, optim_state = get_state_dict(net, opt)
        dcp.load({"model": model_state, "optimizer": optim_state}, checkpoint_id=path)
        set_state_dict(net, opt, model_state_dict=model_state, optim_state_dict=optim_state)

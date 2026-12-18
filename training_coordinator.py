"""Pull-based Vidya workers. Only the holder of a live lease can advance a run."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import uuid

from training_store import Store, artifact, digest, safe

ROOT = Path(__file__).resolve().parent
ROLES = ("audit", "train", "evaluate", "adapt")


def job(kind, **fields):
    return dict(kind=kind, attempts=0, **fields)


def enqueue(state, snapshot):
    if state["mode"] != "adapt" or any(j.get("snapshot") == snapshot for j in state["jobs"]):
        raise ValueError("Expected a new full snapshot for an adapter queue")
    if any("result" not in j for j in state["jobs"]):
        raise ValueError("Finish the current adapter round first")
    state["jobs"].append(job("adapt", snapshot=snapshot, parent=state.get("head")))
    return state, None


def claim(state, role, owner, seconds, now):
    if not state:
        raise ValueError("Initialize the queue first")
    if role == "train" and any(j["kind"] == "audit" and "result" not in j for j in state["jobs"]):
        return None, None
    for index, task in enumerate(state["jobs"]):
        if task["kind"] != role or "result" in task or task.get("expires", 0) > now:
            continue
        task.update(owner=owner, expires=now+seconds, token=uuid.uuid4().hex,
                    attempts=task["attempts"]+1)
        return state, (index, task, state)
    return None, None


def finish(state, index, token, result, now):
    task = state["jobs"][index]
    if task.get("token") != token or task.get("expires", 0) <= now:
        raise ValueError("Lease expired or replaced. Ignoring stale result.")
    if task["kind"] in ("train", "adapt"):
        if task["parent"] != state.get("head"):
            raise ValueError("Checkpoint lineage changed")
        if task["kind"] == "train":
            step = result["step"]
            if not task["start"] < step <= task["end"]:
                raise ValueError("Invalid training interval")
            state["step"] = step
            state["jobs"].append(job("evaluate", step=step, parent=result["ref"]))
            if step < state["plan"]["steps"]:
                state["jobs"].append(segment(state, step, result["ref"]))
        elif result["paused"]:
            state["jobs"].append(job("adapt", snapshot=task["snapshot"], parent=result["ref"]))
        state["head"] = result["ref"]
    task["result"] = result
    del task["token"], task["expires"]
    return state, None


def segment(state, start, parent):
    return job("train", start=start, end=min(start+state["chunk"], state["plan"]["steps"]),
               parent=parent)


def checkpoint(path, state):
    meta = json.loads((path/"state.json").read_bytes())
    plan = state["plan"]
    step = meta["step"]
    if (path.name.endswith(".partial") or meta["dataset"] != state["dataset"]
            or meta["plan"] != plan or not 0 < step <= plan["steps"]
            or meta["cursor"] != step*plan["world"]*plan["batch"]*plan["accumulate"]):
        raise ValueError("Incomplete or incompatible checkpoint")
    paths = [path/"state.json", path/".metadata", *sorted(path.glob("*.distcp"))]
    if len(paths) < 3 or any(not p.is_file() or not p.stat().st_size for p in paths):
        raise ValueError("Missing distributed checkpoint files")
    return step, paths


def initialize(args):
    if args.command == "init-adapter":
        state = dict(mode="adapt", bundle=digest(args.bundle/"bundle.json"), jobs=[])
        enqueue(state, digest(args.snapshot))
        return state, {}
    raw = (args.data/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["format"] != "vidya-u16le-v1":
        raise ValueError("Use a prepared Vidya corpus")
    plan = dict(world=args.world, steps=args.steps, batch=args.batch, accumulate=args.accumulate,
                seed=args.seed, lr=args.lr, warmup=args.warmup, z_loss=args.z_loss)
    if args.resume:
        plan = json.loads((args.resume/"state.json").read_bytes())["plan"]
    if (min(plan[k] for k in ("world", "steps", "batch", "accumulate")) < 1
            or not 0 <= plan["warmup"] < plan["steps"] or not 0 < plan["lr"] < 1
            or not 0 <= plan["z_loss"] < 1 or args.chunk < 1):
        raise ValueError("Invalid schedule")
    profile = manifest["profile"]
    if profile.startswith(("13b", "31b")):
        raise ValueError("Coordinator supports profiles up to 8B")
    if profile.startswith("8b") and plan["world"] < 2:
        raise ValueError("8B pretraining needs one multi-GPU host. Use init-adapter for a single GPU.")
    jobs = [job("audit", file=safe(item["file"]), sha=item["sha256"], size=item["tokens"]*2)
            for split in ("train", "validation", "test") for item in manifest["shards"][split]]
    if not jobs:
        raise ValueError("Empty corpus")
    state = dict(mode="train", dataset=digest(args.data/"manifest.json"), profile=profile,
                 plan=plan, chunk=args.chunk, jobs=jobs, step=0)
    files = {}
    if args.resume:
        step, paths = checkpoint(args.resume, state)
        if step >= plan["steps"]:
            raise ValueError("Training schedule already complete")
        state["step"] = step
        state["head"], files = artifact(paths)
    jobs.append(segment(state, state["step"], state.get("head")))
    return state, files


def launch(command):
    subprocess.run([str(x) for x in command], check=True)


def execute(store, state, task, args):
    role = task["kind"]
    if role == "audit":
        path = args.data/safe(task["file"])
        if path.stat().st_size != task["size"] or digest(path) != task["sha"]:
            raise ValueError("Shard verification failed")
        return {"verified": True}, {}
    if args.work.resolve().is_relative_to(ROOT):
        raise ValueError("Keep worker scratch space outside Git")
    folder = args.work/task["token"]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    parent = store.fetch(task["parent"], folder/"parent") if task["parent"] else None
    if role == "adapt":
        import torch
        from continual_learning import load
        from corpus import CONFIGS
        if not torch.cuda.is_available():
            raise ValueError("Adapter worker needs CUDA")
        output = folder/"learning.safetensors"
        cmd = [sys.executable, ROOT/"continual_learning.py", "train", "--bundle", args.bundle,
               "--snapshot", args.snapshot, "--minutes", args.minutes, "--out", output]
        if parent:
            cmd += ["--previous", parent/output.name]
        launch(cmd)
        cfg = CONFIGS[json.loads((args.bundle/"bundle.json").read_bytes())["profile"]]
        meta, _ = load(output, state["bundle"], cfg.width, "cpu")
        if digest(args.snapshot) != task["snapshot"]:
            raise ValueError("Snapshot changed during the session")
        ref, files = artifact([output])
        return dict(ref=ref, paused=bool(meta.get("pending")), accepted=meta["accepted"]), files

    plan = state["plan"]
    cmd = [sys.executable]
    if plan["world"] > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", plan["world"]]
    if plan["world"] > 1 and args.device not in ("auto", "cuda"):
        raise ValueError("Multi-GPU jobs require CUDA")
    cmd += [ROOT/("pretrain.py" if role == "train" else "evaluate.py"),
            "--data", args.data, "--device", args.device]
    if args.verify:
        cmd.append("--verify")
    if state["profile"].startswith("8b"):
        cmd.append("--allow-8b")
    if role == "evaluate":
        report = folder/"report.jsonl"
        launch(cmd+["--checkpoint", parent, "--windows", args.windows, "--report", report])
        result = json.loads(report.read_text().splitlines()[-1])
        if (result["step"] != task["step"] or result["dataset"] != state["dataset"]
                or not math.isfinite(result["loss_nats"])):
            raise ValueError("Invalid validation result")
        result.pop("checkpoint", None)
        return result, {}
    run = folder/"run"
    for key in ("steps", "seed", "batch", "accumulate", "lr", "warmup", "z_loss"):
        cmd.extend(["--"+key.replace("_", "-"), plan[key]])
    if parent:
        cmd += ["--resume", parent]
    launch(cmd+["--run", run, "--external-eval", "--until-step", task["end"],
                "--stop-after-minutes", args.minutes, "--save-every", plan["steps"]])
    outputs = list(run.glob("step-*/state.json"))
    if len(outputs) != 1:
        raise ValueError("Expected one complete session checkpoint")
    step, paths = checkpoint(outputs[0].parent, state)
    ref, files = artifact(paths)
    return dict(step=step, ref=ref), files


def worker(store, args):
    for _ in range(args.limit):
        def take(state):
            if not state:
                raise ValueError("Initialize the queue first")
            if args.role == "adapt":
                if (not args.snapshot or not args.bundle or state.get("bundle") != digest(args.bundle/"bundle.json")):
                    raise ValueError("Supply the matching bundle and snapshot")
                pending = next((j for j in state["jobs"] if "result" not in j), None)
                if pending and pending["snapshot"] != digest(args.snapshot):
                    raise ValueError("Wrong snapshot for this round")
            elif not args.data or state.get("dataset") != digest(args.data/"manifest.json"):
                raise ValueError("Supply the matching corpus")
            return claim(state, args.role, args.name, 60*args.lease, time.time())
        leased = store.update(take)
        if leased is None:
            print("No eligible work")
            return
        index, task, state = leased
        print("Claimed", args.role, index, "until", task["expires"], flush=True)
        try:
            result, files = execute(store, state, task, args)
            store.update(lambda s: finish(s, index, task["token"], result, time.time()), files)
        except Exception:
            def release(s):
                j = s["jobs"][index]
                if j.get("token") != task["token"]:
                    return None, None
                j["expires"] = 0
                return s, None
            store.update(release)
            raise
        print("Completed", index, json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, help="Private hf://owner/repo or shared POSIX directory")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--data", type=Path, required=True)
    init.add_argument("--resume", type=Path)
    for name, default in dict(world=1, steps=500, batch=1, accumulate=4, warmup=25,
                              chunk=50, seed=42, lr=3e-4, z_loss=1e-4).items():
        init.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    adapt = sub.add_parser("init-adapter")
    adapt.add_argument("--bundle", type=Path, required=True)
    for p in (adapt, sub.add_parser("enqueue")):
        p.add_argument("--snapshot", type=Path, required=True)
    sub.add_parser("status")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    work = sub.add_parser("worker")
    work.add_argument("role", choices=ROLES)
    work.add_argument("--name", required=True, type=safe)
    work.add_argument("--verify", action="store_true", help="Recheck all training or evaluation shards on this host")
    for key in ("data", "snapshot", "bundle", "work"):
        work.add_argument("--"+key, type=Path)
    work.add_argument("--device", choices=("cuda", "cpu", "mps", "auto"), default="auto")
    for key, default in dict(lease=90, minutes=45, limit=1, windows=32).items():
        work.add_argument("--"+key, type=int, default=default)
    args = parser.parse_args()
    store = Store(args.store)
    if args.command.startswith("init"):
        initial, files = initialize(args)
        def create(state):
            if state is not None:
                raise ValueError("Queue already exists")
            return initial, None
        store.update(create, files)
    elif args.command == "enqueue":
        snapshot = digest(args.snapshot)
        store.update(lambda s: enqueue(s, snapshot))
    elif args.command == "worker":
        if (min(args.limit, args.windows, args.minutes) < 1 or args.lease <= args.minutes
                or (args.role != "audit" and not args.work)):
            parser.error("Provide --work, positive counts and a lease longer than the session")
        worker(store, args)
    else:
        state, _ = store.read()
        if not state:
            parser.error("Queue not initialized")
        if args.command == "fetch":
            if not state.get("head"):
                parser.error("No checkpoint yet")
            if args.out.resolve().is_relative_to(ROOT):
                parser.error("Fetch checkpoints outside Git")
            store.fetch(state["head"], args.out)
        else:
            print("Mode", state["mode"], "step", state.get("step"), "head", state.get("head", {}).get("id"))
            for i, j in enumerate(state["jobs"]):
                status = "done" if "result" in j else "leased" if j.get("expires", 0) > time.time() else "waiting"
                print(i, j["kind"], status, j["attempts"], j.get("owner", "-"),
                      j.get("result", {}).get("loss_nats", ""))


if __name__ == "__main__":
    main()

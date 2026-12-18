"""Train in parts on free GPU sessions (Kaggle, Colab) or a laptop, resuming each time.

Each call is one session: it finds the newest complete checkpoint, continues the
same schedule until the time budget, saves, runs a quick benchmark and prunes
older checkpoints. The schedule is fixed in RUNS/plan.json on the first session
so every later session resumes exactly.

    python recipes/free_gpu.py --data DATA --runs RUNS --profile small --tokens 2.5e9 --minutes 500

Where checkpoints live between sessions:
* the same RUNS folder (laptop, or a mounted Google Drive on Colab);
* --previous DIR for read-only folders such as a Kaggle notebook's earlier
  output attached as input (repeatable);
* --hub-repo USER/NAME to sync through a private Hugging Face model repo
  (needs `pip install huggingface_hub` and an HF_TOKEN with write access).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# Tokens per optimizer step, micro-batch and peak learning rate that fit a 16 GB T4.
PLANS = {
    "pilot": dict(batch=16, accumulate=2, lr=1e-3, warmup=200),
    "small": dict(batch=8, accumulate=8, lr=6e-4, warmup=1000),
    "base": dict(batch=4, accumulate=16, lr=3e-4, warmup=1500),
}


def checkpoints(folders):
    found = []
    for folder in folders:
        folder = Path(folder)
        for state in [*folder.glob("step-*/state.json"), *folder.glob("*/step-*/state.json")]:
            try:
                step = json.loads(state.read_text())["step"]
            except (ValueError, KeyError, OSError):
                continue
            if not state.parent.name.endswith(".partial"):
                found.append((step, state.parent))
    return sorted(found)


def make_plan(args, manifest):
    sys.path.insert(0, str(ROOT))
    from corpus import CONFIGS
    context = CONFIGS[manifest["profile"]].context
    base = dict(PLANS[args.profile])
    for key in ("batch", "accumulate"):
        if getattr(args, key, None):
            base[key] = getattr(args, key)
    per_step = base["batch"] * base["accumulate"] * context
    steps = max(base["warmup"] + 10, int(args.tokens // per_step))
    return dict(profile=args.profile, steps=steps, tokens=steps * per_step, seed=args.seed,
                save_every=args.save_every, eval_every=args.save_every, eval_windows=64, **base)


def hub_pull(repo, runs):
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, repo_type="model", local_dir=runs / ".hub",
                             token=os.environ.get("HF_TOKEN"))
    return Path(path)


def hub_push(repo, folder, plan_file, bench):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    name = f"{folder.parent.name}/{folder.name}"
    api.upload_folder(repo_id=repo, folder_path=str(folder), path_in_repo=name,
                      commit_message=f"Checkpoint {name}")
    for extra in (plan_file, bench):
        if extra.exists():
            api.upload_file(repo_id=repo, path_or_fileobj=str(extra), path_in_repo=extra.name)
    # Keep only the newest checkpoint folder in the repo to stay within free storage.
    files = api.list_repo_files(repo)
    old = sorted({f.split("/step-")[0] + "/step-" + f.split("/step-")[1].split("/")[0]
                  for f in files if "/step-" in f} - {name})
    for path in old:
        api.delete_folder(path, repo_id=repo, commit_message=f"Prune {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="Folder from prepare.py")
    p.add_argument("--runs", type=Path, required=True, help="Writable folder for this session's output")
    p.add_argument("--profile", choices=PLANS, help="Needed on the first session only")
    p.add_argument("--tokens", type=float, default=2.5e9, help="Total training tokens (first session)")
    p.add_argument("--minutes", type=float, default=500, help="Training time for this session")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--batch", type=int, help="Micro-batch override (first session)")
    p.add_argument("--accumulate", type=int, help="Gradient accumulation override (first session)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--previous", type=Path, action="append", default=[], help="Read-only earlier runs")
    p.add_argument("--hub-repo", help="Private Hugging Face repo to sync checkpoints through")
    p.add_argument("--keep", type=int, default=2, help="Checkpoints to keep in --runs")
    p.add_argument("--bench-limit", type=int, default=300, help="Examples per quick benchmark; 0 skips")
    args = p.parse_args()

    runs = args.runs.expanduser()
    runs.mkdir(parents=True, exist_ok=True)
    sources = [runs, *[d.expanduser() for d in args.previous]]
    if args.hub_repo:
        try:
            sources.append(hub_pull(args.hub_repo, runs))
        except Exception as exc:  # first session: the repo does not exist yet
            print(f"No checkpoints pulled from {args.hub_repo}: {exc}", flush=True)
    plan_file = runs / "plan.json"
    for folder in sources[1:]:
        if not plan_file.exists() and (folder / "plan.json").exists():
            shutil.copy(folder / "plan.json", plan_file)
    manifest = json.loads((args.data / "manifest.json").read_text())
    if plan_file.exists():
        plan = json.loads(plan_file.read_text())
    else:
        if not args.profile:
            p.error("First session: give --profile.")
        if args.profile != manifest["profile"]:
            p.error(f"Data was prepared for {manifest['profile']}; use --profile {manifest['profile']}.")
        plan = make_plan(args, manifest)
        plan_file.write_text(json.dumps(plan, indent=2))
    if manifest["profile"] != plan["profile"]:
        p.error(f"Data was prepared for {manifest.get('profile')}, plan is for {plan['profile']}.")

    found = checkpoints(sources)
    latest = found[-1] if found else None
    if latest and latest[0] >= plan["steps"]:
        print(f"Training is complete at step {latest[0]}: {latest[1]}")
        return
    session = runs / time.strftime("session-%Y%m%d-%H%M%S")
    command = [sys.executable, str(ROOT / "pretrain.py"), "--data", str(args.data), "--run", str(session),
               "--steps", str(plan["steps"]), "--warmup", str(plan["warmup"]), "--lr", str(plan["lr"]),
               "--batch", str(plan["batch"]), "--accumulate", str(plan["accumulate"]),
               "--save-every", str(plan["save_every"]), "--eval-every", str(plan["eval_every"]),
               "--eval-windows", str(plan["eval_windows"]), "--seed", str(plan["seed"]),
               "--stop-after-minutes", str(args.minutes)]
    if plan["profile"] == "pilot":
        command.append("--no-recompute")
    if latest:
        command += ["--resume", str(latest[1])]
    print(f"Step {latest[0] if latest else 0} of {plan['steps']} "
          f"({plan['tokens'] / 1e9:.2f}B tokens). Running:\n" + " ".join(command), flush=True)
    done = subprocess.run(command, cwd=ROOT)
    if done.returncode:
        sys.exit(done.returncode)

    newest = checkpoints([session])[-1][1]
    bench = runs / "bench.jsonl"
    if args.bench_limit:
        subprocess.run([sys.executable, str(ROOT / "benchmarks.py"), "run", "--data", str(args.data),
                        "--checkpoint", str(newest), "--tasks", "hellaswag,arc_easy,arc_challenge",
                        "--limit", str(args.bench_limit), "--out", str(bench)], cwd=ROOT)
    local = [c for c in checkpoints([runs]) if c[1] != newest]
    for _, old in local[:max(0, len(local) - (args.keep - 1))]:
        shutil.rmtree(old)
    if args.hub_repo:
        hub_push(args.hub_repo, newest, plan_file, bench)
    step = json.loads((newest / "state.json").read_text())["step"]
    print(f"Session saved step {step} of {plan['steps']} at {newest}. "
          f"{100 * step / plan['steps']:.1f}% done. Run this again to continue.")


if __name__ == "__main__":
    main()

"""One Kaggle GPU session of the open-weights track (python pipeline.py open).

Runs as a Kaggle script with GPU and internet on, and the Vidya code attached as a
private dataset (see TRAINING_PLAN.md, "Kaggle"). Each session:

1. copies the code to /tmp and builds the packed kernel;
2. restores the last session's work, if an earlier output of this notebook is attached;
3. downloads the base weights to /tmp (kept out of the saved output);
4. runs the pipeline with a session time budget, so training pauses and saves before
   Kaggle's 12-hour limit; the next session continues from the saved step.

Everything worth keeping is in /kaggle/working/work, which Kaggle saves as the output.

Settings come from the environment, with defaults for a first run:
VIDYA_PROFILE (qwen3-1.7b), VIDYA_STEPS (3000), VIDYA_PREFER (0), VIDYA_SESSION_MINUTES (690).
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BEGAN = time.time()
PROFILE = os.environ.get("VIDYA_PROFILE", "qwen3-1.7b")
STEPS = int(os.environ.get("VIDYA_STEPS", "3000"))
PREFER = int(os.environ.get("VIDYA_PREFER", "0"))
SESSION = float(os.environ.get("VIDYA_SESSION_MINUTES", "690"))
INPUT, WORK, CODE = Path("/kaggle/input"), Path("/kaggle/working/work"), Path("/tmp/vidya")


def run(*cmd, check=True, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(c) for c in cmd], check=check, **kw)


def find(pattern):
    return sorted(INPUT.glob(pattern)) if INPUT.exists() else []


def fetch_code():
    if not CODE.exists():
        found = [p for depth in ("*", "*/*", "*/*/*") for p in find(f"{depth}/pipeline.py")]
        archives = [p for depth in ("*", "*/*", "*/*/*") for p in find(f"{depth}/vidya-code.tar.gz")]
        if found:
            shutil.copytree(found[0].parent, CODE, ignore=shutil.ignore_patterns(".git", "*.so", "*.dylib"))
        elif archives:
            CODE.mkdir(parents=True)
            run("tar", "-xzf", archives[0], "-C", CODE)
        else:
            raise SystemExit("Attach the Vidya code dataset (vidya-code.tar.gz or a folder with pipeline.py).")


def setup():
    fetch_code()
    run(sys.executable, "-m", "pip", "install", "-q", "tokenizers>=0.21,<1", "safetensors>=0.5", "pyarrow>=17",
        "huggingface_hub>=0.30", "bitsandbytes>=0.45")
    run("make", "packed.so", cwd=CODE)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No GPU: set Accelerator to GPU T4 x1 in the notebook settings.")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GB; torch {torch.__version__}", flush=True)


def restore():
    """Continue from the newest earlier session attached as input."""
    if (WORK / "pipeline.json").exists():
        return
    earlier = [p for depth in ("*", "*/*", "*/*/*") for p in find(f"{depth}/work/pipeline.json")]
    if not earlier:
        print("First session: starting fresh.", flush=True)
        return
    newest = max(earlier, key=lambda p: p.stat().st_mtime).parent
    print(f"Continuing from {newest}", flush=True)
    shutil.copytree(newest, WORK)
    state = json.loads((WORK / "pipeline.json").read_text())
    state.pop("benchmarks", None)  # the benchmark cache lives outside the saved output
    (WORK / "pipeline.json").write_text(json.dumps(state, indent=2))


def extra_data(into=Path("/tmp/extra")):
    """Training data attached as a dataset: NAME-train.jsonl becomes /tmp/extra/NAME/train.jsonl."""
    folders = []
    for path in sorted(p for depth in ("*", "*/*") for p in find(f"{depth}/*-train.jsonl")):
        name = path.name[: -len("-train.jsonl")]
        target = into / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target / "train.jsonl")
        valid = path.with_name(f"{name}-valid.jsonl")
        if valid.exists():
            shutil.copy(valid, target / "valid.jsonl")
        folders.append(target)
    print(f"Extra training data: {[f.name for f in folders] or 'none'}", flush=True)
    return folders


def weights():
    from huggingface_hub import snapshot_download
    sys.path.insert(0, str(CODE))
    from pipeline import OPEN_REPOS
    folder = Path("/tmp/weights") / PROFILE
    snapshot_download(OPEN_REPOS[PROFILE], local_dir=folder,
                      allow_patterns=["*.json", "*.safetensors", "LICENSE*", "NOTICE*", "*.txt"])
    return folder


def report():
    state = json.loads((WORK / "pipeline.json").read_text()) if (WORK / "pipeline.json").exists() else {}
    print("\nStages done:", ", ".join(k for k, v in state.items() if v.get("done")) or "none")
    steps = sorted((WORK / "adapt").glob("step-*/adapter.json"))
    if steps:
        meta = json.loads(steps[-1].read_text())
        print(f"Training: step {meta['step']} of {STEPS}, validation loss {meta['valid']}")
        for old in steps[:-2]:  # keep the newest two adapters to stay under Kaggle's output limit
            shutil.rmtree(old.parent)
    finished = all(state.get(k, {}).get("done") for k in ("adapt", "export", "safety_eval"))
    print("Finished: the bundle is in work/exports." if finished else
          "Paused: run a new session with this output attached to continue.")


def main():
    setup()
    restore()
    folder = weights()
    WORK.mkdir(parents=True, exist_ok=True)
    left = SESSION - (time.time() - BEGAN) / 60
    command = [sys.executable, "pipeline.py", "open", "--work", WORK, "--weights", folder, "--profile", PROFILE,
               "--adapt-steps", STEPS, "--session-minutes", int(left)] + (["--prefer", PREFER] if PREFER else [])
    extra = extra_data()
    if extra:
        command += ["--extra", *extra]
    result = run(*command, check=False, cwd=CODE)  # a paused run still saves this session's output
    report()
    return result.returncode


if __name__ == "__main__":
    main()

"""Start a Kaggle GPU session of the open-weights track from this computer.

Needs the Kaggle CLI (pip install kaggle) signed in once with `kaggle auth login`.
Your Kaggle account must be phone verified to use GPUs and the internet.

    python recipes/kaggle_push.py                      # first session: upload code, start training
    python recipes/kaggle_push.py --continue           # next session: continue from the last output
    python recipes/kaggle_push.py --status             # is it running, finished or failed?
    python recipes/kaggle_push.py --download OUT       # fetch the session's log and output

The code goes up as a *private* dataset (USER/vidya-code) built with `git archive`, so
only committed files are sent. The notebook (USER/vidya-train) is private too.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
# The CLI installed next to this Python (a virtual environment), else the one on PATH.
CLI = str(Path(sys.executable).with_name("kaggle")) if Path(sys.executable).with_name("kaggle").exists() else "kaggle"
KERNEL, DATASET, EXTRA = "vidya-train", "vidya-code", "vidya-extra-data"


def kaggle(*args, check=True):
    print("$ kaggle", " ".join(map(str, args)), flush=True)
    result = subprocess.run([CLI, *map(str, args)], text=True, capture_output=True)
    print(result.stdout + result.stderr, end="", flush=True)
    if check and result.returncode:
        raise SystemExit(f"kaggle {args[0]} {args[1]} failed")
    return result


def username():
    """Your Kaggle user name, as the CLI's own configuration reports it."""
    try:
        view = subprocess.run([CLI, "config", "view"], text=True, capture_output=True).stdout
    except FileNotFoundError:
        raise SystemExit("Install the Kaggle CLI first: pip install kaggle")
    for line in view.splitlines():
        if line.strip().startswith("- username:"):
            name = line.split(":", 1)[1].strip()
            if name and name != "None":
                return name
    raise SystemExit("Sign the Kaggle CLI in first: kaggle auth login")


def upload_code(user, folder):
    """Send the committed code as a private dataset, as a new version if it exists."""
    (folder / "vidya-code.tar.gz").unlink(missing_ok=True)
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", folder / "vidya-code.tar.gz", "HEAD"],
                   cwd=ROOT, check=True)
    (folder / "dataset-metadata.json").write_text(json.dumps(dict(
        title="vidya-code", id=f"{user}/{DATASET}", licenses=[dict(name="other")])))
    exists = kaggle("datasets", "status", f"{user}/{DATASET}", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", folder, "-m", "Code update", "--dir-mode", "skip")
    else:
        kaggle("datasets", "create", "-p", folder, "--dir-mode", "skip")  # private by default
    ready(user, DATASET)


def ready(user, name):
    """Wait until Kaggle has processed the upload; a notebook cannot attach it before that."""
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", f"{user}/{name}", check=False).stdout:
            return
        time.sleep(10)
    raise SystemExit(f"The {name} dataset is still processing on Kaggle; try again in a few minutes.")


def upload_data(user, folder, sources):
    """Send extra training data as a private dataset: DIR/train.jsonl becomes DIR-train.jsonl.

    The files sit flat in the dataset, because Kaggle's uploader skips subfolders.
    """
    import shutil
    for source in sources:
        source = Path(source).expanduser()
        if not (source / "train.jsonl").exists():
            raise SystemExit(f"{source} has no train.jsonl")
        for split in ("train", "valid"):
            if (source / f"{split}.jsonl").exists():
                shutil.copy(source / f"{split}.jsonl", folder / f"{source.name}-{split}.jsonl")
    (folder / "dataset-metadata.json").write_text(json.dumps(dict(
        title=EXTRA, id=f"{user}/{EXTRA}", licenses=[dict(name="other")])))
    exists = kaggle("datasets", "status", f"{user}/{EXTRA}", check=False).returncode == 0
    kaggle("datasets", "version" if exists else "create", "-p", folder,
           *(["-m", "Data update"] if exists else []), "--dir-mode", "skip")
    ready(user, EXTRA)


def push(user, args, folder):
    kernel = args.kernel
    settings = dict(VIDYA_PROFILE=args.profile, VIDYA_STEPS=str(args.steps), VIDYA_PREFER=str(args.prefer),
                    VIDYA_SESSION_MINUTES=str(args.session_minutes))
    prelude = "import os\n" + "".join(f"os.environ.setdefault({k!r}, {v!r})\n" for k, v in settings.items())
    runner = (ROOT / "recipes" / "kaggle_open.py").read_text()
    (folder / "vidya_train.py").write_text(prelude + runner)
    meta = dict(id=f"{user}/{kernel}", title=kernel, code_file="vidya_train.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape="NvidiaTeslaT4", dataset_sources=[f"{user}/{DATASET}"] + args.data_sources,
                kernel_sources=[f"{user}/{kernel}"] if args.continue_ else [], competition_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    result = kaggle("kernels", "push", "-p", folder, "--accelerator", "NvidiaTeslaT4")
    if "error" in (result.stdout + result.stderr).lower():  # the CLI reports some refusals with exit code 0
        raise SystemExit("Kaggle did not start the session (see the message above).")
    print(f"\nStarted. Watch it at https://www.kaggle.com/code/{user}/{kernel} "
          f"or run: python recipes/kaggle_push.py --status --kernel {kernel}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="qwen3-1.7b")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--prefer", type=int, default=0)
    p.add_argument("--session-minutes", type=int, default=690)
    p.add_argument("--continue", dest="continue_", action="store_true",
                   help="Attach the previous session's output so training continues")
    p.add_argument("--skip-code", action="store_true", help="Do not upload the code again")
    p.add_argument("--data", type=Path, nargs="*", default=[], metavar="DIR",
                   help="Folders with train.jsonl to train on as well, e.g. from recipes/verified_math.py")
    p.add_argument("--kernel", default=KERNEL,
                   help="Notebook to run in. A new name keeps an earlier run's output, which a push replaces.")
    p.add_argument("--status", action="store_true")
    p.add_argument("--download", type=Path, metavar="OUT")
    args = p.parse_args()
    user = username()
    if args.status:
        kaggle("kernels", "status", f"{user}/{args.kernel}")
        return
    if args.download:
        args.download.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{args.kernel}", "-p", args.download)
        return
    with tempfile.TemporaryDirectory() as tmp:
        if not args.skip_code:
            code = Path(tmp) / "code"
            code.mkdir()
            upload_code(user, code)
        if args.data:
            data = Path(tmp) / "data"
            data.mkdir()
            upload_data(user, data, args.data)
        args.data_sources = ([f"{user}/{EXTRA}"]
                             if kaggle("datasets", "status", f"{user}/{EXTRA}", check=False).returncode == 0 else [])
        kernel = Path(tmp) / "kernel"
        kernel.mkdir()
        push(user, args, kernel)


if __name__ == "__main__":
    main()

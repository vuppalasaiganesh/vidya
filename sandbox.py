"""Scratch environments where Vidya can build and test safely.

Each sandbox is a fresh folder under ~/.vidya/scratch with the coding tools
locked inside it. With a container engine (Podman or Docker) commands run in a
throwaway container with no network and limited CPU and memory; without one,
they run as restricted local processes (allowlisted programs, no secrets in
the environment, time limits), as in coding.py.

    python sandbox.py new            # prints the folder
    python sandbox.py list
    python sandbox.py clean --older-than 7
"""
import argparse
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from coding import Workspace

ROOT = Path("~/.vidya/scratch").expanduser()


def engine():
    for name in ("podman", "docker"):
        if shutil.which(name):
            return name
    return None


class Sandbox(Workspace):
    """A Workspace in a scratch folder; optionally every command runs in an offline container."""
    def __init__(self, folder=None, image=None, network=False, memory="2g", cpus="2"):
        folder = Path(folder) if folder else ROOT / time.strftime("box-%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        super().__init__(folder)
        self.image, self.network, self.memory, self.cpus = image, network, memory, cpus
        self.engine = engine() if image else None
        if image and not self.engine:
            raise RuntimeError("Install Podman or Docker to use container sandboxes.")
        if self.engine:
            local = self.run_command

            def contained(command):
                argv = shlex.split(command)
                if not argv:
                    return "Error: empty command."
                run = [self.engine, "run", "--rm", "--memory", memory, "--cpus", cpus, "--pids-limit", "256",
                       "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
                       "-v", f"{self.root}:/work:Z", "-w", "/work"]
                if not network:
                    run += ["--network", "none"]
                try:
                    done = subprocess.run(run + [image] + argv, capture_output=True, text=True, timeout=300)
                except subprocess.TimeoutExpired:
                    return "exit code 124\nTimed out after 300 seconds."
                return f"exit code {done.returncode}\n{(done.stdout + done.stderr)[-6000:]}"
            self.local_run = local
            self.run_command = contained


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("new")
    sub.add_parser("list")
    sub.add_parser("clean").add_argument("--older-than", type=float, default=7, help="Days")
    args = p.parse_args()
    if args.command == "new":
        print(Sandbox().root)
    elif args.command == "list":
        for box in sorted(ROOT.glob("box-*")):
            print(box)
    else:
        cutoff = time.time() - args.older_than * 86400
        for box in ROOT.glob("box-*"):
            if box.stat().st_mtime < cutoff:
                shutil.rmtree(box)
                print(f"Removed {box}")


if __name__ == "__main__":
    main()

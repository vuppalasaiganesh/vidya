"""Optimistic queue transactions on POSIX storage or a dedicated private Hub repo."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

QUEUE = "vidya-queue.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def safe(name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise ValueError("Invalid artifact name")
    return name


class Store:
    def __init__(self, location):
        self.repo = None
        if location.startswith("hf://"):
            from huggingface_hub import HfApi
            self.repo = location[5:]
            self.api = HfApi(token=os.environ["HF_TOKEN"])
        else:
            self.root = Path(location).resolve()
            if self.root.is_relative_to(Path(__file__).resolve().parent):
                raise ValueError("Keep the queue and weights outside Git")
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def read(self):
        if self.repo:
            from huggingface_hub import hf_hub_download
            info = self.api.model_info(self.repo)
            if not info.private or not info.sha:
                raise ValueError("Use an initialized private model repository")
            if not any(x.rfilename == QUEUE for x in info.siblings):
                return None, info.sha
            path = Path(hf_hub_download(self.repo, QUEUE, revision=info.sha, token=self.api.token))
            return json.loads(path.read_bytes()), info.sha
        path = self.root / QUEUE
        if not path.exists():
            return None, None
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    def commit(self, revision, state, files):
        raw = json.dumps(state, allow_nan=False, sort_keys=True).encode()
        if self.repo:
            from huggingface_hub import CommitOperationAdd
            ops = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                   for name, path in files.items()]
            ops.append(CommitOperationAdd(path_in_repo=QUEUE, path_or_fileobj=raw))
            try:
                self.api.create_commit(repo_id=self.repo, operations=ops,
                                       parent_commit=revision, commit_message="Vidya worker update")
            except Exception as exc:
                if getattr(getattr(exc, "response", None), "status_code", None) in (409, 412):
                    return False
                raise
            return True
        import fcntl
        # Staging large artifacts never blocks claims or status readers.
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            tmp = Path(folder)
            for name, source in files.items():
                (tmp/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, tmp/name)
            (tmp/QUEUE).write_bytes(raw)
            with (self.root / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.read()[1] != revision:
                    return False
                for name in files:
                    (self.root/name).parent.mkdir(parents=True, exist_ok=True)
                    (tmp/name).replace(self.root/name)
                (tmp/QUEUE).replace(self.root/QUEUE)
        return True

    def update(self, change, files=None):
        for attempt in range(8):
            state, rev = self.read()
            new, result = change(state)
            if new is None or self.commit(rev, new, files or {}):
                return result
            time.sleep(0.1 * (attempt+1))
        raise RuntimeError("Queue changed repeatedly. Retry later.")

    def fetch(self, ref, dest):
        prefix = "artifacts/" + safe(ref["id"])
        if self.repo:
            from huggingface_hub import hf_hub_download
        dest.mkdir(parents=True, exist_ok=False)
        for name, expected in ref["files"].items():
            key = prefix + "/" + safe(name)
            if self.repo:
                path = Path(hf_hub_download(self.repo, key, token=self.api.token))
            else:
                path = self.root/key
            if digest(path) != expected:
                raise ValueError("Checkpoint checksum mismatch")
            (dest/name).symlink_to(path.resolve())
        return dest


def artifact(paths):
    ident = uuid.uuid4().hex
    files = {f"artifacts/{ident}/{safe(p.name)}": p for p in paths}
    return dict(id=ident, files={p.name: digest(p) for p in files.values()}), files

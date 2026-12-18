"""Named local projects and explicit, create-only file exchange with desktop apps."""
import hashlib
import os
from pathlib import Path
import re
import stat

from safety import has_secret, redact

NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,79}\.(?:txt|md|json|csv)")
LIMIT = 60000


class Project:
    def __init__(self, name, storage, workspace=None, exchange=None):
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError("Use a lowercase project name of up to 48 letters, digits, hyphens or underscores")
        self.name = name
        # Resolve both sides, or a link (on macOS /var -> /private/var) hides an overlap.
        workspace = Path(workspace).expanduser().resolve() if workspace else None
        root = Path(storage).expanduser().resolve() / "projects"
        self.storage = root / name
        if root.is_symlink() or self.storage.is_symlink():
            raise ValueError("Choose a private project directory")
        if workspace and (self.storage.is_relative_to(workspace) or workspace.is_relative_to(self.storage)):
            raise ValueError("Keep project storage separate from the agent workspace")
        self.exchange = None
        if exchange:
            folder = Path(exchange).expanduser().resolve(strict=True)
            if not folder.is_dir() or not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
                raise ValueError("File exchange requires a dedicated directory and safe relative file access")
            for other in (Path(storage).expanduser().resolve(), Path(__file__).resolve().parent, workspace):
                if other and (folder.is_relative_to(other) or Path(other).is_relative_to(folder)):
                    raise ValueError("Keep the exchange directory separate from code and private storage")
            self.exchange = folder
            self.folder_id = folder.stat()
        identity = [self.storage, workspace, self.exchange]
        self.key = hashlib.sha256("\0".join(map(str, identity)).encode()).hexdigest()[:32]
        self.storage = self.storage / self.key
        if self.storage.is_symlink():
            raise ValueError("Project storage may not be a link")

    def transfer(self, body):
        if self.exchange is None:
            raise ValueError("Start this project with --exchange to enable file handoff")
        action = body.get("action")
        directory = os.open(self.exchange, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not os.path.samestat(self.folder_id, os.fstat(directory)):
                raise ValueError("Exchange directory changed. Restart the project.")
            if action == "list":
                with os.scandir(directory) as entries:
                    names = []
                    for entry in entries:
                        if FILE.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                            names.append(entry.name)
                            if len(names) == 200:
                                break
                return dict(files=sorted(names))
            name = body.get("name")
            if not isinstance(name, str) or not FILE.fullmatch(name):
                raise ValueError("Use a simple .txt, .md, .csv or .json filename")
            if action == "read":
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as src:
                    info = os.fstat(src.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT*4:
                        raise ValueError("Choose a small regular file without links")
                    text = src.read(LIMIT*4+1).decode("utf-8-sig")
            elif action == "create":
                text = body.get("text")
            else:
                raise ValueError("Choose list, read or create")
            if (not isinstance(text, str) or not 0 < len(text) <= LIMIT or "\x00" in text
                    or has_secret(text) or redact(text) != text):
                raise ValueError("Use up to 60,000 characters without sensitive data")
            if action == "read":
                return dict(name=name, text=text)
            data = text.encode("utf-8")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(name, flags, 0o600, dir_fd=directory), "wb") as dst:
                dst.write(data)
                dst.flush()
                os.fsync(dst.fileno())
            return dict(name=name, bytes=len(data))
        finally:
            os.close(directory)

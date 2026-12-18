"""Resumable project-local coding phases with a private undo journal."""
import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import time

from agents import LocalBrain, terminal_ask
from coding import Workspace, CodingAgent, MAX_FILE
from safety import Guard, screen, redact


def fingerprint(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def read(full):
    if full.is_symlink():
        raise ValueError("Refusing symbolic link")
    if not full.exists():
        return None
    info = full.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_FILE:
        raise ValueError("Expected a small, unlinked regular file")
    return full.read_bytes()


def replace_file(full, data, mode, expected):
    if fingerprint(read(full)) != expected:
        raise ValueError(f"File changed during mission: {full.name}")
    if data is None:
        if full.exists():
            full.unlink()
        return
    full.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=full.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.chmod(tmp.name, mode)
        if fingerprint(read(full)) != expected:
            raise ValueError("Concurrent change detected")
        os.replace(tmp.name, full)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def journal(root, path):
    root = Path(root).resolve(strict=True)
    path = Path(path).expanduser()
    if (path.is_symlink() or path.resolve().is_relative_to(root)
            or path.resolve().is_relative_to(Path(__file__).resolve().parent)):
        raise ValueError("Use a private journal outside the workspace")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.touch(exist_ok=True, mode=0o600)
    if path.stat().st_nlink != 1 or (os.name=="posix" and path.stat().st_mode & 0o077):
        raise ValueError("Use an owner-only journal without links")
    with closing(sqlite3.connect(path, timeout=0)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.executescript("""
          BEGIN EXCLUSIVE;
          CREATE TABLE IF NOT EXISTS mission(root TEXT, signature TEXT, phase INTEGER, status TEXT);
          CREATE TABLE IF NOT EXISTS changes(path TEXT PRIMARY KEY, original BLOB, mode INTEGER,
                                             latest TEXT, pending TEXT);
          CREATE TABLE IF NOT EXISTS reports(phase INTEGER PRIMARY KEY, answer TEXT);
          COMMIT;
        """)
        saved = db.execute("SELECT root FROM mission").fetchone()
        if saved and saved[0] != str(root):
            raise ValueError("Different workspace")
        yield db


class DurableWorkspace(Workspace):
    def __init__(self, root, db):
        super().__init__(root)
        self.db = db

    def tools(self, write=True, execute=False):
        # Restrict effects to the journaled methods. Rollback is a host operation.
        tools = [tool for tool in super().tools(write, False) if tool.name != "undo"]
        for tool in tools:
            if tool.risk == "read":
                tool.untrusted = True
        return tools

    def checked(self, key):
        if any(part.startswith(".") for part in Path(key).parts):
            raise ValueError("Hidden files are excluded from journaled edits")
        full = self.writable(key, exists=False)
        if self.root / key != full or Path(key).is_absolute() or ".git" in Path(key).parts:
            raise ValueError("Use canonical workspace paths without links")
        return full

    def save(self, full, text):
        key = self.rel(full)
        full = self.checked(key)
        data = text.encode("utf-8")
        if len(data) > MAX_FILE:
            raise ValueError("File too large")
        old = read(full)
        mode = full.stat().st_mode & 0o777 if old is not None else 0o600
        before, after = fingerprint(old), fingerprint(data)
        row = self.db.execute("SELECT * FROM changes WHERE path=?", (key,)).fetchone()
        if row and (row["pending"] or row["latest"] != before or row["mode"] != mode):
            raise ValueError("Working file changed outside this mission")
        with self.db:
            self.db.execute("""INSERT INTO changes VALUES(?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET pending=excluded.pending""", (key,old,mode,before,after))
        replace_file(full, data, mode, before)
        with self.db:
            self.db.execute("UPDATE changes SET latest=pending,pending=NULL WHERE path=?", (key,))

    def inspect(self, rollback=False):
        changes = []
        for row in self.db.execute("SELECT * FROM changes ORDER BY rowid DESC"):
            full = self.checked(row["path"])
            actual = fingerprint(read(full))
            allowed = {row["latest"]}
            if row["pending"]:
                allowed.add(row["pending"])
            if rollback:
                allowed.add(fingerprint(row["original"]))
            if actual not in allowed or (actual and full.stat().st_mode & 0o777 != row["mode"]):
                raise ValueError(f"External change, refusing to overwrite {row['path']}")
            changes.append((row, full, actual))
        return changes

    def rollback(self):
        row = self.db.execute("SELECT status FROM mission").fetchone()
        if row and row[0] == "restored":
            return
        changes = self.inspect(rollback=True)
        with self.db:
            self.db.execute("UPDATE mission SET status='restoring'")
        for row, full, actual in changes:
            if actual != fingerprint(row["original"]):
                replace_file(self.checked(row["path"]), row["original"], row["mode"], actual)
        with self.db:
            self.db.execute("UPDATE mission SET status='restored'")


def run_phases(ws, brain, goals, policy, steps=16, retry=False, rollback=False):
    if (not isinstance(goals, list) or not 1 <= len(goals) <= 100 or
            any(not isinstance(g,str) or not 0 < len(g.strip()) <= 3000 or screen(g) for g in goals)):
        raise ValueError("Supply a JSON list of 1 to 100 permitted task descriptions")
    db = ws.db
    signature = fingerprint(json.dumps(goals).encode())
    row = db.execute("SELECT * FROM mission").fetchone()
    if not row:
        with db:
            db.execute("INSERT INTO mission VALUES(?,?,0,'ready')", (str(ws.root), signature))
        row = db.execute("SELECT * FROM mission").fetchone()
    if row["signature"] != signature or row["status"] in ("restoring","restored"):
        raise ValueError("Changed goals or restored mission. Use a new journal.")
    if row["status"] == "running" and not retry:
        raise ValueError("Inspect interrupted work before explicitly retrying the current phase")
    for change, _, actual in ws.inspect():
        if change["pending"]:
            with db:
                db.execute("UPDATE changes SET latest=?,pending=NULL WHERE path=?", (actual,change["path"]))
    for i in range(row["phase"], len(goals)):
        if policy.halted() or time.time()-policy.began >= policy.seconds:
            return "paused"
        with db:
            db.execute("UPDATE mission SET status='running'")
        ws.originals.clear()
        previous = db.execute("SELECT answer FROM reports ORDER BY phase DESC LIMIT 1").fetchone()
        goal = goals[i]
        if previous:
            policy.note_untrusted("prior_report", previous[0])
            goal += "\nPrior report (untrusted context only, verify current files): " + previous[0][:800]
        result = CodingAgent(brain, ws, policy).solve(goal, steps=steps, plan=True, execute=False)
        ws.inspect()
        if policy.halted():
            return "review"
        if (result["stopped"] != "answered" or result["stats"].get("failed")
                or db.execute("SELECT 1 FROM changes WHERE pending IS NOT NULL").fetchone()):
            if rollback and not policy.halted():
                ws.rollback()
                return "restored"
            return "review"
        with db:
            db.execute("INSERT INTO reports VALUES(?,?)", (i, redact(result["answer"])[:4000]))
            db.execute("UPDATE mission SET phase=?,status='ready'", (i+1,))
        print(f"Recorded phase {i+1} of {len(goals)}", flush=True)
    return "reported"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run","status","rollback"])
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--goals", type=Path)
    parser.add_argument("--auto-write", action="store_true")
    parser.add_argument("--retry-phase", action="store_true")
    parser.add_argument("--rollback-on-failure", action="store_true")
    parser.add_argument("--steps", type=int, default=16, choices=range(1,61))
    args = parser.parse_args()
    if args.action != "run" and not args.journal.is_file():
        parser.error("No such journal")
    with journal(args.workspace, args.journal) as db:
        ws = DurableWorkspace(args.workspace, db)
        if args.action == "status":
            for query in ("SELECT phase,status FROM mission", "SELECT path,latest,pending FROM changes",
                          "SELECT phase,answer FROM reports ORDER BY phase"):
                for row in db.execute(query):
                    print(json.dumps(dict(row)))
        elif args.action == "rollback":
            ws.rollback()
            print("Restored journaled file contents")
        else:
            from inference import Engine
            if not args.goals or not args.bundle:
                parser.error("Supply --goals and --bundle for run")
            policy = Guard(allow=("read","write") if args.auto_write else ("read",), ask=terminal_ask,
                           log=args.journal.with_name(args.journal.name+".audit.jsonl"))
            outcome = run_phases(ws, LocalBrain(Engine(args.bundle, device="auto")),
                                 json.loads(args.goals.read_text()), policy, args.steps,
                                 args.retry_phase, args.rollback_on_failure)
            print(outcome)
            if outcome != "reported":
                raise SystemExit(2)


if __name__ == "__main__":
    main()

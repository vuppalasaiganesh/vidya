"""Single-worker local scheduling for bounded Vidya operations."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import time

from access import HOME, database
import quality
from safety import STOP_FILE, has_secret, screen


def queue(folder=HOME):
    db = database("queue.sqlite", folder)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, payload TEXT,
            due REAL, period INTEGER, state TEXT DEFAULT 'ready');
        CREATE TABLE IF NOT EXISTS runs(
            id INTEGER PRIMARY KEY, job INTEGER, started REAL, ended REAL,
            status TEXT, result TEXT);
    """)
    return db


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise argparse.ArgumentTypeError("Include a UTC offset or Z")
    return dt.timestamp()


def enqueue(db, kind, payload, due, period):
    if period and not 60 <= period <= 31536000:
        raise ValueError("Repeat every 60–31536000 seconds")
    if kind == "benchmark":
        quality.validate(payload)
    elif kind in ("prompt", "research"):
        if not payload.strip() or len(payload) > 4096 or screen(payload):
            raise ValueError("Invalid or blocked task")
        if kind == "research" and (has_secret(payload) or len(payload) > 280 or len(payload.splitlines()) != 1):
            raise ValueError("Provide one public query of up to 280 characters")
    else:
        raise ValueError("Unknown task type")
    with db:
        return db.execute("INSERT INTO jobs(kind,payload,due,period) VALUES(?,?,?,?)",
                          (kind, json.dumps(payload), due, period)).lastrowid


def claim(db, now, web):
    with db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute("""SELECT * FROM jobs WHERE state='ready' AND due<=?
                            AND (kind!='research' OR ?) ORDER BY due,id LIMIT 1""",
                         (now, web)).fetchone()
        if job is None:
            return None
        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job["id"],))
        run = db.execute("INSERT INTO runs(job,started,status) VALUES(?,?,'running')",
                         (job["id"], now)).lastrowid
        return job, run


def finish(db, job, run, status, result, now):
    due, period = job["due"], job["period"]
    state = "paused"
    if status == "ok":
        state = "ready" if period else "done"
        if period:
            due += max(1, int((now-due)//period)+1) * period
    with db:
        db.execute("UPDATE runs SET ended=?,status=?,result=? WHERE id=?",
                   (now, status, json.dumps(result), run))
        db.execute("UPDATE jobs SET state=?,due=? WHERE id=?", (state, due, job["id"]))
        db.execute("DELETE FROM runs WHERE id NOT IN (SELECT id FROM runs ORDER BY id DESC LIMIT 100)")


class Cancellation:
    def __init__(self):
        self.deadline = time.monotonic() + 1800
        self.stopped = False

    def is_set(self):
        self.stopped = self.stopped or STOP_FILE.exists() or time.monotonic() >= self.deadline
        return self.stopped


def execute(engine, job, event, web):
    kind, payload = job["kind"], json.loads(job["payload"])
    if event.is_set():
        raise InterruptedError
    if kind == "benchmark":
        return quality.evaluate(engine, payload, event)
    from reports import complete, investigate
    if kind == "prompt":
        return complete(engine, "Complete the following task in plain text.", payload, event)
    if kind == "research" and web and not has_secret(payload) and not screen(payload):
        return investigate(engine, payload, event, lambda message: None)["text"]
    raise PermissionError("Operation unavailable")


def worker(db, args):
    from inference import Engine
    with (HOME / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A worker is already active")
        with db:
            db.execute("UPDATE jobs SET state='paused' WHERE state='running'")
            db.execute("UPDATE runs SET status='interrupted',ended=? WHERE status='running'",
                       (time.time(),))
        engine = None
        while not STOP_FILE.exists():
            item = claim(db, time.time(), args.web)
            if item is None:
                if args.once:
                    return
                time.sleep(2)
                continue
            job, run = item
            event = Cancellation()
            try:
                if engine is None:
                    engine = Engine(args.bundle, device=args.device)
                result = execute(engine, job, event, args.web)
                if event.is_set():
                    raise InterruptedError
            except (InterruptedError, KeyboardInterrupt):
                finish(db, job, run, "interrupted", None, time.time())
                return
            except Exception as exc:
                finish(db, job, run, "failed", type(exc).__name__, time.time())
                if args.once:
                    raise SystemExit("Job failed. Check history.")
            else:
                finish(db, job, run, "ok", result, time.time())
            if args.once:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add")
    tasks = add.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--prompt")
    tasks.add_argument("--research")
    tasks.add_argument("--benchmark", type=Path)
    add.add_argument("--at", type=timestamp, default=time.time())
    add.add_argument("--every", type=int, default=0, help="seconds")
    for action in ("pause", "resume", "delete"):
        sub.add_parser(action).add_argument("id", type=int)
    sub.add_parser("list")
    sub.add_parser("history")
    run = sub.add_parser("worker")
    run.add_argument("bundle", type=Path)
    run.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="cpu")
    run.add_argument("--once", action="store_true")
    run.add_argument("--web", action="store_true")
    args = parser.parse_args()
    db = queue()
    if args.action == "worker":
        return worker(db, args)
    if args.action == "add":
        kind = next(k for k in ("prompt", "research", "benchmark") if getattr(args, k) is not None)
        payload = getattr(args, kind)
        if kind == "benchmark":
            payload = json.loads(payload.read_text())
        print(enqueue(db, kind, payload, args.at, args.every))
    elif args.action in ("list", "history"):
        query = "SELECT * FROM jobs" if args.action == "list" else "SELECT * FROM runs ORDER BY id DESC"
        for row in db.execute(query):
            record = dict(row)
            for key in ("payload", "result"):
                if record.get(key):
                    record[key] = json.loads(record[key])
            print(json.dumps(record))
    else:
        sql = {"pause": "UPDATE jobs SET state='paused' WHERE id=? AND state='ready'",
               "resume": "UPDATE jobs SET state='ready' WHERE id=? AND state='paused'",
               "delete": "DELETE FROM jobs WHERE id=? AND state!='running'"}[args.action]
        with db:
            if not db.execute(sql, (args.id,)).rowcount:
                parser.error("Unknown job or invalid state")
            if args.action == "delete":
                db.execute("DELETE FROM runs WHERE job=?", (args.id,))


if __name__ == "__main__":
    main()

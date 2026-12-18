"""Local, revocable API credentials. No implicit grants for new routes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time

HOME = Path.home() / ".vidya" / "operations"
ROUTES = {
    ("GET", "/health"): "status",
    ("GET", "/v1/models"): "status",
    ("POST", "/v1/chat/completions"): "chat",
    ("POST", "/v1/embeddings"): "embed",
    ("POST", "/library/search"): "search",
}


def database(name, folder=HOME):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077 or folder.stat().st_uid != os.getuid():
        raise PermissionError(f"Expected a private owner-only directory at {folder}")
    path = folder / name
    if path.is_symlink():
        raise PermissionError("Refusing symlink")
    db = sqlite3.connect(path, timeout=10)
    path.chmod(0o600)
    db.row_factory = sqlite3.Row
    return db


def keys(folder=HOME):
    db = database("keys.sqlite", folder)
    db.execute("""CREATE TABLE IF NOT EXISTS keys(
        name TEXT PRIMARY KEY, digest TEXT UNIQUE, scopes TEXT, expires INTEGER)""")
    return db


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def issue(db, name, scopes, hours):
    if not name.strip() or not 1 <= hours <= 8760 or not scopes or set(scopes) - set(ROUTES.values()):
        raise ValueError("Provide a name, known scopes and 1–8760 hours")
    token = secrets.token_urlsafe(32)
    with db:
        db.execute("INSERT INTO keys VALUES (?,?,?,?)",
                   (name, digest(token), " ".join(sorted(set(scopes))), int(time.time()) + hours*3600))
    return token


def authorize(header, method, path, folder=HOME):
    if not header.startswith("Bearer ") or len(header) > 128:
        return 401
    db = keys(folder)
    try:
        row = db.execute("SELECT scopes FROM keys WHERE digest=? AND expires>?",
                         (digest(header[7:]), time.time())).fetchone()
        if not row:
            return 401
        return 200 if ROUTES.get((method, path)) in row["scopes"].split() else 403
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("issue")
    add.add_argument("name")
    add.add_argument("scopes", nargs="+", choices=sorted(set(ROUTES.values())))
    add.add_argument("--hours", type=int, default=24)
    sub.add_parser("list")
    sub.add_parser("revoke").add_argument("name")
    args = parser.parse_args()
    with keys() as db:
        if args.action == "issue":
            try:
                print(issue(db, args.name, args.scopes, args.hours))
            except sqlite3.IntegrityError:
                parser.error("Name in use. Revoke it first.")
        elif args.action == "revoke":
            if not db.execute("DELETE FROM keys WHERE name=?", (args.name,)).rowcount:
                parser.error("Unknown key")
        else:
            for row in db.execute("SELECT name, scopes, expires FROM keys"):
                print(json.dumps(dict(row)))


if __name__ == "__main__":
    main()

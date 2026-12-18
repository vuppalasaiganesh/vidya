"""Explicit encrypted synchronization of saved memory notes through a shared folder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

from knowledge import Library, clean
from projects import NAME, Project
from safety import has_secret, redact, suspicious

ID = re.compile("[0-9a-f]{32}")
MAX_BYTES = 8_000_000


def newer(a, b):
    return a != b and all(a.get(k, 0) >= v for k, v in b.items())


def merge(records, local, resolve=False):
    """Choose the non-dominated versions. Divergent concurrent edits require a human."""
    heads = [r for r in records if not any(newer(o["clock"], r["clock"]) for o in records)]
    clock = {}
    for record in heads:
        for peer, version in record["clock"].items():
            clock[peer] = max(clock.get(peer, 0), version)
    if resolve:
        clock[local] = clock.get(local, 0)+1
        return dict(clock=clock, text=records[0]["text"])
    if len({r["text"] for r in heads}) > 1:
        return None
    return dict(clock=clock, text=heads[0]["text"])


def validate(title, record):
    if clean(title, 100) != title or not isinstance(record, dict):
        raise ValueError("Invalid note")
    clock = record.get("clock")
    if (not isinstance(clock, dict) or not 1 <= len(clock) <= 64 or
            any(not ID.fullmatch(k) or type(v) is not int or not 0 < v < 2**63 for k,v in clock.items())):
        raise ValueError("Invalid version vector")
    text = record["text"]
    if text is not None and clean(text, 500) != text:
        raise ValueError("Invalid note body")
    value = title+"\n"+(text or "")
    if has_secret(value) or redact(value) != value or suspicious(value):
        raise ValueError("Sensitive or instruction-like note detected. Review the library before syncing.")


def digest(text):
    return hashlib.sha256(json.dumps(text).encode()).hexdigest()


def sync(library, folder, name, cipher, keep=(), accept_deletes=False):
    if not NAME.fullmatch(name):
        raise ValueError("Use a short lowercase sync group")
    folder = folder.resolve(strict=True)
    if folder.is_relative_to(library.path.parent) or library.path.parent.is_relative_to(folder):
        raise ValueError("Use a separate folder for encrypted snapshots")
    remote = {}
    for file in folder.glob(name+"-*.vnote"):
        peer = file.stem[len(name)+1:]
        if not ID.fullmatch(peer):
            continue
        if len(remote) >= 64 or file.is_symlink() or not file.is_file() or file.stat().st_size > MAX_BYTES:
            raise ValueError("Invalid sync folder or device limit reached")
        packet = json.loads(cipher.decrypt(file.read_bytes()))
        if packet["group"] != name or packet["device"] != peer or packet["format"] != 1:
            raise ValueError("Snapshot identity mismatch")
        notes = packet["notes"]
        if not isinstance(notes, dict) or len(notes)>5000:
            raise ValueError("Invalid note collection")
        for title, record in notes.items():
            validate(title, record)
        remote[peer] = notes
    conflicts, changed = [], 0
    with library.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS sync_state(name TEXT PRIMARY KEY, device TEXT, versions TEXT)")
        prior = db.execute("SELECT device,versions FROM sync_state WHERE name=?", (name,)).fetchone()
        me, known = (prior[0], json.loads(prior[1])) if prior else (uuid.uuid4().hex, {})
        current = dict(db.execute("SELECT title,body FROM items WHERE kind='memory'"))
        candidates = {}
        for title in known.keys() | current.keys():
            text = current.get(title)
            previous = known.get(title, {})
            clock = previous.get("clock", {}).copy()
            if previous.get("digest") != digest(text):
                clock[me] = clock.get(me, 0)+1
            local = dict(clock=clock, text=text)
            validate(title, local)
            candidates[title] = [local]
        for peer, notes in remote.items():
            if peer != me:
                for title, record in notes.items():
                    candidates.setdefault(title, []).append(record)
        if len(candidates)>5000:
            raise ValueError("Too many notes")
        outgoing = {}
        for title, versions in candidates.items():
            exists = title in current or title in known
            selected = merge(versions, me, exists and title in keep)
            if selected is None or (selected["text"] is None and title in current and not accept_deletes):
                conflicts.append(title)
                if not exists:
                    continue
                selected = versions[0]
            text = selected["text"]
            validate(title, selected)
            outgoing[title] = selected
            known[title] = dict(clock=selected["clock"], digest=digest(text))
            if text == current.get(title):
                continue
            item = db.execute("SELECT id FROM items WHERE kind='memory' AND title=?", (title,)).fetchone()
            if item:
                library.clear(db, item[0])
            if text is None:
                db.execute("DELETE FROM items WHERE id=?", (item[0],))
            else:
                db.execute("""INSERT INTO items(kind,title,body) VALUES('memory',?,?)
                           ON CONFLICT(kind,title) DO UPDATE SET body=excluded.body""", (title,text))
                ident = db.execute("SELECT id FROM items WHERE kind='memory' AND title=?", (title,)).fetchone()[0]
                db.execute("INSERT INTO passages VALUES(?,?,?,?)", (ident, 1, title, text))
                library.index(db, ident, 1, text)
            changed += 1
        packet = dict(format=1, group=name, device=me, notes=outgoing)
        payload = cipher.encrypt(json.dumps(packet).encode())
        if len(payload)>MAX_BYTES:
            raise ValueError("Snapshot too large")
        db.execute("INSERT OR REPLACE INTO sync_state VALUES(?,?,?)", (name,me,json.dumps(known)))
    # The committed local state is the retry source if publishing is interrupted.
    if outgoing != remote.get(me):
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, folder/f"{name}-{me}.vnote")
    return dict(changed=changed, conflicts=sorted(conflicts), peers=len(remote.keys()-{me}))


def main():
    from cryptography.fernet import Fernet, InvalidToken
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--new-key", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--storage", type=Path, default=Path.home()/".local/share/vidya")
    parser.add_argument("--project", required=True)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--exchange", type=Path)
    parser.add_argument("--keep-local", action="append", default=[])
    parser.add_argument("--accept-deletes", action="store_true")
    args = parser.parse_args()
    key = args.key.expanduser().resolve()
    if not args.folder:
        parser.error("Supply a shared --folder")
    folder = args.folder.expanduser().resolve(strict=True)
    workspace = args.workspace.expanduser().resolve() if args.workspace else None
    project = Project(args.project, args.storage, workspace, args.exchange)
    for path in (folder, workspace, project.exchange, Path(__file__).resolve().parent):
        if path and key.is_relative_to(path):
            parser.error("Keep the key outside shared, agent and source folders")
    for private in (workspace, project.exchange, Path(__file__).resolve().parent, args.storage.expanduser().resolve()):
        if private and (folder.is_relative_to(private) or private.is_relative_to(folder)):
            parser.error("Use a separate sync folder outside local data, project code and handoff folders")
    if args.new_key:
        with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
            out.write(Fernet.generate_key())
        return
    if os.name == "posix" and key.stat().st_mode & 0o077:
        parser.error("Use a key readable only by its owner")
    if not (project.storage/"vidya.sqlite3").is_file():
        parser.error("Open the named project first and use its matching workspace and exchange settings")
    try:
        result = sync(Library(project.storage), folder, args.project, Fernet(key.read_bytes()),
                      args.keep_local, args.accept_deletes)
    except InvalidToken:
        parser.error("Could not authenticate a snapshot. Check the key and shared folder.")
    print(json.dumps(result))
    if result["conflicts"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

"""Local scene state from time-ordered, normalized object detections."""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3


def distance(track, box, now):
    # Predict the center for short gaps. Penalize inconsistent size.
    x, y, w, h = track["box"]
    dt = min(1., now - track["at"])
    dx, dy = track["velocity"]
    a, b, c, d = box
    return math.hypot(x + dx*dt - a, y + dy*dt - b) + .25*(abs(w-c)+abs(h-d))


def update(state, now, detections, camera=None):
    from spatial import point, relations, scalar
    if (type(now) not in (int, float) or not 0 <= now < 1e12
            or now <= state.get("at", -1) or not isinstance(detections, list) or len(detections) > 64):
        raise ValueError("Use increasing seconds and up to 64 detections")
    tracks = state.get("tracks", [])
    next_id = state.get("next", 1)
    edges = []
    for i, obj in enumerate(detections):
        if not isinstance(obj, dict) or set(obj) not in ({"label", "box"}, {"label", "box", "depth_m"}):
            raise ValueError("Expected label and box")
        label, box = obj["label"], obj["box"]
        if not isinstance(label, str) or not re.fullmatch(r"[\w -]{1,40}", label) or not label.strip():
            raise ValueError("Use short category labels")
        if (not isinstance(box, list) or len(box) != 4 or
                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in box)
                or min(box[2:]) <= 0):
            raise ValueError("Use normalized center x, center y, width and height")
        if "depth_m" in obj and (not scalar(obj["depth_m"]) or obj["depth_m"] <= 0):
            raise ValueError("Use positive depth in meters")
        for t in tracks:
            if now-t["at"] <= 5 and t["label"] == label:
                cost = distance(t, box, now)
                if cost <= .24:
                    edges.append((cost, i, t["id"], t))
    matches, taken = {}, set()
    for _, i, ident, t in sorted(edges):
        if i not in matches and ident not in taken:
            matches[i] = t
            taken.add(ident)
    current, events = [], []
    for i, obj in enumerate(detections):
        old = matches.get(i)
        if old:
            ident = old["id"]
            delta = [a-b for a, b in zip(obj["box"][:2], old["box"])]
            speed = [max(-1., min(1., d/max(.05, now-old["at"]))) for d in delta]
            kind = "returned" if old["missing"] else "moved" if math.hypot(*delta) > .03 else "stable"
        else:
            ident, speed, kind = next_id, [0., 0.], "entered"
            next_id += 1
        track = dict(obj, id=ident, at=now, velocity=speed, missing=False)
        xyz = point(obj["box"], obj.get("depth_m"), camera)
        if xyz:
            track["xyz"] = xyz
        current.append(track)
        if kind != "stable":
            events.append(dict(id=ident, change=kind))
    for t in tracks:
        if t["id"] in taken:
            continue
        if now-t["at"] <= 5 and len(current) < 128:
            current.append(dict(t, missing=True))
            if not t["missing"]:
                events.append(dict(id=t["id"], change="lost"))
        else:
            events.append(dict(id=t["id"], change="expired"))
    return dict(at=now, next=next_id, tracks=current, events=events, relations=relations(current, tracks))


def regions(rgb, background):
    """Connected foreground blobs against a fixed reference, on a 32x32 grid."""
    import numpy as np
    image = np.asarray(rgb, dtype=np.float32)
    base = np.asarray(background, dtype=np.float32)
    if image.shape != (128, 128, 3) or image.shape != base.shape:
        raise ValueError("Expected a pair of 128px RGB images")
    diff = np.abs(image-base).reshape(32, 4, 32, 4, 3).mean(axis=(1, 3, 4))
    cells = set(zip(*np.where(diff > 36)))
    if len(cells) > 768:
        raise ValueError("Background changed too much for fixed-camera tracking")
    found = []
    while cells:
        stack = [cells.pop()]
        component = []
        while stack:
            y, x = stack.pop()
            component.append((int(y), int(x)))
            for k in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):
                if k in cells:
                    cells.remove(k)
                    stack.append(k)
        if len(component) >= 4:
            ys, xs = zip(*component)
            box = [(min(xs)+max(xs)+1)/64, (min(ys)+max(ys)+1)/64,
                   (max(xs)-min(xs)+1)/32, (max(ys)-min(ys)+1)/32]
            found.append((len(component), box))
    return [dict(label="region", box=box) for _, box in sorted(found, reverse=True)[:64]]


class Scene:
    """One private database per scene. Only the most recent state persists."""
    def __init__(self, path=":memory:"):
        if str(path) != ":memory:":
            path = Path(path)
            if path.is_symlink():
                raise ValueError("Choose a private scene file")
            path.touch(mode=0o600, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scene(id INTEGER PRIMARY KEY, data TEXT)")

    def snapshot(self):
        row = self.db.execute("SELECT data FROM scene WHERE id=1").fetchone()
        return json.loads(row[0]) if row else {}

    def observe(self, at, detections, camera=None):
        prior = self.snapshot()
        state = update(prior, at, detections, camera)
        return self.commit(prior, state)

    def commit(self, prior, state):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.snapshot() != prior:
                raise RuntimeError("Scene changed concurrently. Reload the latest state.")
            self.db.execute("INSERT OR REPLACE INTO scene VALUES(1,?)", (json.dumps(state),))
            return state

    def close(self):
        self.db.close()


def describe(state):
    lines = []
    events = {e["id"]: e["change"] for e in state.get("events", [])}
    for t in state.get("tracks", []):
        x, y = t["box"][:2]
        status = "last seen" if t["missing"] else "visible"
        if events.get(t["id"]) == "moved":
            dx, dy = t["velocity"]
            direction = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
            status += ", moved " + direction
        elif events.get(t["id"]) in ("entered", "returned"):
            status += ", " + events[t["id"]]
        lines.append(f'{t["label"]} #{t["id"]} {status} at ({x:.2f},{y:.2f})')
    from spatial import summary
    return "; ".join(filter(None, [summary(state), *lines]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="JSON lines with at and detections")
    parser.add_argument("--state", default=":memory:")
    args = parser.parse_args()
    scene = Scene(args.state)
    try:
        with args.rows.open() as rows:
            for line in rows:
                row = json.loads(line)
                state = scene.observe(row["at"], row["detections"], row.get("camera"))
                print(json.dumps(dict(state=state, summary=describe(state))))
    finally:
        scene.close()

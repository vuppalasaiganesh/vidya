"""Read-only localhost viewer for explicitly selected Vidya run directories."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time
from urllib.parse import urlsplit, parse_qs


def snapshot(root, limit):
    path = root / "metrics.jsonl"
    training, validation = deque(maxlen=limit), deque(maxlen=limit)
    header = {}
    skipped = 0
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError
                    if "plan" in row:
                        header = row
                    elif "step" in row:
                        keys = ("step", "loss", "tokens_s", "tokens_seen", "grad_norm",
                                "lr", "loss_nats", "perplexity", "accuracy")
                        point = {k: row[k] for k in keys if type(row.get(k)) in (int, float)
                                 and math.isfinite(row[k])}
                        if "step" not in point:
                            raise ValueError
                        if "loss" in point:
                            training.append(point)
                        elif row.get("split") == "validation" and "loss_nats" in point:
                            validation.append(point)
                except (ValueError, OverflowError):
                    skipped += 1
    plan = header.get("plan", {})
    checkpoints = sorted(p.name for p in root.glob("step-*")
                         if p.name[5:].isdigit() and (p / "state.json").is_file())
    return dict(train=list(training), valid=list(validation), profile=header.get("profile"),
                stage=plan.get("stage", "pretrain"), steps=plan.get("steps"),
                world=plan.get("world"), skipped=skipped, latest=checkpoints[-1] if checkpoints else None,
                age=max(0, int(time.time()-path.stat().st_mtime)) if path.is_file() else None)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
            return self.send_error(403)
        req = urlsplit(self.path)
        if req.path == "/":
            body = Path(__file__).with_name("dashboard.html").read_bytes()
            mime = "text/html"
        elif req.path == "/runs":
            body = json.dumps([p.name for p in self.server.runs]).encode()
            mime = "application/json"
        elif req.path == "/metrics":
            try:
                index = int(parse_qs(req.query)["run"][0])
                if index < 0:
                    raise ValueError
                root = self.server.runs[index]
                body = json.dumps(snapshot(root, self.server.limit), allow_nan=False).encode()
            except (ValueError, KeyError, IndexError, OSError):
                return self.send_error(400)
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    if args.limit < 2:
        parser.error("Choose at least two points")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.runs, server.limit = args.runs, args.limit
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

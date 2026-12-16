"""Loopback-only Vidya chat server. One CPU generation at a time."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

import torch
from inference import Engine, prompt_ids


def request_args(body, engine):
    if not isinstance(body, dict) or body.get("model") != engine.name:
        raise ValueError(f"Select {engine.name}.")
    if set(body) - {"model", "messages", "temperature", "max_tokens", "stream"}:
        raise ValueError("Unsupported chat option.")
    temp = body.get("temperature", 0.7)
    limit = body.get("max_tokens", 256)
    stream = body.get("stream", False)
    if type(temp) not in (int, float) or not 0 <= temp <= 2 or (0 < temp < 0.001):
        raise ValueError("Choose zero or a temperature from 0.001 through 2.")
    if type(limit) is not int or limit < 1 or type(stream) is not bool:
        raise ValueError("Invalid max_tokens or stream.")
    ids = prompt_ids(body.get("messages"), engine.tok)
    room = engine.cfg.context - len(ids)
    if room < 1:
        raise ValueError("Conversation is full. Start a new chat or shorten the message.")
    return ids, min(limit, room), temp, stream


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        host = self.headers.get("Host")
        if host not in hosts or self.headers.get("Origin", "http://"+host) != "http://"+host:
            self.send_error(403)
            return False
        return True

    def headers_for(self, code, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'")
        self.end_headers()

    def reply(self, obj, status=200):
        self.headers_for(status, "application/json")
        self.wfile.write(json.dumps(obj).encode())

    def error(self, message, status=400):
        self.reply({"error": {"message": message, "type": "vidya_error"}}, status)

    def do_GET(self):
        if not self.local():
            return
        engine = self.server.engine
        assets = {"/": ("chat.html", "text/html"), "/chat.css": ("chat.css", "text/css"),
                  "/chat.js": ("chat.js", "text/javascript")}
        if self.path in assets:
            file, mime = assets[self.path]
            self.headers_for(200, mime)
            self.wfile.write(Path(__file__).with_name(file).read_bytes())
        elif self.path == "/v1/models":
            self.reply(dict(object="list", data=[dict(id=engine.name, object="model",
                owned_by="vidya", created=0, precision=engine.mode, context=engine.cfg.context)]))
        else:
            self.error("Unknown route", 404)

    def do_POST(self):
        if not self.local():
            return
        if self.headers.get_content_type() != "application/json":
            return self.error("Use application/json.", 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 131072:
                return self.error("Request must be 1–131072 bytes.", 413)
            body = json.loads(self.rfile.read(length))
            if self.path == "/cancel":
                if isinstance(body, dict) and body.get("id") in self.server.active:
                    self.server.active[body["id"]].set()
                return self.reply({})
            if self.path != "/v1/chat/completions":
                return self.error("Unknown route", 404)
            ids, limit, temp, stream = request_args(body, self.server.engine)
        except (TypeError, ValueError, RecursionError) as exc:
            return self.error(str(exc))
        if not self.server.lock.acquire(blocking=False):
            return self.error("Another response is in progress.", 429)
        cid = "chatcmpl-"+uuid.uuid4().hex
        event = self.server.active[cid] = threading.Event()
        meta = dict(id=cid, created=int(time.time()), model=self.server.engine.name)
        def chunk(delta, finish=None):
            obj = dict(meta, object="chat.completion.chunk",
                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
            self.wfile.write(("data: "+json.dumps(obj)+"\n\n").encode())
        try:
            if stream:
                self.headers_for(200, "text/event-stream")
                chunk({"role": "assistant"})
            text = ""
            for count, (piece, finish) in enumerate(
                    self.server.engine.generate(ids, limit, temp, event), 1):
                if stream:
                    if piece:
                        chunk({"content": piece})
                    if finish:
                        chunk({}, finish)
                else:
                    text += piece
            if stream:
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.reply(dict(meta, object="chat.completion",
                    choices=[dict(index=0, message=dict(role="assistant", content=text),
                                  finish_reason=finish)],
                    usage=dict(prompt_tokens=len(ids), completion_tokens=count,
                               total_tokens=len(ids)+count)))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            if stream:
                self.wfile.write(b'data: {"error":{"message":"Generation failed."}}\n\n')
            else:
                self.error("Generation failed.", 500)
        finally:
            del self.server.active[cid]
            self.server.lock.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    engine = Engine(args.bundle, args.threads)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine, server.lock, server.active = engine, threading.Lock(), {}
        print(f"Vidya chat at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

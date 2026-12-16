"""Loopback-only Vidya chat server. One generation at a time."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

import torch
from inference import Engine, prompt_ids
from artwork import Artist
from feedback import record
from documents import pdf_pages
from knowledge import Library
from local_media import LocalMedia
from local_tools import enrich, options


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
                         "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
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
                  "/chat.js": ("chat.js", "text/javascript"),
                  "/media.js": ("media.js", "text/javascript"),
                  "/extras.js": ("extras.js", "text/javascript")}
        if self.path in assets:
            file, mime = assets[self.path]
            self.headers_for(200, mime)
            self.wfile.write(Path(__file__).with_name(file).read_bytes())
        elif self.path == "/media":
            self.reply(dict(speech=bool(self.server.media.speech), vision=bool(self.server.media.vision)))
        elif self.path == "/library":
            self.reply({"items": self.server.library.items()})
        elif self.path == "/v1/models":
            self.reply(dict(object="list", data=[dict(id=engine.name, object="model",
                owned_by="vidya", created=0, precision=engine.mode, context=engine.cfg.context,
                device=engine.device.type, semantic=self.server.library.encoder is not None)]))
        else:
            self.error("Unknown route", 404)

    def media_request(self):
        if self.headers.get_content_type() != "application/octet-stream":
            return self.error("Expected binary media.", 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8_000_000:
                return self.error("Media payload exceeds 8 MB or is empty.", 413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.error("Incomplete media payload.")
            if not self.server.lock.acquire(blocking=False):
                return self.error("Wait for the current task to finish.", 429)
            try:
                if self.path == "/media/transcribe":
                    result = self.server.media.transcribe(raw)
                else:
                    # Two-byte big-endian question length, UTF-8 question, image bytes.
                    offset = 2 + int.from_bytes(raw[:2], "big")
                    if offset > 6002 or offset >= size:
                        return self.error("Invalid image payload.")
                    result = self.server.media.describe(raw[offset:], raw[2:offset].decode("utf8"))
            finally:
                self.server.lock.release()
        except ImportError:
            return self.error("Install requirements-media.txt on the inference host.", 503)
        except ValueError as exc:
            return self.error(str(exc))
        except Exception:
            return self.error("Local media processing failed. Check model files and memory.", 500)
        self.reply(result)

    def do_POST(self):
        if not self.local():
            return
        if self.path in ("/media/transcribe", "/media/image"):
            return self.media_request()
        if self.headers.get_content_type() != "application/json":
            return self.error("Use application/json.", 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            cap = 6_100_000 if self.path == "/library/save" else 131072
            if not 0 < length <= cap:
                return self.error(f"Request must be 1–{cap} bytes.", 413)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                return self.error("Expected JSON object.")
            if self.path == "/feedback":
                if body.get("approved") is not True:
                    return self.error("Review and approve a corrected answer first.")
                record(self.server.library, body.get("prompt"), body.get("answer"))
                return self.reply({"saved": True})
            if self.path == "/art":
                if not self.server.lock.acquire(blocking=False):
                    return self.error("Wait for the current operation.", 429)
                try:
                    png = self.server.artist.render(body.get("prompt"))
                except ImportError:
                    return self.error("Install requirements-extras.txt.", 503)
                except ValueError as exc:
                    return self.error(str(exc))
                except Exception:
                    return self.error("Check the local image pipeline and available memory.", 500)
                finally:
                    self.server.lock.release()
                self.headers_for(200, "image/png")
                self.wfile.write(png)
                return
            if self.path == "/library/save":
                if not self.server.lock.acquire(blocking=False):
                    return self.error("Wait for the active generation or import to finish.", 429)
                try:
                    pages = pdf_pages(body["pdf"]) if "pdf" in body else None
                    if pages and body.get("kind") != "document":
                        return self.error("PDFs must be documents.")
                    text = "\n".join(part for _, part in pages) if pages else body.get("text")
                    item = self.server.library.save(body.get("kind"), body.get("title"), text, pages)
                finally:
                    self.server.lock.release()
                return self.reply({"id": item})
            if self.path == "/library/delete":
                self.server.library.delete(body.get("id"))
                return self.reply({})
            if self.path == "/cancel":
                if isinstance(body, dict) and body.get("id") in self.server.active:
                    self.server.active[body["id"]].set()
                return self.reply({})
            if self.path != "/v1/chat/completions":
                return self.error("Unknown route", 404)
            local = options(body.pop("vidya", {}))
            ids, limit, temp, stream = request_args(body, self.server.engine)
        except sqlite3.Error:
            return self.error("Local storage unavailable.", 500)
        except (TypeError, ValueError, RecursionError) as exc:
            return self.error(str(exc))
        if not self.server.lock.acquire(blocking=False):
            return self.error("Another response is in progress.", 429)
        cid = "chatcmpl-"+uuid.uuid4().hex
        event = self.server.active[cid] = threading.Event()
        meta = dict(id=cid, created=int(time.time()), model=self.server.engine.name)
        evidence = []
        def chunk(delta, finish=None, **extra):
            obj = dict(meta, object="chat.completion.chunk", **extra,
                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
            self.wfile.write(("data: "+json.dumps(obj)+"\n\n").encode())
        try:
            if stream:
                self.headers_for(200, "text/event-stream")
                chunk({"role": "assistant"})
            question = body["messages"][-1]["content"].strip()
            explicit = question.partition(" ")[0] in ("/calc", "/time", "/search", "/web", "/read", "/research")
            if any(local.values()) or explicit:
                ids, evidence = enrich(self.server.engine, self.server.library,
                                       body["messages"], local, event, self.server.online)
                if explicit and not evidence:
                    raise ValueError("Too little context left for the tool result. Start a new chat.")
                limit = min(limit, self.server.engine.cfg.context-len(ids))
                if stream and evidence:
                    chunk({}, vidya_sources=evidence)
                if not stream and evidence:
                    meta["vidya_sources"] = evidence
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
        except ValueError as exc:
            if stream:
                payload = json.dumps({"error": {"message": str(exc)}})
                self.wfile.write(("data: "+payload+"\n\n").encode())
            else:
                self.error(str(exc))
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
    p.add_argument("--storage", type=Path, default=Path.home()/".local"/"share"/"vidya",
                   help="Private library directory outside the checkout")
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    p.add_argument("--dense-gpu", action="store_true", help="Keep expanded FP16 matrices on GPU")
    p.add_argument("--semantic", action="store_true", help="Index documents with local Vidya vectors")
    p.add_argument("--speech-model", type=Path, help="Local faster-whisper model folder")
    p.add_argument("--vision-model", type=Path, help="Local SmolVLM instruction model folder")
    p.add_argument("--art-model", type=Path, help="Local Stable Diffusion 1.x folder")
    p.add_argument("--web", action="store_true", help="Enable explicit online search commands")
    args = p.parse_args()
    media = LocalMedia(args.speech_model, args.vision_model)
    torch.set_num_threads(1)
    engine = Engine(args.bundle, args.threads, args.device, args.dense_gpu)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.online = args.web
        server.artist = Artist(args.art_model, engine.device)
        server.media = media
        server.library = Library(args.storage, engine if args.semantic else None)
        server.library.reindex()
        server.engine, server.lock, server.active = engine, threading.Lock(), {}
        print(f"Vidya chat at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

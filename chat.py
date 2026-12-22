"""Loopback-only Vidya chat server. One generation at a time."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

import torch
from boost import ThinkFilter, split_thinking
from dialogue import Holdback, check as check_schema, parse_calls, tool_specs
from inference import Engine, prompt_ids
from artwork import Artist
from feedback import forget, record
from grounding import audit_answer
from conversation import select_context, next_steps
from verification import verify
from adaptive import MODES, refine, request_cache
from safety import STOP_FILE, has_secret, redact, suspicious
from documents import pdf_pages
from identity import with_identity
from public_web import wants_web
from knowledge import Library
from local_media import LocalMedia
from local_tools import enrich, options


CHAT_KEYS = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens",
             "stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls",
             "stop", "top_p", "min_p", "top_k", "n", "seed", "user", "response_format",
             "frequency_penalty", "presence_penalty", "repetition_penalty"}


def tool_choice(value, specs):
    """Normalize OpenAI tool_choice to auto, none, required or a function name."""
    if value is None:
        return "auto"
    if value in ("auto", "none", "required"):
        if value == "required" and not specs:
            raise ValueError("tool_choice required needs tools.")
        return value
    if not isinstance(value, dict) or value.get("type") != "function" or not isinstance(value.get("function"), dict):
        raise ValueError("Unsupported tool_choice.")
    name = value["function"].get("name")
    if name not in {s["name"] for s in specs}:
        raise ValueError("tool_choice names a function that is not in tools.")
    return name


def recent_turns(messages, engine):
    """Keep the original system turn and the largest recent suffix of complete text exchanges."""
    from dialogue import turns, encode_turns, reply_ids
    if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or set(m) != {"role", "content"} or m["role"] == "tool"
            for m in messages):
        raise ValueError("Automatic context fitting requires plain text turns.")
    segments = turns(messages, final="prompt")
    offset = int(segments[0][0] == "system")
    system = encode_turns(segments[:offset], engine.tok)[0]
    tail = encode_turns(segments[-1:], engine.tok)[0] + reply_ids(engine.tok)
    room = engine.cfg.context - min(128, engine.cfg.context//4) - len(system) - len(tail)
    start = len(segments)-1
    blocks = []
    while start >= offset+2:
        pair = encode_turns(segments[start-2:start], engine.tok)[0]
        if len(pair)>room:
            break
        blocks.append(pair)
        room -= len(pair)
        start -= 2
    ids = system + [token for block in reversed(blocks) for token in block] + tail
    return messages[:offset]+messages[start:], ids, (start-offset)//2


def request_args(body, engine, trim=False, *, smart=False, pins=None):
    """Validate an OpenAI-compatible request. Returns ids, limit, temperature, stream, extra."""
    if not isinstance(body, dict) or body.get("model") != engine.name:
        raise ValueError(f"Select {engine.name}.")
    if set(body) - CHAT_KEYS:
        raise ValueError("Unsupported chat option: " + ", ".join(sorted(set(body) - CHAT_KEYS)))
    temp = body.get("temperature", 0.7)
    limit = body.get("max_completion_tokens", body.get("max_tokens", 256))
    stream = body.get("stream", False)
    top_p = body.get("top_p", 1)
    seed = body.get("seed")
    if type(temp) not in (int, float) or not 0 <= temp <= 2 or (0 < temp < 0.001):
        raise ValueError("Choose zero or a temperature from 0.001 through 2.")
    if type(limit) is not int or limit < 1 or type(stream) is not bool:
        raise ValueError("Invalid max_tokens or stream.")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("seed must be a non-negative integer.")
    if body.get("n", 1) != 1:
        raise ValueError("Only n=1 is supported.")
    if isinstance(body.get("messages"), list) and body["messages"] and engine.cfg.context >= 1024:
        body["messages"] = with_identity(body["messages"], tools=bool(body.get("tools")), web=getattr(engine, "web", False))  # who Vidya is, and today's date (not tiny pilots)
    for penalty in ("frequency_penalty", "presence_penalty"):
        if body.get(penalty, 0) != 0:
            raise ValueError(f"{penalty} is not supported; use 0.")
    rep = body.get("repetition_penalty", 1.0)
    if type(rep) not in (int, float) or not 1.0 <= rep <= 2.0:
        raise ValueError("repetition_penalty must be in [1, 2].")
    min_p = body.get("min_p", 0.0)
    if type(min_p) not in (int, float) or not 0.0 <= min_p <= 1.0:
        raise ValueError("min_p must be in [0, 1].")
    top_k = body.get("top_k", 0)
    if type(top_k) is not int or not 0 <= top_k <= 200:
        raise ValueError("top_k must be an integer from 0 through 200.")
    if body.get("user") is not None and not isinstance(body["user"], str):
        raise ValueError("user must be a string.")
    if type(body.get("parallel_tool_calls", True)) is not bool:
        raise ValueError("parallel_tool_calls must be true or false.")
    options = body.get("stream_options") or {}
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        raise ValueError("stream_options supports include_usage only.")
    stops = body.get("stop") or []
    stops = [stops] if isinstance(stops, str) else stops
    if (not isinstance(stops, list) or len(stops) > 4
            or any(not isinstance(x, str) or not 0 < len(x) <= 64 for x in stops)):
        raise ValueError("stop takes up to four strings of 1-64 characters.")
    fmt = (body.get("response_format") or {"type": "text"})
    if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object", "json_schema"):
        raise ValueError("response_format supports text, json_object and json_schema.")
    response_schema = None
    if fmt["type"] == "json_schema":
        js = fmt.get("json_schema")
        if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
            raise ValueError("response_format json_schema requires json_schema.schema object.")
        response_schema = js["schema"]
    tools = body.get("tools")
    specs = tool_specs(tools) if tools is not None else []
    choice = tool_choice(body.get("tool_choice"), specs)
    if choice == "none":
        specs = []
    # Prefill steers the reply. A forced function or JSON mode starts the answer for the model.
    prefill = ""
    if choice == "required":
        prefill = '<tool_call>{"name":"'
    elif choice not in ("auto", "none"):
        prefill = '<tool_call>{"name":' + json.dumps(choice) + ',"arguments":'
    elif fmt["type"] in ("json_object", "json_schema"):
        prefill = "{"
    template = dict(tools=tools if specs else None, choice=choice)
    omitted = 0
    context_info = None
    if smart:
        if tools or not trim:
            raise ValueError("Smart context requires trim and plain chat without tool definitions.")
        body["messages"], ids, context_info = select_context(
            body.get("messages"), engine, [] if pins is None else pins, max(128, limit))
        omitted = context_info["exchanges"] - context_info["kept"]
    elif pins:
        raise ValueError("Pins require smart context.")
    elif trim and not tools:
        body["messages"], ids, omitted = recent_turns(body.get("messages"), engine)
    else:
        ids = prompt_ids(body.get("messages"), engine.tok, **template)
    prefill_ids = engine.tok.encode(prefill).ids if prefill else []
    room = engine.cfg.context - len(ids) - len(prefill_ids)
    if room < 1:
        raise ValueError("Conversation is full. Start a new chat or shorten the message.")
    extra = dict(context_info=context_info, omitted=omitted, specs=specs, template=template, prefill=prefill, prefill_ids=prefill_ids,
                 stops=stops, top_p=float(top_p), min_p=float(min_p), top_k=int(top_k), seed=seed, repetition_penalty=float(rep),
                 usage=options.get("include_usage") is True,
                 parallel=body.get("parallel_tool_calls", True),
                 response_schema=response_schema)
    return ids, min(limit, room), temp, stream, extra


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        project = getattr(self.server, "project", None)
        if self.command == "POST" or self.path == "/library":
            if self.headers.get("X-Vidya-Project", "") != (project.key if project else ""):
                self.error("Project changed. Reload Vidya before continuing.", 409)
                return False
        if getattr(self.server, "scoped_keys", False):
            from access import authorize
            try:
                status = authorize(self.headers.get("Authorization", ""), self.command, self.path)
            except (OSError, sqlite3.Error):
                status = 503
            if status != 200:
                self.error("Access denied or key store unavailable.", status)
                return False
            return True
        api_key = getattr(self.server, "api_key", None)
        if api_key:
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:].encode(), api_key.encode()):
                self.error("Invalid or missing Bearer token.", 401)
                return False
            return True
        hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        host = self.headers.get("Host")
        if (self.headers.get("Sec-Fetch-Site") == "cross-site" or host not in hosts or
                self.headers.get("Origin", "http://"+host) != "http://"+host):
            self.send_error(403)
            return False
        return True

    def headers_for(self, code, mime, attachment=None):
        self.send_response(code)
        self.send_header("Content-Type", mime if attachment else mime+"; charset=utf-8")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="vidya.{attachment}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(self), microphone=(self), display-capture=(self), geolocation=()")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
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
                  "/preferences.js": ("preferences.js", "text/javascript"),
                  "/chat.js": ("chat.js", "text/javascript"),
                  "/conversation.js": ("conversation.js", "text/javascript"),
                  "/audio_capture.js": ("audio_capture.js", "text/javascript"),
                  "/media.js": ("media.js", "text/javascript"),
                  "/studio.js": ("studio.js", "text/javascript"),
                  "/tasks.js": ("tasks.js", "text/javascript"),
                  "/extras.js": ("extras.js", "text/javascript")}
        if self.path in assets:
            file, mime = assets[self.path]
            self.headers_for(200, mime)
            self.wfile.write(Path(__file__).with_name(file).read_bytes())
        elif self.path == "/media":
            self.reply(dict(speech=bool(self.server.media.speech), vision=bool(self.server.media.vision),
                            art=bool(self.server.artist.folder), research=self.server.online,
                            workspace=self.server.workspace is not None, computer=self.server.computer))
        elif self.path == "/library":
            self.reply({"items": self.server.library.items()})
        elif self.path == "/health":
            self.reply(dict(ok=True, model=engine.name, device=engine.device.type,
                            busy=self.server.lock.locked()))
        elif self.path == "/v1/models":
            project = getattr(self.server, "project", None)
            self.reply(dict(object="list", data=[dict(id=engine.name, object="model",
                owned_by="vidya", created=0, precision=engine.mode, context=engine.cfg.context,
                project=project.name if project else None, project_key=project.key if project else "",
                exchange=bool(project and project.exchange), prefill=getattr(engine, "prefill", 32),
                sparse=getattr(engine, "sparse", False), native_context=getattr(engine, "native_context", engine.cfg.context),
                expanded_bytes=getattr(engine, "expanded_bytes", 0),
                device=engine.device.type, semantic=self.server.library.encoder is not None)]))
        else:
            self.error("Unknown route", 404)

    def media_request(self):
        if STOP_FILE.exists():
            return self.error("Local capture processing paused.", 403)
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
                if self.path.endswith("/transcribe"):
                    result = self.server.media.transcribe(raw)
                else:
                    # Two-byte big-endian question length, UTF-8 question, image bytes.
                    offset = 2 + int.from_bytes(raw[:2], "big")
                    if offset > 6002 or offset >= size:
                        return self.error("Invalid image payload.")
                    question = raw[2:offset].decode("utf8")
                    if self.path == "/live/image":
                        result = self.server.media.describe(raw[offset:], question, limit=72)
                    else:
                        result = self.server.media.describe(raw[offset:], question)
                if self.path.startswith("/live/"):
                    text = result["text"]
                    if self.path == "/live/image" and suspicious(text):
                        return self.error("Instruction-like text detected in shared view. Review before resuming.", 403)
                    if has_secret(text) or redact(text) != text:
                        return self.error("Potentially sensitive media. Remove private details.", 403)
            finally:
                self.server.lock.release()
        except ImportError:
            return self.error("Install requirements-media.txt on the inference host.", 503)
        except ValueError as exc:
            return self.error(str(exc))
        except Exception:
            return self.error("Local media processing failed. Check model files and memory.", 500)
        self.reply(result)

    def embeddings(self, body):
        """OpenAI-compatible embeddings from Vidya hidden states (local, no service)."""
        engine = self.server.engine
        if set(body) - {"model", "input", "encoding_format", "user"} or body.get("model") != engine.name:
            return self.error(f"Select {engine.name} with input and optional encoding_format.")
        texts = body.get("input")
        texts = [texts] if isinstance(texts, str) else texts
        fmt = body.get("encoding_format", "float")
        if (not isinstance(texts, list) or not 0 < len(texts) <= 64 or fmt not in ("float", "base64")
                or any(not isinstance(t, str) or not 0 < len(t.strip()) <= 16000 for t in texts)):
            return self.error("Send 1-64 non-empty strings up to 16,000 characters each.")
        if not self.server.lock.acquire(blocking=False):
            return self.error("Another task is in progress.", 429)
        try:
            unique = {t: engine.vector(t) for t in dict.fromkeys(texts)}
            vectors = [unique[t] for t in texts]
        finally:
            self.server.lock.release()
        lengths = {t: min(len(engine.tok.encode(t).ids), 384, engine.cfg.context) for t in unique}
        used = sum(lengths[t] for t in texts)
        data = [dict(object="embedding", index=i, embedding=(
                    base64.b64encode(v.tobytes()).decode() if fmt == "base64" else v.tolist()))
                for i, v in enumerate(vectors)]
        return self.reply(dict(object="list", data=data, model=engine.name,
                               usage=dict(prompt_tokens=used, total_tokens=used)))

    def agent_run(self, body):
        """Stream one agent run as NDJSON events. Writes, commands and screen control wait
        for POST /agents/approve unless the request lists them in auto (control never)."""
        from agents import LocalBrain
        from safety import Guard, screen
        mode, task = body.get("mode"), body.get("task")
        auto, steps = body.get("auto", []), body.get("steps", 24)
        test, read_only = body.get("test"), body.get("read_only", False)
        plan = body.get("plan", False)
        if (type(plan) is not bool or type(read_only) is not bool or mode not in ("code", "team", "computer") or not isinstance(task, str)
                or not 0 < len(task.strip()) <= 4000 or not isinstance(auto, list)
                or any(action not in ("write", "exec") for action in auto) or type(steps) is not int or not 1 <= steps <= 60
                or (test is not None and not isinstance(test, str))):
            return self.error("Send mode code|team|computer, task (1-4000 chars), optional test, "
                              "steps 1-60 and auto drawn from write, exec.")
        if set(auto) - set(getattr(self.server, "agent_auto", ())):
            return self.error("Server has not granted this automatic action.", 403)
        import director
        prompt_info = director.analyze_prompt(task)
        refusal = screen(task) or screen(prompt_info["corrected"])
        if refusal:
            return self.error(refusal, 403)
        run_task = (f"{task}\n[Clarified wording: {prompt_info['corrected']}]"
                    if prompt_info["changed"] else task)
        if mode in ("code", "team") and self.server.workspace is None:
            return self.error("Start chat.py with --workspace PROJECT to enable coding agents.", 403)
        if mode == "computer" and not self.server.computer:
            return self.error("Start chat.py with --computer to enable computer control.", 403)
        if not self.server.lock.acquire(blocking=False):
            return self.error("Another response is in progress.", 429)
        rid = "agent-" + uuid.uuid4().hex
        event = self.server.active[rid] = threading.Event()
        out_lock = threading.Lock()
        def emit(item):
            with out_lock:
                self.wfile.write((json.dumps(dict(item, run=rid), ensure_ascii=False, default=str) + "\n").encode())
                self.wfile.flush()
        def ask(name, args, risk):
            ident = "approve-" + uuid.uuid4().hex[:16]
            ticket = self.server.approvals[ident] = dict(event=threading.Event(), allow=False)
            emit(dict(type="approval", id=ident, tool=name, args=args, risk=risk))
            try:
                for _ in range(1200):
                    if event.is_set() or STOP_FILE.exists():
                        return False
                    if ticket["event"].wait(0.25):
                        return ticket["allow"] and not event.is_set()
                return False
            finally:
                self.server.approvals.pop(ident, None)
        try:
            self.headers_for(200, "application/x-ndjson")
            start_evt = dict(type="start", mode=mode)
            if prompt_info["changed"]:
                start_evt["prompt_fixes"] = dict(
                    original=prompt_info["original"],
                    corrected=prompt_info["corrected"],
                    fixes=prompt_info["fixes"],
                )
            emit(start_evt)
            brain = LocalBrain(self.server.engine)
            policy = Guard(allow=("read", *auto), ask=ask, log=self.server.audit)
            if read_only and mode != "code":
                raise ValueError("read_only applies to mode code.")
            if mode == "computer":
                from computer import Computer, backend
                describe = ((lambda png, q: self.server.media.describe(png, q)["text"])
                            if self.server.media.vision else None)
                out = Computer(brain, backend(), policy, self.server.computer_apps, describe).solve(
                    run_task, steps, event, emit, plan=plan)
            else:
                from coding import CodingAgent, Workspace
                ws = Workspace(self.server.workspace)
                if mode == "code":
                    out = CodingAgent(brain, ws, policy).solve(run_task, None if read_only else test, steps,
                        event=event, emit=emit, write=not read_only, execute=not read_only, plan=plan)
                else:
                    from team import Team
                    out = Team(brain, ws, policy).solve(run_task, test, steps=steps, event=event, emit=emit)
            emit(dict(type="done", stats=out.get("stats"), stopped=out["stopped"], steps=out["steps"], answer=out["answer"],
                      diff=out.get("diff", ""), checks=out.get("checks", []),
                      check=out.get("check"), issues=out.get("issues", [])))
        except (BrokenPipeError, ConnectionResetError):
            event.set()
        except Exception as exc:
            try:
                emit(dict(type="error", text=f"{type(exc).__name__}: {exc}"))
            except OSError:
                pass
        finally:
            del self.server.active[rid]
            self.server.lock.release()

    def do_POST(self):
        if not self.local():
            return
        if self.path in ("/live/transcribe", "/live/image", "/live/reply") and self.client_address[0] not in ("127.0.0.1", "::1"):
            return self.error("Live mode is limited to loopback.", 403)
        if self.path in ("/media/transcribe", "/media/image", "/live/transcribe", "/live/image"):
            return self.media_request()
        if self.headers.get_content_type() != "application/json":
            return self.error("Use application/json.", 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            cap = {"/project/exchange": 750_000, "/library/save": 6_100_000, "/v1/embeddings": 1_100_000}.get(self.path, 262144)
            if self.path == "/v1/chat/completions" and getattr(self.server.engine, "sparse", False):
                cap = 16_000_000
            if not 0 < length <= cap:
                return self.error(f"Request must be 1–{cap} bytes.", 413)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                return self.error("Expected JSON object.")
            if self.path == "/project/exchange":
                project = getattr(self.server, "project", None)
                if not project or not project.exchange or self.client_address[0] not in ("127.0.0.1", "::1"):
                    return self.error("Local project exchange is disabled.", 403)
                try:
                    return self.reply(project.transfer(body))
                except FileExistsError:
                    return self.error("Choose a new filename. Existing files are preserved.", 409)
                except (OSError, UnicodeError):
                    return self.error("Unable to transfer that file. Check its name, permissions and UTF-8 encoding.")
            if self.path == "/live/reply":
                from live_session import serve
                return serve(self, body)
            if self.path == "/studio/run":
                from reports import serve
                return serve(self, body)
            if self.path == "/studio/export":
                from publish import render, MIME
                fmt = body.get("format")
                try:
                    data = render(fmt, body.get("title"), body.get("text"))
                except ImportError:
                    return self.error("Install requirements-documents.txt on the server.", 503)
                except ValueError as exc:
                    return self.error(str(exc))
                except Exception:
                    return self.error("Rendering failed. Try a shorter draft or Markdown.", 500)
                self.headers_for(200, MIME[fmt], fmt)
                self.wfile.write(data)
                return
            if self.path == "/feedback/forget":
                return self.reply({"deleted": forget(self.server.library, body.get("prompt"))})
            if self.path == "/feedback":
                for field in ("prompt", "answer"):
                    value = body.get(field)
                    if isinstance(value, str) and (has_secret(value) or redact(value) != value):
                        return self.error("Remove sensitive information before saving corrections.", 403)
                if body.get("approved") is not True:
                    return self.error("Review and approve a corrected answer first.")
                record(self.server.library, body.get("prompt"), body.get("answer"),
                       kaggle=body.get("kaggle"))
                return self.reply({"saved": True})
            if self.path == "/director/analyze":
                prompt = body.get("prompt")
                mode = body.get("mode", "general")
                seconds = body.get("seconds", 12)
                if (not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 4000
                        or mode not in ("general", "image", "video", "audio", "website", "game")
                        or type(seconds) is not int or not 1 <= seconds <= 60):
                    return self.error("Send prompt (1-4000 chars), mode general|image|video|audio|website|game and optional seconds 1-60.")
                import director
                if mode == "video":
                    result = director.plan_story(prompt, seconds=seconds, narration=body.get("narration"))
                elif mode == "image":
                    result = director.build_visual_spec(prompt)
                elif mode == "audio":
                    info = director.analyze_prompt(prompt)
                    result = dict(kind="audio", seconds=seconds, **info)
                elif mode == "website":
                    import creator
                    result = creator.plan_website(prompt, archetype=body.get("subtype", "auto"))
                elif mode == "game":
                    import creator
                    result = creator.plan_game(prompt, genre=body.get("subtype", "auto"))
                else:
                    result = director.analyze_prompt(prompt)
                return self.reply(result)
            if self.path == "/creator/build":
                if STOP_FILE.exists():
                    return self.error("Vidya is paused by the stop file.", 403)
                kind = body.get("kind", "website")
                prompt = body.get("prompt")
                subtype = body.get("subtype", "auto")
                bundle = body.get("bundle", "single")
                if (kind not in ("website", "game") or not isinstance(prompt, str)
                        or not 0 < len(prompt.strip()) <= 4000 or bundle not in ("single", "multifile")):
                    return self.error("Send kind website|game, prompt (1-4000 chars), and optional subtype and bundle single|multifile.")
                import creator
                try:
                    if kind == "website":
                        res = creator.create_website(prompt, archetype=subtype, bundle=bundle)
                    else:
                        res = creator.create_game(prompt, genre=subtype, bundle=bundle)
                except ValueError as exc:
                    return self.error(str(exc), 403 if "Refused" in str(exc) or "won't help" in str(exc) else 400)
                return self.reply(dict(spec=res["spec"], html=res["html"], files=res["files"], audit=res["audit"]))
            if self.path == "/creator/audit":
                html = body.get("html")
                kind = body.get("kind", "auto")
                if not isinstance(html, str) or not 0 < len(html.strip()) <= 200000 or kind not in ("auto", "website", "game"):
                    return self.error("Send html (1-200000 chars) and optional kind auto|website|game.")
                import creator
                return self.reply(creator.audit_web_project(html, kind=kind))
            if self.path == "/art":
                if not self.server.lock.acquire(blocking=False):
                    return self.error("Wait for the current operation.", 429)
                try:
                    png = self.server.artist.render(body.get("prompt"), **{
                        key: body[key] for key in ("width", "height", "seed", "negative_prompt") if key in body})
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
            if self.path == "/library/search":
                query, kind, count = body.get("query"), body.get("kind", "document"), body.get("limit", 4)
                if (not isinstance(query, str) or not 0 < len(query.strip()) <= 256
                        or kind not in ("memory", "document") or type(count) is not int
                        or not 1 <= count <= 8):
                    return self.error("Send query (1-256 chars), kind memory|document and limit 1-8.")
                if not self.server.lock.acquire(blocking=False):
                    return self.error("Wait for the current operation.", 429)
                try:
                    matches = self.server.library.search(query, kind, count)
                finally:
                    self.server.lock.release()
                return self.reply({"results": matches})
            if self.path == "/v1/embeddings":
                return self.embeddings(body)
            if self.path == "/library/delete":
                self.server.library.delete(body.get("id"))
                return self.reply({})
            if self.path == "/agents/run":
                return self.agent_run(body)
            if self.path == "/agents/approve":
                if type(body.get("allow")) is not bool or not isinstance(body.get("id"), str):
                    return self.error("Expected a boolean approval.")
                ticket = self.server.approvals.pop(body.get("id"), None)
                if ticket is None:
                    return self.error("Send a pending approval id and allow true|false.", 404)
                ticket["allow"] = body["allow"]
                ticket["event"].set()
                return self.reply({})
            if self.path == "/cancel":
                if not isinstance(body.get("id"), str):
                    return self.error("Expected a request ID.")
                pending = self.server.active.get(body["id"])
                if pending:
                    pending.set()
                return self.reply({})
            if self.path != "/v1/chat/completions":
                return self.error("Unknown route", 404)
            scoped = getattr(self.server, "scoped_keys", False)
            if scoped and "vidya" in body:
                return self.error("Scoped chat excludes personal extensions.", 403)
            settings = body.pop("vidya", {})
            if not isinstance(settings, dict):
                raise ValueError("Expected an options object.")
            effort = settings.pop("effort", "fast")
            if effort not in MODES:
                raise ValueError("Choose fast, auto or deep effort.")
            trim = settings.pop("trim", False)
            if type(trim) is not bool:
                raise ValueError("trim must be boolean.")
            smart = settings.pop("smart", False)
            pins = settings.pop("pins", [])
            verify_reply = settings.pop("verify", False)
            predict = settings.pop("predict", False)
            polish = settings.pop("polish", False)
            if any(type(flag) is not bool for flag in (smart, verify_reply, predict, polish)):
                raise ValueError("smart, verify, predict and polish must be boolean.")
            if not isinstance(pins, list):
                raise ValueError("pins must be a list.")
            local = options(settings)
            if local["ground"] and not getattr(self.server, "online", False):
                return self.error("Start with --web or uncheck Wikipedia in Chat settings.", 403)
            prompt_fixes = None
            if polish and isinstance(body.get("messages"), list) and body["messages"]:
                last_msg = body["messages"][-1]
                if (isinstance(last_msg, dict) and last_msg.get("role") == "user"
                        and isinstance(last_msg.get("content"), str)
                        and not last_msg["content"].lstrip().startswith(("/solve ", "/prove "))):
                    import director
                    fix_info = director.analyze_prompt(last_msg["content"])
                    if fix_info["changed"]:
                        body = dict(body, messages=[*body["messages"][:-1], dict(last_msg, content=fix_info["corrected"])])
                        prompt_fixes = dict(original=fix_info["original"], corrected=fix_info["corrected"],
                                            fixes=fix_info["fixes"])
            ids, limit, temp, stream, extra = request_args(body, self.server.engine, trim, smart=smart, pins=pins)
        except sqlite3.Error:
            return self.error("Local storage unavailable.", 500)
        except (TypeError, ValueError, RecursionError) as exc:
            return self.error(str(exc))
        if not self.server.lock.acquire(blocking=False):
            return self.error("Another response is in progress.", 429)
        cid = "chatcmpl-"+uuid.uuid4().hex
        event = self.server.active[cid] = threading.Event()
        meta = dict(id=cid, created=int(time.time()), model=self.server.engine.name)
        if extra["omitted"]:
            meta["vidya_omitted"] = extra["omitted"]
        evidence = []
        def chunk(delta, finish=None, **fields):
            obj = dict(meta, object="chat.completion.chunk", **fields,
                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
            self.wfile.write(("data: "+json.dumps(obj)+"\n\n").encode())
        try:
            if stream:
                self.headers_for(200, "text/event-stream")
                extra_init = {}
                if extra["context_info"]:
                    extra_init["vidya_context"] = extra["context_info"]
                if prompt_fixes:
                    extra_init["vidya_prompt_fixes"] = prompt_fixes
                chunk({"role": "assistant"}, **extra_init)
            else:
                if extra["context_info"]:
                    meta["vidya_context"] = extra["context_info"]
                if prompt_fixes:
                    meta["vidya_prompt_fixes"] = prompt_fixes
            last = body["messages"][-1]
            question = last["content"].strip() if last["role"] == "user" else ""
            explicit = question.partition(" ")[0] in ("/solve", "/prove", "/calc", "/compute", "/time", "/search", "/web", "/read", "/research")
            direct = None
            if not scoped and question.partition(" ")[0] in ("/solve", "/prove"):
                from deductions import solve, prove
                if extra["specs"] or extra["prefill"] or extra["stops"]:
                    raise ValueError("Use plain chat without custom stops for symbolic commands")
                action, _, expr = question.partition(" ")
                direct = solve(expr) if action == "/solve" else prove(expr)
                direct_count = len(self.server.engine.tok.encode(direct).ids)
                if direct_count > limit:
                    raise ValueError("Increase the answer budget for the complete proof result")
            elif not scoped and question and (explicit or any(v for k, v in local.items() if k != "audit")
                                               or (self.server.online and wants_web(body["messages"]))):
                ids, evidence = enrich(self.server.engine, self.server.library,
                                       body["messages"], local, event, self.server.online, base_ids=ids,
                                       allow_compute=getattr(self.server, "compute", False),
                                       **extra["template"])
                if explicit and not evidence:
                    raise ValueError("Too little context left for the tool result. Start a new chat.")
                limit = min(limit, self.server.engine.cfg.context-len(ids)-len(extra["prefill_ids"]))
                if limit < 1:
                    raise ValueError("Conversation is full. Start a new chat or shorten the message.")
                if stream and evidence:
                    chunk({}, vidya_sources=evidence)
                if not stream and evidence:
                    meta["vidya_sources"] = evidence
            specs = extra["specs"]
            prompt_cache = None
            if effort != "fast" and question and not explicit and not specs and not extra["prefill"] and not local["review"]:
                def progress(stage):
                    if stream:
                        chunk({}, vidya_stage=stage)
                engine = self.server.engine
                prompt_cache = request_cache(engine, ids, question, evidence, effort, limit)
                ids, effort_report = refine(engine, ids, question, evidence,
                                            effort, event, limit, progress, prompt_cache)
                if prompt_cache is not None:
                    effort_report["draft_prefix_tokens_reused"] = prompt_cache.reused
                if stream:
                    chunk({}, vidya_effort=effort_report)
                else:
                    meta["vidya_effort"] = effort_report
            hold = Holdback(extra["stops"], tools=bool(specs))
            think = ThinkFilter()
            def emit_piece(piece):
                if not stream or not piece:
                    return
                thought_d, ans_d = think.feed(piece)
                if thought_d:
                    chunk({"reasoning_content": thought_d})
                if ans_d:
                    chunk({"content": ans_d})
            first = hold.feed(extra["prefill"])
            emit_piece(first)
            count, finish = 0, "stop"
            gen_kw = dict(repetition_penalty=extra["repetition_penalty"]) if extra["repetition_penalty"] != 1.0 else {}
            if extra.get("min_p", 0.0) > 0.0:
                gen_kw["min_p"] = extra["min_p"]
            if extra.get("top_k", 0) > 0:
                gen_kw["top_k"] = extra["top_k"]
            if prompt_cache is not None:
                gen_kw["prompt_cache"] = prompt_cache
            stats = {}
            if getattr(self.server.engine, "speculate", 0) and not scoped:
                gen_kw["decode_stats"] = stats
            output = [(direct, "stop")] if direct is not None else self.server.engine.generate(
                    ids + extra["prefill_ids"], limit, temp, event,
                    extra["top_p"], extra["seed"], **gen_kw)
            for count, (piece, done) in enumerate(output, 1):
                out = hold.feed(piece)
                emit_piece(out)
                if hold.stopped:
                    break
                finish = done or finish
            if direct is not None:
                count = direct_count
            tail = hold.flush()
            emit_piece(tail)
            if stream:
                thought_d, ans_d = think.flush()
                if thought_d:
                    chunk({"reasoning_content": thought_d})
                if ans_d:
                    chunk({"content": ans_d})
            thought, clean_text = split_thinking(hold.text)
            if specs:
                content, calls, errors = parse_calls(hold.text, specs)
                _, content = split_thinking(content)
            else:
                content, calls, errors = clean_text, [], []
            if not extra["parallel"]:
                calls = calls[:1]
            if calls:
                finish = "tool_calls"
            if errors:
                meta["vidya_tool_errors"] = errors
            if content and not calls and not event.is_set() and (local["audit"] or verify_reply or predict):
                fields = {}
                if local["audit"]:
                    fields["vidya_audit"] = audit_answer(content, evidence)
                if verify_reply:
                    fields["vidya_verification"] = verify(content, evidence, question)
                if predict and question:
                    fields["vidya_suggestions"] = next_steps(
                        body["messages"], content, finish, fields.get("vidya_verification"),
                        fields.get("vidya_audit"))
                if stream and fields:
                    chunk({}, **fields)
                else:
                    meta.update(fields)
            if stats and not event.is_set():
                if stream:
                    chunk({}, vidya_speculation=stats)
                else:
                    meta["vidya_speculation"] = stats
            usage = dict(prompt_tokens=len(ids), completion_tokens=count,
                         total_tokens=len(ids)+count)
            if stream:
                if calls:
                    chunk({"tool_calls": [dict(call, index=i) for i, call in enumerate(calls)]})
                chunk({}, finish)
                if extra["usage"]:
                    self.wfile.write(("data: "+json.dumps(dict(meta, object="chat.completion.chunk",
                                      choices=[], usage=usage))+"\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                if extra.get("response_schema") and not calls:
                    try:
                        parsed = json.loads(content)
                        check_schema(parsed, extra["response_schema"], "response")
                    except (ValueError, RecursionError) as exc:
                        meta["vidya_schema_error"] = str(exc)
                message = dict(role="assistant", content=content if (content or not calls) else None)
                if thought:
                    message["reasoning_content"] = thought
                if calls:
                    message["tool_calls"] = calls
                self.reply(dict(meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)], usage=usage))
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
    p.add_argument("--host", default="127.0.0.1", help="Bind host (non-loopback requires --api-key)")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--api-key", default=os.environ.get("VIDYA_API_KEY"),
                   help="Optional Bearer token (or VIDYA_API_KEY env) for authenticated access")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--storage", type=Path, default=Path.home()/".local"/"share"/"vidya",
                   help="Private library directory outside the checkout")
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    p.add_argument("--dense-gpu", action="store_true", help="Keep expanded FP16 matrices on GPU")
    p.add_argument("--project", help="Named local project with separate memory, history and logs")
    p.add_argument("--exchange", type=Path, help="Existing dedicated folder for explicit Studio file handoffs")
    p.add_argument("--speculate", type=int, choices=range(9), default=0, help="Greedy prompt lookup draft size")
    p.add_argument("--million", action="store_true", help="Experimental sparse inference up to 1,048,576 positions")
    p.add_argument("--adapter", type=Path, help="Reviewed continuous learning state")
    p.add_argument("--prefill", type=int, help="Prompt batch size in tokens (1-512)")
    p.add_argument("--expand-mb", type=int, default=0, help="MiB budget for selected expanded GPU weights")
    p.add_argument("--semantic", action="store_true", help="Index documents and saved memories with local Vidya vectors")
    p.add_argument("--speech-model", type=Path, help="Local faster-whisper model folder")
    p.add_argument("--vision-model", type=Path, help="Local SmolVLM instruction model folder")
    p.add_argument("--art-model", type=Path, help="Local Stable Diffusion 1.x folder")
    p.add_argument("--web", action="store_true", help="Enable explicit online search commands")
    p.add_argument("--workspace", type=Path, help="Project folder coding and team agents may edit")
    p.add_argument("--computer", action="store_true", help="Enable computer control (every action asks)")
    p.add_argument("--allow-app", action="append", default=[], help="App computer control may use")
    p.add_argument("--compute", action="store_true", help="Enable restricted Python calculations on a trusted local host")
    p.add_argument("--agent-auto", action="append", choices=("write", "exec"), default=[],
                   help="Allow API callers to request this automatic action on a trusted local host")
    p.add_argument("--scoped-keys", action="store_true", help="Local API only, use access.py credentials")
    args = p.parse_args()
    if args.scoped_keys and (args.api_key or args.host not in ("127.0.0.1", "localhost")):
        p.error("Scoped keys require loopback and no global API key")
    if args.compute and args.host not in ("127.0.0.1", "localhost"):
        p.error("--compute requires a loopback host")
    if args.agent_auto and (args.host not in ("127.0.0.1", "localhost") or not args.api_key):
        p.error("--agent-auto requires a loopback host and API key")
    project = None
    if args.exchange and not args.project:
        p.error("--exchange requires a named project")
    if args.project:
        if args.host not in ("127.0.0.1", "localhost") or args.scoped_keys:
            p.error("Named projects require a personal loopback server")
        from projects import Project
        try:
            project = Project(args.project, args.storage,
                              args.workspace.expanduser().resolve() if args.workspace else None, args.exchange)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        args.storage = project.storage
    media = LocalMedia(args.speech_model, args.vision_model)
    torch.set_num_threads(1)
    engine = Engine(args.bundle, args.threads, args.device, args.dense_gpu,
                    prefill=args.prefill, expand_mb=args.expand_mb, speculate=args.speculate)
    if args.adapter:
        from continual_learning import attach
        attach(engine, args.adapter)
    if args.million:
        from sparse_context import extend
        extend(engine)
    if args.host not in ("127.0.0.1", "localhost") and not args.api_key:
        raise SystemExit("Binding to a non-loopback host requires --api-key or VIDYA_API_KEY.")
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.project = project
        server.scoped_keys = args.scoped_keys
        server.api_key = args.api_key
        server.online = engine.web = args.web  # engine.web tells the identity that search results may come
        server.artist = Artist(args.art_model, engine.device)
        server.media = media
        server.library = Library(args.storage, engine if args.semantic else None)
        server.library.reindex()
        server.engine, server.lock, server.active = engine, threading.Lock(), {}
        server.workspace = args.workspace.expanduser().resolve() if args.workspace else None
        server.computer, server.computer_apps = args.computer, args.allow_app
        server.agent_auto = args.agent_auto
        server.compute = args.compute
        server.approvals = {}
        server.audit = args.storage / "agent-audit.jsonl"
        print(f"Vidya chat at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

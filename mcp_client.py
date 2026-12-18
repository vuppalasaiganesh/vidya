"""Use any MCP server's tools from Vidya: Gmail, GitHub, Slack, databases, and more.

Supports both local stdio MCP servers and remote HTTP(S) JSON-RPC MCP servers.
Servers are listed in a JSON file you control:

    {"servers": {
       "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                  "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "$GITHUB_TOKEN"},
                  "risk": {"search_repositories": "read", "create_issue": "send"}},
       "remote_docs": {"url": "https://mcp.example.com/rpc",
                       "headers": {"Authorization": "Bearer $DOCS_MCP_TOKEN"},
                       "required": false}
    }}

Risk per tool comes from the file, else from the server's own annotations
(readOnlyHint means read), else `send`, so anything that might act on the
world needs a person's approval. All results are untrusted data. Environment
values written as $NAME are read from your environment, so secrets stay out of
the file and out of Vidya's context.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from agents import RISKS, Tool

PROTOCOL = "2025-06-18"


class Server:
    """A minimal MCP stdio client: initialize, ping, tools/list, tools/call (JSON-RPC 2.0)."""
    def __init__(self, name, command, args=(), env=None, timeout=60, auto_restart=False):
        self.name, self.timeout = name, timeout
        self._command, self._args, self._env = command, tuple(args), dict(env or {})
        self._auto_restart = auto_restart
        self.lock, self.next_id = threading.Lock(), 0
        self.replies, self.arrived = {}, threading.Condition()
        self.proc = None
        self._start()

    def _start(self):
        resolved = {k: os.path.expandvars(v) for k, v in self._env.items()}
        self.proc = subprocess.Popen([self._command, *self._args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env={**os.environ, **resolved})
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        self.request("initialize", dict(protocolVersion=PROTOCOL, capabilities={},
                                        clientInfo=dict(name="vidya", version="1.1")))
        self.notify("notifications/initialized")

    def _read(self, proc):
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if "id" in message and ("result" in message or "error" in message):
                with self.arrived:
                    self.replies[message["id"]] = message
                    self.arrived.notify_all()

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _ensure_alive(self):
        if not self.alive():
            if self._auto_restart:
                self._start()
            else:
                raise RuntimeError(f"MCP server {self.name} is no longer running.")

    def _send(self, message):
        with self.lock:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()

    def notify(self, method, params=None):
        self._send(dict(jsonrpc="2.0", method=method, params=params or {}))

    def request(self, method, params=None):
        if method != "initialize":
            self._ensure_alive()
        with self.lock:
            self.next_id += 1
            ident = self.next_id
        self._send(dict(jsonrpc="2.0", id=ident, method=method, params=params or {}))
        with self.arrived:
            if not self.arrived.wait_for(lambda: ident in self.replies, self.timeout):
                raise TimeoutError(f"MCP server {self.name} did not answer {method}.")
            message = self.replies.pop(ident)
        if "error" in message:
            raise RuntimeError(f"{self.name}: {message['error'].get('message', message['error'])}")
        return message["result"]

    def ping(self):
        try:
            self.request("ping", {})
            return True
        except Exception:
            return self.alive()

    def tools(self):
        found, cursor = [], None
        while True:
            page = self.request("tools/list", {"cursor": cursor} if cursor else {})
            found += page.get("tools", [])
            cursor = page.get("nextCursor")
            if not cursor:
                return found

    def call(self, tool, arguments):
        result = self.request("tools/call", dict(name=tool, arguments=arguments))
        return _format_result(result)

    def close(self):
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class HttpServer:
    """MCP Streamable HTTP / JSON-RPC 2.0 client for remote MCP endpoints."""

    def __init__(self, name, url, headers=None, timeout=60):
        u = urlsplit(str(url))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"MCP HTTP server {name} requires an http(s):// URL.")
        self.name = name
        self.url = str(url)
        self.timeout = timeout
        self.headers = {k: os.path.expandvars(str(v)) for k, v in (headers or {}).items()}
        self.lock, self.next_id = threading.Lock(), 0
        self.session_id = None
        self._closed = False
        self.request("initialize", dict(protocolVersion=PROTOCOL, capabilities={},
                                        clientInfo=dict(name="vidya", version="1.1")))
        self.notify("notifications/initialized")

    def _headers(self):
        h = {"Content-Type": "application/json", "Accept": "application/json", **self.headers}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _post(self, payload, expect_reply=True):
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                sid = res.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                raw = res.read().decode("utf-8")
                if not expect_reply or not raw.strip():
                    return None
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"{self.name}: HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"{self.name}: unreachable or invalid response: {exc}") from exc

    def notify(self, method, params=None):
        try:
            self._post(dict(jsonrpc="2.0", method=method, params=params or {}), expect_reply=False)
        except RuntimeError:
            pass

    def request(self, method, params=None):
        if self._closed:
            raise RuntimeError(f"MCP HTTP server {self.name} is closed.")
        with self.lock:
            self.next_id += 1
            ident = self.next_id
        message = self._post(dict(jsonrpc="2.0", id=ident, method=method, params=params or {}), expect_reply=True)
        if not isinstance(message, dict):
            raise RuntimeError(f"{self.name}: empty JSON-RPC response for {method}.")
        if "error" in message:
            raise RuntimeError(f"{self.name}: {message['error'].get('message', message['error'])}")
        return message["result"]

    def alive(self):
        if self._closed:
            return False
        try:
            self.request("ping", {})
            return True
        except Exception:
            return False

    def tools(self):
        found, cursor = [], None
        while True:
            page = self.request("tools/list", {"cursor": cursor} if cursor else {})
            found += page.get("tools", [])
            cursor = page.get("nextCursor")
            if not cursor:
                return found

    def call(self, tool, arguments):
        result = self.request("tools/call", dict(name=tool, arguments=arguments))
        return _format_result(result)

    def close(self):
        self._closed = True


def _format_result(result):
    parts = []
    for item in result.get("content", []):
        if item.get("type") == "text":
            parts.append(item["text"])
        else:
            parts.append(f"[{item.get('type')} content omitted]")
    text = "\n".join(parts) or json.dumps(result.get("structuredContent", {}))[:4000]
    return ("Error from tool: " if result.get("isError") else "") + text


def risk_for(spec, overrides):
    name = spec["name"]
    if name in overrides:
        if overrides[name] not in RISKS:
            raise ValueError(f"Risk for {name} must be one of {RISKS}.")
        return overrides[name]
    hints = spec.get("annotations") or {}
    return "read" if hints.get("readOnlyHint") else "send"


def clean_schema(schema):
    schema = dict(schema or {"type": "object", "properties": {}})
    schema.pop("$schema", None)
    schema.setdefault("type", "object")
    return schema


def connect_entry(name, entry):
    """Connect a single stdio or HTTP MCP server entry. Returns (tools, server)."""
    if "url" in entry:
        server = HttpServer(name, entry["url"], entry.get("headers"), timeout=entry.get("timeout", 60))
    else:
        server = Server(name, entry["command"], entry.get("args", ()), entry.get("env"),
                        timeout=entry.get("timeout", 60), auto_restart=bool(entry.get("auto_restart", False)))
    allow = set(entry.get("tools", ()))
    tools = []
    for spec in server.tools():
        if allow and spec["name"] not in allow:
            continue
        tools.append(Tool(f"{name}.{spec['name']}"[:64], (spec.get("description") or spec["name"])[:500],
                          clean_schema(spec.get("inputSchema")),
                          lambda _s=server, _n=spec["name"], **kw: _s.call(_n, kw),
                          risk_for(spec, entry.get("risk", {})), untrusted=True))
    return tools, server


def connect(config_path, only=()):
    """Start the configured servers. Returns (tools, servers)."""
    config = json.loads(Path(config_path).expanduser().read_text())
    tools, servers = [], []
    for name, entry in config["servers"].items():
        if only and name not in only:
            continue
        if entry.get("enabled", True) is False:
            continue
        try:
            found, server = connect_entry(name, entry)
        except Exception as exc:
            if entry.get("required", True) is False:
                print(f"[vidya mcp] skipping optional server {name}: {exc}", file=sys.stderr)
                continue
            raise
        servers.append(server)
        tools += found
    return tools, servers

"""Use any MCP server's tools from Vidya: Gmail, GitHub, Slack, databases, and more.

Servers are listed in a JSON file you control:

    {"servers": {
       "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                  "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "$GITHUB_TOKEN"},
                  "risk": {"search_repositories": "read", "create_issue": "send"}}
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
import threading

from agents import RISKS, Tool

PROTOCOL = "2025-06-18"


class Server:
    """A minimal MCP stdio client: initialize, tools/list, tools/call (JSON-RPC 2.0)."""
    def __init__(self, name, command, args=(), env=None, timeout=60):
        resolved = {k: os.path.expandvars(v) for k, v in (env or {}).items()}
        self.name, self.timeout = name, timeout
        self.proc = subprocess.Popen([command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env={**os.environ, **resolved})
        self.lock, self.next_id = threading.Lock(), 0
        self.replies, self.arrived = {}, threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        self.request("initialize", dict(protocolVersion=PROTOCOL, capabilities={},
                                        clientInfo=dict(name="vidya", version="1.0")))
        self.notify("notifications/initialized")

    def _read(self):
        for line in self.proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if "id" in message and ("result" in message or "error" in message):
                with self.arrived:
                    self.replies[message["id"]] = message
                    self.arrived.notify_all()

    def _send(self, message):
        with self.lock:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()

    def notify(self, method, params=None):
        self._send(dict(jsonrpc="2.0", method=method, params=params or {}))

    def request(self, method, params=None):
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
        parts = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item["text"])
            else:
                parts.append(f"[{item.get('type')} content omitted]")
        text = "\n".join(parts) or json.dumps(result.get("structuredContent", {}))[:4000]
        return ("Error from tool: " if result.get("isError") else "") + text

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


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


def connect(config_path, only=()):
    """Start the configured servers. Returns (tools, servers)."""
    config = json.loads(Path(config_path).expanduser().read_text())
    tools, servers = [], []
    for name, entry in config["servers"].items():
        if only and name not in only:
            continue
        server = Server(name, entry["command"], entry.get("args", ()), entry.get("env"))
        servers.append(server)
        allow = set(entry.get("tools", ()))
        for spec in server.tools():
            if allow and spec["name"] not in allow:
                continue
            tools.append(Tool(f"{name}.{spec['name']}"[:64], (spec.get("description") or spec["name"])[:500],
                              clean_schema(spec.get("inputSchema")),
                              lambda _s=server, _n=spec["name"], **kw: _s.call(_n, kw),
                              risk_for(spec, entry.get("risk", {})), untrusted=True))
    return tools, servers

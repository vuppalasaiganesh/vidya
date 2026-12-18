"""Model Context Protocol server exposing a running Vidya chat server to agents.

Runs over stdio with only the standard library. It forwards to the HTTP server
started by chat.py, so the model is loaded once. Register it in an MCP client,
for example Claude Code:

    claude mcp add vidya -- python /path/to/vidya/mcp_server.py --port 8766

By default every tool is read-only. Pass --allow-write to also expose
`vidya_save_note` and `vidya_health`.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
READ_ONLY = dict(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE_LOCAL = dict(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

TOOLS = [
    dict(name="vidya_chat",
         description="Ask the local Vidya model. Optionally ground the answer in the user's "
                     "saved notes (memory) and imported documents.",
         inputSchema=dict(type="object", required=["prompt"], properties=dict(
             prompt=dict(type="string", description="Question or instruction"),
             system=dict(type="string", description="Optional system instruction"),
             documents=dict(type="boolean", description="Search imported documents", default=False),
             memory=dict(type="boolean", description="Use saved notes", default=False),
             max_tokens=dict(type="integer", minimum=1, maximum=2048, default=512),
             temperature=dict(type="number", minimum=0, maximum=2, default=0.3))),
         annotations=READ_ONLY),
    dict(name="vidya_search_library",
         description="Full-text search of the user's local Vidya documents or notes. "
                     "Returns matching passages with titles and page numbers.",
         inputSchema=dict(type="object", required=["query"], properties=dict(
             query=dict(type="string", description="Keywords"),
             kind=dict(type="string", enum=["document", "memory"], default="document"),
             limit=dict(type="integer", minimum=1, maximum=8, default=4))),
         annotations=READ_ONLY),
    dict(name="vidya_list_library",
         description="List saved notes and imported documents in the local Vidya library.",
         inputSchema=dict(type="object", properties={}), annotations=READ_ONLY),
    dict(name="vidya_code_explore",
         description="Ask Vidya's coding engine about the project chat.py was started with "
                     "(--workspace). It searches and reads files but cannot edit or run anything.",
         inputSchema=dict(type="object", required=["question"], properties=dict(
             question=dict(type="string", description="What to find out about the code"),
             steps=dict(type="integer", minimum=1, maximum=30, description="Tool steps, default 12"))),
         annotations=READ_ONLY),
    dict(name="vidya_status",
         description="Report the loaded Vidya model, precision, device and context length.",
         inputSchema=dict(type="object", properties={}), annotations=READ_ONLY),
]

EXTENDED_TOOLS = [
    dict(name="vidya_save_note",
         description="Save a short note to the user's local Vidya memory library.",
         inputSchema=dict(type="object", required=["title", "text"], properties=dict(
             title=dict(type="string", description="Note title"),
             text=dict(type="string", description="Note body"))),
         annotations=WRITE_LOCAL),
    dict(name="vidya_health",
         description="Check the health and availability of the running Vidya server.",
         inputSchema=dict(type="object", properties={}), annotations=READ_ONLY),
]


class Bridge:
    def __init__(self, port, timeout=600, host="127.0.0.1", token=None, allow_write=False):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout
        self.token = token if token is not None else os.environ.get("VIDYA_API_KEY")
        self.allow_write = bool(allow_write)
        self._model = None

    def active_tools(self):
        return TOOLS + (EXTENDED_TOOLS if self.allow_write else [])

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def http(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return json.loads(res.read())
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read())["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {exc.code}"
            raise RuntimeError(message) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Vidya is not reachable at {self.base}. Start chat.py first.") from exc

    def stream(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return [json.loads(line) for line in res if line.strip()]
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read())["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {exc.code}"
            raise RuntimeError(message) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Vidya is not reachable at {self.base}. Start chat.py first.") from exc

    def model(self):
        if self._model is None:
            self._model = self.http("/v1/models")["data"][0]["id"]
        return self._model

    def call(self, name, args):
        if name == "vidya_status":
            return json.dumps(self.http("/v1/models")["data"][0], indent=2)
        if name == "vidya_health":
            return json.dumps(self.http("/health"), indent=2)
        if name == "vidya_save_note":
            if not self.allow_write:
                raise RuntimeError("vidya_save_note requires --allow-write.")
            out = self.http("/library/save", dict(kind="memory", title=args["title"], text=args["text"]))
            return f"Saved note {args['title']!r} (id={out.get('id')})."
        if name == "vidya_code_explore":
            events = self.stream("/agents/run", dict(mode="code", task=args["question"], read_only=True,
                                                     steps=args.get("steps", 12)))
            done = next((e for e in events if e.get("type") == "done"), None)
            if done is None:
                failure = next((e.get("text") for e in events if e.get("type") == "error"), "No answer.")
                raise RuntimeError(failure)
            used = [e["tool"] for e in events if e.get("type") == "call"]
            return (done.get("answer") or f"Stopped: {done.get('stopped')}") + (
                f"\n\n(Read with: {', '.join(used)})" if used else "")
        if name == "vidya_list_library":
            items = self.http("/library")["items"]
            return json.dumps(items, indent=2, ensure_ascii=False) if items else "The library is empty."
        if name == "vidya_search_library":
            rows = self.http("/library/search", dict(query=args["query"], kind=args.get("kind", "document"),
                                                     limit=args.get("limit", 4)))["results"]
            if not rows:
                return "No matching passages."
            return "\n\n".join(
                f"[{i}] {r.get('title')}" + (f" (page {r['page']})" if r.get("page") else "") + "\n" + r.get("text", "")
                for i, r in enumerate(rows, 1))
        if name == "vidya_chat":
            messages = ([dict(role="system", content=args["system"])] if args.get("system") else [])
            messages.append(dict(role="user", content=args["prompt"]))
            body = dict(model=self.model(), messages=messages,
                        max_tokens=args.get("max_tokens", 512), temperature=args.get("temperature", 0.3),
                        vidya=dict(documents=bool(args.get("documents")), memory=bool(args.get("memory"))))
            out = self.http("/v1/chat/completions", body)
            text = out["choices"][0]["message"]["content"] or ""
            sources = out.get("vidya_sources") or []
            if sources:
                text += "\n\nSources:\n" + "\n".join(s.get("label", s.get("title", "")) for s in sources)
            return text
        raise KeyError(name)


def validate(name, args, tools=TOOLS):
    tool = next((t for t in tools if t["name"] == name), None)
    if tool is None:
        raise KeyError(name)
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    props = tool["inputSchema"]["properties"]
    for key in tool["inputSchema"].get("required", []):
        if not isinstance(args.get(key), str) or not args[key].strip():
            raise ValueError(f"{key} is required")
    kinds = dict(string=str, boolean=bool, integer=int, number=(int, float))
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            raise ValueError(f"unknown argument {key}")
        if not isinstance(value, kinds[spec["type"]]) or (spec["type"] != "boolean" and isinstance(value, bool)):
            raise ValueError(f"{key} must be {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"{key} must be one of {spec['enum']}")
        if "minimum" in spec and not spec["minimum"] <= value <= spec["maximum"]:
            raise ValueError(f"{key} must be between {spec['minimum']} and {spec['maximum']}")


def handle(msg, bridge):
    """Return a JSON-RPC response for one message, or None for notifications."""
    method, ident = msg.get("method"), msg.get("id")
    if ident is None:
        return None
    def ok(result):
        return dict(jsonrpc="2.0", id=ident, result=result)
    tools = bridge.active_tools() if hasattr(bridge, "active_tools") else TOOLS
    if method == "initialize":
        asked = (msg.get("params") or {}).get("protocolVersion")
        return ok(dict(protocolVersion=asked if asked in PROTOCOLS else PROTOCOLS[0],
                       capabilities=dict(tools=dict(listChanged=False)),
                       serverInfo=dict(name="vidya", version="1.1.0"),
                       instructions="Tools reach the user's Vidya model and private library."))
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok(dict(tools=tools))
    if method == "tools/call":
        params = msg.get("params") or {}
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            validate(name, args, tools=tools)
        except KeyError:
            return dict(jsonrpc="2.0", id=ident, error=dict(code=-32602, message=f"Unknown tool {name}"))
        except ValueError as exc:
            return ok(dict(content=[dict(type="text", text=f"Invalid arguments: {exc}")], isError=True))
        try:
            return ok(dict(content=[dict(type="text", text=bridge.call(name, args))], isError=False))
        except (RuntimeError, KeyError, ValueError, TypeError) as exc:
            return ok(dict(content=[dict(type="text", text=str(exc))], isError=True))
    return dict(jsonrpc="2.0", id=ident, error=dict(code=-32601, message=f"Method not found: {method}"))


def serve(bridge, stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            reply = handle(msg, bridge) if isinstance(msg, dict) else dict(
                jsonrpc="2.0", id=None, error=dict(code=-32600, message="Invalid request"))
        except ValueError:
            reply = dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="Parse error"))
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1", help="Host of the running chat.py server")
    p.add_argument("--port", type=int, default=8766, help="Port of the running chat.py server")
    p.add_argument("--token", default=None, help="Bearer token for chat.py (or VIDYA_API_KEY env)")
    p.add_argument("--allow-write", action="store_true", help="Expose vidya_save_note and vidya_health")
    p.add_argument("--timeout", type=int, default=600, help="Seconds to wait for a generation")
    a = p.parse_args()
    serve(Bridge(a.port, a.timeout, host=a.host, token=a.token, allow_write=a.allow_write))

"""Validation tests for plugins.py and HTTP MCP client transport (no torch required)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from agents import Tool, schema
from mcp_client import HttpServer, connect
from plugins import CircuitBreaker, PluginRegistry


def demo_plugin_factory(config):
    prefix = config.get("prefix", "ok")
    closed = []
    tools = [
        Tool("echo", "Echo input text.", schema(["text"], text=("string", "Text")),
             lambda text: f"{prefix}:{text}", risk="read"),
        Tool("post", "Post externally.", schema(["text"], text=("string", "Text")),
             lambda text: f"posted:{text}", risk="send"),
    ]
    return dict(tools=tools, health=lambda: dict(ok=True, detail="ready"), close=lambda: closed.append(True))


class PluginRegistryChecks(unittest.TestCase):
    def test_manifest_loading_env_expansion_and_health(self):
        os.environ["VIDYA_DEMO_PREFIX"] = "hello"
        self.addCleanup(lambda: os.environ.pop("VIDYA_DEMO_PREFIX", None))
        tmp = Path(tempfile.mkdtemp())
        manifest = tmp / "demo.plugin.json"
        manifest.write_text(json.dumps({
            "plugins": [
                {
                    "name": "demo",
                    "version": "1.2.0",
                    "description": "Demo connector",
                    "entry": f"{__name__}:demo_plugin_factory",
                    "config": {"prefix": "$VIDYA_DEMO_PREFIX"},
                },
                {
                    "name": "disabled_one",
                    "enabled": False,
                    "entry": f"{__name__}:demo_plugin_factory",
                },
            ]
        }), encoding="utf-8")

        reg = PluginRegistry()
        reg.load_path(tmp)
        by = {t.name: t for t in reg.tools()}
        self.assertIn("demo.echo", by)
        self.assertIn("demo.post", by)
        self.assertNotIn("disabled_one.echo", by)
        self.assertEqual(by["demo.echo"].risk, "read")
        self.assertEqual(by["demo.post"].risk, "send")
        self.assertEqual(by["demo.echo"].run(text="world"), "hello:world")

        health = reg.health()
        self.assertTrue(health["demo"]["ok"])
        self.assertEqual(health["demo"]["version"], "1.2.0")
        reg.close()

    def test_retries_only_for_read_and_circuit_breaker(self):
        now = [0.0]
        reg = PluginRegistry(clock=lambda: now[0], sleep=lambda _: None)

        read_attempts = [0]
        def flaky_read():
            read_attempts[0] += 1
            if read_attempts[0] < 3:
                raise TimeoutError("transient")
            return "recovered"

        send_attempts = [0]
        def flaky_send():
            send_attempts[0] += 1
            raise TimeoutError("network blip")

        reg.register("flaky", [
            Tool("get", "Read", schema(), flaky_read, risk="read"),
            Tool("push", "Send", schema(), flaky_send, risk="send"),
        ], retries=2, failure_threshold=2, recovery_seconds=10.0)
        by = {t.name: t for t in reg.tools()}

        # Read tool retries twice and succeeds on attempt 3.
        self.assertEqual(by["flaky.get"].run(), "recovered")
        self.assertEqual(read_attempts[0], 3)

        # Send tool NEVER retries (only 1 attempt per call), and trips circuit breaker after 2 failures.
        with self.assertRaises(TimeoutError):
            by["flaky.push"].run()
        self.assertEqual(send_attempts[0], 1)
        with self.assertRaises(TimeoutError):
            by["flaky.push"].run()
        self.assertEqual(send_attempts[0], 2)

        # Circuit is now open: fast-fails without calling the underlying tool.
        self.assertFalse(reg.health()["flaky"]["ok"])
        with self.assertRaises(RuntimeError) as ctx:
            by["flaky.push"].run()
        self.assertIn("temporarily paused", str(ctx.exception))
        self.assertEqual(send_attempts[0], 2)

        # After cooldown elapses, probe is allowed again.
        now[0] = 11.0
        self.assertTrue(reg.health()["flaky"]["ok"])


class HttpMcpChecks(unittest.TestCase):
    def setUp(self):
        seen_auth = []
        self.seen_auth = seen_auth

        class MockMcpHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen_auth.append(self.headers.get("Authorization"))
                if self.headers.get("Authorization") != "Bearer mcp-secret":
                    self.send_response(401)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                msg = json.loads(self.rfile.read(length))
                if "id" not in msg:
                    self.send_response(204)
                    self.end_headers()
                    return
                method = msg["method"]
                if method == "initialize":
                    result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "remote"}}
                elif method == "ping":
                    result = {}
                elif method == "tools/list":
                    result = {"tools": [
                        {"name": "search", "description": "Search docs", "annotations": {"readOnlyHint": True},
                         "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                        {"name": "create_ticket", "description": "Create ticket",
                         "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}}},
                    ]}
                else:
                    args = msg["params"]["arguments"]
                    result = {"content": [{"type": "text", "text": "remote:" + json.dumps(args)}]}
                payload = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-42")
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockMcpHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/rpc"

    def test_http_mcp_connect_and_optional_skip(self):
        os.environ["VIDYA_MCP_TEST_KEY"] = "mcp-secret"
        self.addCleanup(lambda: os.environ.pop("VIDYA_MCP_TEST_KEY", None))
        tmp = Path(tempfile.mkdtemp())
        cfg = tmp / "mcp.json"
        cfg.write_text(json.dumps({
            "servers": {
                "docs": {"url": self.url, "headers": {"Authorization": "Bearer $VIDYA_MCP_TEST_KEY"}},
                "broken_optional": {"url": "http://127.0.0.1:1/unreachable", "required": False, "timeout": 1},
            }
        }), encoding="utf-8")

        tools, servers = connect(cfg)
        self.addCleanup(lambda: [s.close() for s in servers])
        self.assertEqual(len(servers), 1)
        self.assertIsInstance(servers[0], HttpServer)
        self.assertEqual(servers[0].session_id, "sess-42")
        self.assertTrue(servers[0].alive())
        by = {t.name: t for t in tools}
        self.assertEqual((by["docs.search"].risk, by["docs.create_ticket"].risk), ("read", "send"))
        self.assertEqual(by["docs.search"].run(q="vidya"), 'remote:{"q": "vidya"}')


if __name__ == "__main__":
    unittest.main()
